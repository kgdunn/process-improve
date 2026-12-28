# (c) Kevin Dunn, 2010-2026. MIT License. Based on own private work over the years.
"""Resampling utilities for the multivariate estimators (ENG-01).

Holds :class:`Resampler`, which rebuilds an estimator across jackknife,
bootstrap or fractional resamples of a :class:`DataFrameDict` and summarizes the
spread of a chosen parameter, and its standard error.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from tqdm import tqdm

from .._random import check_random_state
from ..visualization.colors import colorscale
from ._common import BlockSet
from ._tpls import DataFrameDict

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - exercised via env-without-plotly
    from process_improve._extras import _MissingExtra

    go = _MissingExtra("plotly", "plotting")  # type: ignore[assignment]

try:
    import ridgeplot
except ImportError:  # pragma: no cover - exercised via env-without-plotly
    from process_improve._extras import _MissingExtra

    ridgeplot = _MissingExtra("ridgeplot", "plotting")  # type: ignore[assignment]


class Resampler:
    """Base class for resampling methods."""

    def __init__(
        self,
        estimator: BaseEstimator,
        x: DataFrameDict,
        accessor: Callable,
        use_jackknife: bool = True,
        bootstrap_rounds: int = 0,
        fraction_excluded: float = 0.0,
        random_state: int | np.random.Generator | None = None,
    ):
        """Initialize the resampling method.

        The `accessor` is a callable that takes an estimator and returns the parameters of interest.

        Resampling-mode parameters (see ``resample()`` below for the actual precedence):
            * `use_jackknife` flag indicates whether to use jackknife resampling (leave out one sample; rebuild)
            * `bootstrap_rounds` specifies the number of bootstrap rounds if applicable (resample data with replacement)
            * `fraction_excluded` specifies the fraction of the rows to leave out in each resample (for fractional
              resampling), strictly between 0 and 1

        These are validated as mutually exclusive only when *all three* are set together
        (a ``ValueError`` is raised in that case). Setting just two, such as leaving
        ``use_jackknife=True`` (the default) and additionally passing ``bootstrap_rounds > 0``,
        does NOT raise: ``resample()`` picks by strict precedence ``jackknife > bootstrap
        > fractional``, so the request further down that ordering is silently ignored.
        Callers that want bootstrap or fractional resampling should therefore also pass
        ``use_jackknife=False`` explicitly.

        Parameters
        ----------
        random_state : int, np.random.Generator, or None, optional
            Seeds the RNG used by ``bootstrap()`` and ``fractional()``;
            see ``docs/development/reproducibility.rst`` (ENG-08). Pass
            the same int twice to get bit-identical resamples; pass
            ``None`` for fresh entropy on each call. ``jackknife()``
            is deterministic and ignores this parameter.
        """
        if not isinstance(estimator, BaseEstimator):
            raise TypeError("estimator must be a BaseEstimator instance.")
        self.estimator = estimator

        # Both containers offer the only two things resampling needs: ``len(x)`` rows
        # and ``x[indices]`` row-slicing. ``DataFrameDict`` is TPLS's nested Z/F/Y
        # layout; ``BlockSet`` is the flat ``dict[str, DataFrame]`` that MBPCA and
        # MBPLS take (#193). A plain dict is still refused: it silently has no row
        # axis, and guessing one for the caller is how a resample ends up misaligned.
        if not isinstance(x, DataFrameDict | BlockSet):
            raise TypeError(
                "x must be a DataFrameDict instance (TPLS) or a BlockSet instance (multi-block); "
                f"got {type(x).__name__}. Wrap a plain dict[str, DataFrame] in BlockSet(...)."
            )
        self.x = x

        if not callable(accessor):
            raise TypeError("accessor must be a callable function.")
        self.accessor = accessor

        self.use_jackknife = use_jackknife
        self.bootstrap_rounds = int(bootstrap_rounds)
        self.fraction_excluded = float(fraction_excluded)
        if self.use_jackknife and self.bootstrap_rounds > 0 and self.fraction_excluded > 0.0:
            raise ValueError(
                "`use_jackknife`, `bootstrap_rounds`, and `fraction_excluded` are mutually exclusive. "
                "Set only one of them."
            )

        # Resolve random_state up front so the same instance can be
        # called twice and produce bit-identical resamples (ENG-08).
        # Keep the original value for repr / debugging.
        self.random_state = random_state
        self._rng = check_random_state(random_state)

        self.parameters: list = []
        self.n_resamples = 0
        # What the resampling that filled ``parameters`` drew, for the plot, and the standard error of an
        # estimate per standard deviation of its resampled values, for ``summary``.
        self._drew = ""  # pragma: no mutate - every resampling sets it before it is read
        self._error_per_spread = np.nan  # pragma: no mutate - every resampling sets it before it is read

    def resample(self, show_progress: bool = True) -> Resampler:
        """Perform the resampling."""
        if self.use_jackknife:
            return self.jackknife(show_progress=show_progress)
        elif self.bootstrap_rounds > 0:
            return self.bootstrap(show_progress=show_progress)
        elif self.fraction_excluded > 0.0:
            return self.fractional(show_progress=show_progress)
        else:
            raise ValueError("Either use_jackknife or bootstrap_rounds must be set.")

    def jackknife(self, show_progress: bool) -> Resampler:
        """Perform jackknife resampling on the given estimator: one fit without each row.

        The leave-one-out estimates in ``parameters`` hardly differ from each other: their spread is not the
        standard error of the estimate, which is about the square root of the number of rows times as large.
        :meth:`summary` gives it.
        """
        self.parameters = []
        indices = np.arange(len(self.x))
        for i in tqdm(range(len(self.x)), desc="Jackknife Resampling", disable=not show_progress):
            leave_one_out_indices = indices[indices != i]
            x_train = self.x[leave_one_out_indices]
            parameter = self.accessor(clone(self.estimator).fit(x_train))
            self.parameters.append(parameter)

        self.n_resamples = len(self.parameters)
        if self.n_resamples == 0:
            raise ValueError("No resamples were generated. Check your data and parameters.")
        self._drew = "leave-one-out estimates; their spread is not the standard error"
        self._error_per_spread = (len(self.x) - 1) / np.sqrt(len(self.x))
        return self

    def bootstrap(self, show_progress: bool) -> Resampler:
        """Perform bootstrap resampling on the given estimator."""
        self.parameters = []

        # Generate bootstrap samples, resample with replacement, in a loop of self.bootstrap_rounds iterations.
        # The shared ``self._rng`` is seeded via the constructor's ``random_state`` (ENG-08).
        for _ in tqdm(range(self.bootstrap_rounds), desc="Bootstrap Resampling", disable=not show_progress):
            indices = self._rng.choice(len(self.x), size=len(self.x))  # with replacement, choice's default
            x_train = self.x[indices]
            parameter = self.accessor(clone(self.estimator).fit(x_train))
            self.parameters.append(parameter)

        self.n_resamples = len(self.parameters)
        if self.n_resamples == 0:
            raise ValueError("No resamples were generated. Check your data and parameters.")
        self._drew = "bootstrap estimates"
        self._error_per_spread = 1.0

        return self

    def fractional(self, show_progress: bool) -> Resampler:
        """Perform fractional resampling on the given estimator.

        Will repeat N times (N = number of rows in x), each time leaving out ``round(fraction_excluded * N)`` rows
        drawn at random without replacement: at least one row, and at most all but one.
        """
        self.parameters = []

        # The shared ``self._rng`` is seeded via the constructor's ``random_state`` (ENG-08).
        # Re-validate here: the __init__ guard can be bypassed by mutating
        # ``fraction_excluded`` to 0 (or out of range) before calling fractional().
        if not 0.0 < self.fraction_excluded < 1.0:
            raise ValueError(
                f"`fraction_excluded` must be in the open interval (0, 1) to perform fractional "
                f"resampling, got {self.fraction_excluded}."
            )
        n_out = max(1, min(round(self.fraction_excluded * len(self.x)), len(self.x) - 1))
        for _ in tqdm(range(len(self.x)), desc="Fractional Resampling", disable=not show_progress):
            # Find the indices to leave out
            all_indices = np.arange(len(self.x))
            self._rng.shuffle(all_indices)
            train_indices = np.sort(all_indices[n_out:])
            x_train = self.x[train_indices]
            parameter = self.accessor(clone(self.estimator).fit(x_train))
            self.parameters.append(parameter)

        self.n_resamples = len(self.parameters)
        if self.n_resamples == 0:
            raise ValueError("No resamples were generated. Check your data and parameters.")
        self._drew = f"estimates with {n_out} of {len(self.x)} rows left out; summary() gives the standard error"
        self._error_per_spread = np.sqrt((len(self.x) - n_out) / n_out)

        return self

    def summary(self) -> pd.DataFrame:
        r"""Return the estimate and the standard error of each parameter, after a resampling.

        The estimate is the one from all the rows, which takes one more fit. With :math:`\hat\theta_i` the
        :math:`B` resampled values, :math:`\bar\theta` their mean and :math:`N` the rows, the standard error is

        - after :meth:`jackknife`, :math:`\sqrt{\frac{N-1}{N}\sum_i(\hat\theta_i-\bar\theta)^2}`;
        - after :meth:`bootstrap`, the standard deviation of the values,
          :math:`\sqrt{\frac{1}{B-1}\sum_i(\hat\theta_i-\bar\theta)^2}`, so NaN after a single round;
        - after :meth:`fractional`, that standard deviation times :math:`\sqrt{(N-d)/d}`, where :math:`d` is the
          number of rows left out: the delete-d jackknife, over the subsets drawn in place of all of them.

        A loading or a weight can change sign from one fit to the next, and its standard error is then of no use:
        give an ``accessor`` whose values do not depend on the sign.

        Returns
        -------
        pd.DataFrame
            One row per parameter, with the columns ``estimate`` and ``standard_error``.

        Raises
        ------
        ValueError
            If nothing was resampled yet.

        References
        ----------
        Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*, chapters 6 and 11.

        Shao, J., & Wu, C. F. J. (1989). A general theory for jackknife variance estimation. *Annals of
        Statistics*, 17(3), 1176-1197.
        """
        if not self.parameters:
            raise ValueError("Nothing was resampled yet: call resample() before summary().")
        estimate = self.accessor(clone(self.estimator).fit(self.x[np.arange(len(self.x))]))
        return pd.DataFrame(
            {
                "estimate": pd.DataFrame([estimate]).iloc[0],
                "standard_error": pd.DataFrame(self.parameters).std() * self._error_per_spread,
            }
        )

    def plot_results(self, cutoff: float | None = None) -> go.Figure:
        """
        Plot the results of the resampling.

        One density per parameter, ordered by median, largest first, each estimated on one grid
        from the smallest to the largest resampled value. A vertical line can be added at the
        specified cutoff value. If `cutoff` is None, no vertical line is added.

        The densities are of the resampled values, as the x-axis says. After a jackknife, or a
        fractional resampling that leaves out other than half of the rows, their width is not the
        uncertainty of the estimate, so where a density lies against the cutoff does not say how sure
        the estimate is: :meth:`summary` gives the standard error.
        """
        parameters = pd.DataFrame(self.parameters)

        # Resort the columns of the parameters DataFrame by the .median() value of each column
        parameters = parameters.reindex(parameters.median().sort_values(ascending=False).index, axis=1)
        values = parameters.to_numpy()

        fig = ridgeplot.ridgeplot(
            samples=values.T,  # one row of samples per parameter
            kde_points=np.linspace(values.min(), values.max(), 500),
            colorscale=[(float(at), str(colour)) for at, colour in colorscale()],  # batlow, the package's own
            colormode="row-index",
            opacity=0.6,
            # An array-valued accessor gives integer column labels, which ridgeplot cannot join.
            labels=[str(label) for label in parameters.columns],
            spacing=0.1,
            norm="probability",
        )
        if cutoff is not None:
            fig.add_vline(
                x=cutoff, line_color="red", line_dash="dash", annotation_text="Cutoff", annotation_position="top left"
            )
        # ridgeplot already shows the grid, hides the zero line and shows the tick labels on both axes.
        fig.update_layout(
            font_size=16,
            plot_bgcolor="white",
            xaxis=dict(title=f"Parameter Value ({self._drew})"),
            yaxis=dict(title="Parameter Index"),
            title="Resampling Results",
        )
        return fig
