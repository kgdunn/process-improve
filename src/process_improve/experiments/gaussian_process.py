# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Gaussian process models for computer experiments, fitted by maximum likelihood.

A computer model gives the same output every time it is run at the same inputs, so its
experiments are modeled by interpolation rather than regression. The usual model (ordinary
kriging; Sacks, Welch, Mitchell and Wynn, 1989) treats the output as a constant :math:`\mu` plus a
Gaussian process of variance :math:`\sigma^2` whose correlation between two runs falls with their
distance in each input:

.. math::

    R_{ij} = \exp\Big(-\sum_k \theta_k (x_{ik} - x_{jk})^2\Big).

A categorical input (a column of text that is not all numbers, or of pandas' ``category`` type) takes,
in place of the squared difference, 0 for two runs at the same level and 1 for two at different
levels: two runs that differ in its level only are correlated by :math:`\exp(-\theta_k)`, whichever
the two levels are (the exchangeable correlation of Qian, Wu and Wu, 2008). Mixture components (a
blend's proportions) are numeric inputs like any other.

This is the model and the parameterization of Montgomery's Example 11.4, whose numbers
commercial software printed: the inputs in their own units, :math:`\mu` and :math:`\sigma^2` by maximum
likelihood at each :math:`\theta`, and :math:`\theta` maximizing the likelihood,

.. math::

    -2 \log L = n \log(2 \pi \hat\sigma^2) + \log|R| + n, \qquad
    \hat\mu = \frac{1^T R^{-1} y}{1^T R^{-1} 1}, \qquad
    \hat\sigma^2 = \frac{(y - 1\hat\mu)^T R^{-1} (y - 1\hat\mu)}{n}.

The prediction at :math:`x` is :math:`\hat\mu + r(x)^T w` with weights :math:`w = R^{-1}(y - 1\hat\mu)`,
which passes through every run, and its variance is
:math:`\hat\sigma^2 [1 - r^T R^{-1} r + (1 - 1^T R^{-1} r)^2 / (1^T R^{-1} 1)]`.

Every fit adds :math:`10^{-10}` to the diagonal of :math:`R`, a nugget that lets its Cholesky factor
exist when the runs are strongly correlated. So the interpolation is that close and not exact: at a run
the standard error is close to :math:`\sqrt{\hat\sigma^2 \, 10^{-10}}`, not 0 (that at most, and less
where the other runs all but fix the output there). Where :math:`R` is well conditioned nothing else is
seen of the nugget. Where :math:`R` is ill-conditioned (a condition number near :math:`10^{10}`, the
normal state for a smooth output, whose :math:`\theta` is small) it also moves :math:`\hat\mu`, the
predictions and their standard errors in digits that are printed, so they differ from those of a program
that adds no nugget or another one.

A physical experiment's runs scatter: two runs at one setting give two results. With ``noise=True``
the model adds a noise term, :math:`R + g I`, where :math:`g` is the noise variance over the process
variance, estimated with :math:`\theta` (a nugget). The prediction then smooths the runs rather than
passing through them, and a new run's variance is the prediction's plus :math:`\hat\sigma^2 g`.

The sensitivity indices split the variance of the prediction over the box of the inputs into the
fraction each input explains alone (the main effect) and the fraction it is part of with the others
(the total effect), as Sobol's indices do. For this correlation the integrals over the box
separate into one integral per input, worked by Gauss-Legendre quadrature to machine precision; a
categorical input's is the average over its levels, each with the same weight.
They are arranged so that no two large terms cancel: a smooth output is fitted with a small
:math:`\theta`, and then the weights are large and of both signs, where the usual
:math:`E[f^2] - E[f]^2` loses its digits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import linalg, optimize

from process_improve._linalg import one_blas_thread
from process_improve._random import check_random_state

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Random starts of the likelihood search, beside the start at the middle of the range.
_N_STARTS = 20

#: The search looks for theta_k between these multiples of 1 / range_k^2.
_THETA_BOUNDS = (1e-3, 1e5)

#: Added to the diagonal of R, as a fraction of it, so that the Cholesky factor exists at small theta.
_JITTER = 1e-10

#: The search looks for the noise ratio g, the noise variance over the process variance, between these.
_NOISE_BOUNDS = (1e-8, 1e2)

#: Gauss-Legendre nodes per panel of the sensitivity integrals; a panel is one correlation length wide at most.
_NODES = 20


@dataclass(frozen=True, eq=False)
class GaussianProcessFit:
    r"""A Gaussian process model fitted by :func:`fit_gaussian_process`.

    Attributes
    ----------
    inputs : tuple[str, ...]
        The inputs, in the order of ``theta``.
    theta : numpy.ndarray
        The correlation parameter of each input, in the inputs' own units.
    mu : float
        The constant mean.
    sigma2 : float
        The process variance.
    minus_two_log_likelihood : float
        :math:`-2 \log L` at the estimates.
    weights : numpy.ndarray
        :math:`R^{-1}(y - 1\hat\mu)`, one per run: the prediction is :math:`\hat\mu + r(x)^T w`.
    runs : numpy.ndarray
        The inputs of the runs, one row each.
    noise_ratio : float
        :math:`g`, the noise variance over the process variance: 0 for the interpolating model,
        estimated with ``noise=True``. The noise variance is ``sigma2 * noise_ratio``.
    levels : dict
        The levels of each categorical input, in the order of the codes ``runs`` holds for them;
        empty when every input is numeric.
    """

    inputs: tuple[str, ...]
    theta: np.ndarray
    mu: float
    sigma2: float
    minus_two_log_likelihood: float
    weights: np.ndarray = field(repr=False)
    runs: np.ndarray = field(repr=False)
    _factor: np.ndarray = field(repr=False)  # the Cholesky factor of R + g I
    noise_ratio: float = 0.0
    levels: dict[str, tuple] = field(default_factory=dict, repr=False)

    @property
    def _unordered(self) -> np.ndarray:
        """Which inputs are categorical."""
        return np.array([name in self.levels for name in self.inputs])

    def predict(self, points: pd.DataFrame) -> pd.DataFrame:
        """Predict at new points, with the standard error of each prediction.

        Parameters
        ----------
        points : pandas.DataFrame
            A column per input, in its own units; a categorical input's level, which may be one no
            run has: such a point differs in that input from every run.

        Returns
        -------
        pandas.DataFrame
            ``predicted`` and ``std_error``, the standard error of the mean output there, one row
            per point. For the interpolating model the prediction at a run is the run's output, and
            its standard error is near 0 but not 0: a nugget of 1e-10 is always added to the correlation
            matrix, which makes it ``sqrt(sigma2 * 1e-10)`` there, or somewhat less (see the module's
            documentation for when that nugget moves ``mu`` and the predictions too). A model with a
            noise term adds ``std_error_new_run``, the standard error of one new run there, which takes
            the noise in too.
        """
        x = self._points(points)[0]
        r = np.exp(-_squared_differences(x, self.runs, self._unordered) @ self.theta)  # (m, n)
        ones = np.ones(len(self.runs))
        r_inv_r = linalg.cho_solve((self._factor, True), r.T)  # (n, m)
        r_inv_1 = linalg.cho_solve((self._factor, True), ones)
        explained = np.einsum("nm,nm->m", r.T, r_inv_r)
        correction = (1.0 - ones @ r_inv_r) ** 2 / float(ones @ r_inv_1)
        variance = np.clip(self.sigma2 * (1.0 - explained + correction), 0.0, None)
        found = {"predicted": self.mu + r @ self.weights, "std_error": np.sqrt(variance)}
        if self.noise_ratio > 0:
            found["std_error_new_run"] = np.sqrt(variance + self.sigma2 * self.noise_ratio)
        return pd.DataFrame(found, index=points.index)

    def with_runs(self, points: pd.DataFrame, outputs: np.ndarray) -> GaussianProcessFit:
        """Return the model with these runs added, its correlation parameters and noise ratio kept as estimated.

        The constant mean and the process variance are worked out again at those parameters. A batch of runs to
        make before any result is read takes each run chosen to give its prediction (the "kriging believer").

        Parameters
        ----------
        points : pandas.DataFrame
            The runs' inputs, a column per input, in its own units.
        outputs : numpy.ndarray
            Their outputs, one per run.

        Returns
        -------
        GaussianProcessFit
            The model of every run, the new ones among them.
        """
        added, levels = self._points(points)
        x = np.vstack([self.runs, added])
        y = np.concatenate([self._outputs, np.asarray(outputs, dtype=float)])
        squared = _squared_differences(x, x, self._unordered)
        factor, mu, sigma2, criterion = _profile(self.theta, squared, y, self.noise_ratio)
        weights = linalg.cho_solve((factor, True), y - mu)
        return GaussianProcessFit(
            self.inputs, self.theta, mu, sigma2, criterion, weights, x, factor, self.noise_ratio, levels
        )

    def _points(self, points: pd.DataFrame) -> tuple[np.ndarray, dict[str, tuple]]:
        """Return :func:`_matrix` of new points, refusing a point with an input missing."""
        x, levels = _matrix(points, self.inputs, self.levels)
        if not np.isfinite(x).all():
            msg = "Every point needs every input: a finite number, or a categorical input's level."
            raise ValueError(msg)
        return x, levels

    @property
    def _outputs(self) -> np.ndarray:
        """The runs' outputs, from the weights: K w = y - mu, so y = K w + mu."""
        return self._factor @ (self._factor.T @ self.weights) + self.mu

    def sensitivity(self, ranges: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
        r"""Return each input's main-effect and total sensitivity index over the box of the inputs.

        Parameters
        ----------
        ranges : dict or None
            Each numeric input's range, ``{"x": (low, high)}``; by default the range of the runs. A
            categorical input takes no range: its levels are averaged, each with the same weight.

        Returns
        -------
        pandas.DataFrame
            ``main_effect`` and ``total_effect``, one row per input: the fractions of the
            prediction's variance over the box that the input explains alone, and that it
            explains alone or together with the others. For two inputs, ``total_effect -
            main_effect`` is the fraction of their interaction.

        Raises
        ------
        ValueError
            If a range names no input or a categorical one, or does not go from a low end to a higher one.

        Notes
        -----
        The prediction is :math:`\hat\mu + \sum_i w_i \prod_k c_{ik}(x_k)`, with
        :math:`c_{ik}(t) = \exp(-\theta_k (t - x_{ik})^2)`. Over the box, write :math:`s_k` for
        the vector of the averages of :math:`c_{ik}`, :math:`D_k` for their covariance matrix,
        and :math:`P_k = s_k s_k^T + D_k`. With products taken entry by entry, the main effect
        and the total effect of input :math:`j` are :math:`V_j / V` and :math:`T_j / V`, where

        .. math::

            V_j = (w \circ a_j)^T D_j (w \circ a_j), \quad a_j = \prod_{k \ne j} s_k, \qquad
            T_j = w^T \Big(D_j \circ \prod_{k \ne j} P_k\Big) w

        are the variance that input :math:`j` explains alone and the variance left, on average,
        when the other inputs are held, and the variance of the prediction is

        .. math::

            V = \sum_m (w \circ b_m)^T \Big(D_m \circ \prod_{k < m} P_k\Big) (w \circ b_m),
            \quad b_m = \prod_{k > m} s_k.
        """
        lows, highs = _box(self.runs, self.inputs, ranges, self.levels)
        moments = [
            _level_moments(self.runs[:, k], self.theta[k], len(self.levels[name]))
            if name in self.levels
            else _moments(self.runs[:, k], self.theta[k], lows[k], highs[k])
            for k, name in enumerate(self.inputs)
        ]
        means = np.array([mean for mean, _ in moments])  # (k, n)
        covariances = np.array([covariance for _, covariance in moments])  # (k, n, n)
        products = covariances + means[:, :, None] * means[:, None, :]

        def form(matrix: np.ndarray, scale: np.ndarray) -> float:
            """Return (w * scale)' matrix (w * scale)."""
            scaled = self.weights * scale
            return float(scaled @ matrix @ scaled)

        k, every = len(self.inputs), np.ones_like(self.weights)
        variance = sum(
            form(covariances[m] * np.prod(products[:m], axis=0), np.prod(means[m + 1 :], axis=0)) for m in range(k)
        )
        rows = {}
        for j, name in enumerate(self.inputs):
            others = np.arange(k) != j
            alone = form(covariances[j], np.prod(means[others], axis=0))
            left = form(covariances[j] * np.prod(products[others], axis=0), every)
            rows[name] = {"main_effect": alone / variance, "total_effect": left / variance}
        return pd.DataFrame.from_dict(rows, orient="index")


def fit_gaussian_process(
    data: pd.DataFrame,
    response: str,
    inputs: Sequence[str] | None = None,
    *,
    noise: bool = False,
    random_state: int | np.random.Generator | None = 0,
) -> GaussianProcessFit:
    r"""Fit a Gaussian process (ordinary kriging) model by maximum likelihood.

    Parameters
    ----------
    data : pandas.DataFrame
        The runs: the inputs, in their own units, and the output. An input of pandas' ``category``
        type, or of text that is not all numbers, is categorical: give a categorical factor with
        numeric levels the ``category`` type. Numbers written as text are numbers.
    response : str
        The output's column.
    inputs : sequence of str or None
        The input columns; every other column by default.
    noise : bool
        Add a noise term, estimated with the other parameters, for runs whose output scatters,
        as a physical experiment's does; runs may then repeat a setting. False, the default, fits
        the interpolating model of a computer experiment, which passes through every run.
    random_state : int, numpy.random.Generator or None
        Seeds the random starts of the likelihood search.

    Returns
    -------
    GaussianProcessFit
        The estimates, with ``predict`` and ``sensitivity``.

    Raises
    ------
    ValueError
        If there are fewer than three runs, a value is missing or not finite, an input or the
        output does not vary, or, without ``noise``, two runs share their inputs (the model passes
        through every run, so it cannot take two outputs at one setting).

    Examples
    --------
    A smooth function of one input, interpolated from six runs:

    >>> import numpy as np
    >>> import pandas as pd
    >>> runs = pd.DataFrame({"x": np.linspace(0, 1, 6)}).assign(y=lambda d: np.sin(3 * d["x"]))
    >>> fit = fit_gaussian_process(runs, "y")
    >>> predicted = fit.predict(pd.DataFrame({"x": [0.4]}))["predicted"].iloc[0]
    >>> print(f"{predicted:.3f} against sin(1.2) = {np.sin(1.2):.3f}")
    0.932 against sin(1.2) = 0.932
    """
    names = tuple(inputs) if inputs is not None else tuple(c for c in data.columns if c != response)
    x, y, levels = _checked(data, response, names, repeats=noise)
    unordered = np.array([name in levels for name in names])
    squared = _squared_differences(x, x, unordered)
    spans = np.where(unordered, 1.0, np.ptp(x, axis=0))  # a categorical input's "squared difference" is 0 or 1
    lows, highs = np.log(_THETA_BOUNDS[0] / spans**2), np.log(_THETA_BOUNDS[1] / spans**2)
    if noise:  # the noise ratio's logarithm is searched with theta's, as its last parameter
        lows, highs = np.append(lows, np.log(_NOISE_BOUNDS[0])), np.append(highs, np.log(_NOISE_BOUNDS[1]))
    rng = check_random_state(random_state)
    starts = [(lows + highs) / 2.0, *(rng.uniform(lows, highs) for _ in range(_N_STARTS))]
    bounds = list(zip(lows, highs, strict=True))
    # Many small dense factorizations: waking a BLAS thread pool for each costs more than the arithmetic.
    with one_blas_thread():
        searches = [
            optimize.minimize(_criterion, start, args=(squared, y, noise), jac=True, method="L-BFGS-B", bounds=bounds)
            for start in starts
        ]
    found = np.exp(min(searches, key=lambda search: search.fun).x)
    theta, ratio = (found[:-1], float(found[-1])) if noise else (found, 0.0)
    factor, mu, sigma2, criterion = _profile(theta, squared, y, ratio)
    weights = linalg.cho_solve((factor, True), y - mu)
    return GaussianProcessFit(names, theta, mu, sigma2, criterion, weights, x, factor, ratio, levels)


def _checked(
    data: pd.DataFrame, response: str, names: tuple[str, ...], *, repeats: bool = False
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple]]:
    """Return the inputs and the output as arrays, and the categorical inputs' levels, refusing data the model cannot
    fit; ``repeats`` allows runs at one setting, as a model with a noise term takes them.
    """
    unordered = {name: () for name in names if name in data.columns and _categorical(data[name])}
    x, levels = _matrix(data, names, unordered)
    y = data[response].to_numpy(dtype=float)
    if len(y) < 3 or not names or not (np.isfinite(x).all() and np.isfinite(y).all()):
        msg = (
            "A Gaussian process needs at least three runs and an input, with every value given: a finite number, "
            "or a categorical input's level."
        )
        raise ValueError(msg)
    fixed = [n for n, span in zip(names, np.ptp(x, axis=0), strict=True) if span == 0]
    if fixed:
        msg = f"Every input must vary over the runs; {fixed} do not."
        raise ValueError(msg)
    if np.ptp(y) == 0:
        msg = f"The output {response!r} is the same in every run; there is nothing to model."
        raise ValueError(msg)
    if not repeats and len(np.unique(x, axis=0)) < len(x):
        msg = "Two runs share their inputs; a model that passes through every run cannot take two outputs there."
        raise ValueError(msg)
    return x, y, levels


def _categorical(column: pd.Series) -> bool:
    """Return whether an input is categorical: of pandas' ``category`` type, or text that is not all numbers.

    Numbers written as text, as JSON can carry them, stay numbers.
    """
    if isinstance(column.dtype, pd.CategoricalDtype):
        return True
    return not pd.api.types.is_numeric_dtype(column) and bool(
        pd.to_numeric(column.dropna(), errors="coerce").isna().any()
    )


def _matrix(
    frame: pd.DataFrame, names: tuple[str, ...], levels: dict[str, tuple]
) -> tuple[np.ndarray, dict[str, tuple]]:
    """Return the inputs as floats, a categorical input as the code of its level, and the levels with any new ones.

    A level not in ``levels`` takes the next code, so it differs from every level before it. A missing level is NaN.
    """
    missing = [n for n in names if n not in frame.columns]
    if missing:
        msg = f"The inputs {missing} are not columns of the data."
        raise ValueError(msg)
    if not levels:
        return frame[list(names)].to_numpy(dtype=float), {}
    grown, columns = dict(levels), []
    for name in names:
        if name not in levels:
            columns.append(frame[name].to_numpy(dtype=float))
            continue
        codes = {level: code for code, level in enumerate(levels[name])}
        for value in frame[name]:
            if not pd.isna(value):
                codes.setdefault(value, len(codes))
        grown[name] = tuple(codes)
        columns.append(np.array([np.nan if pd.isna(value) else codes[value] for value in frame[name]], dtype=float))
    return np.column_stack(columns), grown


def _squared_differences(a: np.ndarray, b: np.ndarray, unordered: np.ndarray | None = None) -> np.ndarray:
    """Return (a_ik - b_jk)^2 for every pair of rows and every input, shaped (len(a), len(b), k).

    For a categorical input (``unordered``) it is 1 where the two levels differ, and 0 where they are the same.
    """
    found = (a[:, None, :] - b[None, :, :]) ** 2
    if unordered is not None:
        found[..., unordered] = np.sign(found[..., unordered])  # a missing level stays NaN
    return found


def _profile(
    theta: np.ndarray, squared: np.ndarray, y: np.ndarray, ratio: float = 0.0
) -> tuple[np.ndarray, float, float, float]:
    """Return the Cholesky factor of R + g I, the estimates of mu and sigma^2, and -2 log L, at ``theta`` and g."""
    n = len(y)
    factor = linalg.cholesky(np.exp(-squared @ theta) + (ratio + _JITTER) * np.eye(n), lower=True)
    ones = np.ones(n)
    r_inv_1 = linalg.cho_solve((factor, True), ones)
    mu = float(r_inv_1 @ y / (ones @ r_inv_1))
    residual = y - mu
    sigma2 = float(residual @ linalg.cho_solve((factor, True), residual) / n)
    log_det = 2.0 * float(np.sum(np.log(np.diag(factor))))
    return factor, mu, sigma2, n * np.log(2.0 * np.pi * sigma2) + log_det + n


def _criterion(logs: np.ndarray, squared: np.ndarray, y: np.ndarray, noise: bool) -> tuple[float, np.ndarray]:
    """Return -2 log L at theta = exp(logs), and its gradient in log theta; with ``noise``, the last is log g.

    With K = R + g I, and mu and sigma^2 at their estimates, d(-2 log L) = tr(K^-1 dK) - w' dK w / sigma^2,
    where dK / d(log theta_k) = -theta_k (x_ik - x_jk)^2 R_ij and dK / d(log g) = g I.
    """
    theta, ratio = (np.exp(logs[:-1]), float(np.exp(logs[-1]))) if noise else (np.exp(logs), 0.0)
    factor, mu, sigma2, value = _profile(theta, squared, y, ratio)
    k_inv = linalg.cho_solve((factor, True), np.eye(len(y)))
    weights = k_inv @ (y - mu)
    middle = k_inv - np.outer(weights, weights) / sigma2
    gradient = -theta * np.einsum("ij,ijk->k", middle * np.exp(-squared @ theta), squared)
    return value, np.append(gradient, ratio * np.trace(middle)) if noise else gradient


def _box(
    runs: np.ndarray,
    inputs: tuple[str, ...],
    ranges: dict[str, tuple[float, float]] | None,
    levels: dict[str, tuple],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the low and high end of each input's range: as given, or the range of the runs."""
    ranges = ranges or {}
    unknown = sorted(set(ranges) - set(inputs))
    if unknown:
        msg = f"The ranges {unknown} are not inputs of the model; its inputs are {list(inputs)}."
        raise ValueError(msg)
    unordered = sorted(set(ranges) & set(levels))
    if unordered:
        msg = f"The inputs {unordered} are categorical: their levels are averaged, each with the same weight."
        raise ValueError(msg)
    lows, highs = runs.min(axis=0).copy(), runs.max(axis=0).copy()
    for j, name in enumerate(inputs):
        if name in ranges:
            lows[j], highs[j] = ranges[name]
    if np.any(highs <= lows):
        msg = "Each range must go from a low end to a higher one."
        raise ValueError(msg)
    return lows, highs


def _moments(runs: np.ndarray, theta: float, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the averages over [low, high] of c_i(t) = exp(-theta (t - x_i)^2), one per run, and their covariances.

    The integrals are by Gauss-Legendre quadrature on panels at most 1 / sqrt(theta) wide, which is
    exact to rounding for these Gaussians. The covariances are of c_i - 1, kept by ``expm1`` to
    full relative precision when theta is small and c_i close to 1.
    """
    panels = max(1, int(np.ceil((high - low) * np.sqrt(theta))))
    nodes, weights = np.polynomial.legendre.leggauss(_NODES)
    edges = np.linspace(low, high, panels + 1)
    half = np.diff(edges)[:, None] / 2.0
    t = (edges[:-1, None] + half * (nodes + 1.0)).ravel()
    fraction = (half * weights).ravel() / (high - low)  # sums to 1: the quadrature of an average
    return _averages(np.expm1(-theta * (t[None, :] - runs[:, None]) ** 2), fraction)  # c_i(t) - 1


def _level_moments(runs: np.ndarray, theta: float, n_levels: int) -> tuple[np.ndarray, np.ndarray]:
    """Return :func:`_moments` of a categorical input: c_i(t) = exp(-theta [t != x_i]), averaged over its levels."""
    codes = np.arange(n_levels)
    return _averages(np.expm1(-theta * (codes[None, :] != runs[:, None])), np.full(n_levels, 1.0 / n_levels))


def _averages(shifted: np.ndarray, fraction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the averages of c_i = 1 + ``shifted``, with the points' weights ``fraction``, and their covariances."""
    offset = shifted @ fraction
    centred = shifted - offset[:, None]
    return 1.0 + offset, (centred * fraction) @ centred.T
