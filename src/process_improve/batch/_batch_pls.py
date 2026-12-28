# (c) Kevin Dunn, 2010-2026. MIT License. Based on own private work over the years.
"""Batchwise-unfolded (multiway) PLS relating batch trajectories to final quality.

Mirrors :class:`process_improve.batch.BatchPCA`, but regresses the unfolded
``[Z | X]`` matrix onto a final-quality block ``Y`` (one row per batch) with the
existing :class:`process_improve.multivariate.PLS`. This is the batch
regression / prediction model: it captures how the initial conditions and the
time-varying trajectories drive the final product quality, and predicts the
quality of a completed batch from its data.

The scaling of the unfolded ``[Z | X]`` block is owned by this class (a
:class:`process_improve.multivariate.MCUVScaler` whose ``center_`` and
``scale_`` are public fitted attributes), and the quality block has its own
scaler (``y_center_``, ``y_scale_``). Downstream users that need to move
between engineering units and the model's scaled space, such as the
mid-course-correction optimizer in :mod:`process_improve.batch.control`, read
these public attributes instead of reaching into the inner PLS estimator.

See Wold, Kettaneh-Wold, MacGregor and Dunn, "Batch Process Modeling and
MSPC", Comprehensive Chemometrics, Elsevier, 2009.
"""

from __future__ import annotations

import numbers
import operator
import typing

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score
from sklearn.utils import Bunch
from sklearn.utils.validation import check_is_fitted

from ..multivariate._common import check_x_varies
from ..multivariate._diagnostics import score_contributions as _score_contributions
from ..multivariate._diagnostics import spe_contributions as _spe_contributions
from ..multivariate._diagnostics import t2_contributions as _t2_contributions
from ..multivariate._limits import JudgedRows
from ..multivariate._limits import score_limit as _score_limit
from ..multivariate._limits import spe_limit as _spe_limit
from ..multivariate._pls import PLS
from ..multivariate._preprocessing import MCUVScaler
from ..multivariate.plots import predictions_vs_observed_plot as _predictions_vs_observed_plot
from ..multivariate.plots import score_plot as _score_plot
from ..multivariate.plots import spe_plot as _spe_plot
from ..multivariate.plots import t2_plot as _t2_plot
from ._common import contribution_method, inner_method, scale_constant_cells
from ._online import (
    coerce_single_initial_conditions,
    forecast_frame,
    instantaneous_spe,
    observed_series,
    residuals_of,
    scaled_row,
    stack_online_patterns,
    unfolded_layout,
)
from .data_input import _batch_names, _without_batch_id, check_valid_batch_dict, dict_to_wide

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    import plotly.graph_objects as go


def _pls_method(fn: Callable[..., typing.Any]) -> Callable[..., typing.Any]:
    """Forward a standalone ``fn(model, ...)`` to the inner PLS (see :func:`inner_method`)."""
    return inner_method(fn, inner="_pls", fitted="x_weights_")


class BatchPLS(RegressorMixin, BaseEstimator):
    """Batchwise-unfolded PLS from batch trajectories (and Z) to final quality Y.

    Unfolds an aligned batch-data dictionary batchwise (one row per batch),
    optionally joins an initial-conditions (Z) block onto that row, centers and
    scales every column with its own :class:`~process_improve.multivariate.MCUVScaler`,
    and fits a :class:`process_improve.multivariate.PLS` model against a
    batch-indexed quality block ``Y``. The fitted model relates the initial
    conditions and the time-varying trajectory deviations to the final
    quality, and predicts the quality of a completed batch.

    The batches must be aligned before fitting (every batch the same number of
    samples; see :func:`process_improve.batch.resample_to_reference` and
    :func:`process_improve.batch.batch_dtw`) with no missing values.

    Parameters
    ----------
    n_components : int
        Number of PLS components.
    scale : bool, default=True
        Scale each unfolded ``[Z | X]`` column to unit variance after
        centering. Centering always happens (it removes the average
        trajectory); set this to False to keep the columns in their centered,
        unscaled units. A cell that is equal in every training batch takes the
        scale of its tag, as in :class:`process_improve.batch.BatchPCA`. The
        quality block ``Y`` is always centered and scaled to unit variance
        internally, and every reported prediction is mapped back to the
        original quality units.
    group_by_batch : bool, default=False
        Ordering of the unfolded column index, passed to
        :func:`process_improve.batch.dict_to_wide`.

    Attributes (after fitting)
    --------------------------
    x_weights_ : pd.DataFrame of shape (n_unfolded_features, n_components)
        X-block weights (w), indexed by the 2-level unfolded column index so
        the trajectory part reshapes to a (tag, time) grid.
    loadings_ : pd.DataFrame
        Alias of ``x_weights_``, so
        :func:`process_improve.batch.time_varying_loading_plot` can plot the
        time-varying weights.
    x_loadings_ : pd.DataFrame of shape (n_unfolded_features, n_components)
        X-block loadings (p), on the same 2-level index.
    direct_weights_ : pd.DataFrame of shape (n_unfolded_features, n_components)
        Direct weights ``R = W (P'W)^{-1}``, so scores are ``T = X_scaled R``.
    y_loadings_ : pd.DataFrame of shape (n_targets, n_components)
        Y-block loadings (c), mapping scores to the scaled quality space.
    explained_variance_ : np.ndarray of shape (n_components,)
        Variance of each training score.
    beta_coefficients_ : pd.DataFrame
        Regression coefficients from the unfolded X to Y, in the original
        (engineering) units of both blocks.
    r2_cumulative_ : pd.Series
        Cumulative R2 of the quality block after each component.
    r2y_per_variable_ : pd.DataFrame of shape (n_targets, n_components)
        Cumulative R2 of each quality variable after each component.
    rmse_ : pd.DataFrame of shape (n_targets, n_components)
        Root-mean-square error of the fit, on the original quality units.
    predictions_ : pd.DataFrame of shape (n_batches, n_targets)
        Fitted quality of every training batch, on the original quality
        units, indexed by batch identifier.
    r2_per_variable_ : pd.DataFrame of shape (n_unfolded_features, n_components)
        Cumulative R2 of each unfolded ``[Z | X]`` column after each
        component, on the 2-level unfolded index. With ``scale=True`` every
        column has unit variance, so the column mean is the R2 of the whole
        block; with ``scale=False`` it is an unweighted average.
    scores_, spe_, hotellings_t2_ : pd.DataFrame
        Batch-level scores and diagnostics; one row per batch.
    center_, scale_ : pd.Series of length n_unfolded_features
        The per-column centering and scaling of the ``[Z | X]`` block.
    y_center_, y_scale_ : pd.Series of length n_targets
        The centering and scaling of the quality block.
    n_batches_, n_tags_, n_timesteps_, n_initial_conditions_ : int
        Problem dimensions.
    batch_ids_, tag_names_, initial_condition_names_, target_names_, time_index_ : list
        Labels for the batches, tags, initial conditions, targets, and time
        samples.

    Examples
    --------
    >>> from process_improve.batch import BatchPLS, load_dryer, resample_to_reference
    >>> import pandas as pd
    >>> batches = load_dryer()
    >>> tags = [c for c in next(iter(batches.values())).columns if c != "ClockTime"]
    >>> trimmed = {k: v[tags] for k, v in batches.items()}
    >>> aligned = resample_to_reference(trimmed, columns_to_align=tags, reference_batch=1)
    >>> quality = pd.DataFrame({"final": [float(b["DryerTemp"].iloc[-1]) for b in aligned.values()]},
    ...                        index=list(aligned.keys()))
    >>> model = BatchPLS(n_components=2).fit(aligned, quality)  # doctest: +SKIP
    >>> model.predict(aligned).y_hat.shape  # doctest: +SKIP
    (71, 1)

    See Also
    --------
    process_improve.batch.BatchPCA : the unsupervised (monitoring) counterpart.
    process_improve.multivariate.PLS : the underlying estimator.
    """

    _parameter_constraints: typing.ClassVar = {
        "n_components": [numbers.Integral, None],
        "scale": ["boolean"],
        "group_by_batch": ["boolean"],
    }

    def __init__(self, n_components: int, *, scale: bool = True, group_by_batch: bool = False) -> None:
        self.n_components = n_components
        self.scale = scale
        self.group_by_batch = group_by_batch

    def _unfold(
        self,
        batches: dict[Hashable, pd.DataFrame],
        initial_conditions: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Unfold the batches batchwise and join the initial-conditions block.

        Trajectory columns keep their ``(tag, sequence)`` labels; initial-
        condition columns are labeled ``(name, "")`` (or ``("", name)`` when
        ``group_by_batch`` is set) since they carry no time axis.
        """
        batches = _without_batch_id(batches)
        check_valid_batch_dict(batches, no_nan=True)
        wide = dict_to_wide(batches, group_by_batch=self.group_by_batch)
        if initial_conditions is None:
            return wide
        if not isinstance(initial_conditions, pd.DataFrame):
            raise TypeError(
                "initial_conditions must be a pandas DataFrame indexed by batch identifier; "
                f"got {type(initial_conditions).__name__}."
            )
        if set(initial_conditions.index) != set(wide.index):
            missing = set(wide.index) - set(initial_conditions.index)
            extra = set(initial_conditions.index) - set(wide.index)
            raise ValueError(
                "initial_conditions must have exactly one row per batch. "
                f"Missing batch ids: {sorted(missing, key=str)}; unmatched extra ids: {sorted(extra, key=str)}."
            )
        z_wide = initial_conditions.reindex(wide.index)
        if z_wide.select_dtypes(include="number").shape[1] != z_wide.shape[1]:
            raise ValueError("All initial_conditions columns must be numeric.")
        if z_wide.isna().to_numpy().sum() > 0:
            raise ValueError("No missing values allowed in initial_conditions.")
        tuples = [("", name) if self.group_by_batch else (name, "") for name in z_wide.columns]
        z_wide.columns = pd.MultiIndex.from_tuples(tuples, names=wide.columns.names)
        return pd.concat([z_wide, wide], axis=1)

    @staticmethod
    def _quality_of(Y: pd.DataFrame, batch_ids: pd.Index) -> pd.DataFrame:
        """Return the quality block with its rows in the order of ``batch_ids``, or refuse one that does not match."""
        if not isinstance(Y, pd.DataFrame):
            raise TypeError(f"Y must be a pandas DataFrame indexed by batch id; got {type(Y).__name__}.")
        if set(Y.index) != set(batch_ids):
            missing = set(batch_ids) - set(Y.index)
            extra = set(Y.index) - set(batch_ids)
            raise ValueError(
                "Y must have exactly one row per batch, indexed by the same batch ids as X. "
                f"Missing batch ids: {sorted(missing, key=str)}; unmatched extra ids: {sorted(extra, key=str)}."
            )
        y_aligned = Y.reindex(batch_ids)
        if y_aligned.isna().to_numpy().sum() > 0:
            raise ValueError("No missing values allowed in Y.")
        return y_aligned

    def fit(
        self,
        X: dict[Hashable, pd.DataFrame],
        Y: pd.DataFrame,
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> BatchPLS:
        """Fit the batchwise-unfolded PLS model against the quality block ``Y``.

        Parameters
        ----------
        X : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of aligned batches.
        Y : pd.DataFrame
            Final-quality block: one row per batch (indexed by the same batch
            identifiers as ``X``), one column per quality variable.
        initial_conditions : pd.DataFrame, optional
            The Z block: one row per batch, joined onto the unfolded row.

        Returns
        -------
        self : BatchPLS
        """
        self._validate_params()
        wide = self._unfold(X, initial_conditions)
        y_aligned = self._quality_of(Y, wide.index)

        # This class owns the scaling of both blocks (the inner PLS is fitted
        # with scale=False), so the centering/scaling constants are public
        # fitted attributes rather than internals of the PLS estimator.
        x_scaler = MCUVScaler().fit(wide)
        check_x_varies([wide], explains_y=True)  # as BatchPCA: the error comes before a warning names the columns
        if not self.scale:
            x_scaler.scale_ = pd.Series(1.0, index=x_scaler.scale_.index)
        else:
            scale_constant_cells(x_scaler, wide, "BatchPLS")
        y_scaler = MCUVScaler().fit(y_aligned)
        x_mcuv = pd.DataFrame(x_scaler.transform(wide).to_numpy(), index=wide.index, columns=wide.columns)
        y_mcuv = pd.DataFrame(
            y_scaler.transform(y_aligned).to_numpy(), index=y_aligned.index, columns=y_aligned.columns
        )

        self._x_scaler_own = x_scaler
        self._y_scaler_own = y_scaler
        self._pls = PLS(n_components=self.n_components, scale=False).fit(x_mcuv, y_mcuv)
        # Kept for per-decision-point reference distributions: the mid-course
        # corrector re-projects the training batches under each decision
        # point's missingness pattern to build time-varying SPE and T2 limits
        # (Garcia-Munoz, Kourti and MacGregor, 2004).
        self._x_scaled_training = x_mcuv
        # The scaled Y block is kept for the same reason: the corrector needs
        # the training batches' quality to measure the prediction error of the
        # model at each decision point (a time-varying prediction interval).
        self._y_scaled_training = y_mcuv
        self._expose_fitted_attributes(wide, x_scaler, y_scaler)

        first_batch = X[next(iter(X.keys()))]
        self.batch_ids_ = list(wide.index)
        self.n_batches_ = len(self.batch_ids_)
        unfolded_tags = set(wide.columns.get_level_values("tag"))
        self.tag_names_ = [tag for tag in first_batch.columns if tag in unfolded_tags]
        self.n_tags_ = len(self.tag_names_)
        self.n_timesteps_ = int(first_batch.shape[0])
        self.time_index_ = list(range(self.n_timesteps_))
        self.target_names_ = list(Y.columns)
        if initial_conditions is None:
            self.initial_condition_names_ = []
            self.n_initial_conditions_ = 0
        else:
            self.initial_condition_names_ = list(initial_conditions.columns)
            self.n_initial_conditions_ = len(self.initial_condition_names_)
        self.n_samples_ = self._pls.n_samples_
        return self

    def _expose_fitted_attributes(self, wide: pd.DataFrame, x_scaler: MCUVScaler, y_scaler: MCUVScaler) -> None:
        """Re-index the inner model's fitted attributes onto the unfolded layout."""
        self.feature_columns_ = wide.columns
        # PLS flattens the feature index; re-attach the 2-level unfolded index
        # so the trajectory weights reshape to a (tag, time) grid.
        self.x_weights_ = pd.DataFrame(
            self._pls.x_weights_.to_numpy(), index=wide.columns, columns=self._pls.x_weights_.columns
        )
        self.loadings_ = self.x_weights_
        self.x_loadings_ = pd.DataFrame(
            self._pls.x_loadings_.to_numpy(), index=wide.columns, columns=self._pls.x_loadings_.columns
        )
        self.direct_weights_ = pd.DataFrame(
            self._pls.direct_weights_.to_numpy(), index=wide.columns, columns=self._pls.direct_weights_.columns
        )
        # The inner model ran in the scaled spaces; report beta and RMSE on
        # the original (engineering) units: beta_orig = beta_scaled * sy / sx,
        # rmse_orig = rmse_scaled * sy.
        y_scale_row = y_scaler.scale_.to_numpy()[None, :]
        x_scale_col = x_scaler.scale_.to_numpy()[:, None]
        self.beta_coefficients_ = pd.DataFrame(
            self._pls.beta_coefficients_.to_numpy() * (y_scale_row / x_scale_col),
            index=wide.columns,
            columns=self._pls.beta_coefficients_.columns,
        )
        self.rmse_ = self._pls.rmse_.mul(y_scaler.scale_.to_numpy(), axis=0)
        self.predictions_ = y_scaler.inverse_transform(self._pls.predictions_)
        self.r2_per_variable_ = pd.DataFrame(
            self._pls.r2_per_variable_.to_numpy(), index=wide.columns, columns=self._pls.r2_per_variable_.columns
        )
        self.y_loadings_ = self._pls.y_loadings_
        self.r2_cumulative_ = self._pls.r2_cumulative_
        self.r2y_per_variable_ = self._pls.r2y_per_variable_
        self.explained_variance_ = self._pls.explained_variance_
        self.scores_ = self._pls.scores_
        self.spe_ = self._pls.spe_
        self.hotellings_t2_ = self._pls.hotellings_t2_
        self.scaling_factor_for_scores_ = self._pls.scaling_factor_for_scores_
        # Forwarded so the mid-course corrector, which projects rows against this
        # model's arrays directly, can hand the TSR estimator the same training
        # residual block that ``_pls.project`` uses.
        self._x_residuals = self._pls._x_residuals
        self.center_ = x_scaler.center_
        self.scale_ = x_scaler.scale_
        self.y_center_ = y_scaler.center_
        self.y_scale_ = y_scaler.scale_

    def _scaled_wide(
        self, batches: dict[Hashable, pd.DataFrame], initial_conditions: pd.DataFrame | None
    ) -> pd.DataFrame:
        """Unfold new batches, check the layout, and apply the training scaling."""
        check_is_fitted(self, "x_weights_")
        wide = self._unfold(batches, initial_conditions)
        if list(wide.columns) != list(self.feature_columns_):
            raise ValueError(
                "The new batches do not unfold to the training column layout. "
                f"Expected {len(self.feature_columns_)} unfolded columns "
                f"({self.n_tags_} tags x {self.n_timesteps_} samples"
                + (f" + {self.n_initial_conditions_} initial conditions" if self.n_initial_conditions_ else "")
                + f"); got {len(wide.columns)}. Align new batches to the training "
                "length and pass the same tags and initial-condition columns."
            )
        return pd.DataFrame(self._x_scaler_own.transform(wide).to_numpy(), index=wide.index, columns=wide.columns)

    def predict(
        self,
        X: dict[Hashable, pd.DataFrame],
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> Bunch:
        """Predict the final quality of completed batches.

        Parameters
        ----------
        X : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of aligned batches with the same
            tags and length as the training data.
        initial_conditions : pd.DataFrame, optional
            The Z block for the new batches; required if the model was fitted
            with one.

        Returns
        -------
        result : sklearn.utils.Bunch
            With keys ``y_hat`` (predicted quality in the original units, one
            row per batch), ``scores``, ``hotellings_t2`` and ``spe`` (batch
            diagnostics).
        """
        wide = self._scaled_wide(X, initial_conditions)
        diagnostics = self._pls.diagnose(wide)
        y_hat = self._y_scaler_own.inverse_transform(self._pls.predict(wide))
        order = _batch_names(X)
        return Bunch(
            y_hat=y_hat.reindex(order),
            scores=diagnostics.scores.reindex(order),
            hotellings_t2=diagnostics.cumulative_hotellings_t2.iloc[:, -1].rename("Hotelling's T²").reindex(order),
            spe=diagnostics.spe.reindex(order),
        )

    def score(
        self,
        X: dict[Hashable, pd.DataFrame],
        y: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> float:
        """Return the R2 of the predicted quality, averaged over the quality variables.

        Parameters
        ----------
        X : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of aligned batches.
        y : pd.DataFrame
            The measured quality: one row per batch, matched to ``X`` by batch
            identifier, with the quality variables of :meth:`fit`.
        sample_weight : array-like of shape (n_batches,), optional
            A weight per batch, in the order of the batches in ``X``.
        initial_conditions : pd.DataFrame, optional
            The Z block for the batches; required if the model was fitted
            with one.

        Returns
        -------
        score : float
            1.0 for a perfect prediction; higher is better.
        """
        y_hat = self.predict(X, initial_conditions=initial_conditions).y_hat
        measured = self._quality_of(y, y_hat.index)
        if set(measured.columns) != set(self.target_names_):
            raise ValueError(f"y must have the quality variables {self.target_names_}; got {list(measured.columns)}.")
        return float(r2_score(measured[self.target_names_], y_hat, sample_weight=sample_weight))

    def prediction_interval(
        self,
        X: dict[Hashable, pd.DataFrame],
        *,
        conf_level: float = 0.95,
        initial_conditions: pd.DataFrame | None = None,
    ) -> Bunch:
        """Prediction interval for the final quality of completed batches.

        Forwards to :meth:`process_improve.multivariate.PLS.prediction_interval`
        on the scaled row and maps the bounds back to the original quality
        units.

        Parameters
        ----------
        X : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of aligned batches.
        conf_level : float, default=0.95
            Confidence level for the interval, in (0.5, 1.0).
        initial_conditions : pd.DataFrame, optional
            The Z block for the new batches; required if the model was fitted
            with one.

        Returns
        -------
        result : sklearn.utils.Bunch
            With keys ``y_hat``, ``lower`` and ``upper`` (DataFrames on the
            original quality units) and ``conf_level``.

        Raises
        ------
        ValueError
            If ``conf_level`` is out of range, or if the number of batches less the
            number of components less 1 is below 1 and the model fits the quality of
            its batches exactly, to rounding error: there is then no residual to
            estimate the prediction error from.
        """
        wide = self._scaled_wide(X, initial_conditions)
        scaled = self._pls.prediction_interval(wide, conf_level=conf_level)
        order = _batch_names(X)
        return Bunch(
            y_hat=self._y_scaler_own.inverse_transform(scaled.y_hat).reindex(order),
            lower=self._y_scaler_own.inverse_transform(scaled.lower).reindex(order),
            upper=self._y_scaler_own.inverse_transform(scaled.upper).reindex(order),
            conf_level=scaled.conf_level,
        )

    def transform(
        self,
        X: dict[Hashable, pd.DataFrame],
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Return the batch-level PLS scores for ``X`` (in the input batch order)."""
        return self._pls.transform(self._scaled_wide(X, initial_conditions)).reindex(_batch_names(X))

    def predict_online(
        self,
        batch: pd.DataFrame,
        upto_k: int,
        *,
        initial_conditions: pd.Series | pd.DataFrame | None = None,
        method: str = "tsr",
        ridge: float = 0.0,
    ) -> Bunch:
        """Predict the final quality of a running batch from its data so far.

        The unfolded row of a batch that has run for ``upto_k`` samples is
        complete up to that sample and missing after it. This method scales
        the observed part, estimates the batch's scores from those cells alone
        with the shared missing-data projection
        (:meth:`process_improve.multivariate.PLS.project`), and maps the
        scores to a quality prediction through the model's Y loadings. It is
        the "batch so far" primitive of Garcia-Munoz, Kourti and MacGregor
        (2004), and Eqs. 2 and 5 of Wold, Kettaneh-Wold, MacGregor and Dunn
        (2009) when ``method="pmp"``. The default estimator is trimmed score
        regression.

        The batch may be truncated to the samples observed so far (at least
        ``upto_k`` rows) or be a complete aligned batch; only its first
        ``upto_k`` rows are used, the tags are matched by name, and a NaN cell
        among them counts as one more missing cell. The first few samples
        constrain the scores weakly, so read the early predictions together
        with ``condition_number`` (and consider ``ridge``); the estimate
        settles as samples accumulate. To compare the returned statistics against
        control limits use :class:`process_improve.batch.BatchMonitor`, which
        builds per-sample limits from reference batches with the same
        estimator; the ``hotellings_t2`` returned here uses the end-of-batch
        score scaling and is not a per-sample statistic.

        Parameters
        ----------
        batch : pd.DataFrame
            The batch's trajectories (the training tags as columns), at least
            ``upto_k`` rows.
        upto_k : int
            Number of leading time samples to treat as observed, in
            ``1 .. n_timesteps_``. At ``upto_k == n_timesteps_`` the row is
            complete and ``y_hat`` equals :meth:`predict` for that batch.
        initial_conditions : pd.Series or pd.DataFrame, optional
            The Z block for this batch (required if the model was fitted with
            one).
        method : {"tsr", "scp", "pmp"}, default="tsr"
            The missing-data score estimator; see
            :meth:`process_improve.multivariate.PLS.project`.
        ridge : float, default=0.0
            Regularization for the ``"tsr"`` / ``"pmp"`` estimators.

        Returns
        -------
        result : sklearn.utils.Bunch
            With keys ``scores`` (Series, one entry per component), ``y_hat``
            (Series in the original quality units, one entry per target),
            ``hotellings_t2`` (float, end-of-batch scaling), ``spe`` (float,
            the length of the residual over the observed cells),
            ``spe_instantaneous`` (float, the length of the residual over the
            newest observed sample only), ``condition_number`` (float),
            ``residuals`` (Series over ``feature_columns_``, NaN where
            unobserved) and ``forecast`` (DataFrame, ``n_timesteps_`` rows by
            the training tags, in engineering units: the batch's own values
            up to ``upto_k`` and the model's imputation of the remainder,
            Eq. 4 of Wold et al., 2009).
        """
        check_is_fitted(self, "x_weights_")
        upto_k = operator.index(upto_k)
        if not 1 <= upto_k <= self.n_timesteps_:
            raise ValueError(f"upto_k must lie in [1, {self.n_timesteps_}]; got {upto_k}.")
        observed = observed_series(self, batch, initial_conditions, upto_k)
        row = scaled_row(self, observed)
        frame = pd.DataFrame(row[None, :], index=["_online_"], columns=self.feature_columns_)
        result = self._pls.project(frame, method=method, ridge=ridge)

        scores = result.scores.to_numpy(dtype=float)
        loadings = self.x_loadings_.to_numpy(dtype=float)
        layout = unfolded_layout(self.feature_columns_)
        residual = residuals_of(row[None, :], scores, loadings)[0]
        newest = layout.sequence == upto_k - 1
        y_hat = self._y_scaler_own.inverse_transform(result.y_hat)
        return Bunch(
            scores=pd.Series(scores[0], index=self.scores_.columns, name="scores"),
            y_hat=pd.Series(y_hat.to_numpy(dtype=float)[0], index=self.target_names_, name="y_hat"),
            hotellings_t2=float(result.hotellings_t2.iloc[0]),
            spe=float(result.spe.iloc[0]),
            spe_instantaneous=float(np.sqrt(np.nansum(residual[newest] ** 2))),
            condition_number=float(result.condition_number.iloc[0]),
            residuals=pd.Series(residual, index=self.feature_columns_, name="residuals"),
            forecast=forecast_frame(self, scores[0], batch, upto_k, loadings),
        )

    def predict_online_trace(
        self,
        batch: pd.DataFrame,
        *,
        initial_conditions: pd.Series | pd.DataFrame | None = None,
        method: str = "tsr",
        ridge: float = 0.0,
    ) -> Bunch:
        """Predict the final quality at every time sample of a complete batch, in one call.

        Equivalent to :meth:`predict_online` for ``upto_k`` in
        ``1 .. n_timesteps_``: the batch is unfolded and scaled once and all
        the per-sample missingness patterns are projected together. This is
        the evolving prediction of a batch as it would have looked in real
        time, and what :class:`process_improve.batch.BatchMonitor` uses to
        build its per-sample limits.

        Parameters
        ----------
        batch : pd.DataFrame
            A single complete batch, aligned to the training length, the
            training tags as columns.
        initial_conditions : pd.Series or pd.DataFrame, optional
            The Z block for this batch; required if the model was fitted
            with one.
        method : {"tsr", "scp", "pmp"}, default="tsr"
            The missing-data score estimator.
        ridge : float, default=0.0
            Regularization for the ``"tsr"`` / ``"pmp"`` estimators.

        Returns
        -------
        result : sklearn.utils.Bunch
            With keys ``time`` (1-based number of samples observed),
            ``scores`` (DataFrame, n_timesteps x n_components; row ``k - 1``
            uses samples up to ``k``), ``y_hat`` (DataFrame, n_timesteps x
            n_targets, original quality units, index named ``upto_k``),
            ``hotellings_t2`` (with the end-of-batch score scaling at every
            sample), ``spe``, ``spe_instantaneous`` and
            ``condition_number`` (arrays of length n_timesteps). For a
            training batch the last row of ``y_hat`` equals its entry in
            ``predictions_``.
        """
        check_is_fitted(self, "x_weights_")
        z_frame = coerce_single_initial_conditions(self, initial_conditions)
        wide = self._scaled_wide({"_online_": batch.drop(columns="batch_id", errors="ignore")}, z_frame)
        full_row = wide.to_numpy(dtype=float)[0]
        layout = unfolded_layout(self.feature_columns_)
        n = self.n_timesteps_
        stacked = stack_online_patterns(full_row, layout, n)
        frame = pd.DataFrame(stacked, columns=self.feature_columns_, index=pd.RangeIndex(n))
        result = self._pls.project(frame, method=method, ridge=ridge)

        scores = result.scores.to_numpy(dtype=float)
        residual = residuals_of(stacked, scores, self.x_loadings_.to_numpy(dtype=float))
        time = np.arange(1, n + 1)
        y_hat = self._y_scaler_own.inverse_transform(result.y_hat)
        return Bunch(
            time=time,
            scores=pd.DataFrame(scores, index=pd.RangeIndex(n), columns=self.scores_.columns),
            y_hat=pd.DataFrame(
                y_hat.to_numpy(dtype=float), index=pd.Index(time, name="upto_k"), columns=self.target_names_
            ),
            hotellings_t2=result.hotellings_t2.to_numpy(dtype=float),
            spe=result.spe.to_numpy(dtype=float),
            spe_instantaneous=instantaneous_spe(residual, layout),
            condition_number=result.condition_number.to_numpy(dtype=float),
        )

    def online_rmse(
        self,
        X: dict[Hashable, pd.DataFrame],
        Y: pd.DataFrame,
        *,
        initial_conditions: pd.DataFrame | None = None,
        method: str = "tsr",
        ridge: float = 0.0,
    ) -> pd.DataFrame:
        """Root-mean-square error of the evolving quality prediction, per sample and target.

        Each batch in ``X`` is traced with :meth:`predict_online_trace` and
        its prediction after ``k`` samples compared with its measured quality
        in ``Y``; the errors are squared, averaged over the batches and
        rooted, giving one curve per target over the batch. On the training
        batches this is the estimation error (RMSEE) as a function of how
        much of the batch has been observed. On batches the model was not
        fitted on (for example one held-out batch at a time) it is the
        prediction error (RMSEP).

        Parameters
        ----------
        X : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of complete, aligned batches.
        Y : pd.DataFrame
            Measured final quality, one row per batch in ``X`` (indexed by
            batch identifier), the training targets as columns.
        initial_conditions : pd.DataFrame, optional
            The Z block for the batches; required if the model was fitted
            with one.
        method : {"tsr", "scp", "pmp"}, default="tsr"
            The missing-data score estimator.
        ridge : float, default=0.0
            Regularization for the ``"tsr"`` / ``"pmp"`` estimators.

        Returns
        -------
        pd.DataFrame of shape (n_timesteps, n_targets)
            Indexed by ``upto_k`` (1-based number of samples observed), in
            the original quality units.
        """
        check_is_fitted(self, "x_weights_")
        if not isinstance(Y, pd.DataFrame):
            raise TypeError(f"Y must be a pandas DataFrame indexed by batch identifier; got {type(Y).__name__}.")
        if list(Y.columns) != list(self.target_names_):
            raise ValueError(f"Y must carry exactly the training targets {self.target_names_}; got {list(Y.columns)}.")
        if not X:
            raise ValueError("X is empty; at least one batch is needed.")
        if not Y.index.is_unique:
            raise ValueError("Y must have one row per batch identifier; its index is not unique.")
        X = _without_batch_id(X)  # by name, as Y is indexed
        missing = [batch_id for batch_id in X if batch_id not in Y.index]
        if missing:
            raise ValueError(f"Y has no row for batch id(s) {missing[:5]}.")
        if Y.loc[list(X)].isna().to_numpy().any():
            raise ValueError("Y contains missing values for the batches in X; the error cannot be formed.")
        if initial_conditions is not None:
            absent = [batch_id for batch_id in X if batch_id not in initial_conditions.index]
            if absent:
                raise ValueError(f"initial_conditions has no row for batch id(s) {absent[:5]}.")
        squared = np.zeros((self.n_timesteps_, len(self.target_names_)))
        for batch_id, batch in X.items():
            z = None if initial_conditions is None else initial_conditions.loc[[batch_id]]
            trace = self.predict_online_trace(batch, initial_conditions=z, method=method, ridge=ridge)
            squared += (trace.y_hat.to_numpy(dtype=float) - Y.loc[[batch_id]].to_numpy(dtype=float)[0]) ** 2
        rmse = np.sqrt(squared / len(X))
        return pd.DataFrame(
            rmse, index=pd.Index(np.arange(1, self.n_timesteps_ + 1), name="upto_k"), columns=self.target_names_
        )

    def projection_matrix(self, observed: object, *, method: str = "tsr", ridge: float = 0.0) -> Bunch:
        """Build the fixed operator mapping observed unfolded columns to score estimates.

        Forwards to :meth:`process_improve.multivariate.PLS.projection_matrix`
        on the inner model. The operator acts on the *scaled* space of the
        unfolded ``[Z | X]`` row; use the public ``center_`` and ``scale_``
        attributes to move engineering-unit values into that space. This is
        the primitive the mid-course corrector precomputes once per decision
        point: for a fixed pattern of observed columns, the score estimate is
        an affine function of any subset of those columns.

        Parameters
        ----------
        observed : array-like
            Boolean mask over ``feature_columns_`` (True = observed) or a
            list of unfolded column labels, e.g. ``[("temperature", 4), ...]``.
        method : {"tsr", "scp", "pmp"}, default="tsr"
        ridge : float, default=0.0

        Returns
        -------
        result : sklearn.utils.Bunch
            With keys ``matrix`` (DataFrame, n_components x n_observed),
            ``condition_number`` (float) and ``method``.
        """
        check_is_fitted(self, "x_weights_")
        return self._pls.projection_matrix(observed, method=method, ridge=ridge)

    def unfold_and_scale(
        self,
        X: dict[Hashable, pd.DataFrame],
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Unfold batches batchwise and apply the training centering and scaling.

        Parameters
        ----------
        X : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of aligned batches with the same
            tags and length as the training data.
        initial_conditions : pd.DataFrame, optional
            The Z block for the batches; required if the model was fitted
            with one.

        Returns
        -------
        pd.DataFrame of shape (n_batches, n_unfolded_features)
            The one-row-per-batch ``[Z | X]`` matrix in the model's scaled
            space, indexed by batch identifier, with the 2-level unfolded
            column index. Passing the training batches reproduces the fitted
            scores. :meth:`score_contributions`, :meth:`spe_contributions` and
            :meth:`t2_contributions` take this matrix, or the batches
            themselves, as :meth:`transform` takes them.
        """
        return self._scaled_wide(X, initial_conditions)

    def hotellings_t2_limit(self, conf_level: float = 0.95, *, judged_rows: JudgedRows | None = None) -> float:
        """Hotelling's T2 limit at the given confidence level.

        ``judged_rows`` is ``"fitted"`` to judge the batches the model was fitted to, or ``"new"``
        to judge other batches (see :func:`process_improve.multivariate.hotellings_t2_limit`).
        ``None`` gives the ``"new"`` limit until 3.0 and the ``"fitted"`` one from 3.0, with a
        :class:`FutureWarning`.
        """
        check_is_fitted(self, "x_weights_")
        return self._pls.hotellings_t2_limit(conf_level=conf_level, judged_rows=judged_rows)

    def ellipse_coordinates(
        self,
        score_horiz: int,
        score_vert: int,
        conf_level: float = 0.95,
        n_points: int = 100,
        *,
        judged_rows: JudgedRows | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates of the T2 confidence ellipse for a score plot."""
        check_is_fitted(self, "x_weights_")
        return self._pls.ellipse_coordinates(
            score_horiz=score_horiz,
            score_vert=score_vert,
            conf_level=conf_level,
            n_points=n_points,
            judged_rows=judged_rows,
        )

    def predictions_vs_observed_plot(
        self,
        y_observed: pd.DataFrame,
        variable: str | None = None,
        settings: dict | None = None,
        fig: go.Figure | None = None,
    ) -> go.Figure:
        """Observed-versus-predicted (parity) plot of the training batches.

        Both axes are on the original quality units: the fitted values come
        from ``predictions_`` and the observed values from ``y_observed``,
        matched by batch identifier.

        Parameters
        ----------
        y_observed : pd.DataFrame
            The quality block passed to :meth:`fit`, indexed by batch
            identifier. Rows are aligned to ``predictions_`` by label, so the
            row order does not matter.
        variable : str, optional
            Which quality variable to plot. Defaults to the first one.
        settings : dict, optional
            Plot settings, as for
            :func:`process_improve.multivariate.plots.predictions_vs_observed_plot`.
        fig : go.Figure, optional
            An existing figure to draw onto.

        Returns
        -------
        go.Figure
        """
        check_is_fitted(self, "x_weights_")
        if not isinstance(y_observed, pd.DataFrame):
            raise TypeError(
                f"y_observed must be a pandas DataFrame indexed by batch id; got {type(y_observed).__name__}."
            )
        missing = set(self.predictions_.index) - set(y_observed.index)
        if missing:
            raise ValueError(
                f"y_observed must have a row for every training batch; missing batch ids: {sorted(missing, key=str)}."
            )
        aligned = y_observed.reindex(self.predictions_.index)
        return _predictions_vs_observed_plot(self, y_observed=aligned, variable=variable, settings=settings, fig=fig)

    # Convenience methods forwarding to the standalone multivariate functions
    # with the internal (batchwise-unfolded) PLS as the model argument.
    score_plot = _pls_method(_score_plot)
    spe_plot = _pls_method(_spe_plot)
    t2_plot = _pls_method(_t2_plot)
    spe_limit = _pls_method(_spe_limit)
    score_limit = _pls_method(_score_limit)
    score_contributions = contribution_method(_score_contributions, inner="_pls", fitted="x_weights_")
    spe_contributions = contribution_method(_spe_contributions, inner="_pls", fitted="x_weights_")
    t2_contributions = contribution_method(_t2_contributions, inner="_pls", fitted="x_weights_")
