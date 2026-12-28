# (c) Kevin Dunn, 2010-2026. MIT License. Based on own private work over the years.
"""Batchwise-unfolded (multiway) PCA for batch trajectory data.

Implements the batch modeling approach of Nomikos and MacGregor: align the
batches, unfold them batchwise (one row per batch), mean-center and scale each
column (which removes the average trajectory), and fit an ordinary PCA on the
result. The fitted model summarizes the deviations of every batch from the
average trajectory, so batches can be compared, and new batches diagnosed,
in a low-dimensional score space with Hotelling's T2 and SPE limits.

Initial conditions (the Z block: one row of pre-batch measurements per batch)
can be appended to the unfolded row, so the model sees ``[Z | X-unfolded]``
with exactly one row per batch.

See Wold, Kettaneh-Wold, MacGregor and Dunn, "Batch Process Modeling and
MSPC", Comprehensive Chemometrics, Elsevier, 2009, for the methodology.
"""

from __future__ import annotations

import numbers
import operator
import typing

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import Bunch
from sklearn.utils.validation import check_is_fitted

from ..multivariate._common import DiagnoseResult, check_x_varies
from ..multivariate._diagnostics import score_contributions as _score_contributions
from ..multivariate._diagnostics import spe_contributions as _spe_contributions
from ..multivariate._diagnostics import t2_contributions as _t2_contributions
from ..multivariate._limits import JudgedRows
from ..multivariate._limits import score_limit as _score_limit
from ..multivariate._limits import spe_limit as _spe_limit
from ..multivariate._pca import PCA
from ..multivariate._preprocessing import MCUVScaler
from ..multivariate.plots import explained_variance_plot as _explained_variance_plot
from ..multivariate.plots import loading_plot as _loading_plot
from ..multivariate.plots import score_plot as _score_plot
from ..multivariate.plots import spe_plot as _spe_plot
from ..multivariate.plots import t2_plot as _t2_plot
from ._common import contribution_method, inner_method, scale_constant_cells
from ._online import (
    coerce_single_initial_conditions,
    forecast_frame,
    instantaneous_spe,
    residuals_of,
    stack_online_patterns,
    unfolded_layout,
)
from .data_input import _batch_names, _without_batch_id, check_valid_batch_dict, dict_to_wide

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Hashable


def _pca_method(fn: Callable[..., typing.Any]) -> Callable[..., typing.Any]:
    """Forward a standalone ``fn(model, ...)`` to the inner PCA (see :func:`inner_method`)."""
    return inner_method(fn, inner="_pca", fitted="loadings_")


class BatchPCA(TransformerMixin, BaseEstimator):
    """Batchwise-unfolded (multiway) PCA on aligned batch trajectory data.

    Each batch becomes one row of the model matrix: the trajectories are
    unfolded batchwise via :func:`process_improve.batch.dict_to_wide`, the
    optional initial-conditions block is joined on, every column is
    mean-centered and (optionally) scaled to unit variance with
    :class:`process_improve.multivariate.MCUVScaler`, and an ordinary
    :class:`process_improve.multivariate.PCA` is fitted to the result.
    Centering the unfolded columns removes the average trajectory, so the
    components model the batch-to-batch deviations.

    The batches must be aligned before fitting: every batch must have the
    same number of samples (see
    :func:`process_improve.batch.resample_to_reference` and
    :func:`process_improve.batch.batch_dtw`), and no missing values are
    allowed.

    Parameters
    ----------
    n_components : int
        Number of principal components to extract.
    scale : bool, default=True
        Scale each unfolded column to unit variance after centering. Centering
        always happens (it removes the average trajectory); set this to False
        to keep the columns in their centered, unscaled units.
        A cell that is equal in every training batch has no standard deviation: it takes the
        scale of its tag, the root-mean-square of the standard deviations of the tag's other cells
        (or, for a set point, the standard deviation of the tag over the batch).
    group_by_batch : bool, default=False
        Ordering of the unfolded column index, passed to
        :func:`process_improve.batch.dict_to_wide`: ``False`` groups all time
        samples of a tag together (``(tag, sequence)``); ``True`` groups all
        tags of a time sample together (``(sequence, tag)``).
    algorithm : str, default="auto"
        Fitting algorithm, passed to
        :class:`process_improve.multivariate.PCA`.

    Attributes (after fitting)
    --------------------------
    scores_ : pd.DataFrame of shape (n_batches, n_components)
        Batch-level scores; one row per batch, indexed by batch identifier.
    loadings_ : pd.DataFrame of shape (n_unfolded_features, n_components)
        Loadings, indexed by the 2-level unfolded column index, so the
        trajectory part reshapes to a (tag, time) grid. Initial-condition
        rows (if any) carry an empty string in the ``sequence`` level.
    spe_ : pd.DataFrame of shape (n_batches, n_components)
        Per-batch SPE after each component (residual scale).
    hotellings_t2_ : pd.DataFrame of shape (n_batches, n_components)
        Per-batch cumulative Hotelling's T2.
    explained_variance_ : np.ndarray of shape (n_components,)
        Variance explained by each component.
    r2_per_component_, r2_cumulative_ : pd.Series of length n_components
        Fractional and cumulative R2 of the unfolded matrix.
    n_batches_ : int
        Number of batches in the training set.
    n_tags_ : int
        Number of trajectory tags per batch.
    n_timesteps_ : int
        Number of (aligned) time samples per batch.
    n_initial_conditions_ : int
        Number of initial-condition (Z) columns; zero when none were given.
    batch_ids_ : list
        Batch identifiers, in model-row order.
    tag_names_ : list
        Trajectory tag names.
    initial_condition_names_ : list
        Initial-condition column names (empty when none were given).
    time_index_ : list
        The aligned sequence values (0, 1, ..., ``n_timesteps_`` - 1).
    center_, scale_ : pd.Series of length n_unfolded_features
        The per-column centering and scaling applied before the PCA fit.

    Examples
    --------
    >>> from process_improve.batch import BatchPCA, load_nylon, resample_to_reference
    >>> batches = load_nylon()
    >>> tags = list(next(iter(batches.values())).columns)
    >>> aligned = resample_to_reference(batches, columns_to_align=tags, reference_batch=1)
    >>> model = BatchPCA(n_components=3).fit(aligned)
    >>> model.scores_.shape
    (57, 3)

    See Also
    --------
    process_improve.multivariate.PCA : the underlying estimator.

    References
    ----------
    Nomikos, P. and MacGregor, J.F., "Monitoring of Batch Processes Using
    Multi-Way Principal Component Analysis", AIChE Journal, 40, 1361-1375,
    1994.

    Wold, S., Kettaneh-Wold, N., MacGregor, J.F. and Dunn, K.G., "Batch
    Process Modeling and MSPC", Comprehensive Chemometrics, Elsevier, 2009.
    """

    _parameter_constraints: typing.ClassVar = {
        "n_components": [numbers.Integral, None],
        "scale": ["boolean"],
        "group_by_batch": ["boolean"],
        "algorithm": [str],
    }

    def __init__(
        self,
        n_components: int,
        *,
        scale: bool = True,
        group_by_batch: bool = False,
        algorithm: str = "auto",
    ) -> None:
        self.n_components = n_components
        self.scale = scale
        self.group_by_batch = group_by_batch
        self.algorithm = algorithm

    def _unfold(
        self,
        batches: dict[Hashable, pd.DataFrame],
        initial_conditions: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Unfold the batches batchwise and join the initial-conditions block.

        Returns the one-row-per-batch ``[Z | X-unfolded]`` matrix with a
        2-level column index throughout: trajectory columns keep their
        ``(tag, sequence)`` labels; initial-condition columns are labeled
        ``(name, "")`` since they carry no time axis.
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
        if self.group_by_batch:
            tuples = [("", name) for name in z_wide.columns]
        else:
            tuples = [(name, "") for name in z_wide.columns]
        z_wide.columns = pd.MultiIndex.from_tuples(tuples, names=wide.columns.names)
        return pd.concat([z_wide, wide], axis=1)

    def fit(
        self,
        X: dict[Hashable, pd.DataFrame],
        y: object = None,  # noqa: ARG002
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> BatchPCA:
        """Fit the batchwise-unfolded PCA model.

        Parameters
        ----------
        X : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of aligned batches: keys are batch
            identifiers, values are per-batch dataframes with identical
            all-numeric columns and the same number of rows. No missing
            values.
        y : ignored
            Present for sklearn Pipeline compatibility.
        initial_conditions : pd.DataFrame, optional
            The Z block: one row per batch (indexed by the same batch
            identifiers as ``X``), one column per pre-batch measurement.
            Joined onto the unfolded row before centering and scaling.

        Returns
        -------
        self : BatchPCA
        """
        self._validate_params()
        wide = self._unfold(X, initial_conditions)
        # Refuses fewer than two batches first, in the family's words: one batch would be taken for no variance
        scaler = MCUVScaler().fit(wide)
        check_x_varies([wide], explains_y=False)  # as PCA refuses it when the caller fits it (#1144)
        if not self.scale:
            scaler.scale_ = pd.Series(1.0, index=scaler.scale_.index)
        else:
            scale_constant_cells(scaler, wide, "BatchPCA")
        mcuv = pd.DataFrame(scaler.transform(wide).to_numpy(), index=wide.index, columns=wide.columns)

        self._scaler = scaler
        self._pca = PCA(n_components=self.n_components, algorithm=self.algorithm).fit(mcuv)

        # Batch-shaped views over the fitted internal model. The internal PCA
        # was fitted on the wide frame directly, so its row index is already
        # the batch identifiers and its feature index is the 2-level unfolded
        # column index.
        self.feature_columns_ = wide.columns
        self.scores_ = self._pca.scores_
        self.loadings_ = self._pca.loadings_
        self.spe_ = self._pca.spe_
        self.hotellings_t2_ = self._pca.hotellings_t2_
        self.explained_variance_ = self._pca.explained_variance_
        self.r2_per_component_ = self._pca.r2_per_component_
        self.r2_cumulative_ = self._pca.r2_cumulative_
        self.scaling_factor_for_scores_ = self._pca.scaling_factor_for_scores_
        # Forwarded so the mid-course corrector, which projects rows against this
        # model's arrays directly, can hand the TSR estimator the same training
        # residual block that ``_pca.project`` uses.
        self._x_residuals = self._pca._x_residuals

        first_batch = X[next(iter(X.keys()))]
        self.batch_ids_ = list(wide.index)
        self.n_batches_ = len(self.batch_ids_)
        unfolded_tags = set(wide.columns.get_level_values("tag"))
        self.tag_names_ = [tag for tag in first_batch.columns if tag in unfolded_tags]
        self.n_tags_ = len(self.tag_names_)
        self.n_timesteps_ = int(first_batch.shape[0])
        self.time_index_ = list(range(self.n_timesteps_))
        if initial_conditions is None:
            self.initial_condition_names_ = []
            self.n_initial_conditions_ = 0
        else:
            self.initial_condition_names_ = list(initial_conditions.columns)
            self.n_initial_conditions_ = len(self.initial_condition_names_)
        self.center_ = scaler.center_
        self.scale_ = scaler.scale_
        self.n_samples_ = self._pca.n_samples_
        return self

    def _scaled_wide(
        self,
        batches: dict[Hashable, pd.DataFrame],
        initial_conditions: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Unfold new batches and apply the training centering/scaling."""
        check_is_fitted(self, "loadings_")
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
        return pd.DataFrame(self._scaler.transform(wide).to_numpy(), index=wide.index, columns=wide.columns)

    def transform(
        self,
        X: dict[Hashable, pd.DataFrame],
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Project new (complete, aligned) batches onto the model.

        Parameters
        ----------
        X : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of aligned batches with the same
            tags and number of samples as the training data.
        initial_conditions : pd.DataFrame, optional
            The Z block for the new batches; required if (and only if) the
            model was fitted with one.

        Returns
        -------
        pd.DataFrame of shape (n_new_batches, n_components)
            Batch-level scores, indexed by batch identifier, in the order of ``X``.
        """
        # In the caller's order, as BatchPLS gives it: unfolding sorts the rows by batch id (#1184).
        return self._pca.transform(self._scaled_wide(X, initial_conditions).reindex(_batch_names(X)))

    def fit_transform(
        self,
        X: dict[Hashable, pd.DataFrame],
        y: object = None,
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Fit the model and return the training batch scores, in the order of ``X``, as :meth:`transform` does."""
        self.fit(X, y, initial_conditions=initial_conditions)
        return self.scores_.reindex(_batch_names(X))

    def diagnose(
        self,
        X: dict[Hashable, pd.DataFrame],
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> Bunch:
        """Project new batches and compute their monitoring diagnostics.

        Parameters
        ----------
        X : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of aligned batches with the same
            tags and number of samples as the training data.
        initial_conditions : pd.DataFrame, optional
            The Z block for the new batches; required if (and only if) the
            model was fitted with one.

        Returns
        -------
        result : sklearn.utils.Bunch
            With keys ``scores`` (DataFrame, one row per batch, in the order of ``X``),
            ``cumulative_hotellings_t2`` (DataFrame, cumulative per component,
            as in ``hotellings_t2_``), and ``spe`` (Series). Compare against
            :meth:`hotellings_t2_limit` with ``judged_rows="new"`` and
            :meth:`spe_limit` to flag abnormal batches. ``hotellings_t2``, the
            same DataFrame, is deprecated since 2.4.0 and is removed in 3.0.
        """
        result = self._pca.diagnose(self._scaled_wide(X, initial_conditions).reindex(_batch_names(X)))
        return DiagnoseResult("batch.BatchPCA", **dict(result))

    def predict_online(
        self,
        batch: pd.DataFrame,
        upto_k: int,
        *,
        initial_conditions: pd.Series | pd.DataFrame | None = None,
        method: str = "tsr",
        ridge: float = 0.0,
    ) -> Bunch:
        """Project a partially-complete batch, treating the future as missing data.

        During a running batch, the trajectory data for the future (time
        samples ``upto_k`` and later) are not yet known. This method marks
        those unfolded columns as missing and delegates to the shared
        missing-data projection (:meth:`process_improve.multivariate.PCA.project`),
        which estimates the score vector from the observed columns only.
        Initial conditions, known from the batch start, are always part of
        the observed set, so they sharpen the projection from the first
        sample. The default estimator is trimmed score regression, the
        method recommended for exactly this batch-so-far problem by
        Garcia-Munoz, Kourti and MacGregor (2004).

        The batch is expected to be aligned to the training length; ``upto_k``
        selects how many leading time samples are treated as observed. To
        compare the returned statistics against control limits, use
        :class:`process_improve.batch.BatchMonitor`, which builds the
        time-varying limits from good batches with the same estimator; the
        ``hotellings_t2`` returned here uses the end-of-batch score scaling
        and is not a per-sample statistic, so it is not the T2 those limits
        judge (see :meth:`process_improve.batch.BatchMonitor.monitor`).

        Parameters
        ----------
        batch : pd.DataFrame
            A single aligned batch (``n_timesteps`` rows, the training tags as
            columns).
        upto_k : int
            Number of leading time samples to treat as observed, in
            ``1 .. n_timesteps_``. At ``upto_k == n_timesteps_`` every
            trajectory column is observed and the result matches
            :meth:`diagnose` for that batch.
        initial_conditions : pd.Series or pd.DataFrame, optional
            The Z block for this batch (required if the model was fitted with
            one). A Series of the initial-condition values, or a single-row
            DataFrame.
        method : {"tsr", "scp", "pmp"}, default="tsr"
            The missing-data score estimator; see
            :meth:`process_improve.multivariate.PCA.project`.
        ridge : float, default=0.0
            Regularization for the ``"tsr"`` / ``"pmp"`` estimators.

        Returns
        -------
        result : sklearn.utils.Bunch
            With keys ``scores`` (Series, one entry per component),
            ``hotellings_t2`` (float, cumulative over all components, with the
            end-of-batch score scaling),
            ``spe`` (float, the length of the residual over the observed
            columns), ``spe_instantaneous`` (float, the length of the residual
            over the newest observed sample only), ``condition_number`` (float,
            the estimator's conditioning diagnostic at this pattern),
            ``residuals`` (Series over ``feature_columns_``, NaN where
            unobserved) and ``forecast`` (DataFrame, ``n_timesteps_`` rows by
            the training tags, in engineering units: the batch's own values up
            to ``upto_k`` and the model's imputation of the remainder, Eq. 4 of
            Wold et al., 2009).
        """
        check_is_fitted(self, "loadings_")
        upto_k = operator.index(upto_k)
        if not 1 <= upto_k <= self.n_timesteps_:
            raise ValueError(f"upto_k must lie in [1, {self.n_timesteps_}]; got {upto_k}.")

        z_frame = self._coerce_online_initial_conditions(initial_conditions)
        wide = self._unfold({"_online_": batch.drop(columns="batch_id", errors="ignore")}, z_frame)
        if list(wide.columns) != list(self.feature_columns_):
            raise ValueError(
                "The batch does not unfold to the training column layout. Align it to the training "
                f"length ({self.n_timesteps_} samples) and pass the same tags and initial conditions."
            )

        # Observed columns: initial conditions (sequence == "") plus trajectory
        # columns whose time sample is strictly before upto_k.
        layout = unfolded_layout(wide.columns)
        observed = layout.is_z | (layout.sequence < upto_k)

        scaled = pd.DataFrame(self._scaler.transform(wide).to_numpy(), index=wide.index, columns=wide.columns)
        scaled.iloc[0, ~observed] = np.nan
        result = self._pca.project(scaled, method=method, ridge=ridge)

        row = scaled.to_numpy(dtype=float)
        scores = result.scores.to_numpy(dtype=float)
        loadings = self.loadings_.to_numpy(dtype=float)
        residual = residuals_of(row, scores, loadings)[0]
        newest = layout.sequence == upto_k - 1
        return Bunch(
            scores=pd.Series(scores[0], index=self.scores_.columns, name="scores"),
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
        """Project a batch at every time sample in one vectorized call.

        Equivalent to calling :meth:`predict_online` for ``upto_k`` in
        ``1 .. n_timesteps_``, but the batch is unfolded and scaled once and
        all the per-sample patterns are projected together, which is what an
        online monitor needs (:class:`process_improve.batch.BatchMonitor`
        builds its per-sample limits this way).

        Parameters
        ----------
        batch : pd.DataFrame
            A single aligned batch (``n_timesteps`` rows, the training tags
            as columns).
        initial_conditions : pd.Series or pd.DataFrame, optional
            The Z block for this batch; required if the model was fitted with
            one.
        method : {"tsr", "scp", "pmp"}, default="tsr"
            The missing-data score estimator.
        ridge : float, default=0.0
            Regularization for the ``"tsr"`` / ``"pmp"`` estimators.

        Returns
        -------
        result : sklearn.utils.Bunch
            With keys ``time`` (1-based sample indices), ``scores``
            (DataFrame, n_timesteps x n_components; row ``k-1`` is the score
            estimate using samples up to ``k``), ``hotellings_t2`` (with the
            end-of-batch score scaling at every sample), ``spe``,
            ``spe_instantaneous`` (the residual over the newest observed sample
            only) and ``condition_number`` (np.ndarray of length n_timesteps).
        """
        check_is_fitted(self, "loadings_")
        z_frame = self._coerce_online_initial_conditions(initial_conditions)
        wide = self._unfold({"_online_": batch.drop(columns="batch_id", errors="ignore")}, z_frame)
        if list(wide.columns) != list(self.feature_columns_):
            raise ValueError(
                "The batch does not unfold to the training column layout. Align it to the training "
                f"length ({self.n_timesteps_} samples) and pass the same tags and initial conditions."
            )
        scaled_row = self._scaler.transform(wide).to_numpy(dtype=float)[0]
        layout = unfolded_layout(wide.columns)

        n = self.n_timesteps_
        stacked = stack_online_patterns(scaled_row, layout, n)
        frame = pd.DataFrame(stacked, columns=wide.columns, index=pd.RangeIndex(n))
        result = self._pca.project(frame, method=method, ridge=ridge)
        scores = result.scores.to_numpy(dtype=float)
        residual = residuals_of(stacked, scores, self.loadings_.to_numpy(dtype=float))
        return Bunch(
            time=np.arange(1, n + 1),
            scores=pd.DataFrame(scores, index=pd.RangeIndex(n), columns=self.scores_.columns),
            hotellings_t2=result.hotellings_t2.to_numpy(),
            spe=result.spe.to_numpy(),
            spe_instantaneous=instantaneous_spe(residual, layout),
            condition_number=result.condition_number.to_numpy(),
        )

    def _coerce_online_initial_conditions(
        self, initial_conditions: pd.Series | pd.DataFrame | None
    ) -> pd.DataFrame | None:
        """Normalize a single batch's initial conditions to a 1-row DataFrame (see :mod:`._online`)."""
        return coerce_single_initial_conditions(self, initial_conditions)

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
            tags and number of samples as the training data.
        initial_conditions : pd.DataFrame, optional
            The Z block for the batches; required if (and only if) the model
            was fitted with one.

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
        check_is_fitted(self, "loadings_")
        return self._pca.hotellings_t2_limit(conf_level=conf_level, judged_rows=judged_rows)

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
        check_is_fitted(self, "loadings_")
        return self._pca.ellipse_coordinates(
            score_horiz=score_horiz,
            score_vert=score_vert,
            conf_level=conf_level,
            n_points=n_points,
            judged_rows=judged_rows,
        )

    # Convenience methods forwarding to the standalone multivariate functions
    # with the internal (batchwise-unfolded) PCA as the model argument.
    score_plot = _pca_method(_score_plot)
    spe_plot = _pca_method(_spe_plot)
    t2_plot = _pca_method(_t2_plot)
    loading_plot = _pca_method(_loading_plot)
    explained_variance_plot = _pca_method(_explained_variance_plot)
    spe_limit = _pca_method(_spe_limit)
    score_limit = _pca_method(_score_limit)
    t2_contributions = contribution_method(_t2_contributions, inner="_pca", fitted="loadings_")
    spe_contributions = contribution_method(_spe_contributions, inner="_pca", fitted="loadings_")
    score_contributions = contribution_method(_score_contributions, inner="_pca", fitted="loadings_")
