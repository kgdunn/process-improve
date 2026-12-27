# (c) Kevin Dunn, 2010-2026. MIT License. Based on own private work over the years.
"""Adaptive (recursive) PCA and PLS for on-line process monitoring.

This module revives the adaptive multivariate monitoring method the author
developed for an industrial fault-detection and soft-sensor system. A static
PCA / PLS model, built once from a stretch of common-cause data, slowly loses
relevance as a process drifts: sensors recalibrate, catalysts decay, equipment
fouls, feedstock and seasons change. The estimators here keep such a model
current by updating it recursively, one observation at a time, without ever
re-storing the historical data.

The state carried between observations is a small set of *association matrices*
(the kernels ``X'X`` and, for PLS, ``X'Y``) plus exponentially-weighted moving
average (EWMA) centering and scaling vectors. Each new observation that is not
far out of control nudges these quantities; the loadings / weights are then
recomputed from the kernels by a standard eigendecomposition (PCA) or the
Dayal-MacGregor kernel algorithm (PLS). "Far" is beyond limits at a higher level
than the ones that flag a row, 99.9% for the default 95%: a model that learns only
from the rows within its own 95% limits never sees the tail of the process, finds
it less variable than it is, and flags more and more of it. The price is that a
sustained fault within those wider limits is learned as the new normal, and its
alarms stop: see ``update_when_out_of_control`` of :class:`AdaptivePCA`.
Three design choices from the source method are reproduced:

1. **A forgetting factor** ``forgetting_factor`` (mu) sets how strongly a new
   observation is mixed into the kernel, trading detection speed against
   stability. The kernel is a sum over the ``N`` training observations, so a new
   one enters it as ``N - 1`` of its kind: the kernel over ``N - 1`` is then the
   covariance matrix ``C <- (1 - mu) C + mu x x'``, whose memory is about
   ``1 / mu`` observations, however many the model was trained on.
2. **An injection term** ``gamma`` re-adds a scaled portion of the *original*
   kernel to every update, in proportion to the new observation's information
   content. This gives perpetual excitation, guards the kernel against
   ill-conditioning under prolonged quiet operation, and pulls the adapting
   model gently back toward its starting subspace: in the long run the original
   kernel makes up about ``gamma / (1 + gamma)`` of the current one. ``gamma = 0``
   recovers the textbook recursive update (Li et al., 2000), re-scaled to the
   training total variance.
3. **An overlap metric** ``distance_`` (after Krzanowski's between-group
   comparison of principal components) reports, in units of components, how much
   the current subspace still overlaps the original one. It ranges from the
   component count ``A`` (identical) down to ``0`` (orthogonal), so it falls as the
   model moves away: the drift is ``A - distance_``. It is insensitive
   to sign flips, and its rate of change over time helps tune ``forgetting_factor``.

Adaptation is driven by two mechanisms, and the model exposes diagnostics for
each so they can be separated. The *preprocessing* channel is the moving
centering / scaling: ``center_shift_`` (how far the operating point has migrated
from the training data, in training standard-deviation units) and ``scale_shift_`` (the mean
fractional change of the scaling vector). The *kernel* channel is the moving
subspace / regression: ``distance_``, and for PLS ``beta_shift_``; the raw
per-step kernel movement is ``injection_ratio_`` (the gamma term's weight) and
``kernel_update_norm_``. For PLS, ``prediction_channels_`` and
``decompose_prediction`` split each prediction's departure from the frozen training
model into these two channels in the response's own units, and
``adaptation_plot`` renders the whole picture.

The estimators initialize themselves from the batch :class:`~process_improve.multivariate._pca.PCA`
/ :class:`~process_improve.multivariate._pls.PLS`, so the ``i = 0`` model, its
limits, and its sign conventions match the rest of the package exactly. They
then expose an :meth:`~_AdaptiveModel.update` (single observation) and
:meth:`~_AdaptiveModel.partial_fit` (a block) streaming interface, accumulating
the per-observation scores, Hotelling's T2, SPE and distance into history frames
so the existing plotting and limit helpers work unchanged.

References
----------
The kernel PLS recomputation follows Dayal and MacGregor, "Improved PLS
algorithms", *Journal of Chemometrics*, 11, 73-85, 1997. The subspace overlap
metric follows Krzanowski, "Between-groups comparison of principal components",
*Journal of the American Statistical Association*, 74, 703-707, 1979. The
chi-squared moment-matched SPE limit follows Nomikos and MacGregor, "Multivariate
SPC charts for monitoring batch processes", *Technometrics*, 37, 41-59, 1995,
and is reused from :mod:`process_improve.multivariate._limits`. The recursive
update of the covariance matrix is that of Li, Yue, Valle-Cervantes and Qin,
"Recursive PCA for adaptive process monitoring", *Journal of Process Control*, 10,
471-486, 2000.
"""

from __future__ import annotations

import numbers
import typing
from collections import deque

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.utils import Bunch
from sklearn.utils.validation import check_is_fitted

from ._base import _LatentVariableModel
from ._common import (
    DataMatrix,
    _align_to_fit_features,
    check_at_least_one,
    check_response_block,
    check_x_varies,
    components_to_fit,
    epsqrt,
    refuse_empty_block,
    unobserved_columns,
)
from ._diagnostics import _t2_score_sd
from ._limits import hotellings_t2_limit as _hotellings_t2_limit
from ._limits import spe_calculation
from ._nipals import _kernel_pls, _sign_align
from ._pca import _opposes_convention
from ._pls import PLS
from ._preprocessing import MCUVScaler

#: The fraction of the alarm rate, ``1 - conf_level``, beyond the limits up to which a row is learned from:
#: 1 row in 1000 of a process that does not change, for each limit at the default ``conf_level`` of 0.95.
#:
#: The value trades false alarms on an unchanged process against the detection of a sustained fault, which the
#: model absorbs when it learns from the faulty rows (#1971). For AdaptivePCA(2) with its defaults, 300 training
#: rows of the 8 columns ``T @ [[1] * 8, [1, -1] * 4] + noise``, noise SD 1 and score SDs 3 and 2, 200 unchanged
#: rows and then a step on one column, the percentage of rows flagged by T2 or SPE (two limits at 95%, so about
#: 10% is right for no step), means of 40 streams:
#:
#: =====================  =======  =======  ==========  ===========  ===============  ===============
#: value                  learn    no step  step 6 SD,  step 6 SD,   step 8 SD,       step 10 SD,
#:                        up to             rows 1-20   rows 21-100  rows 21-100      rows 301-600
#: =====================  =======  =======  ==========  ===========  ===============  ===============
#: 1 (the old rule)       95%      38       100         100          100              100
#: 0.2                    99%      14       99          94           100              100
#: 0.02 (chosen)          99.9%    10       92          27           95               100
#: 0.002                  99.99%   10       78          13           65               94
#: =====================  =======  =======  ==========  ===========  ===============  ===============
#:
#: Steps of 6, 8 and 10 SD start at 1.5, 2.0 and 2.4 times the 95% SPE limit. No step is in rows 301 to 600 too.
#: The 95% SPE limit of AdaptivePCA alone flags 5.4% of an unchanged process at 0.002, 5.9% at 0.02 and 9.9% at 0.2
#: (40 processes of random loadings, 600 rows); a step of 10 SD on those is flagged in 44%, 51% and 70% of rows 301
#: to 600. AdaptivePLS(2) has the same rate, 5.5% at 0.02, when the response follows both factors. When it follows one,
#: X'Y hardly determines the second component: it wanders, factor 2 leaks into the SPE, whose tail is then heavier
#: than a chi-squared one, and 8.0% are flagged (6.0% at 0.002). That is the component's doing, not this limit's.
#:
#: Not implemented, for the maintainer: correcting the window's moments for the cut (about 15 lines; sound for PCA,
#: partial for PLS, T2 not corrected) would allow 0.2: 11.5% flagged with no step, not 10.7%, and 81% of rows 21-100
#: of the step of 6 SD, not 32% (a separate simulation of 40 streams, whose rates at 0.02 differ from the table's).
_LEARN_TAIL = 0.02


def _learn_level(conf_level: float) -> float:
    """Return the level of the wider limits up to which a row is learned from, for limits at ``conf_level``."""
    return 1.0 - _LEARN_TAIL * (1.0 - conf_level)


# -----------------------------------------------------------------------------
# Kernel-space model recomputation and subspace geometry helpers.
# -----------------------------------------------------------------------------


def _kernel_pca(kernel: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the top ``n_components`` loadings and eigenvalues of a kernel matrix.

    The symmetric association matrix ``kernel = X'X`` (built from mean-centered,
    scaled data) has eigendecomposition ``X'X = P L P'``; its eigenvectors are
    the PCA loadings and its eigenvalues are the score sums-of-squares, so
    ``explained_variance = L / (N - 1)`` for the ``N`` rows that formed it.

    Parameters
    ----------
    kernel : np.ndarray of shape (K, K)
        Symmetric positive-semidefinite association matrix ``X'X``.
    n_components : int
        Number of components ``A`` to keep.

    Returns
    -------
    loadings : np.ndarray of shape (K, n_components)
        The eigenvectors for the ``n_components`` largest eigenvalues, columns
        sign-fixed so the largest-magnitude entry of each is positive (the same
        convention as the SVD path in :meth:`PCA._fit_svd`).
    eigenvalues : np.ndarray of shape (n_components,)
        The corresponding eigenvalues, in descending order, clipped at zero.
    """
    # eigh returns ascending eigenvalues for a symmetric matrix; reverse to
    # descending and keep the leading A.
    eigenvalues, eigenvectors = np.linalg.eigh((kernel + kernel.T) / 2.0)
    order = np.argsort(eigenvalues)[::-1][:n_components]
    loadings = eigenvectors[:, order]
    values = np.clip(eigenvalues[order], a_min=0.0, a_max=None)
    return np.where(_opposes_convention(loadings), -loadings, loadings), values


def _subspace_distance(reference: np.ndarray, current: np.ndarray) -> float:
    """Krzanowski's measure of the overlap of two loading/weight subspaces.

    Returns ``trace(M0' M M' M0)`` with ``M0 = reference`` and ``M = current``,
    the sum of squared cosines of the angles between the two subspaces. For
    orthonormal columns it ranges from ``A`` (the matrices span the same space)
    down to ``0`` (orthogonal). It is invariant to a sign flip of any column.

    Parameters
    ----------
    reference : np.ndarray of shape (K, A)
        The original loadings / weights ``M0``.
    current : np.ndarray of shape (K, A)
        The current loadings / weights ``M``.

    Returns
    -------
    float
        The subspace overlap, in units of components.
    """
    cross = reference.T @ current
    return float(np.trace(cross @ cross.T))


def _scores_and_spe(
    x: np.ndarray, direct: np.ndarray, guide: np.ndarray, loadings: np.ndarray
) -> tuple[np.ndarray, float]:
    """Return the scores and the SPE of one scaled row, ``NaN`` where a value is missing.

    A complete row's scores are ``x @ direct`` and its residual ``x - loadings @ scores``.
    A row with missing values is projected one component at a time (single-component
    projection; Nelson, Taylor and MacGregor, 1996): each score is the observed part of
    the row on the observed part of its ``guide`` column, over that part's squared length,
    and the row is deflated by the observed part of its loading. PCA guides by its
    loadings, PLS by its weights. The SPE is the length of what is left of the observed
    entries.

    Parameters
    ----------
    x : np.ndarray of shape (n_features,)
        The row, centered and scaled.
    direct, guide, loadings : np.ndarray of shape (n_features, n_components)
        The direct weights ``R`` (scores of a complete row), the columns each score is
        read along in a row with missing values, and the loadings ``P``.

    Returns
    -------
    scores : np.ndarray of shape (n_components,)
    spe : float
    """
    missing = np.isnan(x)
    if not missing.any():
        scores = x @ direct
        residual = x - loadings @ scores
        return scores, float(np.sqrt(residual @ residual))
    deflate = np.where(missing, 0.0, x)
    scores = np.zeros(guide.shape[1])
    for a in range(guide.shape[1]):
        along = np.where(missing, 0.0, guide[:, a])
        denom = float(along @ along)
        # A column with (almost) nothing observed gives no score.
        observed = denom > epsqrt  # pragma: no mutate - >= differs only at a denom of exactly epsqrt
        scores[a] = float(deflate @ along) / denom if observed else 0.0
        deflate = deflate - scores[a] * np.where(missing, 0.0, loadings[:, a])
    return scores, float(np.sqrt(deflate @ deflate))


def _scaled_prediction(x: np.ndarray, model: tuple[np.ndarray, ...]) -> np.ndarray:
    """Return the scaled prediction of one scaled row by the PLS model ``(R, W, P, C)``, as ``scores @ C'``.

    The scores are those of :func:`_scores_and_spe`, so a row with missing values is projected.
    """
    direct, weights, loadings, y_loadings = model
    return _scores_and_spe(x, direct, weights, loadings)[0] @ y_loadings.T


def _as_rows(X: DataMatrix) -> tuple[pd.Index, np.ndarray]:
    """Return the row labels of ``X`` (0, 1, ... for an array) and its values as floats.

    ``to_numpy(dtype=float)`` reads a missing value of a nullable column as NaN and a
    flag as 0 or 1, in a frame of mixed column types as in any other.
    """
    frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    return frame.index, frame.to_numpy(dtype=float)


def _ewma_step(
    centre: np.ndarray, scale: np.ndarray, value: np.ndarray, factor_centre: np.ndarray, factor_scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Move an EWMA centering and scaling vector one observation toward ``value``.

    Equations 1a and 2a of the method: the scale tracks the squared deviation from
    the center before this step, then the center moves toward the value. A variable
    with a zero factor is frozen, and one whose value is missing moves neither its
    center nor its scale.

    Parameters
    ----------
    centre, scale : np.ndarray of shape (n_variables,)
        The current centering and scaling vectors.
    value : np.ndarray of shape (n_variables,)
        The new raw observation, ``NaN`` where missing.
    factor_centre, factor_scale : np.ndarray of shape (n_variables,)
        The EWMA factors of the center (lambda) and of the scale (alpha).

    Returns
    -------
    centre, scale : np.ndarray of shape (n_variables,)
        The vectors after this step. A scale of exactly 0 (a scale factor of 1 and a
        value at the center) is set to 1, as :class:`MCUVScaler` scales a column of
        equal values; a scale in small units is kept, in any units.
    """
    deviation = value - centre
    observed = ~np.isnan(deviation)
    spread = np.sqrt((1.0 - factor_scale) * scale**2 + factor_scale * deviation**2)
    spread = np.where(spread > 0.0, spread, 1.0)
    # (1 - lambda) m + lambda x, written as m + lambda (x - m): the same value, but exact
    # when x equals m, so an observation at the center leaves it unchanged to the last bit.
    moved = centre + factor_centre * deviation
    return np.where(observed, moved, centre), np.where(observed, spread, scale)


# -----------------------------------------------------------------------------
# Shared base class.
# -----------------------------------------------------------------------------


class _AdaptiveModel(_LatentVariableModel):
    """Scaffolding shared by :class:`AdaptivePCA` and :class:`AdaptivePLS`.

    Holds the EWMA preprocessing update, the streaming history buffers, the
    rolling SPE-limit machinery, and the ``partial_fit`` loop. Subclasses provide
    the kernel state (``AdaptivePCA`` carries only ``X'X``; ``AdaptivePLS`` adds
    ``X'Y``) and the ``_recompute`` / ``_project`` steps specific to each method.
    """

    _RENAME_CONTEXT: typing.ClassVar[str] = "adaptive multivariate"
    _parameter_constraints: typing.ClassVar = {
        "n_components": [numbers.Integral],
        "spe_limit_window": [numbers.Integral],
    }
    # transform scores a row with a missing cell by single-component projection (_scores_and_spe),
    # and keeps no training residuals for TSR, so the contributions split that score.
    _MISSING_CELL_ESTIMATOR: typing.ClassVar[str] = "scp"
    # spe_ and hotellings_t2_ hold each observation as it was judged, before the model learned from it, so
    # spe_limit has no fitted residual to correct for a new row (#1971).
    _RECORDED_WHEN_NEW: typing.ClassVar[bool] = True

    if typing.TYPE_CHECKING:  # fitted state set in each subclass's fit()
        mx_: np.ndarray
        sx_: np.ndarray
        lambda_center_: np.ndarray
        alpha_scale_: np.ndarray
        n_components_: int
        n_samples_: int
        adaptive_spe_limit: bool
        conf_level: float
        forgetting_factor: float
        gamma: float
        _component_names: list[int]
        _spe_buffer: deque[float]
        _min_spe_window: int
        _spe_limit_0: float
        _t2_learn_limit: float
        _spe_learn_limit_0: float
        _mx0: np.ndarray
        _sx0: np.ndarray
        _last_injection: float
        _last_kernel_norm: float
        XtX0_: np.ndarray
        XtX_: np.ndarray
        _norm_xx0: float

    # ---- helpers used by both subclasses -----------------------------------

    @staticmethod
    def _as_vector(value: float | np.ndarray, size: int, name: str) -> np.ndarray:
        """Broadcast a scalar or validate a per-variable vector of forgetting factors."""
        arr = np.broadcast_to(np.asarray(value, dtype=float), (size,)).copy()
        if not np.all((arr >= 0.0) & (arr <= 1.0)):  # a NaN is refused too
            raise ValueError(f"{name} must lie in [0, 1]; got values outside that range.")
        return arr

    def __setstate__(self, state: dict) -> None:
        """Restore a pickled model, with what an older version did not keep.

        One pickled before #1144 kept no label count, so it is read off its labels. One pickled before
        #1971 kept no wider limits to learn up to: that of T2 is worked out, and that of the SPE, used
        only while the SPE limit stays at the training rows', is the SPE limit itself, as it was then.
        Nor did it keep the X'X of the observations with a response, which starts from that of them all.
        """
        if "_spe_limit_0" in state and "_spe_learn_limit_0" not in state:
            t2_learn_limit = _hotellings_t2_limit(
                conf_level=_learn_level(state["conf_level"]),
                n_components=state["n_components_"],
                n_rows=state["n_samples_"],
                judged_rows="new",
            )
            state = {**state, "_t2_learn_limit": t2_learn_limit, "_spe_learn_limit_0": state["_spe_limit_0"]}
        if "XtY_" in state and "_XtX_at_responses" not in state:
            state = {**state, "_XtX_at_responses": state["XtX_"]}
        if "_hist_index" in state and (
            "_next_label" not in state  # pragma: no mutate - the count kept and the one its labels give number alike
        ):
            labels = state["_hist_index"]
            state = {
                **state,
                "_next_label": max((int(old) + 1 for old in labels if pd.api.types.is_integer(old)), default=0),
            }
        super().__setstate__(state)

    def _init_history(self) -> None:
        """Allocate the empty per-observation history containers."""
        self._hist_scores: list[np.ndarray] = []
        self._hist_t2: list[float] = []
        self._hist_spe: list[float] = []
        self._hist_distance: list[float] = []
        self._hist_index: list[typing.Any] = []
        self._next_label = 0  # one past the largest integer label recorded so far
        # Adaptation diagnostics (state-drift and kernel-update magnitudes).
        self._hist_center_shift: list[float] = []
        self._hist_scale_shift: list[float] = []
        self._hist_injection: list[float] = []
        self._hist_kernel_norm: list[float] = []

    def _check_spe_limit_window(self, n_components: int) -> None:
        """Refuse a rolling SPE window that cannot hold the values its limit is fitted to (#1082).

        The rolling limit is refitted only from ``max(20, A + 2)`` squared SPEs, as fewer give an
        unreliable fit. A shorter window never holds that many, so the limit would stay at its
        training value with no sign of it. Checked whether or not ``adaptive_spe_limit`` is set,
        since that flag is read at every update and can be turned on after ``fit``.
        """
        self._min_spe_window = max(20, n_components + 2)
        if not self.spe_limit_window >= self._min_spe_window:
            raise ValueError(
                f"spe_limit_window must be >= {self._min_spe_window} (the larger of 20 and n_components + 2, "
                f"the fewest SPE values the rolling SPE limit is fitted to); got {self.spe_limit_window}."
            )

    def _start_limits(self, training_spe: np.ndarray) -> None:
        """Set the T2 limit, the training SPE limit, and the rolling window of squared SPEs it starts from."""
        A, N = self.n_components_, self.n_samples_
        # Every monitored row is new to the model the limit comes from (#978).
        self._t2_limit_0 = _hotellings_t2_limit(conf_level=self.conf_level, n_components=A, n_rows=N, judged_rows="new")
        self._spe_limit_0 = spe_calculation(training_spe, conf_level=self.conf_level)
        # A row is learned from up to these wider limits. Learning only from the rows within the limits
        # at conf_level cuts the tail off what the next limit is estimated from, so each limit is lower
        # than the one before, and a process that does not change is flagged more and more often (#1971).
        level = _learn_level(self.conf_level)
        self._t2_learn_limit = _hotellings_t2_limit(conf_level=level, n_components=A, n_rows=N, judged_rows="new")
        self._spe_learn_limit_0 = spe_calculation(training_spe, conf_level=level)
        self._spe_buffer: deque[float] = deque((training_spe**2).tolist(), maxlen=int(self.spe_limit_window))

    def _monitor(self, x0: np.ndarray, t2: float, spe: float) -> tuple[float, bool, bool]:
        """Return the SPE limit, whether the row is in control, and whether it updates the model.

        A row within the wider limits of :meth:`_start_limits` is learned from: it updates the
        model, and its squared SPE joins the rolling window, after its own limit was taken. A row
        with no observed value is out of control and updates nothing.
        """
        spe_limit = self._current_spe_limit()
        observed = not np.isnan(self._left_out(x0, np.nan)).all()
        below_t2 = t2 <= self._t2_limit_0  # pragma: no mutate - < differs only at a T2 exactly on its limit
        below_spe = spe <= spe_limit  # pragma: no mutate - < differs only at an SPE exactly on its limit
        in_control = below_t2 and below_spe and observed
        learned = (
            t2 <= self._t2_learn_limit  # pragma: no mutate - as below_t2
            and spe <= self._current_spe_limit(learn=True)  # pragma: no mutate - as below_spe
            and observed
        )
        if learned:
            self._spe_buffer.append(spe**2)
        return spe_limit, in_control, (learned or self.update_when_out_of_control) and observed

    def _left_out(self, values: np.ndarray, fill: float) -> np.ndarray:
        """Return raw or scaled rows with ``fill`` in each column the fit left out, having no observed value (#1098).

        A model pickled before then left none out.
        """
        left_out = getattr(
            self,
            "_unobserved_columns",
            False,  # pragma: no mutate - np.where reads a condition of None as False
        )
        return np.where(left_out, fill, values)

    def _scaled(
        self, rows: np.ndarray, centre: np.ndarray | None = None, scale: np.ndarray | None = None
    ) -> np.ndarray:
        """Return raw rows centered and scaled, by the current vectors unless others are given, as the model reads them.

        A column the fit left out is read at 0, so a value a new row has in it adds nothing to the
        row's scores or SPE, as in PCA and PLS (#1098).
        """
        centre = self.mx_ if centre is None else centre
        scale = self.sx_ if scale is None else scale
        return self._left_out((rows - centre) / scale, 0.0)

    def _ewma_update_x(self, x0: np.ndarray) -> np.ndarray:
        """Advance the X-space EWMA center and scale by one observation, and return it scaled by them.

        The monitoring statistics used the vectors before this step; the kernel takes the
        observation scaled with the moved ones, a missing value at the center, 0.
        """
        # A column the fit left out stays out: its center and scale do not move, and the kernel takes 0 (#1098)
        x0 = self._left_out(x0, np.nan)
        self.mx_, self.sx_ = _ewma_step(self.mx_, self.sx_, x0, self.lambda_center_, self.alpha_scale_)
        return np.nan_to_num((x0 - self.mx_) / self.sx_)

    def _new_row_weight(self) -> float:
        """Return the weight of a new row's cross-product: ``mu (N - 1)``, as the kernels are ``N - 1`` covariances.

        With a weight of ``mu`` alone the kernel forgot at a rate of about ``mu / (N - 1)`` (#1971).
        """
        return self.forgetting_factor * (self.n_samples_ - 1)

    def _mixed_kernel_xx(self, kernel: np.ndarray, x_scaled: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Return ``kernel``, an ``X'X``, with one scaled observation mixed in at the training trace.

        Also returns the weight of the injection term, and the factor of the re-scale to that trace.
        """
        update = self._new_row_weight() * np.outer(x_scaled, x_scaled)
        # Nuclear norm (= trace for the PSD X'X) throughout, for consistency with the
        # re-scale below; the rank-1 update's trace equals its Frobenius norm.
        # The training trace is not 0: fit refuses an X with no variance (#1144)
        f_x = self.gamma * float(np.trace(update)) / self._norm_xx0
        mixed = (1.0 - self.forgetting_factor) * kernel + update + f_x * self.XtX0_
        norm = float(np.trace(mixed))
        rescale = self._norm_xx0 / norm if norm > epsqrt else 1.0  # pragma: no mutate - >= differs only at epsqrt
        return mixed * rescale, f_x, rescale

    def _update_kernel_xx(self, x_scaled: np.ndarray) -> float:
        """Mix one scaled observation into ``X'X``, and return the factor of its re-scale.

        Records the injection weight and the relative size of the change to ``X'X`` for
        the drift diagnostics.
        """
        prev_xx = self.XtX_
        self.XtX_, self._last_injection, rescale = self._mixed_kernel_xx(prev_xx, x_scaled)
        denom = float(np.linalg.norm(prev_xx))
        # pragma below: an X'X of exactly 0 is out of reach, as the step forgetting all of it leaves rounding (1e-33)
        self._last_kernel_norm = (
            float(np.linalg.norm(self.XtX_ - prev_xx)) / denom if denom > 0 else 0.0  # pragma: no mutate - see above
        )
        return rescale

    def _record(self, scores: np.ndarray, t2: float, spe: float, updated: bool, label: object) -> float:
        """Append one observation's statistics and the model's drift to the history; return the distance.

        ``center_shift`` is how far the X-centering vector has migrated from the
        training data, in training standard-deviation units; ``scale_shift`` is the
        mean fractional change of the scaling vector. ``injection`` is the gamma
        term's weight ``f_x`` and ``kernel_norm`` the relative size of this step's
        change to ``X'X``; both are zero on observations that did not update. A row with no
        ``label`` is numbered one past the largest integer label recorded so far, or by the
        number of rows recorded when that is larger, so the count goes on across calls (#1082)
        and repeats no label, whatever labels came between (#1144).
        """
        if label is None:
            label = max(self._next_label, len(self._hist_index))
        if pd.api.types.is_integer(label):
            self._next_label = max(self._next_label, int(label) + 1)
        distance = self._distance()
        self._hist_scores.append(scores)
        self._hist_t2.append(t2)
        self._hist_spe.append(spe)
        self._hist_distance.append(distance)
        self._hist_center_shift.append(float(np.linalg.norm((self.mx_ - self._mx0) / self._sx0)))
        self._hist_scale_shift.append(float(np.mean(np.abs(self.sx_ / self._sx0 - 1.0))))
        self._hist_injection.append(self._last_injection if updated else 0.0)
        self._hist_kernel_norm.append(self._last_kernel_norm if updated else 0.0)
        self._hist_index.append(label)
        return distance

    def _update_scaling_factor(self) -> None:
        """Recompute the per-score standard deviations used for Hotelling's T2."""
        self.scaling_factor_for_scores_ = pd.Series(
            np.sqrt(self.explained_variance_), index=self._component_names, name="Standard deviation per score"
        )

    def _hotellings_t2(self, scores: np.ndarray) -> float:
        """Return one row's Hotelling's T2, leaving out a component with no spread as PCA and PLS do."""
        return float(np.sum((scores / _t2_score_sd(self.scaling_factor_for_scores_.to_numpy())) ** 2))

    def _current_spe_limit(self, *, learn: bool = False) -> float:
        """Return the SPE limit, rolling or fixed, at ``conf_level`` or the wider one up to which to learn."""
        if self.adaptive_spe_limit and len(self._spe_buffer) >= self._min_spe_window:
            level = _learn_level(self.conf_level) if learn else self.conf_level
            return spe_calculation(np.sqrt(np.asarray(self._spe_buffer)), conf_level=level)
        return self._spe_learn_limit_0 if learn else self._spe_limit_0

    def partial_fit(self, X: DataMatrix, Y: DataMatrix | None = None) -> _AdaptiveModel:
        """Stream a block of observations through :meth:`update`, in row order.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New observations, processed one row at a time. A DataFrame's row labels
            are recorded in the history frames; the rows of an array, and of a
            DataFrame whose rows pandas numbered 0, 1, ... (its default
            ``RangeIndex``), are numbered on as :meth:`update` numbers a row given
            no label.
        Y : array-like of shape (n_samples, n_targets), optional
            Matching responses (PLS only). A row whose response has a missing
            value updates the X-space model but not the regression part, which
            mirrors an infrequently-sampled laboratory measurement.

        Returns
        -------
        self : _AdaptiveModel
        """
        check_is_fitted(self, "mx_")
        labels, rows = _as_rows(X)
        # Rows that pandas numbered 0, 1, ..., an array's or a frame's, carry no labels of their own: two
        # frames of them repeated those numbers (#1144).
        labelled = not (isinstance(labels, pd.RangeIndex) and labels.start == 0 and labels.step == 1)
        y_rows = None if Y is None else _as_rows(Y)[1]  # by position: Y's labels are not read
        for pos, label in enumerate(labels):
            self.update(rows[pos], y_row=None if y_rows is None else y_rows[pos], label=label if labelled else None)
        return self

    def transform(self, X: DataMatrix) -> pd.DataFrame:
        """Project data onto the *current* model, returning the X scores (no update)."""
        check_is_fitted(self, "mx_")
        labels, rows = _as_rows(X)
        scores = np.reshape([self._project(row)[0] for row in rows], (len(labels), self.n_components_))
        return pd.DataFrame(scores, index=labels, columns=self._component_names)

    def _scaled_rows(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return ``X`` centered and scaled by the *current* center and spread, as ``_project`` reads each row.

        The contribution functions read new rows through this, so they take the data :meth:`transform`
        takes (#1125). They pass a frame, whose columns are matched to the fit as PCA and PLS match them.
        They check that the model is fitted first.
        """
        labels, rows = _as_rows(_align_to_fit_features(X, self._feature_names))
        return pd.DataFrame(self._scaled(rows), index=labels, columns=self._feature_names)

    # ---- history views (built lazily on access, so update() stays O(1)) ------

    @property
    def scores_(self) -> pd.DataFrame:
        """Per-observation scores accumulated by :meth:`update` (rows x components)."""
        data = np.array(self._hist_scores, dtype=float).reshape(-1, len(self._component_names))
        return pd.DataFrame(data, index=self._hist_index, columns=self._component_names)

    @property
    def spe_(self) -> pd.DataFrame:
        """Per-observation SPE history (single column, keyed by the component count)."""
        return pd.DataFrame({self.n_components_: self._hist_spe}, index=self._hist_index)

    @property
    def hotellings_t2_(self) -> pd.DataFrame:
        """Per-observation Hotelling's T2 history (single column, keyed by the component count)."""
        return pd.DataFrame({self.n_components_: self._hist_t2}, index=self._hist_index)

    @property
    def distance_(self) -> pd.Series:
        """Per-observation subspace overlap with the training model, in units of components; it falls with drift."""
        return pd.Series(self._hist_distance, index=self._hist_index, name="Subspace overlap (components)")

    @property
    def center_shift_(self) -> pd.Series:
        """Per-observation X-centering migration from the training data, in training-SD units.

        The norm ``||(m_x,i - m_x,0) / s_x,0||``: how far the operating point the
        model is centered on has moved from where it was built, expressed in the
        training model's standard-deviation units. Part of the *preprocessing* channel
        of adaptation, complementary to :attr:`distance_` (the *kernel* channel).
        """
        return pd.Series(self._hist_center_shift, index=self._hist_index, name="Center migration (training SD)")

    @property
    def scale_shift_(self) -> pd.Series:
        """Per-observation mean fractional change of the X-scaling vector from the training data.

        ``mean |s_x,i / s_x,0 - 1|`` across the tags: how much the per-variable
        spreads the model scales by have changed since the training data.
        """
        return pd.Series(self._hist_scale_shift, index=self._hist_index, name="Scale change (fraction)")

    @property
    def injection_ratio_(self) -> pd.Series:
        """Per-observation gamma-injection weight ``f_x`` applied to the training kernel.

        The scalar ``f_x = gamma * ||update|| / ||X'X_0||`` re-added to ``X'X`` each
        step; larger when the new observation carries more information relative to
        the training data. Zero on observations that did not update the model.
        """
        return pd.Series(self._hist_injection, index=self._hist_index, name="Injection weight f_x")

    @property
    def kernel_update_norm_(self) -> pd.Series:
        """Per-observation relative size of the change to ``X'X``: ``||dX'X|| / ||X'X||``.

        A direct measure of how much this step moved the X-space kernel. Zero on
        observations that did not update the model.
        """
        return pd.Series(self._hist_kernel_norm, index=self._hist_index, name="Kernel update (relative)")

    def _channels_to_plot(self) -> pd.DataFrame | None:
        """Return the prediction channels, and the regression change, the adaptation plot shows: none here."""
        return None

    def adaptation_plot(self, valid: np.ndarray | None = None) -> object:
        """Plot the adaptation as preprocessing vs kernel channels and state drift.

        Returns a Plotly figure. For a PLS model with a response the top panel
        splits each prediction's departure from the frozen training model into a
        centering/scaling channel and a kernel (subspace/regression) channel, with
        the total on a secondary axis; the lower panels show the preprocessing
        drift (center migration, scale change) and the kernel drift (subspace
        rotation ``A - distance_``, and for PLS the regression change). For an
        AdaptivePCA model only the two state-drift panels are shown.

        Parameters
        ----------
        valid : array-like of bool, optional
            Mask of observations to show in the channel panel (others are blanked,
            for excluding held predictions on shutdown / transition rows).

        Returns
        -------
        plotly.graph_objects.Figure
        """
        import plotly.graph_objects as go  # noqa: PLC0415
        from plotly.subplots import make_subplots  # noqa: PLC0415

        x = list(self._hist_index)
        rot = self.n_components_ - np.asarray(self._hist_distance)
        channels = self._channels_to_plot()

        if channels is not None:
            fig = make_subplots(
                rows=3,  # in one column, the default
                shared_xaxes=True,
                vertical_spacing=0.07,
                specs=[[{"secondary_y": True}], [{}], [{}]],
                subplot_titles=["Prediction departure from static, by channel", "Preprocessing drift", "Kernel drift"],
            )
            prep = channels["preprocessing"].to_numpy()
            kern = channels["kernel"].to_numpy()
            if valid is not None:
                prep = np.where(valid, prep, np.nan)
                kern = np.where(valid, kern, np.nan)
            total = prep + kern
            # A history of one row or more; a frozen model's channels are all 0.
            span = float(np.nanmax(np.abs(np.concatenate([prep, kern])))) or 1.0
            fig.add_trace(
                go.Scatter(x=x, y=prep, name="Centering + scaling", line=dict(color="#1f4e79", width=1)), row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=x, y=kern, name="Kernel (subspace/regression)", line=dict(color="#c55a11", width=1)),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=x, y=total, name="Total (right axis)", line=dict(color="#222222", width=1)),
                row=1,
                col=1,
                secondary_y=True,
            )
            fig.update_layout(
                yaxis={"title_text": "Channel", "range": [-1.05 * span, 1.05 * span]},
                yaxis2={"title_text": "Total", "range": [-2.1 * span, 2.1 * span]},
            )
            r_pre, r_ker = 2, 3
        else:
            fig = make_subplots(
                rows=2,  # in one column, the default
                shared_xaxes=True,
                vertical_spacing=0.09,
                subplot_titles=["Preprocessing drift", "Kernel drift"],
            )
            r_pre, r_ker = 1, 2

        fig.add_trace(
            go.Scatter(
                x=x,
                y=self._hist_center_shift,
                name="Center migration [training SD]",
                line=dict(color="#1f4e79", width=1),
            ),
            row=r_pre,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=self._hist_scale_shift,
                name="Scale change [fraction]",
                line=dict(color="#2e75b6", width=1, dash="dash"),
            ),
            row=r_pre,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=x, y=rot, name="Subspace rotation (A - distance)", line=dict(color="#c55a11", width=1)),
            row=r_ker,
            col=1,
        )
        if channels is not None:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=channels["regression"],
                    name="Regression change",
                    line=dict(color="#e0912f", width=1, dash="dash"),
                ),
                row=r_ker,
                col=1,
            )
        fig.update_layout(
            height=270 * (2 if channels is None else 3),
            margin=dict(l=70, r=70, t=40, b=40),
            legend=dict(font=dict(size=9)),
        )
        return fig


# -----------------------------------------------------------------------------
# Adaptive PCA.
# -----------------------------------------------------------------------------


class AdaptivePCA(_AdaptiveModel, TransformerMixin, BaseEstimator):
    """Recursive, adaptive Principal Component Analysis for on-line monitoring.

    Initialize the model on a block of common-cause data with :meth:`fit`, then feed
    new observations through :meth:`update` (one row) or :meth:`partial_fit` (a
    block). Each observation within the limits it learns up to (see
    ``update_when_out_of_control``) updates the EWMA centering / scaling
    vectors and the ``X'X`` kernel; the loadings are recomputed from the kernel
    and :attr:`distance_` reports how far they still overlap the training ones.

    Parameters
    ----------
    n_components : int
        Number of principal components ``A``.
    forgetting_factor : float, default=0.02
        The kernel forgetting factor ``mu`` in ``[0, 1]``. ``0`` freezes the
        kernel (no adaptation); larger values adapt faster but are less stable. The
        kernel's memory is about ``1 / mu`` observations, 50 for the default.
    gamma : float, default=0.1
        The injection weight in ``[0, 1]``. Re-adds ``gamma`` times the original
        kernel, scaled by the new observation's relative information content,
        into every update. ``0`` recovers the textbook recursive update.
    lambda_center : float or array-like, default=0.02
        EWMA factor(s) for the centering vector, scalar or one per variable. ``0``
        freezes a variable's center (for tags that must not drift).
    alpha_scale : float or array-like, default=0.01
        EWMA factor(s) for the scaling vector, scalar or one per variable.
    update_when_out_of_control : bool, default=False
        If ``False`` (the recommended default) an observation beyond a T2 or SPE limit at
        the level ``1 - (1 - conf_level) / 50``, 99.9% for the default 95%, does not
        update the model. An observation between that limit and the one at ``conf_level``
        is flagged, and does update the model: 5% of the observations of a process that
        does not change lie beyond a 95% limit, and a model that left them out would flag
        more and more.

        This trades the detection of a sustained fault for fewer false alarms. A fault
        whose observations lie within the wider limits is learned as the new normal, a larger
        one more slowly, and any slow drift is learned as it goes. In a simulated process of 8 columns
        and 2 components, a step of 6 noise standard deviations in one column, which
        starts at 1.5 times the limit, was flagged in 92% of its first 20 observations and
        in 27% of the next 80, where 10% are flagged without a fault. A step of 8 (2 times
        the limit) was flagged in 95% of observations 21 to 100, and none of the first 300 of
        a step of 20 was learned from. How soon a step is absorbed depends on the loadings
        and on the column, not on its size alone.

        The ``updated`` field of an update says that the model learned from an
        observation, also from a flagged one; :attr:`center_shift_` and :attr:`distance_`
        show a fault or a drift that was absorbed. To keep a sustained fault flagged, act
        on the first alarms, or run beside it a model that does not adapt
        (``forgetting_factor``, ``lambda_center`` and ``alpha_scale`` of 0, and
        ``adaptive_spe_limit=False``).
    adaptive_spe_limit : bool, default=True
        Recompute the SPE limit from a rolling window of recent SPE values, those of the
        observations within the wider limits of ``update_when_out_of_control``; otherwise
        keep the fixed limit from the training model. The fixed limit does not follow the
        errors of a model refitted to about ``1 / forgetting_factor`` observations, and at 95% it
        flags more than 5% of an unchanged process: about 7% in a simulated one of 8 columns
        and 2 factors, and 8% to 14% in one of 50 columns, where the rolling limit flags about
        5.5%, and 6% to 8%. In :class:`AdaptivePLS` both rates also rise with a component that
        the response does not determine, which wanders as the model adapts: to about 11% and 8%
        when the response follows one of the 2 factors and both components are fitted.
    spe_limit_window : int, default=200
        Length of the rolling SPE window when ``adaptive_spe_limit`` is True. At least
        ``max(20, n_components + 2)``, the fewest SPE values the rolling limit is fitted to;
        :meth:`fit` refuses a shorter window.
    conf_level : float, default=0.95
        Confidence level for the T2 and SPE limits.

    Attributes
    ----------
    loadings_ : pd.DataFrame of shape (n_features, n_components)
        The current loadings ``P``.
    distance_ : pd.Series
        Per-update subspace overlap with the training model, in units of components
        (``n_components`` = identical, ``0`` = orthogonal): it falls as the model drifts.
    center_shift_, scale_shift_ : pd.Series
        Preprocessing-drift diagnostics: center migration (training-SD units) and mean
        fractional scale change per observation.
    injection_ratio_, kernel_update_norm_ : pd.Series
        Kernel-update magnitudes per observation: the gamma-injection weight and
        the relative size of the change to ``X'X``.
    scores_, hotellings_t2_, spe_ : pd.DataFrame
        Per-observation history accumulated by :meth:`update`.
    """

    _ATTRIBUTE_RENAMES: typing.ClassVar[dict[str, str]] = {}

    def __init__(  # noqa: PLR0913
        self,
        n_components: int,
        *,
        forgetting_factor: float = 0.02,
        gamma: float = 0.1,
        lambda_center: float | np.ndarray = 0.02,
        alpha_scale: float | np.ndarray = 0.01,
        update_when_out_of_control: bool = False,
        adaptive_spe_limit: bool = True,
        spe_limit_window: int = 200,
        conf_level: float = 0.95,
    ):
        self.n_components = n_components
        self.forgetting_factor = forgetting_factor
        self.gamma = gamma
        self.lambda_center = lambda_center
        self.alpha_scale = alpha_scale
        self.update_when_out_of_control = update_when_out_of_control
        self.adaptive_spe_limit = adaptive_spe_limit
        self.spe_limit_window = spe_limit_window
        self.conf_level = conf_level

    def fit(self, X: DataMatrix, y: DataMatrix | None = None) -> AdaptivePCA:  # noqa: ARG002
        """Fit the adaptive model's initial state from a block of common-cause data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data used to establish the ``i = 0`` model, its centering /
            scaling vectors, kernel and limits.
        y : ignored

        Returns
        -------
        self : AdaptivePCA

        Raises
        ------
        NotEnoughVarianceError
            If every column of X is constant or has no observed value, as across the family (#1144).
        """
        self._validate_params()
        check_at_least_one("n_components", self.n_components)
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        refuse_empty_block(X_df, "X")
        self._feature_names = X_df.columns
        N, K = X_df.shape
        A = components_to_fit(self.n_components, N, K)  # the kernel has K eigenvectors, and the scores rank N
        self.n_components_ = A
        self.n_features_in_ = K
        self.n_samples_ = N
        self._component_names = list(range(1, A + 1))

        if not 0.0 <= self.forgetting_factor <= 1.0:
            raise ValueError(f"forgetting_factor must lie in [0, 1]; got {self.forgetting_factor}.")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must lie in [0, 1]; got {self.gamma}.")
        self._check_spe_limit_window(A)
        self.lambda_center_ = self._as_vector(self.lambda_center, K, "lambda_center")
        self.alpha_scale_ = self._as_vector(self.alpha_scale, K, "alpha_scale")

        # Initialize preprocessing from MCUVScaler, then build the kernel and loadings
        # from the *scaled* data so every downstream projection (which scales the
        # incoming observation) lives in the same space. Initializing the loadings from
        # the same eigendecomposition that later updates use keeps the distance
        # metric at exactly A until the model actually adapts.
        self._scaler = MCUVScaler().fit(X_df)  # refuses fewer than two rows
        # A column with nothing observed is left out, with a warning, as across the family (#1098)
        self._unobserved_columns = unobserved_columns(X_df, "X")
        # As PCA refuses it (#1144): no row is told from another. None for False reads the same.
        check_x_varies([X_df], explains_y=False)  # pragma: no mutate - see above
        self.mx_ = self._scaler.center_.to_numpy().copy()
        self.sx_ = self._scaler.scale_.to_numpy().copy()
        self._mx0 = self.mx_.copy()  # frozen training center / scale for the drift diagnostics
        self._sx0 = self.sx_.copy()

        # A missing cell is 0: at the center, it adds nothing to X'X.
        Xs = np.nan_to_num(self._scaler.transform(X_df).to_numpy())
        self.XtX0_ = Xs.T @ Xs
        self.XtX_ = self.XtX0_.copy()
        # Nuclear norm of the kernel. For a symmetric PSD matrix this is the sum
        # of its eigenvalues, i.e. its trace, which for mean-centered unit-variance
        # data equals K * (N - 1): the total sum of squares. Holding this constant
        # in the injection ratio and the re-scale keeps the total variance fixed,
        # so the score scaling used for Hotelling's T2 does not drift as the
        # eigenvalue *shape* changes. The rank-1 update term has identical trace,
        # Frobenius and spectral norms, so only this denominator sees the choice.
        self._norm_xx0 = float(np.trace(self.XtX0_))

        loadings, eigenvalues = _kernel_pca(self.XtX0_, A)
        self.loadings0_ = loadings.copy()
        self._loadings = loadings.copy()
        self.explained_variance_ = eigenvalues / (N - 1)  # MCUVScaler refused fewer than 2 rows
        self._update_scaling_factor()

        # The limits, and the rolling SPE window, start from the training SPE, computed
        # with the training loadings on the scaled data.
        residual = Xs - Xs @ self._loadings @ self._loadings.T
        self._start_limits(np.sqrt(np.sum(residual**2, axis=1)))
        self._init_history()
        return self

    @property
    def loadings_(self) -> pd.DataFrame:
        """The current loadings ``P`` as a DataFrame (features x components)."""
        return pd.DataFrame(self._loadings, index=self._feature_names, columns=self._component_names)

    def _project(self, x0: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Project one raw observation onto the current model: its scores, Hotelling's T2 and SPE.

        Missing entries are handled by single-component projection along the loadings.
        """
        P = self._loadings
        t, spe = _scores_and_spe(self._scaled(x0), P, P, P)
        return t, self._hotellings_t2(t), spe

    def _distance(self) -> float:
        """Return the overlap of the current loadings with the training ones, in components."""
        return _subspace_distance(self.loadings0_, self._loadings)

    def _recompute(self, x_scaled: np.ndarray) -> None:
        """Update the kernel with one scaled observation and recompute the loadings."""
        self._update_kernel_xx(x_scaled)
        loadings, eigenvalues = _kernel_pca(self.XtX_, self.n_components_)
        signs = _sign_align(loadings, self._loadings)
        loadings *= signs  # pragma: no mutate - the signs are +1 and -1, which / reads the same
        self._loadings = loadings
        self.explained_variance_ = eigenvalues / (self.n_samples_ - 1)
        self._update_scaling_factor()

    def update(
        self,
        x_row: np.ndarray,
        y_row: np.ndarray | None = None,  # noqa: ARG002
        *,
        label: object = None,
    ) -> Bunch:
        """Process one new observation and, if warranted, update the model.

        Parameters
        ----------
        x_row : array-like of shape (n_features,)
            The new raw observation.
        y_row : ignored
            Present for a uniform signature with :class:`AdaptivePLS`.
        label : hashable, optional
            Index label recorded in the history frames for this observation. If
            omitted, one past the largest integer label recorded so far, or the
            number of observations recorded when that is larger, so that no
            label repeats.

        Returns
        -------
        sklearn.utils.Bunch
            With fields ``scores``, ``hotellings_t2``, ``spe``, ``spe_limit``,
            ``hotellings_t2_limit``, ``in_control``, ``updated`` and ``distance``.
        """
        check_is_fitted(self, "mx_")
        x0 = np.asarray(x_row, dtype=float).ravel()
        t, t2, spe = self._project(x0)
        spe_limit, in_control, updated = self._monitor(x0, t2, spe)
        if updated:
            self._recompute(self._ewma_update_x(x0))
        distance = self._record(t, t2, spe, updated, label)
        return Bunch(
            scores=t,
            hotellings_t2=t2,
            spe=spe,
            spe_limit=spe_limit,
            hotellings_t2_limit=self._t2_limit_0,
            in_control=in_control,
            updated=updated,
            distance=distance,
        )


# -----------------------------------------------------------------------------
# Adaptive PLS.
# -----------------------------------------------------------------------------


class AdaptivePLS(_AdaptiveModel, RegressorMixin, TransformerMixin, BaseEstimator):
    """Recursive, adaptive Projection to Latent Structures for on-line monitoring.

    The PLS analog of :class:`AdaptivePCA`, carrying both association matrices
    ``X'X`` and ``X'Y``. Initialize on a block of common-cause data with :meth:`fit`,
    then stream new observations through :meth:`update` / :meth:`partial_fit`. The
    weights, loadings and regression coefficients are recomputed from the kernels
    by the Dayal-MacGregor algorithm after each update.

    A response row may be omitted (``y_row=None``): the X-space model
    (centering / scaling, ``X'X``, the loadings and the score spread) still adapts, but
    the ``X'Y`` kernel and the regression part (the weights and the coefficients on
    scaled data) are held until a response arrives. This matches a
    soft-sensor whose reference laboratory value is available only occasionally,
    while the process tags stream continuously.

    Parameters
    ----------
    n_components : int
        Number of latent variables ``A``.
    forgetting_factor : float, default=0.02
        The kernel forgetting factor ``mu`` in ``[0, 1]`` (see :class:`AdaptivePCA`).
    gamma : float, default=0.1
        The injection weight in ``[0, 1]`` (see :class:`AdaptivePCA`).
    lambda_center, alpha_scale : float or array-like
        EWMA factors for the X-block centering / scaling vectors.
    lambda_center_y, alpha_scale_y : float or array-like
        EWMA factors for the Y-block centering / scaling vectors.
    update_when_out_of_control, adaptive_spe_limit, spe_limit_window, conf_level
        As documented on :class:`AdaptivePCA`.

    Attributes
    ----------
    x_weights_, x_loadings_, direct_weights_ : pd.DataFrame
        The current PLS weights ``W``, loadings ``P`` and direct weights ``R``.
    beta_coefficients_ : pd.DataFrame
        The current regression coefficients mapping raw X to raw Y.
    distance_ : pd.Series
        Per-update subspace overlap (on the weights ``W``) with the training model, in units
        of components (``n_components`` = identical, ``0`` = orthogonal): it falls as it drifts.
    center_shift_, scale_shift_ : pd.Series
        Preprocessing-drift diagnostics: X-center migration (training-SD units) and
        mean fractional scale change per observation.
    beta_shift_ : pd.Series
        Relative change of the scaled regression from the training data, per observation.
    injection_ratio_, kernel_update_norm_ : pd.Series
        Kernel-update magnitudes per observation (gamma-injection weight and
        relative change to ``X'X``).
    prediction_channels_ : pd.DataFrame
        Per-observation prediction split into ``static`` / ``preprocessing`` /
        ``kernel`` / ``adaptive`` channels (see :meth:`decompose_prediction`).
    scores_, hotellings_t2_, spe_, predictions_ : pd.DataFrame
        Per-observation history accumulated by :meth:`update`.
    """

    _ATTRIBUTE_RENAMES: typing.ClassVar[dict[str, str]] = {}

    if typing.TYPE_CHECKING:  # fitted state set in fit() / _recompute_from_kernels()
        _weights: np.ndarray
        _loadings: np.ndarray
        _direct: np.ndarray
        _y_loadings: np.ndarray
        _beta_scaled: np.ndarray
        _XtX_at_responses: np.ndarray
        my_: np.ndarray
        sy_: np.ndarray
        lambda_center_y_: np.ndarray
        alpha_scale_y_: np.ndarray
        n_targets_: int
        _feature_names: pd.Index
        _target_names: pd.Index
        _my0: np.ndarray
        _sy0: np.ndarray
        _beta0: np.ndarray
        _training_model: tuple[np.ndarray, ...]
        _norm_beta0: float
        _hist_static: list[np.ndarray]
        _hist_prep: list[np.ndarray]
        _hist_kern: list[np.ndarray]
        _hist_beta_shift: list[float]

    def __init__(  # noqa: PLR0913
        self,
        n_components: int,
        *,
        forgetting_factor: float = 0.02,
        gamma: float = 0.1,
        lambda_center: float | np.ndarray = 0.02,
        alpha_scale: float | np.ndarray = 0.01,
        lambda_center_y: float | np.ndarray = 0.02,
        alpha_scale_y: float | np.ndarray = 0.01,
        update_when_out_of_control: bool = False,
        adaptive_spe_limit: bool = True,
        spe_limit_window: int = 200,
        conf_level: float = 0.95,
    ):
        self.n_components = n_components
        self.forgetting_factor = forgetting_factor
        self.gamma = gamma
        self.lambda_center = lambda_center
        self.alpha_scale = alpha_scale
        self.lambda_center_y = lambda_center_y
        self.alpha_scale_y = alpha_scale_y
        self.update_when_out_of_control = update_when_out_of_control
        self.adaptive_spe_limit = adaptive_spe_limit
        self.spe_limit_window = spe_limit_window
        self.conf_level = conf_level

    def fit(self, X: DataMatrix, Y: DataMatrix) -> AdaptivePLS:  # noqa: PLR0915
        """Fit the adaptive PLS model's initial state from a block of common-cause data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training predictors.
        Y : array-like of shape (n_samples, n_targets)
            Training responses.

        Returns
        -------
        self : AdaptivePLS

        Raises
        ------
        NotEnoughVarianceError
            If every column of X is constant or has no observed value, as :meth:`PLS.fit` raises (#1144).
        """
        self._validate_params()
        check_at_least_one("n_components", self.n_components)  # before the data, as AdaptivePCA (#1149)
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        # np.asarray of a 1-D Series / array yields a single-column frame, so Y is
        # always 2-D here.
        Y_df = Y if isinstance(Y, pd.DataFrame) else pd.DataFrame(np.asarray(Y))
        refuse_empty_block(X_df, "X")
        refuse_empty_block(Y_df, "Y")
        check_response_block(Y_df, X_df.shape[0])
        N, K = X_df.shape
        M = Y_df.shape[1]
        A = components_to_fit(self.n_components, N, K)  # once: the PLS fitted below is asked for this many
        self.n_components_ = A
        self.n_features_in_ = K
        self.n_targets_ = M
        self.n_samples_ = N
        self._feature_names = X_df.columns
        self._target_names = Y_df.columns
        self._component_names = list(range(1, A + 1))

        if not 0.0 <= self.forgetting_factor <= 1.0:
            raise ValueError(f"forgetting_factor must lie in [0, 1]; got {self.forgetting_factor}.")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must lie in [0, 1]; got {self.gamma}.")
        self._check_spe_limit_window(A)
        self.lambda_center_ = self._as_vector(self.lambda_center, K, "lambda_center")
        self.alpha_scale_ = self._as_vector(self.alpha_scale, K, "alpha_scale")
        self.lambda_center_y_ = self._as_vector(self.lambda_center_y, M, "lambda_center_y")
        self.alpha_scale_y_ = self._as_vector(self.alpha_scale_y, M, "alpha_scale_y")

        # Initialize preprocessing and the batch model, matching PLS(scale=True), its default.
        self._x_scaler = MCUVScaler().fit(X_df)
        self._y_scaler = MCUVScaler().fit(Y_df)
        self.mx_ = self._x_scaler.center_.to_numpy().copy()
        self.sx_ = self._x_scaler.scale_.to_numpy().copy()
        self.my_ = self._y_scaler.center_.to_numpy().copy()
        self.sy_ = self._y_scaler.scale_.to_numpy().copy()
        # It refuses a block with no X'Y covariance, so _beta0 below is not 0.
        training_model = PLS(n_components=A).fit(X_df, Y_df)
        self._unobserved_columns = training_model._unobserved_columns  # which that fit names in a warning (#1098)

        # A missing cell is 0: at the center, it adds nothing to X'X or X'Y.
        Xs = np.nan_to_num(self._x_scaler.transform(X_df).to_numpy())
        Ys = np.nan_to_num(self._y_scaler.transform(Y_df).to_numpy())
        self.XtX0_ = Xs.T @ Xs
        self.XtY0_ = Xs.T @ Ys
        self.XtX_ = self.XtX0_.copy()
        self.XtY_ = self.XtY0_.copy()
        # Nuclear norm of X'X, its trace, used in the injection ratio and the
        # re-scale, as in AdaptivePCA. X'Y has no norm of its own: _recompute gives
        # it the injection weight and the re-scale of its X'X.
        self._norm_xx0 = float(np.trace(self.XtX0_))

        self._XtX_at_responses = self.XtX_
        self._recompute_from_kernels(align_to=None)
        self.weights0_ = self._weights.copy()

        # Frozen training snapshot for the adaptation diagnostics (prediction-channel
        # split and the beta-drift metric).
        self._mx0 = self.mx_.copy()
        self._sx0 = self.sx_.copy()
        self._my0 = self.my_.copy()
        self._sy0 = self.sy_.copy()
        self._beta0 = self._beta_scaled.copy()
        self._training_model = tuple(
            part.copy() for part in (self._direct, self._weights, self._loadings, self._y_loadings)
        )
        self._norm_beta0 = float(np.linalg.norm(self._beta0))

        self._start_limits(training_model.spe_.iloc[:, A - 1].to_numpy())
        self._hist_pred: list[np.ndarray] = []
        self._hist_static = []
        self._hist_prep = []
        self._hist_kern = []
        self._hist_beta_shift = []
        self._init_history()
        return self

    def _channel_split(self, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split the current model's prediction for one raw row into a static baseline and two channels.

        Returns ``(static, preprocessing, kernel)`` prediction vectors, each of length
        ``M``, whose sum is the adaptive prediction:

        - ``static``: the frozen training model's prediction (training centering/scaling
          and training regression);
        - ``preprocessing``: the extra correction from the *moved* centering /
          scaling vectors, holding the regression at its training value;
        - ``kernel``: the further correction from the *moved* subspace / regression
          (the kernels), on top of the updated preprocessing.

        The split is exact by a one-at-a-time swap and uses the current model
        state, so streamed on each observation it attributes the departure from
        the static model to the two mechanisms. Each of the three predictions scores
        the row as :meth:`predict` does, a row with missing values by single-component
        projection over its observed values, so the sum is the prediction.
        """
        xs_cur = self._scaled(x0)
        y_static = self._my0 + self._sy0 * _scaled_prediction(
            self._scaled(x0, self._mx0, self._sx0), self._training_model
        )
        y_prep = self.my_ + self.sy_ * _scaled_prediction(xs_cur, self._training_model)
        current = (self._direct, self._weights, self._loadings, self._y_loadings)
        y_full = self.my_ + self.sy_ * _scaled_prediction(xs_cur, current)
        return y_static, y_prep - y_static, y_full - y_prep

    def _recompute_from_kernels(self, align_to: np.ndarray | None) -> None:
        """Recompute W, P, R, C and beta from the current kernels; sign-align if asked.

        The regression part (W, R, C and beta) is read from X'Y and the X'X of the same observations.
        """
        W, P, R, C, score_ssq = _kernel_pls(self._XtX_at_responses, self.XtY_, self.n_components_)
        if self._XtX_at_responses is not self.XtX_:
            # Observations came without a response: the loadings and the score spread follow the X'X of them all
            cross = self.XtX_ @ R
            P = cross @ np.linalg.pinv(R.T @ cross)
            score_ssq = np.sum(R * cross, axis=0)
        if align_to is not None:
            signs = _sign_align(P, align_to)
            W, P, R, C = (part * signs for part in (W, P, R, C))  # pragma: no mutate - signs are +1, -1: / is *
        self._weights = W
        self._loadings = P
        self._direct = R
        self._y_loadings = C
        self._beta_scaled = R @ C.T  # (K, M) mapping scaled X to scaled Y
        self.explained_variance_ = score_ssq / (self.n_samples_ - 1)  # MCUVScaler refused fewer than 2 rows
        self._update_scaling_factor()

    # ---- current-parameter DataFrame views ---------------------------------

    @property
    def x_weights_(self) -> pd.DataFrame:
        """The current X-space weights ``W``."""
        return pd.DataFrame(self._weights, index=self._feature_names, columns=self._component_names)

    @property
    def x_loadings_(self) -> pd.DataFrame:
        """The current X-space loadings ``P``."""
        return pd.DataFrame(self._loadings, index=self._feature_names, columns=self._component_names)

    @property
    def direct_weights_(self) -> pd.DataFrame:
        """The current direct weights ``R`` such that ``T = X R``."""
        return pd.DataFrame(self._direct, index=self._feature_names, columns=self._component_names)

    @property
    def beta_coefficients_(self) -> pd.DataFrame:
        """The current regression coefficients mapping raw X to raw Y."""
        beta_raw = self._beta_scaled * (self.sy_[np.newaxis, :] / self.sx_[:, np.newaxis])
        return pd.DataFrame(beta_raw, index=self._feature_names, columns=self._target_names)

    def _project(self, x0: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Project one raw observation: its scores, Hotelling's T2, SPE and predicted response.

        Missing entries are handled by single-component projection along the weights.
        """
        t, spe = _scores_and_spe(self._scaled(x0), self._direct, self._weights, self._loadings)
        y_hat = (t @ self._y_loadings.T) * self.sy_ + self.my_
        return t, self._hotellings_t2(t), spe, y_hat

    def _distance(self) -> float:
        """Return the overlap of the current weights with the training ones, in components."""
        return _subspace_distance(self.weights0_, self._weights)

    def _recompute(self, x_scaled: np.ndarray, y_scaled: np.ndarray | None) -> None:
        """Update the kernels with one scaled observation and recompute the model.

        ``X'X`` takes every observation, and ``X'Y`` those with a response. With an ``X'X`` of other
        observations than its ``X'Y`` a regression is a poor one, so a second ``X'X``, of the
        observations with a response, stands beside ``X'Y`` from the first observation without one (#1971).
        """
        every_row_had_a_response = self._XtX_at_responses is self.XtX_
        rescale = self._update_kernel_xx(x_scaled)
        if y_scaled is not None:
            injection = self._last_injection  # the same for both X'X: it is the observation's own size
            if every_row_had_a_response:
                self._XtX_at_responses = self.XtX_
            else:
                self._XtX_at_responses, _, rescale = self._mixed_kernel_xx(self._XtX_at_responses, x_scaled)
            # X'Y takes the injection weight and the re-scale of its X'X, so both kernels weigh every
            # observation alike and neither moves the coefficients. X'Y was held at its own training norm: that
            # scaled the regression by the chance size of the last covariance, and kept a changed gain out (#1971).
            kept = (1.0 - self.forgetting_factor) * self.XtY_
            update = self._new_row_weight() * np.outer(x_scaled, y_scaled)
            self.XtY_ = (kept + update + injection * self.XtY0_) * rescale
        self._recompute_from_kernels(align_to=self._loadings)

    def update(self, x_row: np.ndarray, y_row: np.ndarray | None = None, *, label: object = None) -> Bunch:
        """Process one new observation and, if warranted, update the model.

        Parameters
        ----------
        x_row : array-like of shape (n_features,)
            The new raw observation.
        y_row : array-like of shape (n_targets,), optional
            The matching response, if available. When omitted, the X-space model
            still adapts but the regression part is held.
        label : hashable, optional
            Index label recorded in the history frames, numbered as in
            :meth:`AdaptivePCA.update` if omitted.

        Returns
        -------
        sklearn.utils.Bunch
            With fields ``scores``, ``prediction``, ``hotellings_t2``, ``spe``,
            ``spe_limit``, ``hotellings_t2_limit``, ``in_control``, ``updated``
            and ``distance``.
        """
        check_is_fitted(self, "mx_")
        x0 = np.asarray(x_row, dtype=float).ravel()
        t, t2, spe, y_hat = self._project(x0)
        # Attribution of this (deployed) prediction to the two adaptation channels,
        # using the state before the update, as y_hat does.
        static_ch, prep_ch, kernel_ch = self._channel_split(x0)
        spe_limit, in_control, updated = self._monitor(x0, t2, spe)
        if updated:
            x_scaled = self._ewma_update_x(x0)
            y_scaled = None
            if y_row is not None:
                y0 = np.asarray(y_row, dtype=float).ravel()
                if not np.isnan(y0).any():
                    self.my_, self.sy_ = _ewma_step(self.my_, self.sy_, y0, self.lambda_center_y_, self.alpha_scale_y_)
                    y_scaled = (y0 - self.my_) / self.sy_  # with the moved vectors, as for X
            self._recompute(x_scaled, y_scaled)

        distance = self._record(t, t2, spe, updated, label)
        self._hist_pred.append(y_hat)
        self._hist_static.append(static_ch)
        self._hist_prep.append(prep_ch)
        self._hist_kern.append(kernel_ch)
        self._hist_beta_shift.append(float(np.linalg.norm(self._beta_scaled - self._beta0)) / self._norm_beta0)
        return Bunch(
            scores=t,
            prediction=y_hat,
            hotellings_t2=t2,
            spe=spe,
            spe_limit=spe_limit,
            hotellings_t2_limit=self._t2_limit_0,
            in_control=in_control,
            updated=updated,
            distance=distance,
        )

    @property
    def predictions_(self) -> pd.DataFrame:
        """Per-observation response predictions accumulated by :meth:`update`."""
        data = np.array(self._hist_pred, dtype=float).reshape(-1, self.n_targets_)
        return pd.DataFrame(data, index=self._hist_index, columns=self._target_names)

    def _channels_frame(
        self,
        static: typing.Any,  # noqa: ANN401
        prep: typing.Any,  # noqa: ANN401
        kern: typing.Any,  # noqa: ANN401
        index: typing.Any,  # noqa: ANN401
    ) -> pd.DataFrame:
        """Assemble a static / preprocessing / kernel / adaptive channel DataFrame.

        For a single response the columns are ``static``, ``preprocessing``,
        ``kernel`` and ``adaptive`` (their sum). For several responses the columns
        are a two-level ``(target, channel)`` index.
        """
        shape = (len(index), self.n_targets_)
        parts = {"static": np.reshape(static, shape), "preprocessing": np.reshape(prep, shape)}
        parts["kernel"] = np.reshape(kern, shape)
        parts["adaptive"] = parts["static"] + parts["preprocessing"] + parts["kernel"]
        if self.n_targets_ == 1:
            return pd.DataFrame({channel: values[:, 0] for channel, values in parts.items()}, index=index)
        data = {
            (name, channel): values[:, j]
            for j, name in enumerate(self._target_names)
            for channel, values in parts.items()
        }
        frame = pd.DataFrame(data, index=index)
        frame.columns = pd.MultiIndex.from_tuples(list(data), names=["target", "channel"])
        return frame

    def _channels_to_plot(self) -> pd.DataFrame | None:
        """Return the channels of a single response, and the regression change, once there is a history."""
        if self._hist_static and self.n_targets_ == 1:
            return self.prediction_channels_.assign(regression=self._hist_beta_shift)
        return None

    @property
    def beta_shift_(self) -> pd.Series:
        """Per-observation relative change of the scaled regression from the training data.

        ``||beta_i - beta_0|| / ||beta_0||`` on the scaled-space coefficients: the
        *kernel* channel's effect on the regression, complementary to the
        subspace-only :attr:`distance_`.
        """
        return pd.Series(self._hist_beta_shift, index=self._hist_index, name="Regression change (relative)")

    @property
    def prediction_channels_(self) -> pd.DataFrame:
        """Per-observation prediction split into static, preprocessing and kernel channels.

        Streamed by :meth:`update` (using each observation's deployed state), the
        columns attribute the prediction's departure from the frozen training model to
        the moving centering / scaling (``preprocessing``) and the moving subspace
        / regression (``kernel``); ``adaptive = static + preprocessing + kernel``.
        """
        return self._channels_frame(self._hist_static, self._hist_prep, self._hist_kern, self._hist_index)

    def decompose_prediction(self, X: DataMatrix) -> pd.DataFrame:
        """Split the *current* model's prediction for each row of ``X`` into channels.

        A snapshot version of :attr:`prediction_channels_` for arbitrary rows: it
        uses the model's current state, and returns the static (training) prediction
        plus the preprocessing and kernel corrections that carry it to the
        adaptive prediction.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to decompose (no model update is performed).

        Returns
        -------
        pd.DataFrame
            Columns ``static``, ``preprocessing``, ``kernel``, ``adaptive`` for a
            single response, or a ``(target, channel)`` column MultiIndex for
            several responses.
        """
        check_is_fitted(self, "mx_")
        labels, rows = _as_rows(X)
        split = np.reshape([self._channel_split(row) for row in rows], (len(labels), 3, self.n_targets_))
        return self._channels_frame(split[:, 0], split[:, 1], split[:, 2], labels)

    def predict(self, X: DataMatrix) -> pd.DataFrame:
        """Predict the response with the *current* model (no update)."""
        check_is_fitted(self, "mx_")
        labels, rows = _as_rows(X)
        predictions = np.reshape([self._project(row)[3] for row in rows], (len(labels), self.n_targets_))
        return pd.DataFrame(predictions, index=labels, columns=self._target_names)
