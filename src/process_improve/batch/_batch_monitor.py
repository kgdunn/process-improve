# (c) Kevin Dunn. MIT License. Based on own private work over the years.
"""Online (real-time) monitoring of batches against a fitted batch model.

Implements the Nomikos-MacGregor online monitoring scheme: build a batchwise
model from good (common-cause) batches, then track a new batch in real time
by projecting the partially-observed trajectories at each time sample (via
:meth:`process_improve.batch.BatchPCA.predict_online_trace` or
:meth:`process_improve.batch.BatchPLS.predict_online_trace`) and comparing the
resulting Hotelling's T2 and SPE against per-sample control limits. The
limits are learned from the same projection applied to the reference batches,
so the statistic at each sample is compared against the reference-batch spread
at that same point in the batch evolution: the score estimates early in a batch
are noisier than the estimates near its end, and the T2 at each sample uses the
covariance of the reference batches' score estimates at that sample. Nomikos and
MacGregor set the limits of their score charts from that spread and note that
the T2 chart needs the time-varying covariance as well; Garcia-Munoz, Kourti and
MacGregor compute it, which is what this module does.

See Nomikos and MacGregor, "Multivariate SPC Charts for Monitoring Batch
Processes", Technometrics, 37, 41-59, 1995, and Garcia-Munoz, Kourti and
MacGregor, "Model predictive monitoring for batch processes", Industrial and
Engineering Chemistry Research, 43, 5929-5941, 2004.
"""

from __future__ import annotations

import numbers
import operator
import typing
import warnings

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils import Bunch
from sklearn.utils.validation import check_is_fitted

from ..multivariate._common import components_with_spread, user_stacklevel
from ..multivariate._diagnostics import t2_precision
from ..multivariate._limits import JudgedRows, hotellings_t2_limit, spe_as_new_rows, spe_calculation
from .data_input import _without_batch_id

if typing.TYPE_CHECKING:
    import pandas as pd

    from ._batch_pca import BatchPCA
    from ._batch_pls import BatchPLS

SPE_STATISTICS = ("cumulative", "instantaneous")


class BatchMonitor(BaseEstimator):
    """Per-sample (online) control limits for a fitted :class:`BatchPCA` or :class:`BatchPLS` model.

    Builds a Hotelling's T2 and an SPE control limit at every time sample by
    passing each reference batch through the model's missing-data score
    estimate at that sample and summarizing the reference-batch spread. A new
    batch can then be tracked in real time: at each sample its projected T2
    and SPE are compared against the limit for that sample, flagging abnormal
    behavior while the batch is still running.

    The T2 at sample ``k`` is ``t_k' S_k^-1 t_k`` with ``S_k`` the scatter of
    the reference batches' score estimates at that sample about zero, the
    center of the training scores (so the reference batches' mean T2 is
    ``A (N - 1) / N`` at every sample), and its limit is the F-distribution
    limit for the number of reference batches and components. The reference
    batches are normally the batches the model was fitted on, as in Nomikos
    and MacGregor; a different reference set is centered on the model's
    training batches, not on itself. The SPE is either the length of the residual over every cell
    observed so far (``"cumulative"``) or over the newest sample only
    (``"instantaneous"``, the per-interval SPE of Nomikos and MacGregor,
    which reacts in the sample a fault begins); its limit at each sample is
    the moment-matched chi-squared limit on the reference batches' values at
    that sample, or pooled over a window of neighboring samples
    (``spe_window``). Until 3.0 that SPE limit is by default the limit of the
    reference batches: when the model was fitted to them, a new batch in control
    exceeds it more often than the level says, at 23% of its samples for a 95%
    limit from 30 simulated batches of 60 cells and two components. Pass
    ``spe_judged_rows="new"`` for the limit for new batches, which is exceeded at
    8% of them. At a 99% limit, with 100 cells, the two are 13% and 3%.

    Parameters
    ----------
    model : BatchPCA or BatchPLS
        A fitted batch model, ideally built from good (common-cause) batches
        only.
    conf_level : float, default=0.99
        Confidence level for the control limits.
    method : {"tsr", "scp", "pmp"}, default="tsr"
        The missing-data score estimator used for every projection, passed to
        the model's ``predict_online_trace``. The limits and the monitored
        traces always use the same estimator, so the statistic at each sample
        is compared against the reference-batch spread computed the same way.
    spe_statistic : {"cumulative", "instantaneous"}, default="cumulative"
        Which SPE to chart and to build limits for (see above).
    spe_window : int, default=0
        Half-width of the window of neighboring samples whose reference SPE
        values are pooled with those of sample ``k`` before its limit is
        fitted: ``0`` fits each limit to the reference values of that sample
        alone, ``2`` to the values of samples ``k - 2`` to ``k + 2`` (fewer at
        the two ends of the batch). Pooling steadies the limits when few
        reference batches are available, at the cost of blurring a limit
        across samples where the reference SPE changes level. The mean trace
        ``spe_mean_over_time_`` is never pooled.
    ridge : float, default=0.0
        Regularization for the ``"tsr"`` / ``"pmp"`` estimators, passed to
        ``predict_online_trace``.
    spe_judged_rows : {"fitted", "new"} or None, default=None
        Which batches the SPE limit judges. ``None`` gives the ``"fitted"`` limit
        until 3.0 and the ``"new"`` one from 3.0; until then ``fit`` warns with a
        :class:`FutureWarning`, and either value silences it.
        ``"fitted"``: the reference batches
        themselves. ``"new"``: batches that the model was not fitted to, when the
        reference batches are those it was fitted to. The limit is then fitted to
        ``SPE / (1 - h)``, with ``h = 1/N + T2/(N - 1)`` the leverage of a
        reference batch at that sample, as for ``judged_rows="new"`` of
        :func:`process_improve.multivariate.methods.spe_limit`. With few batches
        it is still low (see above). With ``A + 1`` reference batches no residual
        says what that of a new batch is, and the limit is ``inf``. The model is
        new to a reference set it was not fitted to, so ``"fitted"`` is the limit
        for new batches there. The T2 limit is the one for new batches either way.

    Attributes (after fitting)
    --------------------------
    spe_limit_over_time_ : np.ndarray of shape (n_timesteps,)
        The SPE limit at each sample.
    t2_limit_over_time_ : np.ndarray of shape (n_timesteps,)
        The T2 limit at each sample (the same value at every sample, since
        the T2 is standardized by the per-sample score covariance).
    spe_mean_over_time_, t2_mean_over_time_ : np.ndarray of shape (n_timesteps,)
        The mean reference-batch statistic at each sample.
    score_covariance_over_time_ : np.ndarray of shape (n_timesteps, n_components, n_components)
        The scatter matrix (about zero, divided by ``N - 1``) of the reference
        batches' score estimates at each sample.
    n_reference_batches_ : int
        Number of reference batches the limits were built from.
    n_timesteps_ : int
        Number of time samples in an aligned batch.
    """

    _parameter_constraints: typing.ClassVar = {
        "model": [BaseEstimator],
        "conf_level": [numbers.Real],
        "method": [str],
        "spe_statistic": [str],
        "spe_window": [numbers.Integral],
        "ridge": [numbers.Real],
        "spe_judged_rows": [str, None],
    }

    def __init__(
        self,
        model: BatchPCA | BatchPLS,
        *,
        conf_level: float = 0.99,
        method: str = "tsr",
        spe_statistic: str = "cumulative",
        spe_window: int = 0,
        ridge: float = 0.0,
        spe_judged_rows: JudgedRows | None = None,
    ) -> None:
        self.model = model
        self.conf_level = conf_level
        self.method = method
        self.spe_statistic = spe_statistic
        self.spe_window = spe_window
        self.ridge = ridge
        self.spe_judged_rows = spe_judged_rows

    def _spe_judged_rows(self) -> JudgedRows:
        """Return the batches the SPE limits judge, with a notice when ``None`` leaves that to the default."""
        if self.spe_judged_rows is None:
            warnings.warn(
                "BatchMonitor: spe_judged_rows=None gives the SPE limits for the reference batches until 3.0, and "
                "from 3.0 those for new batches, as announced in 2.11.0. A new batch in control exceeds the limits "
                'for the reference batches more often than conf_level says. Pass spe_judged_rows="new" when the model '
                'was fitted to the reference batches, or "fitted" when it was not; either silences this warning.',
                FutureWarning,
                stacklevel=user_stacklevel(),
            )
            return "fitted"
        if self.spe_judged_rows not in ("fitted", "new"):
            raise ValueError(f'spe_judged_rows must be "fitted", "new" or None; got {self.spe_judged_rows!r}.')
        return self.spe_judged_rows

    def _trace_for_batch(self, batch: pd.DataFrame, initial_conditions: pd.Series | pd.DataFrame | None) -> Bunch:
        """Return the model's online trace (scores, T2, SPE, ...) over every time sample for one batch."""
        return self.model.predict_online_trace(
            batch, initial_conditions=initial_conditions, method=self.method, ridge=self.ridge
        )

    def _spe_from_trace(self, trace: Bunch) -> np.ndarray:
        """Return the SPE trace selected by ``spe_statistic``."""
        return np.asarray(trace.spe_instantaneous if self.spe_statistic == "instantaneous" else trace.spe, dtype=float)

    def _t2_from_scores(self, scores: np.ndarray) -> np.ndarray:
        """T2 at each sample from the score estimates, using that sample's reference covariance."""
        return np.einsum("ka,kab,kb->k", scores, self._score_precision_over_time, scores)

    def fit(
        self,
        good_batches: dict[typing.Hashable, pd.DataFrame],
        y: object = None,  # noqa: ARG002
        *,
        initial_conditions: pd.DataFrame | None = None,
    ) -> BatchMonitor:
        """Learn the per-sample control limits from reference batches.

        Parameters
        ----------
        good_batches : dict[Hashable, pd.DataFrame]
            Standard batch-data dictionary of aligned good (common-cause)
            batches, the same tags and length as the model's training data.
        y : ignored
            Present for sklearn Pipeline compatibility.
        initial_conditions : pd.DataFrame, optional
            The Z block for the good batches; required if (and only if) the
            model was fitted with one.

        Returns
        -------
        self : BatchMonitor
        """
        self._validate_params()
        if self.spe_statistic not in SPE_STATISTICS:
            raise ValueError(f"spe_statistic must be one of {SPE_STATISTICS}; got {self.spe_statistic!r}.")
        judged_rows = self._spe_judged_rows()
        window = operator.index(self.spe_window)
        if window < 0:
            raise ValueError(f"spe_window must be a non-negative integer; got {self.spe_window!r}.")
        check_is_fitted(self.model, "loadings_")
        n_timesteps = int(self.model.n_timesteps_)
        n_components = int(self.model.loadings_.shape[1])  # the fitted width, also when n_components=None
        good_batches = _without_batch_id(good_batches)  # by name, as the initial conditions are indexed
        batch_ids = list(good_batches)
        n_reference = len(batch_ids)
        if n_reference <= n_components:
            raise ValueError(
                f"At least n_components + 1 = {n_components + 1} reference batches are needed to build "
                f"limits; got {n_reference}."
            )

        scores = np.empty((n_reference, n_timesteps, n_components))
        spe_matrix = np.empty((n_reference, n_timesteps))
        for row, batch_id in enumerate(batch_ids):
            z = None if initial_conditions is None else initial_conditions.loc[[batch_id]]
            trace = self._trace_for_batch(good_batches[batch_id], z)
            scores[row] = trace.scores.to_numpy(dtype=float)
            spe_matrix[row] = self._spe_from_trace(trace)

        # The score estimates early in a batch are shrunk and noisy compared
        # with those near its end, so T2 is standardized sample by sample. The
        # scatter is taken about zero, the center of the training scores, so
        # the quadratic form and its normalization agree.
        # A component with no spread in the fit adds 0 to T2, as in every other T2 (#1124), so only
        # the components with spread must span their dimensions at each sample.
        score_sd = np.sqrt(np.asarray(self.model.explained_variance_, dtype=float))
        spread = components_with_spread(score_sd)
        covariance = np.empty((n_timesteps, n_components, n_components))
        precision = np.empty_like(covariance)
        for k in range(n_timesteps):
            at_k = scores[:, k, :]
            covariance[k] = at_k.T @ at_k / (n_reference - 1)
            if np.linalg.matrix_rank(covariance[k][np.ix_(spread, spread)]) < spread.sum():
                raise ValueError(
                    f"The reference batches' score estimates after {k + 1} sample(s) span fewer than "
                    f"{spread.sum()} dimensions, so no T2 limit can be formed there: fewer cells than components "
                    "are observed. Use fewer components, add initial conditions, or pass a ridge."
                )
            precision[k] = t2_precision(covariance[k], score_sd, what=f"reference score scatter at sample {k + 1}")
        self._score_precision_over_time = precision
        t2_matrix = np.stack([self._t2_from_scores(scores[row]) for row in range(n_reference)])

        reference_spe = spe_matrix
        if judged_rows == "new":
            # The T2 of a batch's score estimates at a sample gives its leverage on the fit to the cells seen so far.
            reference_spe = np.column_stack(
                [spe_as_new_rows(spe_matrix[:, k], t2_matrix[:, k]) for k in range(n_timesteps)]
            )

        # Each limit is fitted to the reference values of that sample, pooled with those of its
        # ``window`` neighbors on either side when asked; the pool is shorter at the two ends.
        spe_limits = np.array(
            [
                spe_calculation(
                    reference_spe[:, max(0, k - window) : k + window + 1].ravel(), conf_level=self.conf_level
                )
                for k in range(n_timesteps)
            ]
        )
        if judged_rows == "new":
            # With A + 1 batches each has a component to itself: no residual says what a new batch's is.
            spe_limits[np.isnan(spe_limits)] = np.inf
        # A monitored batch is a new row to the reference batches the limits come from (#978).
        t2_limit = hotellings_t2_limit(
            conf_level=self.conf_level, n_components=n_components, n_rows=n_reference, judged_rows="new"
        )

        self.spe_limit_over_time_ = spe_limits
        self.t2_limit_over_time_ = np.full(n_timesteps, t2_limit)
        self.spe_mean_over_time_ = spe_matrix.mean(axis=0)
        self.t2_mean_over_time_ = t2_matrix.mean(axis=0)
        self.score_covariance_over_time_ = covariance
        self.n_reference_batches_ = n_reference
        self.n_timesteps_ = n_timesteps
        return self

    def monitor(
        self,
        batch: pd.DataFrame,
        upto_k: int | None = None,
        *,
        initial_conditions: pd.Series | pd.DataFrame | None = None,
    ) -> Bunch:
        """Track a batch in real time against the per-sample limits.

        This replays a complete, aligned batch and reports the statistics up
        to ``upto_k``, which is how limits are checked on historical batches.
        The statistics after ``k`` samples use the first ``k`` only. So for a
        batch that is still running, fill the samples to come with any finite
        values, such as its last row repeated, and pass the number of samples
        observed as ``upto_k``.

        The T2 of the model's ``predict_online`` is not comparable with
        ``t2_limit_over_time_``: it scales the scores by their spread at the
        end of the batch, and early in a batch it is usually the smaller. The
        T2 that limit judges is ``t' S^-1 t``, with ``t`` the ``scores`` that
        ``predict_online`` returns after ``k`` samples, for this monitor's
        ``method`` and ``ridge``, and ``S`` the matrix
        ``score_covariance_over_time_[k - 1]``. The SPE is the same by either
        route.

        Parameters
        ----------
        batch : pd.DataFrame
            A single complete, aligned batch to monitor (the training tags as
            columns).
        upto_k : int, optional
            Report only up to this time sample (simulating a still-running
            batch). Defaults to the full batch length.
        initial_conditions : pd.Series or pd.DataFrame, optional
            The Z block for this batch; required if the model was fitted with
            one.

        Returns
        -------
        result : sklearn.utils.Bunch
            With keys ``time`` (1-based number of samples observed; the
            newest of them is the ``k = time - 1`` of
            :func:`~process_improve.batch.contribution_at_time_plot`),
            ``scores`` (DataFrame, the score estimates at each sample),
            ``hotellings_t2`` and ``spe`` (the batch's statistic traces),
            ``t2_limit`` and ``spe_limit`` (the limits over the same samples),
            and ``t2_alarm`` / ``spe_alarm`` (boolean arrays where the
            statistic exceeds its limit).
        """
        check_is_fitted(self, "spe_limit_over_time_")
        end = self.n_timesteps_ if upto_k is None else operator.index(upto_k)
        if not 1 <= end <= self.n_timesteps_:
            raise ValueError(f"upto_k must lie in [1, {self.n_timesteps_}]; got {upto_k}.")

        trace = self._trace_for_batch(batch, initial_conditions)
        scores = trace.scores.to_numpy(dtype=float)
        t2 = self._t2_from_scores(scores)[:end]
        spe = self._spe_from_trace(trace)[:end]
        t2_limit = self.t2_limit_over_time_[:end]
        spe_limit = self.spe_limit_over_time_[:end]
        return Bunch(
            time=np.arange(1, end + 1),
            scores=trace.scores.iloc[:end],
            hotellings_t2=t2,
            spe=spe,
            t2_limit=t2_limit,
            spe_limit=spe_limit,
            t2_alarm=t2 > t2_limit,
            spe_alarm=spe > spe_limit,
        )
