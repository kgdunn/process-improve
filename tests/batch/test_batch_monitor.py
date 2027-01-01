"""Tests for online (Nomikos-MacGregor) batch monitoring."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from process_improve.batch._batch_monitor import BatchMonitor
from process_improve.batch._batch_pca import BatchPCA
from process_improve.batch._batch_pls import BatchPLS
from process_improve.batch.datasets import load_nylon
from process_improve.batch.preprocessing import resample_to_reference


@pytest.fixture
def aligned_nylon() -> dict:
    """Nylon batches resampled to a common length."""
    batches = load_nylon()
    tags = list(next(iter(batches.values())).columns)
    return resample_to_reference(batches, columns_to_align=tags, reference_batch=1)


@pytest.fixture
def good_model_and_monitor(aligned_nylon: dict) -> tuple[BatchPCA, BatchMonitor, dict]:
    """Build a BatchPCA + fitted BatchMonitor from a good subset of nylon."""
    good = {k: v for k, v in aligned_nylon.items() if 1 <= k <= 36}
    model = BatchPCA(n_components=3).fit(good)
    monitor = BatchMonitor(model, conf_level=0.99).fit(good)
    return model, monitor, good


def test_predict_online_matches_diagnose_when_complete(aligned_nylon: dict) -> None:
    """At full observation the PMP projection equals the offline diagnosis."""
    model = BatchPCA(n_components=3).fit(aligned_nylon)
    batch = aligned_nylon[48]
    online = model.predict_online(batch, upto_k=model.n_timesteps_)
    offline = model.diagnose({48: batch})
    np.testing.assert_allclose(online.scores.to_numpy(), offline.scores.iloc[0].to_numpy(), atol=1e-6)
    assert np.isclose(online.hotellings_t2, offline.cumulative_hotellings_t2.iloc[0, -1], atol=1e-6)
    assert np.isclose(online.spe, offline.spe.iloc[0], atol=1e-6)


def test_predict_online_bad_upto_k(aligned_nylon: dict) -> None:
    """upto_k outside the valid range is rejected."""
    model = BatchPCA(n_components=2).fit(aligned_nylon)
    with pytest.raises(ValueError, match="upto_k"):
        model.predict_online(aligned_nylon[1], upto_k=0)
    with pytest.raises(ValueError, match="upto_k"):
        model.predict_online(aligned_nylon[1], upto_k=model.n_timesteps_ + 1)


def test_monitor_limits_shapes(good_model_and_monitor: tuple) -> None:
    """The fitted limits span every time sample."""
    _, monitor, _ = good_model_and_monitor
    assert monitor.spe_limit_over_time_.shape == (monitor.n_timesteps_,)
    assert monitor.t2_limit_over_time_.shape == (monitor.n_timesteps_,)
    assert np.all(monitor.spe_limit_over_time_ > 0)


def test_good_batch_stays_mostly_in_limit(good_model_and_monitor: tuple) -> None:
    """A good training batch rarely breaches its own control limits."""
    _, monitor, good = good_model_and_monitor
    result = monitor.monitor(good[20])
    assert result.spe.shape == (monitor.n_timesteps_,)
    # good batches define the 99% limit, so alarms should be rare
    assert result.spe_alarm.mean() < 0.1


def test_injected_fault_breaches_spe(good_model_and_monitor: tuple, aligned_nylon: dict) -> None:
    """A large sustained fault in a batch trips the SPE limit in that window."""
    _, monitor, _ = good_model_and_monitor
    faulty = aligned_nylon[10].copy()
    tag = faulty.columns[7]
    window = slice(60, 80)
    faulty.iloc[window, faulty.columns.get_loc(tag)] += 5.0 * faulty[tag].std()
    result = monitor.monitor(faulty)
    # the fault window (1-based samples 61..80) should raise SPE alarms
    fault_mask = (result.time >= 61) & (result.time <= 80)
    assert result.spe_alarm[fault_mask].any()


def test_monitor_upto_k_truncates(good_model_and_monitor: tuple) -> None:
    """upto_k truncates the returned traces to that many samples."""
    _, monitor, good = good_model_and_monitor
    result = monitor.monitor(good[20], upto_k=50)
    assert len(result.time) == 50
    assert len(result.spe) == 50
    assert result.time[-1] == 50


def test_monitor_bad_upto_k(good_model_and_monitor: tuple) -> None:
    """An out-of-range upto_k for monitor is rejected."""
    _, monitor, good = good_model_and_monitor
    with pytest.raises(ValueError, match="upto_k"):
        monitor.monitor(good[20], upto_k=monitor.n_timesteps_ + 5)


def test_monitor_with_initial_conditions(aligned_nylon: dict) -> None:
    """Monitoring threads an initial-conditions block through end to end."""
    good = {k: v for k, v in aligned_nylon.items() if 1 <= k <= 20}
    z = pd.DataFrame({"charge": [float(k) for k in good]}, index=list(good.keys()))
    model = BatchPCA(n_components=2).fit(good, initial_conditions=z)
    monitor = BatchMonitor(model, conf_level=0.95).fit(good, initial_conditions=z)
    z_one = pd.Series({"charge": 5.0})
    result = monitor.monitor(good[5], initial_conditions=z_one)
    assert len(result.spe) == monitor.n_timesteps_


def test_t2_limit_needs_as_many_observed_cells_as_components() -> None:
    """One tag observed once cannot spread two score estimates over two dimensions, so no T2 limit exists there.

    A ridge lets the projection itself run; the per-sample covariance check is what refuses.
    """
    rng = np.random.default_rng(0)
    one_tag = {i: pd.DataFrame({"a": rng.normal(size=8).cumsum()}) for i in range(1, 13)}
    model = BatchPCA(n_components=2).fit(one_tag)
    with pytest.raises(ValueError, match=r"after 1 sample\(s\) span fewer than 2 dimensions"):
        BatchMonitor(model, ridge=0.1).fit(one_tag)


def test_predict_online_rejects_unexpected_initial_conditions(aligned_nylon: dict) -> None:
    """Passing a Z block to a model fitted without one is rejected."""
    model = BatchPCA(n_components=2).fit({k: v for k, v in aligned_nylon.items() if k <= 10})
    with pytest.raises(ValueError, match="without initial conditions"):
        model.predict_online(aligned_nylon[1], upto_k=10, initial_conditions=pd.Series({"charge": 1.0}))


def test_reference_t2_averages_a_times_n_minus_one_over_n(good_model_and_monitor: tuple) -> None:
    """The mean T2 of the reference batches is A(N-1)/N at every sample.

    The T2 at sample k is t_k' S_k^-1 t_k with S_k the reference batches'
    score covariance at that sample. Summing over the N reference batches
    gives the trace of S_k^-1 S_k scaled by N - 1, so the mean is
    A(N-1)/N, whatever the batch data. A departure from this value would
    mean the covariance and the scores it standardizes are out of step.
    """
    model, monitor, good = good_model_and_monitor
    n_components, n_reference = model.n_components, len(good)
    assert monitor.n_reference_batches_ == n_reference
    expected = n_components * (n_reference - 1) / n_reference
    np.testing.assert_allclose(monitor.t2_mean_over_time_, expected, rtol=1e-9)
    assert np.unique(monitor.t2_limit_over_time_).size == 1
    assert monitor.score_covariance_over_time_.shape == (monitor.n_timesteps_, n_components, n_components)


def test_spe_window_pools_neighbouring_samples(good_model_and_monitor: tuple) -> None:
    """``spe_window`` pools the reference SPE of neighboring samples before each limit is fitted.

    A window of 0 is the per-sample fit; a window that spans the whole batch
    pools every reference value into one limit; a window of 1 at an interior
    sample fits the limit to the three samples' values, which is checked
    against the reference traces directly. The mean trace is never pooled.
    """
    from process_improve.multivariate._limits import spe_calculation

    model, monitor, good = good_model_and_monitor
    same = BatchMonitor(model, conf_level=0.99, spe_window=0).fit(good)
    np.testing.assert_allclose(same.spe_limit_over_time_, monitor.spe_limit_over_time_)

    everything = BatchMonitor(model, conf_level=0.99, spe_window=monitor.n_timesteps_).fit(good)
    assert np.unique(everything.spe_limit_over_time_.round(9)).size == 1
    np.testing.assert_allclose(everything.spe_mean_over_time_, monitor.spe_mean_over_time_)

    one = BatchMonitor(model, conf_level=0.99, spe_window=1).fit(good)
    reference_spe = np.stack(
        [np.asarray(model.predict_online_trace(batch).spe, dtype=float) for batch in good.values()]
    )
    k = monitor.n_timesteps_ // 2
    expected = spe_calculation(reference_spe[:, k - 1 : k + 2].ravel(), conf_level=0.99)
    assert one.spe_limit_over_time_[k] == pytest.approx(expected, rel=1e-12)
    assert one.spe_limit_over_time_[0] == pytest.approx(
        spe_calculation(reference_spe[:, :2].ravel(), conf_level=0.99), rel=1e-12
    )

    with pytest.raises(ValueError, match="spe_window"):
        BatchMonitor(model, conf_level=0.99, spe_window=-1).fit(good)


# ---------------------------------------------------------------------------
# A batch that is still running, and the SPE limit for new batches (#1971)
# ---------------------------------------------------------------------------


def _simulated_batches(
    rng: np.random.Generator, n_batches: int, shapes: np.ndarray, noise: float = 0.8
) -> dict[int, pd.DataFrame]:
    """Return batches in control: two random amounts of the trajectory ``shapes`` (2 x samples x tags), plus noise."""
    amounts = rng.normal(size=(n_batches, 2)) * [1.5, 1.0]
    cells = np.einsum("ba,akj->bkj", amounts, shapes) + noise * rng.normal(size=(n_batches, *shapes.shape[1:]))
    return dict(enumerate(pd.DataFrame(batch, columns=list("abcd")[: shapes.shape[2]]) for batch in cells))


@pytest.fixture(scope="module")
def simulated() -> tuple[dict[int, pd.DataFrame], BatchPCA, BatchPLS]:
    """Return 14 batches of 6 samples and 3 tags, and a two-component model of each kind fitted to them."""
    rng = np.random.default_rng(10)
    batches = _simulated_batches(rng, 14, rng.normal(size=(2, 6, 3)))
    quality = pd.DataFrame({"q": [batch.iloc[-1].sum() for batch in batches.values()]}, index=list(batches))
    return batches, BatchPCA(n_components=2).fit(batches), BatchPLS(n_components=2).fit(batches, quality)


def _spe_limit_by_hand(spe: np.ndarray, level: float) -> float:
    """Return the root of the chi-square quantile matched to the mean and the variance of the squared SPE."""
    mean, variance = np.mean(spe**2), np.var(spe**2, ddof=1)
    return float(np.sqrt(chi2.ppf(level, 2 * mean**2 / variance) * variance / (2 * mean)))


@pytest.mark.parametrize("kind", ["pca", "pls"])
def test_a_running_batch_is_tracked_by_either_documented_route(simulated: tuple, kind: str) -> None:
    """The first samples padded, or the scores of ``predict_online`` with that sample's covariance, give the same T2.

    The T2 of ``predict_online`` itself is on the scale of the end of the batch, and was documented as the one
    to compare with the limits (BAT-10).
    """
    batches, pca, pls = simulated
    model = pca if kind == "pca" else pls
    monitor = BatchMonitor(model).fit(batches)
    replayed = monitor.monitor(batches[5])
    apart = []
    for k in range(1, 7):
        running = batches[5].iloc[:k].reindex(range(6)).ffill()
        padded = monitor.monitor(running, upto_k=k)
        np.testing.assert_allclose(padded.hotellings_t2, replayed.hotellings_t2[:k], rtol=1e-9)
        np.testing.assert_allclose(padded.spe, replayed.spe[:k], rtol=1e-9)

        online = model.predict_online(running, k)
        t = online.scores.to_numpy()
        by_hand = t @ np.linalg.solve(monitor.score_covariance_over_time_[k - 1], t)
        assert by_hand == pytest.approx(replayed.hotellings_t2[k - 1], rel=1e-9)
        assert online.spe == pytest.approx(replayed.spe[k - 1], rel=1e-9)
        apart.append(replayed.hotellings_t2[k - 1] / online.hotellings_t2)
    assert apart[0] > 1.05
    assert apart[-1] == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("window", [0, 1])
@pytest.mark.parametrize("statistic", ["cumulative", "instantaneous"])
@pytest.mark.parametrize("kind", ["pca", "pls"])
def test_the_spe_limit_for_new_batches_is_that_of_the_spe_over_one_minus_the_leverage(
    simulated: tuple, kind: str, statistic: str, window: int
) -> None:
    """``1 - h`` with ``h = 1/N + T2/(N - 1)`` at each sample, written out; the default limit takes the SPE as it is."""
    batches, pca, pls = simulated
    model = pca if kind == "pca" else pls
    traces = [model.predict_online_trace(batch) for batch in batches.values()]
    scores = np.stack([trace.scores.to_numpy() for trace in traces])
    spe = np.stack([trace.spe if statistic == "cumulative" else trace.spe_instantaneous for trace in traces])
    as_new = np.empty_like(spe)
    for k in range(6):
        t = scores[:, k]
        t2 = np.sum(t @ np.linalg.inv(t.T @ t / 13) * t, axis=1)
        as_new[:, k] = spe[:, k] / (1 - 1 / 14 - t2 / 13)

    for judged_rows, reference in (("fitted", spe), ("new", as_new)):
        monitor = BatchMonitor(
            model, conf_level=0.95, spe_statistic=statistic, spe_window=window, spe_judged_rows=judged_rows
        ).fit(batches)
        by_hand = [_spe_limit_by_hand(reference[:, max(0, k - window) : k + window + 1], 0.95) for k in range(6)]
        np.testing.assert_allclose(monitor.spe_limit_over_time_, by_hand, rtol=1e-9)
        # The mean of the reference batches is their own, whichever batches the limit judges.
        np.testing.assert_allclose(monitor.spe_mean_over_time_, spe.mean(axis=0), rtol=1e-12)


def test_the_default_spe_limit_is_the_one_for_the_reference_batches(simulated: tuple) -> None:
    """Leaving ``spe_judged_rows`` out keeps the limits of earlier releases until 3.0, with a notice; either value
    silences it, and another value is refused.
    """
    batches, model, _ = simulated
    with pytest.warns(FutureWarning, match=r"spe_judged_rows=None gives .* until 3\.0") as caught:
        by_default = BatchMonitor(model).fit(batches)
    assert [w.filename for w in caught] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        BatchMonitor(model, spe_judged_rows="new").fit(batches)
    asked = BatchMonitor(model, spe_judged_rows="fitted").fit(batches)
    np.testing.assert_array_equal(by_default.spe_limit_over_time_, asked.spe_limit_over_time_)
    with pytest.raises(ValueError, match='spe_judged_rows must be "fitted", "new" or None; got \'reference\''):
        BatchMonitor(model, spe_judged_rows="reference").fit(batches)


def test_the_spe_limit_for_new_batches_is_infinite_with_one_batch_more_than_components(simulated: tuple) -> None:
    """Each of three batches then has one of two components and the mean to itself, so its residual tells nothing."""
    batches = {i: simulated[0][i] for i in range(3)}
    monitor = BatchMonitor(BatchPCA(n_components=2).fit(batches), spe_judged_rows="new").fit(batches)
    assert np.isposinf(monitor.spe_limit_over_time_).all()
    assert not monitor.monitor(simulated[0][9]).spe_alarm.any()


@pytest.mark.slow
def test_new_batches_in_control_alarm_near_the_level_beside_the_limit_for_them() -> None:
    """Seed 1971: 25 models of 30 batches (8 samples, 4 tags, 2 components), 40 new batches each, 95% limits.

    Beside the limit for new batches 5% to 9% of the SPE values of new batches in control lie beyond it, at each
    sample on average over the models; beside the default, over 15% (BAT-09). The batches of one model are judged
    by one set of limits, so the rate is held to a band and not to a binomial error.
    """
    rng = np.random.default_rng(1971)
    beyond: dict[str, list[np.ndarray]] = {"fitted": [], "new": []}
    for _ in range(25):
        shapes = rng.normal(size=(2, 8, 4))
        reference, new = _simulated_batches(rng, 30, shapes), _simulated_batches(rng, 40, shapes)
        model = BatchPCA(n_components=2).fit(reference)
        spe = np.stack([model.predict_online_trace(batch).spe for batch in new.values()])
        for judged_rows, rates in beyond.items():
            monitor = BatchMonitor(model, conf_level=0.95, spe_judged_rows=judged_rows).fit(reference)
            rates.append(np.mean(spe > monitor.spe_limit_over_time_, axis=0))
    assert 0.04 < np.mean(beyond["new"]) < 0.09
    assert np.mean(beyond["fitted"]) > 0.15
