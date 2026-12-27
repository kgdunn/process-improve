"""Tests for BatchPCA: batchwise-unfolded (multiway) PCA on batch data."""

import doctest
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.batch._batch_monitor import BatchMonitor
from process_improve.batch._batch_pca import BatchPCA
from process_improve.batch._batch_pls import BatchPLS
from process_improve.batch.datasets import load_nylon
from process_improve.batch.preprocessing import batch_dtw, resample_to_reference, unfold_blocks


@pytest.fixture
def aligned_nylon() -> dict:
    """Nylon batches resampled to a common length, ready for unfolding."""
    batches = load_nylon()
    tags = list(next(iter(batches.values())).columns)
    return resample_to_reference(batches, columns_to_align=tags, reference_batch=1)


def _synthetic_good_batches(n_batches: int = 12, n_timesteps: int = 40, *, seed_offset: int = 0) -> dict:
    """Build a set of similar, smoothly-varying good batches (three tags)."""
    t = np.linspace(0, 1, n_timesteps)
    out = {}
    for i in range(n_batches):
        rng = np.random.default_rng(i + seed_offset)
        out[f"g{i}"] = pd.DataFrame(
            {
                "A": np.sin(2 * np.pi * t) + 0.02 * rng.standard_normal(n_timesteps),
                "B": t**2 + 0.02 * rng.standard_normal(n_timesteps),
                "C": np.exp(t) + 0.02 * rng.standard_normal(n_timesteps),
            }
        )
    return out


@pytest.mark.dataset
def test_the_class_example_runs() -> None:
    """The example passed reference_batch="1" where the nylon batches are keyed by integers (#1184)."""
    [test] = doctest.DocTestFinder(recurse=False).find(BatchPCA, "BatchPCA", globs={})
    result = doctest.DocTestRunner().run(test)
    assert (result.failed, result.attempted) == (0, 6)


def test_fit_on_real_nylon(aligned_nylon: dict) -> None:
    """Fitting on aligned nylon yields batch-level scores and reshapeable loadings."""
    model = BatchPCA(n_components=3).fit(aligned_nylon)
    assert model.scores_.shape == (57, 3)
    assert model.n_batches_ == 57
    assert model.n_tags_ == 10
    # loadings reshape to a (tag, time) grid
    grid = model.loadings_.iloc[:, 0].unstack(level="sequence")  # noqa: PD010
    assert grid.shape == (model.n_tags_, model.n_timesteps_)
    # cumulative R2 is monotone non-decreasing and within [0, 1]
    r2 = model.r2_cumulative_.to_numpy()
    assert np.all(np.diff(r2) >= -1e-9)
    assert 0.0 <= r2[0] <= r2[-1] <= 1.0


def test_transform_round_trip(aligned_nylon: dict) -> None:
    """Transforming the training batches reproduces the fitted scores."""
    model = BatchPCA(n_components=3).fit(aligned_nylon)
    scores = model.transform(aligned_nylon)
    np.testing.assert_allclose(scores.to_numpy(), model.scores_.to_numpy(), atol=1e-8)


def test_diagnose_matches_internal_pca(aligned_nylon: dict) -> None:
    """Diagnosing the training data matches the fitted diagnostics."""
    model = BatchPCA(n_components=3).fit(aligned_nylon)
    result = model.diagnose(aligned_nylon)
    np.testing.assert_allclose(result.scores.to_numpy(), model.scores_.to_numpy(), atol=1e-8)
    np.testing.assert_allclose(result.cumulative_hotellings_t2.to_numpy(), model.hotellings_t2_.to_numpy(), atol=1e-8)


def test_fit_returns_self_and_limits(aligned_nylon: dict) -> None:
    """Fitting returns self; the limit helpers return positive finite numbers."""
    model = BatchPCA(n_components=3)
    assert model.fit(aligned_nylon) is model
    assert model.hotellings_t2_limit(0.95) > 0
    assert model.spe_limit(0.95) > 0
    # The limit for new batches is the inner PCA's, wider than the one for the batches fitted to (#1971)
    assert model.spe_limit(0.95, judged_rows="new") == model._pca.spe_limit(0.95, judged_rows="new")
    assert model.spe_limit(0.95, judged_rows="new") > model.spe_limit(0.95)


def test_injected_fault_is_flagged() -> None:
    """A batch with a large deviation trips the SPE and T2 limits."""
    good = _synthetic_good_batches()
    model = BatchPCA(n_components=2).fit(good)

    faulty = _synthetic_good_batches(n_batches=1, seed_offset=99)
    only = next(iter(faulty.values()))
    only["A"] = only["A"] + 1.5  # sustained upset on tag A
    result = model.diagnose({"bad": only})

    assert float(result.spe.iloc[-1]) > model.spe_limit(0.95)
    assert float(result.cumulative_hotellings_t2.iloc[-1, -1]) > model.hotellings_t2_limit(0.95)


def test_initial_conditions_join() -> None:
    """The Z block is appended to the unfolded row, one row per batch."""
    good = _synthetic_good_batches()
    z = pd.DataFrame(
        {"charge": [10.0 + i for i in range(12)], "purity": [0.9 - 0.01 * i for i in range(12)]},
        index=list(good.keys()),
    )
    model = BatchPCA(n_components=2).fit(good, initial_conditions=z)
    # 3 tags x 40 samples + 2 initial conditions
    assert model.loadings_.shape[0] == 3 * 40 + 2
    assert model.n_initial_conditions_ == 2
    z_rows = [label for label in model.loadings_.index if label[1] == ""]
    assert {label[0] for label in z_rows} == {"charge", "purity"}


def test_initial_conditions_index_mismatch_raises() -> None:
    """A Z block whose index does not match the batch ids is rejected."""
    good = _synthetic_good_batches(n_batches=4)
    z = pd.DataFrame({"charge": [1.0, 2.0, 3.0]}, index=["g0", "g1", "g2"])  # missing g3
    with pytest.raises(ValueError, match="one row per batch"):
        BatchPCA(n_components=2).fit(good, initial_conditions=z)


def test_transform_wrong_length_raises(aligned_nylon: dict) -> None:
    """Projecting batches of a different length gives a clear error."""
    model = BatchPCA(n_components=2).fit(aligned_nylon)
    shorter = {k: v.iloc[:50].reset_index(drop=True) for k, v in aligned_nylon.items()}
    with pytest.raises(ValueError, match="training column layout"):
        model.transform(shorter)


@pytest.mark.parametrize("entry_point", ["predict_online", "predict_online_trace"])
def test_online_entry_points_reject_a_different_tag_set(entry_point: str) -> None:
    """A running batch must unfold to the training columns; a renamed tag does not."""
    good = _synthetic_good_batches(n_batches=6, n_timesteps=10)
    model = BatchPCA(n_components=2).fit(good)
    renamed = good["g0"].rename(columns={"A": "nope"})
    args = (renamed, 4) if entry_point == "predict_online" else (renamed,)
    with pytest.raises(ValueError, match=r"The batch does not unfold to the training column layout\."):
        getattr(model, entry_point)(*args)


def test_one_batch_is_refused_as_too_few_rows_as_across_the_family() -> None:
    """One batch is one row of the unfolded matrix: refused as PCA refuses one row (#1149).

    It was refused as an X with no variance, which sent the caller to look for a stuck sensor.
    """
    one = dict(list(_synthetic_good_batches().items())[:1])
    with pytest.raises(ValueError, match=r"^Found array with 1 sample\(s\) .* while a minimum of 2 is required"):
        BatchPCA(n_components=1).fit(one)


@pytest.mark.parametrize("group_by_batch", [False, True])
@pytest.mark.parametrize("text_ids", [False, True], ids=["number-ids", "text-ids"])
def test_the_output_of_batch_dtw_is_a_model_input(text_ids: bool, group_by_batch: bool) -> None:
    """The ``batch_id`` column that batch_dtw adds names the batch; it is not a tag (BAT-01).

    The oracle is the same data without the column: the model, its counts and its forecasts are equal.
    """
    raw = {(name if text_ids else i): b for i, (name, b) in enumerate(_synthetic_good_batches(n_batches=8).items())}
    tags = list(next(iter(raw.values())).columns)
    aligned = batch_dtw(raw, tags, next(iter(raw)), {"show_progress": False, "interpolate_time_axis_maximum": 12})
    with_id = aligned["aligned_batch_dfdict"]
    assert all(frame.columns[0] == "batch_id" for frame in with_id.values())
    without = {key: frame.drop(columns="batch_id") for key, frame in with_id.items()}
    key = list(raw)[3]
    y = pd.DataFrame({"q": np.random.default_rng(0).normal(size=len(raw))}, index=list(raw))

    pca, pca_plain = (BatchPCA(n_components=2, group_by_batch=group_by_batch).fit(x) for x in (with_id, without))
    pls, pls_plain = (BatchPLS(n_components=2, group_by_batch=group_by_batch).fit(x, y) for x in (with_id, without))
    for model, plain in ((pca, pca_plain), (pls, pls_plain)):
        assert model.tag_names_ == tags
        assert model.n_tags_ == len(tags)
        np.testing.assert_allclose(model.scores_, plain.scores_, rtol=1e-9)
        found, expected = model.predict_online(with_id[key], 5), plain.predict_online(without[key], 5)
        pd.testing.assert_frame_equal(found.forecast, expected.forecast)
        pd.testing.assert_series_equal(found.scores, expected.scores)
        traces = model.predict_online_trace(with_id[key]), plain.predict_online_trace(without[key])
        pd.testing.assert_frame_equal(traces[0].scores, traces[1].scores)
        pd.testing.assert_frame_equal(model.transform({key: with_id[key]}), plain.transform({key: without[key]}))

    pd.testing.assert_frame_equal(unfold_blocks({"x": with_id})["x"], unfold_blocks({"x": without})["x"])


@pytest.mark.parametrize("group_by_batch", [False, True])
@pytest.mark.parametrize("entry", ["BatchPCA", "BatchPLS", "unfold_blocks"])
def test_batches_numbered_again_are_named_by_their_batch_id_column(entry: str, group_by_batch: bool) -> None:
    """A batch taken out and the others keyed 1, 2, ... again: some keys equal the column and others do not (BAT-01).

    The oracle is the same call on frames without the column, keyed by the numbers it held.
    """
    good = {i: b.assign(batch_id=i) for i, b in enumerate(_synthetic_good_batches(n_batches=8).values(), 1)}
    del good[4]
    numbered_again = dict(enumerate(good.values(), 1))
    clean = {i: b.drop(columns="batch_id") for i, b in good.items()}
    if entry == "unfold_blocks":
        unfolded = unfold_blocks({"x": numbered_again}, group_by_batch=group_by_batch)["x"]
        pd.testing.assert_frame_equal(unfolded, unfold_blocks({"x": clean}, group_by_batch=group_by_batch)["x"])
        assert list(unfolded.index) == [1, 2, 3, 5, 6, 7, 8]
        return

    y = pd.DataFrame({"q": np.random.default_rng(0).normal(size=7)}, index=list(good))
    fit = {"BatchPCA": lambda m, x: m.fit(x), "BatchPLS": lambda m, x: m.fit(x, y)}[entry]
    cls = {"BatchPCA": BatchPCA, "BatchPLS": BatchPLS}[entry]
    model, plain = (fit(cls(n_components=2, group_by_batch=group_by_batch), x) for x in (numbered_again, clean))
    assert model.batch_ids_ == [1, 2, 3, 5, 6, 7, 8]
    assert model.tag_names_ == ["A", "B", "C"]
    np.testing.assert_allclose(model.scores_, plain.scores_, rtol=1e-9)
    # One batch whose key is not its number: the running batch of an online prediction, and of a monitor.
    found, expected = model.predict_online(numbered_again[4], 5), plain.predict_online(clean[5], 5)
    pd.testing.assert_series_equal(found.scores, expected.scores)
    limits = [BatchMonitor(m, ridge=1e-6).fit(x) for m, x in ((model, numbered_again), (plain, clean))]
    np.testing.assert_allclose(limits[0].spe_limit_over_time_, limits[1].spe_limit_over_time_)


def test_a_batch_id_column_that_is_not_the_key_still_names_the_batches() -> None:
    """Such a column has always labelled the rows of the unfolded matrix, and it is not counted as a tag."""
    good = {i: b.assign(batch_id=100 + i) for i, b in enumerate(_synthetic_good_batches(n_batches=6).values())}
    model = BatchPCA(n_components=2).fit(good)
    assert model.batch_ids_ == [100, 101, 102, 103, 104, 105]
    assert "batch_id" not in model.tag_names_


def test_initial_conditions_must_be_dataframe() -> None:
    """A non-DataFrame Z block is rejected."""
    good = _synthetic_good_batches(n_batches=4)
    with pytest.raises(TypeError, match="pandas DataFrame"):
        BatchPCA(n_components=2).fit(good, initial_conditions={"charge": [1, 2, 3, 4]})


def test_initial_conditions_must_be_numeric() -> None:
    """A non-numeric Z column is rejected."""
    good = _synthetic_good_batches(n_batches=4)
    z = pd.DataFrame({"grade": ["A", "B", "A", "C"]}, index=list(good.keys()))
    with pytest.raises(ValueError, match="numeric"):
        BatchPCA(n_components=2).fit(good, initial_conditions=z)


def test_initial_conditions_no_missing() -> None:
    """A NaN in the Z block is rejected."""
    good = _synthetic_good_batches(n_batches=4)
    z = pd.DataFrame({"charge": [1.0, np.nan, 3.0, 4.0]}, index=list(good.keys()))
    with pytest.raises(ValueError, match="missing values"):
        BatchPCA(n_components=2).fit(good, initial_conditions=z)


def test_group_by_batch_with_initial_conditions() -> None:
    """group_by_batch labels Z loadings on the other level and still round-trips."""
    good = _synthetic_good_batches(n_batches=6)
    z = pd.DataFrame({"charge": [float(i) for i in range(6)]}, index=list(good.keys()))
    model = BatchPCA(n_components=2, group_by_batch=True).fit(good, initial_conditions=z)
    assert model.n_initial_conditions_ == 1
    # with group_by_batch the Z label sits on the outer ("sequence") level as ""
    z_rows = [label for label in model.loadings_.index if label[0] == ""]
    assert {label[1] for label in z_rows} == {"charge"}


def test_fit_transform_returns_training_scores() -> None:
    """fit_transform returns the fitted scores, in the order of the batches given, as transform does."""
    good = _synthetic_good_batches()
    scores = BatchPCA(n_components=2).fit_transform(good)
    model = BatchPCA(n_components=2).fit(good)
    assert list(scores.index) == list(good)
    np.testing.assert_allclose(scores.to_numpy(), model.scores_.loc[list(good)].to_numpy(), atol=1e-8)
    np.testing.assert_allclose(scores.to_numpy(), model.transform(good).to_numpy(), atol=1e-8)


def test_new_batches_keep_the_order_they_were_given_in() -> None:
    """BatchPCA sorted the rows of transform and diagnose by batch id, g10 before g2, unlike BatchPLS (#1184)."""
    good = _synthetic_good_batches()
    model = BatchPCA(n_components=2).fit(good)
    new = {key: good[key] for key in ["g9", "g10", "g2", "g0"]}
    one_at_a_time = pd.concat([model.transform({key: batch}) for key, batch in new.items()])

    scores = model.transform(new)
    result = model.diagnose(new)

    assert list(scores.index) == list(new)
    pd.testing.assert_frame_equal(scores, one_at_a_time)
    for name in ("scores", "cumulative_hotellings_t2", "spe"):
        assert list(result[name].index) == list(new), name
    pd.testing.assert_frame_equal(result.scores, one_at_a_time)


def test_diagnose_with_initial_conditions() -> None:
    """Diagnosing accepts a Z block for the new batches."""
    good = _synthetic_good_batches()
    z = pd.DataFrame({"charge": [float(i) for i in range(12)]}, index=list(good.keys()))
    model = BatchPCA(n_components=2).fit(good, initial_conditions=z)
    one = {"g0": good["g0"]}
    z_new = pd.DataFrame({"charge": [0.0]}, index=["g0"])
    result = model.diagnose(one, initial_conditions=z_new)
    assert result.scores.shape == (1, 2)


def test_ellipse_coordinates(aligned_nylon: dict) -> None:
    """The T2 confidence ellipse returns paired coordinate arrays."""
    model = BatchPCA(n_components=3).fit(aligned_nylon)
    x, y = model.ellipse_coordinates(1, 2)
    assert len(x) == len(y) > 0


def test_unscaled_keeps_centring_only() -> None:
    """scale=False leaves the scaling factors at 1.0 (centering still applied)."""
    good = _synthetic_good_batches()
    model = BatchPCA(n_components=2, scale=False).fit(good)
    np.testing.assert_allclose(model.scale_.to_numpy(), 1.0)
    # centering is non-trivial
    assert np.any(np.abs(model.center_.to_numpy()) > 1e-6)


def test_unfold_and_scale_matches_training_matrix(aligned_nylon: dict) -> None:
    """The public scaled matrix is the MCUV-scaled unfolded training data, on the fitted layout."""
    from process_improve.batch.data_input import dict_to_wide
    from process_improve.multivariate import MCUVScaler

    model = BatchPCA(n_components=2).fit(aligned_nylon)
    scaled = model.unfold_and_scale(aligned_nylon)
    assert list(scaled.columns) == list(model.feature_columns_)
    assert list(scaled.index) == model.batch_ids_
    expected = MCUVScaler().fit_transform(dict_to_wide(aligned_nylon)).to_numpy()
    assert np.allclose(scaled.to_numpy(), expected, atol=1e-8)
    # Projecting the public matrix through the inner PCA reproduces the fitted scores.
    assert np.allclose(model.transform(aligned_nylon).to_numpy(), model.scores_.to_numpy(), atol=1e-8)


def test_score_contributions_sum_to_scores(aligned_nylon: dict) -> None:
    """Score contributions keep the (tag, sequence) index and add up to the fitted scores."""
    model = BatchPCA(n_components=2).fit(aligned_nylon)
    scaled = model.unfold_and_scale(aligned_nylon)
    for component in (1, 2):
        contributions = model.score_contributions(scaled, component=component)
        assert list(contributions.columns.names) == ["tag", "sequence"]
        assert np.allclose(contributions.sum(axis=1), model.scores_.iloc[:, component - 1], atol=1e-8)


@pytest.mark.slow
def test_the_spe_limit_for_new_batches_is_near_its_level_on_them() -> None:
    """About one new batch in twenty lies beyond the 95% limit for new batches (#1971).

    One in ten lies beyond the default, the limit for the batches fitted to.

    40 fits to 60 batches of 5 samples and 4 tags, 50 new batches each. The batches of one fit are judged by one
    limit, so the rate is held to 2 points, not to a binomial error.
    """
    rng = np.random.default_rng(0)
    beyond = {"fitted": [], "new": []}
    for _ in range(40):
        scores = rng.normal(size=(110, 2)) * [3.0, 2.0]
        cells = scores @ rng.normal(size=(2, 20)) + rng.normal(size=(110, 20))
        batches = {i: pd.DataFrame(row.reshape(5, 4), columns=list("abcd")) for i, row in enumerate(cells)}
        new = {i: batches.pop(i) for i in range(60, 110)}
        model = BatchPCA(n_components=2, scale=False).fit(batches)
        spe = model.diagnose(new).spe.to_numpy().ravel()
        for judged_rows, rates in beyond.items():
            rates.append(np.mean(spe > model.spe_limit(judged_rows=judged_rows)))
    assert np.mean(beyond["new"]) == pytest.approx(0.05, abs=0.02)
    assert np.mean(beyond["fitted"]) > 0.08


@pytest.mark.parametrize("text_names", [False, True], ids=["number-names", "text-names"])
def test_every_result_names_batches_numbered_again_by_their_batch_id_column(text_names: bool) -> None:
    """Scores, predictions and limits are the same as for the frames keyed by those names (BAT-08).

    The rows were looked up by the dictionary's keys, so most of them came back as NaN, and names
    that are text were refused.
    """
    named = {f"run {i}" if text_names else i: b for i, b in enumerate(_synthetic_good_batches(8).values(), 101)}
    again = dict(enumerate((b.assign(batch_id=name) for name, b in named.items()), 1))
    rng = np.random.default_rng(0)
    y = pd.DataFrame({"q": rng.normal(size=8)}, index=list(named))
    z = pd.DataFrame({"charge": rng.normal(size=8)}, index=list(named))

    pca, plain = (BatchPCA(n_components=2).fit(x, initial_conditions=z) for x in (again, named))
    assert pca.batch_ids_ == list(named)
    calls = [
        lambda m, x: m.transform(x, initial_conditions=z),
        lambda m, x: m.diagnose(x, initial_conditions=z).scores,
        lambda _, x: BatchPCA(n_components=2).fit_transform(x, initial_conditions=z),
        lambda m, x: pd.Series(BatchMonitor(m).fit(x, initial_conditions=z).spe_limit_over_time_),
    ]
    for call in calls:
        found, expected = call(pca, again), call(plain, named)
        assert not np.isnan(expected.to_numpy()).any()
        np.testing.assert_allclose(found.to_numpy(), expected.to_numpy(), rtol=1e-9)
        assert list(found.index) == list(expected.index)

    pls, plain = (BatchPLS(n_components=2).fit(x, y) for x in (again, named))
    for call in (
        lambda m, x: m.transform(x),
        lambda m, x: m.predict(x).y_hat,
        lambda m, x: m.prediction_interval(x).lower,
        lambda m, x: m.online_rmse(x, y),
    ):
        found, expected = call(pls, again), call(plain, named)
        assert not np.isnan(expected.to_numpy()).any()
        np.testing.assert_allclose(found.to_numpy(), expected.to_numpy(), rtol=1e-9)
        assert list(found.index) == list(expected.index)


def _stuck_at_the_start(units: float) -> tuple[dict, dict]:
    """Twenty batches whose first sample of ``a`` is 5.0 in all of them, ``a`` in some units, and a 21st that is not."""
    rng = np.random.default_rng(11)
    batches = {i: pd.DataFrame(5 + rng.normal(scale=0.1, size=(10, 3)), columns=["a", "b", "c"]) for i in range(21)}
    for batch in batches.values():
        batch.iloc[0, 0] = 5.0
    batches[20].iloc[0, 0] = 5.5
    for batch in batches.values():
        batch["a"] *= units
    return batches, {20: batches.pop(20)}


@pytest.mark.parametrize("group_by_batch", [False, True])
@pytest.mark.parametrize("estimator", ["BatchPCA", "BatchPLS"])
def test_a_cell_equal_in_every_training_batch_is_scaled_by_its_tag(estimator: str, group_by_batch: bool) -> None:
    """Its deviation enters SPE in standard deviations of the tag, in any units (BAT-13).

    By hand: the cell has a zero loading, so its residual is the 0.5 over the root-mean-square of the
    nine standard deviations of the tag's other cells.
    """
    y = pd.DataFrame({"q": np.random.default_rng(0).normal(size=20)}, index=range(20))
    label = (0, "a") if group_by_batch else ("a", 0)
    for units in (1.0, 3.0, 7.0, 0.1, 1000.0, 1e-160):
        training, new = _stuck_at_the_start(units)
        by_hand = np.std([batch["a"].to_numpy()[1:] / units for batch in training.values()], axis=0, ddof=1)
        expected = 0.5 / np.sqrt(np.mean(by_hand**2))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            if estimator == "BatchPCA":
                model = BatchPCA(n_components=2, group_by_batch=group_by_batch).fit(training)
                spe = float(model.diagnose(new).spe.iloc[0])
            else:
                model = BatchPLS(n_components=2, group_by_batch=group_by_batch).fit(training, y)
                spe = float(model.predict(new).spe.iloc[0])
        in_the_middle = {20: new[20].copy()}
        in_the_middle[20].iloc[0, 0] = 5.0 * units
        without = float(
            model.diagnose(in_the_middle).spe.iloc[0]
            if estimator == "BatchPCA"
            else model.predict(in_the_middle).spe.iloc[0]
        )
        assert spe**2 - without**2 == pytest.approx(expected**2, rel=1e-6), units
        assert model.loadings_.loc[label].to_numpy() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("units", [1.0, 1000.0])
def test_a_set_point_equal_in_every_batch_is_scaled_by_its_own_profile(units: float) -> None:
    """No cell of it varies between batches, so its spread over the batch is the scale: 2 for a step of 4."""
    batches = {
        name: b.assign(setpoint=units * np.repeat([20.0, 24.0], len(b) // 2))
        for name, b in _synthetic_good_batches(6, n_timesteps=10).items()
    }
    model = BatchPCA(n_components=2).fit(batches)
    assert model.scale_.loc["setpoint"].to_numpy() == pytest.approx(2.0 * units, rel=1e-12)


def test_a_tag_with_one_value_in_all_the_data_is_named() -> None:
    """There is nothing to scale it by, so the units do enter, and the fit says so."""
    batches = {name: b.assign(stuck=7.0) for name, b in _synthetic_good_batches(6).items()}
    z = pd.DataFrame({"charge": 3.0}, index=list(batches))
    with pytest.warns(UserWarning, match=r"BatchPCA: these tags or initial conditions .*\['charge', 'stuck'\]"):
        model = BatchPCA(n_components=2).fit(batches, initial_conditions=z)
    assert (model.scale_.loc[["charge", "stuck"]] == 1.0).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BatchPCA(n_components=2, scale=False).fit(batches)  # its own units are what was asked for
