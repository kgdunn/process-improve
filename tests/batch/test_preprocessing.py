import logging
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import interp1d
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from process_improve.batch.alignment_helpers import (
    backtrack_optimal_path,
    distance_matrix,
    full_band,
    itakura,
    itakura_band,
    resolve_band,
    sakoe_chiba,
    sakoe_chiba_band,
    validate_band,
)
from process_improve.batch.data_input import dict_to_wide
from process_improve.batch.preprocessing import (
    BatchScaler,
    _batch_weights,
    _ranking_pca,
    align_with_path,
    apply_scaling,
    batch_dtw,
    determine_scaling,
    dtw_core,
    find_average_length,
    find_reference_batch,
    one_iteration_dtw,
    resample_to_reference,
    reverse_scaling,
)


def test_scaling(dryer_data: dict) -> None:
    """Test batch scaling and reverse scaling."""
    columns_to_align = [
        "AgitatorPower",
        "AgitatorTorque",
        "JacketTemperatureSP",
        "JacketTemperature",
        "DryerTemp",
    ]
    scale_df = determine_scaling(
        dryer_data,
        columns_to_align=columns_to_align,
        settings={"robust": False},
    )
    assert np.array([152.3796, 48.2545, 101.7032, 73.1462, 68.0041]) == pytest.approx(
        scale_df.loc[columns_to_align]["Range"]
    )

    batches_scaled = apply_scaling(dryer_data, scale_df, columns_to_align=columns_to_align)
    reference_batch = batches_scaled[1]
    assert np.array([0.793227, 0.171115, 1.007772, 0.051198, 0.050173]) == pytest.approx(
        reference_batch[columns_to_align].iloc[0], abs=1e-4
    )
    orig = reverse_scaling(batches_scaled, scale_df)
    assert np.linalg.norm(orig[1] - dryer_data[1][columns_to_align]) == pytest.approx(0, abs=1e-10)


def _warping_path_written_out(test: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the last sample of ``test`` on each row of ``reference``, and the cost, of the cheapest warping path.

    A cell costs the squared distance between its two samples; a step is one row, one column or both, each at the
    full cost of the cell it enters. Of equal steps the diagonal one is taken, then the one along ``test``.
    """
    cost = cdist(reference, test, "sqeuclidean")
    total = np.full((len(reference) + 1, len(test) + 1), np.inf)
    total[0, 0] = 0.0
    for i, j in np.ndindex(*cost.shape):
        total[i + 1, j + 1] = cost[i, j] + min(total[i, j], total[i + 1, j], total[i, j + 1])
    i, j = cost.shape
    last: dict[int, int] = {}
    while i and j:
        last.setdefault(i - 1, j - 1)
        i, j = min(((i - 1, j - 1), (i, j - 1), (i - 1, j)), key=lambda cell: total[cell])
    return np.array([last[row] for row in range(len(reference))]), float(total[-1, -1])


@pytest.mark.slow
def test_alignment(dryer_data: dict) -> None:
    """Test batch DTW alignment on dryer data.

    The literal numbers are regression pins, recorded from this package. The ranges, and the warping path and cost
    of the first iteration, are also worked out here from the data; the average batch and the weights are pins only.
    """
    columns_to_align = [
        "AgitatorPower",
        "AgitatorTorque",
        "JacketTemperatureSP",
        "JacketTemperature",
        "DryerTemp",
    ]
    outputs = batch_dtw(
        dryer_data,
        columns_to_align=columns_to_align,
        reference_batch=2,
        settings={
            "robust": False,
            "tolerance": 1,
        },  # high tolerance ensures only 1 iteration
    )
    assert pytest.approx(outputs["weight_history"].iloc[0]) == [1, 1, 1, 1, 1]
    assert pytest.approx(outputs["scale_df"]["Range"][columns_to_align]) == [
        152.379618,
        48.254502,
        101.703155,
        73.146169,
        68.004085,
    ]
    ranges = np.mean([np.ptp(batch[columns_to_align].to_numpy(), axis=0) for batch in dryer_data.values()], axis=0)
    np.testing.assert_allclose(outputs["scale_df"]["Range"][columns_to_align], ranges, rtol=1e-12)
    for batch_id in (1, 3, 10):
        path, cost = _warping_path_written_out(
            *(dryer_data[key][columns_to_align].to_numpy() / ranges for key in (batch_id, 2))
        )
        np.testing.assert_array_equal(outputs["aligned_batch_objects"][batch_id].warping_path, path)
        assert outputs["aligned_batch_objects"][batch_id].distance == pytest.approx(cost, rel=1e-9)
    b1 = outputs["aligned_batch_objects"][1]
    expected_warping_path = [
        1,
        2,
        3,
        4,
        5,
        6,
        6,
        7,
        8,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        9,
        10,
        11,
        11,
        11,
        11,
        11,
        11,
        11,
        12,
        13,
        14,
        16,
        23,
        24,
        25,
        36,
        37,
        38,
        39,
        53,
        54,
        55,
        56,
        57,
        58,
        59,
        60,
        61,
        74,
        75,
        76,
        77,
        78,
        81,
        82,
        91,
        92,
        95,
        96,
        97,
        101,
        102,
        104,
        105,
        106,
        108,
        109,
        110,
        110,
        110,
        110,
        110,
        111,
        112,
        113,
        114,
        115,
        115,
        116,
        116,
        117,
        118,
        118,
        118,
        119,
        119,
        120,
        120,
        121,
        121,
        122,
        123,
        124,
        125,
        126,
        127,
        128,
        129,
        130,
        131,
        139,
        140,
        141,
        142,
        142,
        142,
        142,
        142,
        142,
        142,
        143,
        147,
        148,
    ]
    assert expected_warping_path == pytest.approx(b1.warping_path + 1)
    assert pytest.approx(
        outputs["last_average_batch"].iloc[1, :] / (outputs["scale_df"]["Range"][columns_to_align]),
        abs=1e-4,
    ) == [1.0371, 0.1673, 0.9712, 0.6538, 0.2532]
    assert len(outputs["aligned_batch_dfdict"]) == 71
    assert outputs["aligned_batch_dfdict"].pop(1).shape == (100, 12)

    # Repeat, with a lower tolerance, to ensure the number of iterations exceeds 3.
    outputs = batch_dtw(
        dryer_data,
        columns_to_align=columns_to_align,
        reference_batch=2,
        settings={"robust": False, "tolerance": 0.06, "show_progress": True},
    )
    assert outputs["weight_history"].shape == (3, 5)
    # Restored (#197). The assertion was commented out while DTW termination was in flux;
    # it indexed `weight_history[4, :]`, a row that does not exist in a 3-row history, and
    # positional indexing no longer works on what is now a DataFrame. These are the values
    # this tolerance actually converges to, captured from a run rather than transcribed.
    assert outputs["weight_history"].iloc[-1].to_numpy() == pytest.approx(
        [
            0.4436887267921799,
            1.3462170688939308,
            0.971991318132117,
            0.9288826144452699,
            1.3092202717365031,
        ],
        rel=1e-6,
    )
    # The first iteration always starts from unit weights, whatever the tolerance.
    assert outputs["weight_history"].iloc[0].to_numpy() == pytest.approx([1, 1, 1, 1, 1])


def test_reference_batch_selection_dryer(dryer_data: dict) -> None:
    """Test that the correct reference batch is selected for dryer data."""
    columns_to_align = [
        "AgitatorPower",
        "AgitatorTorque",
        "JacketTemperatureSP",
        "JacketTemperature",
        "DryerTemp",
    ]
    good_reference_candidate = find_reference_batch(
        dryer_data,
        columns_to_align=columns_to_align,
        settings={
            "robust": False,
        },
    )
    assert good_reference_candidate == 3


def test_reference_batch_selection_without_settings(dryer_data: dict) -> None:
    """With no settings the robust defaults apply: the median-length batch sets the grid, and batch 3 is chosen."""
    columns_to_align = ["AgitatorPower", "AgitatorTorque", "JacketTemperatureSP", "JacketTemperature", "DryerTemp"]
    assert find_average_length(dryer_data) == 52  # the robust grid differs from the mean-length batch 2 ...
    assert find_reference_batch(dryer_data, columns_to_align=columns_to_align) == 3  # ... and the pick does not


def test_find_reference_batch_wants_a_list_of_columns(dryer_data: dict) -> None:
    """A tuple of column names is refused by type, not silently mis-indexed."""
    with pytest.raises(TypeError, match=r"`columns_to_align` must be a list of column names; got tuple\."):
        find_reference_batch(dryer_data, columns_to_align=("AgitatorPower", "DryerTemp"))


@pytest.mark.parametrize(
    ("lengths", "settings", "expected"),
    [
        ((10, 11, 12, 13, 100), None, "c"),
        ((10, 11, 12, 13, 100), {"robust": False}, "d"),
        ((10, 11, 11, 30), None, "c"),
        ((10, 12, 16, 30), None, "c"),
    ],
    ids=[
        "median-length-by-default",
        "nearest-the-mean-when-not-robust",
        "last-of-several-median-length-batches",
        "nearest-the-mean-when-no-batch-has-the-median-length",
    ],
)
def test_find_average_length(lengths: tuple, settings: dict | None, expected: str) -> None:
    """The robust choice is the median-length batch; without one of that length, the batch nearest the mean."""
    batches = {name: pd.DataFrame({"x": np.arange(float(n))}) for name, n in zip("abcde", lengths, strict=False)}
    assert find_average_length(batches, settings) == expected


def test_reference_batch_selection_nylon(nylon_data: dict) -> None:
    """Test that the correct reference batch is selected for nylon data."""
    columns_to_align = [
        "Tag01",
        "Tag02",
        "Tag03",
        "Tag04",
        "Tag05",
        "Tag06",
        "Tag07",
        "Tag08",
        "Tag09",
        "Tag10",
    ]
    good_reference_candidate = find_reference_batch(
        nylon_data,
        columns_to_align=columns_to_align,
        settings={
            "robust": False,
        },
    )
    assert good_reference_candidate == 45


def test_find_reference_batch_rejects_request_exceeding_candidates(dryer_data: dict) -> None:
    """SEC-13 (#261) regression guard.

    Requesting more reference batches than exist used to enter an unbounded
    cutoff-relaxation loop that eventually tripped ``assert conf_level < 1.0``
    inside ``spe_calculation`` -- an opaque, ``python -O``-strippable
    AssertionError. The fix validates up front and raises a clear
    ValueError.
    """
    columns_to_align = [
        "AgitatorPower",
        "AgitatorTorque",
        "JacketTemperatureSP",
        "JacketTemperature",
        "DryerTemp",
    ]
    with pytest.raises(ValueError, match="exceeds the number of candidate batches"):
        find_reference_batch(
            dryer_data,
            columns_to_align=columns_to_align,
            settings={
                "robust": False,
                "number_of_reference_batches": len(dryer_data) + 100,
            },
        )


def test_find_reference_batch_returns_multiple(dryer_data: dict) -> None:
    """SEC-13 (#261): requesting >1 batches returns a list, exercising the
    cutoff-relaxation loop body and the multi-batch return path.
    """
    columns_to_align = [
        "AgitatorPower",
        "AgitatorTorque",
        "JacketTemperatureSP",
        "JacketTemperature",
        "DryerTemp",
    ]
    # 36 dryer batches pass the SPE cutoff at the starting conf_level=0.5, so a request
    # for 40 has to relax the cutoff (43 pass at 0.55); a request for 3 never did.
    result = find_reference_batch(
        dryer_data,
        columns_to_align=columns_to_align,
        settings={
            "robust": False,
            "number_of_reference_batches": 40,
        },
    )
    assert isinstance(result, list)
    assert len(result) == 40


def test_find_reference_batch_relaxes_the_spe_cutoff_up_to_95_percent(dryer_data: dict) -> None:
    """The cutoff relaxation reaches conf_level=0.95, the level its error message names.

    On the dryer data 58 batches pass the SPE cutoff at conf_level=0.90 and 60
    at 0.95. The levels used to be built by adding 0.05 to a float, which
    stopped at 0.9000000000000004, so asking for 60 failed while claiming 0.95
    had been tried, and asking for 61 reported only 58 passing batches.
    """
    columns_to_align = [
        "AgitatorPower",
        "AgitatorTorque",
        "JacketTemperatureSP",
        "JacketTemperature",
        "DryerTemp",
    ]
    settings = {"robust": False, "number_of_reference_batches": 60}
    assert len(find_reference_batch(dryer_data, columns_to_align=columns_to_align, settings=settings)) == 60
    with pytest.raises(
        ValueError,
        match=(
            r"Could not find 61 reference batches even at conf_level=0\.95; "
            r"only 60 batches passed the SPE cutoff\."
        ),
    ):
        find_reference_batch(
            dryer_data,
            columns_to_align=columns_to_align,
            settings={**settings, "number_of_reference_batches": 61},
        )


def test_find_reference_batch_rejects_zero_request(dryer_data: dict) -> None:
    """SEC-13 (#261): a non-positive request raises a clear ValueError."""
    columns_to_align = [
        "AgitatorPower",
        "AgitatorTorque",
        "JacketTemperatureSP",
        "JacketTemperature",
        "DryerTemp",
    ]
    with pytest.raises(ValueError, match=r"must be >= 1"):
        find_reference_batch(
            dryer_data,
            columns_to_align=columns_to_align,
            settings={
                "robust": False,
                "number_of_reference_batches": 0,
            },
        )


def _noisy_batches(n_batches: int) -> dict:
    """``n_batches`` warped batches of unequal length, ``b0`` the shortest, each with its own noise."""
    return {
        f"b{i}": _warped_batch(30 + 2 * i) + 0.1 * np.random.default_rng(i).standard_normal((30 + 2 * i, 2))
        for i in range(n_batches)
    }


class TestFindReferenceBatchForAnyNumberOfBatches:
    """Every number of batches gives a reference; 2 to 5 raised "Found array with 1 sample(s)" (#1184).

    With ``n - 1`` components the PCA passed through every batch, so each had the same T2, the
    90% limit for the fitted batches equaled it, and the screen left one batch or none.
    """

    def test_one_batch_is_its_own_reference(self) -> None:
        assert find_reference_batch(_noisy_batches(1), ["a", "b"]) == "b0"

    def test_of_two_batches_the_one_of_average_length_comes_first(self) -> None:
        """Centered and scaled, two batches are mirror images, so a PCA cannot rank them."""
        batches = _noisy_batches(2)
        settings = {"judged_rows": "fitted"}
        assert find_average_length(batches) == "b0"
        assert find_reference_batch(batches, ["a", "b"], settings) == "b0"
        assert find_reference_batch(batches, ["a", "b"], {**settings, "number_of_reference_batches": 2}) == ["b0", "b1"]
        with pytest.raises(ValueError, match=r"number_of_reference_batches=3 exceeds the number of candidate batches"):
            find_reference_batch(batches, ["a", "b"], {**settings, "number_of_reference_batches": 3})

    def test_a_batch_left_out_by_the_t2_screen_is_not_the_reference(self) -> None:
        """Of three batches, one far from the others is above the 90% T2 limit: the other two are ranked.

        A model of the one or two batches the screen keeps has no SPE limit, so they are ranked by
        their T2 alone. Ranked with the batch left out, by the SPE of a one-component model, that
        batch was the reference: the model's one direction runs through it.
        """
        batches = _noisy_batches(3)
        batches["b2"] += 5.0
        settings = {"judged_rows": "fitted"}

        assert find_reference_batch(batches, ["a", "b"], settings) in ("b0", "b1")
        assert find_reference_batch(batches, ["a", "b"], {**settings, "number_of_reference_batches": 2}) in (
            ["b0", "b1"],
            ["b1", "b0"],
        )
        with pytest.raises(ValueError, match=r"number_of_reference_batches=3 exceeds the number of candidate batches"):
            find_reference_batch(batches, ["a", "b"], {**settings, "number_of_reference_batches": 3})

    @pytest.mark.parametrize("n_batches", [3, 4, 5, 6])
    def test_the_batch_at_the_mean_is_the_reference(self, n_batches: int) -> None:
        """With ``n - 2`` components, the model leaves the residuals one direction, so no SPE screens (#1169).

        The other batches' coordinates along it sum to minus the mean batch's: the 50% SPE limit
        dropped the batch at the mean of the others in every one of 200 such sets, for 3 to 6 batches.
        """
        rng = np.random.default_rng(n_batches)
        time = np.linspace(0, 1, 40)
        offsets = rng.standard_normal((n_batches - 1, 2))
        offsets -= offsets.mean(axis=0)
        typical = pd.DataFrame({"a": np.sin(3 * time), "b": time**2})
        batches = {
            f"b{i}": typical + np.outer(time, offset) + 0.05 * rng.standard_normal((40, 2))
            for i, offset in enumerate(offsets)
        }
        batches["mean"] = typical
        assert find_reference_batch(batches, ["a", "b"], {"judged_rows": "fitted"}) == "mean"

    @pytest.mark.parametrize("seed", [1, 24])
    def test_a_model_with_no_residual_ranks_by_t2(self, seed: int) -> None:
        """One tag at 4 times gives 4 unfolded columns, all taken by the 4 components: SPE is rounding error.

        Screened by that rounding error, the pick was not the batch of lowest T2 in these sets.
        """
        rng = np.random.default_rng(seed)
        batches = {f"b{i}": pd.DataFrame({"a": np.arange(4) + rng.standard_normal(4)}) for i in range(10)}
        model, kept = _ranking_pca(dict_to_wide(batches), 4, "fitted")
        assert model.n_components_ == model.n_features_in_ == 4
        lowest_t2 = model.hotellings_t2_.iloc[:, -1].loc[kept].idxmin()
        assert find_reference_batch(batches, ["a"], {"judged_rows": "fitted"}) == lowest_t2

    @pytest.mark.parametrize("n_batches", [3, 4, 5, 6, 8])
    @pytest.mark.parametrize("judged_rows", ["fitted", "new"])
    def test_a_reference_is_found_without_a_warning(self, n_batches: int, judged_rows: str) -> None:
        """A PCA asked for more components than the batches allow warned for 5 batches."""
        batches = _noisy_batches(n_batches)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert find_reference_batch(batches, ["a", "b"], {"judged_rows": judged_rows}) in batches


# ---- Alignment helper tests (batch/alignment_helpers.py) ----


@pytest.mark.slow
def test_distance_matrix_identity() -> None:
    """distance_matrix of identical sequences should have zero diagonal."""
    ref = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    test = ref.copy()
    weight = np.eye(2)
    d_matrix = distance_matrix(test, ref, weight)
    assert d_matrix.shape == (3, 3)
    # Diagonal of dist (not cumulative D) should be 0 for identical sequences
    assert d_matrix[0, 0] == pytest.approx(0.0, abs=1e-10)


def test_distance_matrix_shape() -> None:
    """distance_matrix should return (nr, nt) shaped matrix."""
    ref = np.array([[1.0], [2.0], [3.0], [4.0]])
    test = np.array([[1.5], [2.5], [3.5]])
    weight = np.eye(1)
    d_matrix = distance_matrix(test, ref, weight)
    assert d_matrix.shape == (4, 3)


def test_backtrack_optimal_path_identity() -> None:
    """Backtrack on a zero-diagonal D matrix should return the diagonal path."""
    # Build a simple cumulative distance matrix where diagonal is optimal
    d_matrix = np.array([[0.0, 10.0, 20.0], [10.0, 0.0, 10.0], [20.0, 10.0, 0.0]])
    path, _path_sum = backtrack_optimal_path(d_matrix)
    assert path.shape[1] == 2
    # Path should start at (0,0) and end at (2,2)
    assert path[0, 0] == 0
    assert path[0, 1] == 0
    assert path[-1, 0] == 2
    assert path[-1, 1] == 2


def test_backtrack_optimal_path_returns_sum() -> None:
    """Backtrack should return a finite path sum."""
    ref = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    test = np.array([[1.1, 0.0], [2.1, 0.0], [3.1, 0.0]])
    weight = np.eye(2)
    d_matrix = distance_matrix(test, ref, weight)
    _path, path_sum = backtrack_optimal_path(d_matrix)
    assert np.isfinite(path_sum)
    assert path_sum >= 0


def _warped_batch(n_samples: int) -> pd.DataFrame:
    """Two smooth tags on a time axis bent the same way, so batches differ only in length."""
    t = np.linspace(0.0, 1.0, n_samples) ** 1.2
    return pd.DataFrame({"a": np.sin(2 * np.pi * t), "b": np.cos(np.pi * t) + 2.0 * t})


def test_dtw_core_rejects_batches_with_different_columns() -> None:
    """Samples can only be compared when the test and reference batches carry the same number of tags."""
    test = pd.DataFrame(np.zeros((6, 3)))
    with pytest.raises(
        ValueError,
        match=r"test and ref must have the same number of columns; got test\.shape\[1\]=3, ref\.shape\[1\]=2\.",
    ):
        dtw_core(test, _warped_batch(5), np.eye(3))


def test_one_iteration_dtw_without_settings_aligns_every_sample() -> None:
    """With no settings every sample is used and no band applies, so copies of the reference average to it."""
    reference = _warped_batch(36)
    aligned, average = one_iteration_dtw({"p": reference, "q": reference.copy()}, reference, np.eye(2))
    pd.testing.assert_frame_equal(average, reference)
    assert sorted(aligned) == ["p", "q"]


def test_batch_dtw_without_settings_uses_the_documented_defaults(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """With no settings, every batch is resampled onto the 100-point default axis.

    Each iteration is logged at DEBUG level, as ``docs/development/logging.rst`` says; nothing
    is printed to stdout (#1184).
    """
    batches = {"x": _warped_batch(30), "y": _warped_batch(36), "z": _warped_batch(42)}
    with caplog.at_level(logging.DEBUG, logger="process_improve.batch.preprocessing"):
        outputs = batch_dtw(batches, columns_to_align=["a", "b"], reference_batch="y")
    assert capsys.readouterr().out == ""
    assert "batch_dtw: iteration 1, weight-delta norm=1.41421 (tolerance=0.1)" in caplog.messages
    assert {batch_id: len(frame) for batch_id, frame in outputs["aligned_batch_dfdict"].items()} == {
        "x": 100,
        "y": 100,
        "z": 100,
    }
    quiet = batch_dtw(batches, columns_to_align=["a", "b"], reference_batch="y", settings={"show_progress": False})
    for batch_id, frame in outputs["aligned_batch_dfdict"].items():
        pd.testing.assert_frame_equal(frame, quiet["aligned_batch_dfdict"][batch_id])


@pytest.mark.parametrize(
    ("reference_batch", "settings", "exc", "match"),
    [
        (
            "y",
            {"maximum_iterations": 2},
            ValueError,
            r"At least 3 iterations are required; got maximum_iterations=2\.",
        ),
        ("nope", None, KeyError, r"`reference_batch` was not found in the dict of batches; got 'nope'\."),
    ],
    ids=["fewer-than-three-iterations", "unknown-reference-batch"],
)
def test_batch_dtw_rejects_bad_arguments(reference_batch: str, settings: dict | None, exc: type, match: str) -> None:
    """Settings that cannot run are rejected before any alignment work is done."""
    batches = {"x": _warped_batch(30), "y": _warped_batch(36)}
    with pytest.raises(exc, match=match):
        batch_dtw(batches, columns_to_align=["a", "b"], reference_batch=reference_batch, settings=settings)


def test_batch_dtw_keeps_each_batch_key_when_the_keys_differ_in_type() -> None:
    """The aligned batches keep their own keys: casting to the last key's type turned 1 into '1' (#513)."""
    batches = {1: _warped_batch(30), "two": _warped_batch(36)}
    outputs = batch_dtw(batches, columns_to_align=["a", "b"], reference_batch=1, settings={"show_progress": False})
    assert set(outputs["aligned_batch_dfdict"]) == {1, "two"}
    assert len(outputs["aligned_batch_dfdict"][1]) == 100


def test_batch_dtw_carries_a_text_column_along() -> None:
    """A phase label that is not aligned on takes the nearest sample's value (BAT-23).

    The oracle is the numeric tag the label was cut from: after the alignment the two still agree,
    but for the one sample beside each change of phase.
    """
    batches = {}
    for name, n in {"A": 30, "B": 41, "C": 36}.items():
        frame = _warped_batch(n)
        frame["ramp"] = np.linspace(0.0, 1.0, n) ** 1.2
        frame["phase"] = np.where(frame["ramp"] < 0.3, "heat", np.where(frame["ramp"] < 0.7, "hold", "cool"))
        batches[name] = frame
    aligned = batch_dtw(batches, ["a", "b"], "A", {"show_progress": False})["aligned_batch_dfdict"]
    plain = {name: frame.drop(columns="phase") for name, frame in batches.items()}
    without = batch_dtw(plain, ["a", "b"], "A", {"show_progress": False})["aligned_batch_dfdict"]
    for name, frame in aligned.items():
        assert list(frame.columns) == ["batch_id", "a", "b", "ramp", "phase"]
        pd.testing.assert_frame_equal(frame.drop(columns="phase"), without[name])
        assert frame["phase"].drop_duplicates().tolist() == ["heat", "hold", "cool"]
        assert (frame["phase"] != frame["phase"].shift()).sum() == 3
        # One sample of the 30-sample reference covers about 0.05 of the ramp.
        clear = frame[(frame["ramp"] - 0.3).abs().gt(0.08) & (frame["ramp"] - 0.7).abs().gt(0.08)]
        assert len(clear) > 60
        cut = np.where(clear["ramp"] < 0.3, "heat", np.where(clear["ramp"] < 0.7, "hold", "cool"))
        assert clear["phase"].tolist() == cut.tolist()


def test_batch_dtw_runs_one_iteration_even_when_the_tolerance_is_already_met() -> None:
    """A tolerance above the norm of the unit weights (sqrt(2) here) used to skip the alignment and crash (#513)."""
    batches = {"x": _warped_batch(30), "y": _warped_batch(36)}
    outputs = batch_dtw(
        batches, columns_to_align=["a", "b"], reference_batch="y", settings={"show_progress": False, "tolerance": 5}
    )
    assert outputs["weight_history"].to_numpy() == pytest.approx(np.ones((1, 2)))
    assert set(outputs["aligned_batch_dfdict"]) == {"x", "y"}


def test_batch_dtw_returns_the_trajectory_its_last_iteration_aligned_to() -> None:
    """The reference batch itself after one iteration; after the third, the average of the iteration before (#1105)."""
    batches = {"x": _warped_batch(30), "y": _warped_batch(36) + 0.1, "z": _warped_batch(42)}
    one = batch_dtw(batches, ["a", "b"], reference_batch="y", settings={"show_progress": False, "tolerance": 5})
    pd.testing.assert_frame_equal(one["reference_trajectory"], batches["y"], rtol=1e-12)

    four = batch_dtw(
        batches,
        ["a", "b"],
        reference_batch="y",
        settings={"show_progress": False, "tolerance": 0, "maximum_iterations": 4, "subsample": 2},
    )
    assert len(four["weight_history"]) == 4
    assert list(four["reference_trajectory"].columns) == ["a", "b"]
    assert four["reference_trajectory"].index.equals(pd.RangeIndex(18))
    # An average over the three batches, so no longer the reference batch shifted by 0.1.
    assert not np.allclose(four["reference_trajectory"], batches["y"].iloc[::2])


@pytest.mark.parametrize("reference_batch", ["long", "one"], ids=["short-batch", "short-reference"])
def test_resample_to_reference_rejects_a_batch_of_one_row(reference_batch: str) -> None:
    """One row has no duration to rescale, so it is refused by name instead of failing inside scipy (#513)."""
    batches = {"long": _warped_batch(30), "one": _warped_batch(1)}
    with pytest.raises(ValueError, match=r"every batch to have at least 4 rows.*\{'one': 1\}"):
        resample_to_reference(batches, columns_to_align=["a", "b"], reference_batch=reference_batch)


@pytest.mark.parametrize("n_rows", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("kind", ["linear", "nearest", "zero", "quadratic", "cubic", 0, 1, 4])
def test_the_length_check_is_what_the_interpolation_needs(kind: str | int, n_rows: int) -> None:
    """A batch is refused, by name, exactly when scipy itself cannot interpolate that many rows (BAT-22)."""
    x = np.linspace(0.0, 1.0, n_rows)
    batches = {"long": _warped_batch(9), "short": _warped_batch(n_rows)}
    settings = {"interpolate_kind": kind}
    try:
        expected = interp1d(x, batches["short"]["a"], kind=kind)(np.linspace(0.0, 1.0, 9))
    except ValueError:
        with pytest.raises(ValueError, match=rf"\{{'short': {n_rows}\}}\. Take only .*, or pass settings=.*'linear'"):
            resample_to_reference(batches, ["a", "b"], reference_batch="long", settings=settings)
    else:
        resampled = resample_to_reference(batches, ["a", "b"], reference_batch="long", settings=settings)
        np.testing.assert_allclose(resampled["short"]["a"], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind", ["cubicc", -1, 2.5, None])
def test_an_unknown_interpolation_is_refused_with_the_kinds_it_can_be(kind: object) -> None:
    batches = {"x": _warped_batch(30), "y": _warped_batch(36)}
    expected = r"is not recognized; expected one of \['linear', .*'cubic', .*or the order of a spline"
    with pytest.raises(ValueError, match=r"settings\['interpolate_kind'\]=.*" + expected):
        resample_to_reference(batches, ["a", "b"], "x", {"interpolate_kind": kind})
    with pytest.raises(ValueError, match=r"settings\['interpolate_method'\]=.*" + expected):
        batch_dtw(batches, ["a", "b"], "x", {"show_progress": False, "interpolate_method": kind})


def test_batch_dtw_refuses_a_reference_too_short_for_its_interpolation() -> None:
    """Only the reference's rows are interpolated: a shorter batch is warped onto them (BAT-22)."""
    batches = {"x": _warped_batch(30), "y": _warped_batch(8), "tiny": _warped_batch(3)}
    settings = {"show_progress": False, "subsample": 3}
    with pytest.raises(
        ValueError,
        match=r"batch_dtw needs the reference batch.* at least 4 rows.*\{'y': 3\}.*'interpolate_method': 'linear'",
    ):
        batch_dtw(batches, ["a", "b"], reference_batch="y", settings=settings)
    linear = batch_dtw(batches, ["a", "b"], "y", {**settings, "interpolate_method": "linear"})
    assert {len(frame) for frame in linear["aligned_batch_dfdict"].values()} == {100}
    assert len(batch_dtw(batches, ["a", "b"], "x", {"show_progress": False})["aligned_batch_dfdict"]["tiny"]) == 100


def test_resample_to_reference_puts_every_batch_on_the_reference_length() -> None:
    """Two rows are enough for a linear interpolation onto the reference's rows."""
    batches = {"long": _warped_batch(30), "two": _warped_batch(2)}
    out = resample_to_reference(
        batches, columns_to_align=["a", "b"], reference_batch="long", settings={"interpolate_kind": "linear"}
    )
    assert {batch_id: frame.shape for batch_id, frame in out.items()} == {"long": (30, 2), "two": (30, 2)}


@pytest.mark.parametrize(
    "call",
    [
        lambda batches: resample_to_reference(batches, columns_to_align=["a", "b"], reference_batch="x"),
        lambda batches: find_reference_batch(batches, ["a", "b"], settings={"judged_rows": "fitted"}),
    ],
    ids=["resample-to-reference", "find-reference-batch"],
)
def test_a_missing_value_is_refused_by_batch_and_tag(call: object) -> None:
    """One NaN made the whole resampled tag NaN under the default cubic interpolation (#1184).

    It is refused, naming the batch and the tag, as ``batch_dtw`` refuses one, and the caller is
    pointed at ``fill_gaps``, which says how long a gap it bridges.
    """
    gappy = _warped_batch(36)
    gappy.loc[5, "a"] = np.nan
    batches = {"x": _warped_batch(30), "y": gappy, "z": _warped_batch(42)}

    with pytest.raises(ValueError, match=r"cannot resample a tag with missing values; .*\{'y': \['a'\]\}.*fill_gaps"):
        call(batches)  # type: ignore[operator]


@pytest.mark.parametrize(
    ("call", "broken", "match"),
    [
        (
            lambda batches: batch_dtw(batches, ["a", "b"], reference_batch="x", settings={"show_progress": False}),
            _warped_batch(36).assign(b=np.nan),
            r"No missing values allowed\. Missing values found in y\.",
        ),
        (
            lambda batches: find_reference_batch(batches, ["a", "b"]),
            _warped_batch(36).assign(b="text"),
            r"All columns must be a numeric type\. Differs in y\.",
        ),
    ],
    ids=["batch-dtw-missing-values", "find-reference-batch-non-numeric"],
)
def test_invalid_batches_are_rejected_by_name(call: object, broken: pd.DataFrame, match: str) -> None:
    """The batch-dict validation raises from the caller and names the offending batch."""
    with pytest.raises(ValueError, match=match):
        call({"x": _warped_batch(30), "y": broken})  # type: ignore[operator]


class TestScalingRejectsUnsupportedContainers:
    """The scaling functions take a dict of per-batch frames. Regression tests for #560.

    A single wide DataFrame used to pass the column-resolution branch and then fail
    inside the loop with ``AttributeError: 'Series' object has no attribute
    'columns'``, because ``DataFrame.items()`` yields ``(column, Series)`` pairs.
    """

    @staticmethod
    def _wide_frame() -> pd.DataFrame:
        return pd.DataFrame({"temp": [10.0, 11, 12], "press": [1.0, 2, 3]})

    def test_determine_scaling_rejects_a_dataframe(self) -> None:
        with pytest.raises(TypeError, match=r"determine_scaling expects `batches` as a dict"):
            determine_scaling(self._wide_frame())

    def test_apply_scaling_rejects_a_dataframe(self) -> None:
        with pytest.raises(TypeError, match=r"apply_scaling expects `batches` as a dict"):
            apply_scaling(self._wide_frame(), scale_df=None)

    def test_reverse_scaling_rejects_a_dataframe(self) -> None:
        with pytest.raises(TypeError, match=r"reverse_scaling expects `batches` as a dict"):
            reverse_scaling(self._wide_frame(), scale_df=None)

    def test_the_message_names_the_conversion(self) -> None:
        """The error is actionable: it says how to turn the frame into the right shape."""
        with pytest.raises(TypeError, match=r"dict\(tuple\(df\.groupby\(batch_col\)\)\)"):
            determine_scaling(self._wide_frame())

    def test_non_mapping_input_is_rejected(self) -> None:
        with pytest.raises(TypeError, match=r"got list"):
            determine_scaling([self._wide_frame()])

    def test_empty_dict_without_explicit_columns_raises(self) -> None:
        with pytest.raises(ValueError, match=r"cannot resolve `columns_to_align` from an empty"):
            determine_scaling({})

    def test_dict_input_is_unaffected(self, dryer_data: dict) -> None:
        """The supported path keeps working, and still resolves columns from batch one."""
        scale_df = determine_scaling(dryer_data)
        assert list(scale_df.columns) == ["Range", "Minimum"]
        assert not scale_df.empty


_DRYER_ALIGN_COLUMNS = [
    "AgitatorPower",
    "AgitatorTorque",
    "JacketTemperatureSP",
    "JacketTemperature",
    "DryerTemp",
]


class TestBatchDtwDistancesOutput:
    """`batch_dtw` reports each batch's distance to the reference (#199).

    The per-batch distances were computed on every iteration and thrown away, so there
    was no way to see which batches aligned badly. They come from the `DTWresult`
    objects already returned, so nothing extra is computed.
    """

    def _run(self, dryer_data: dict, **extra_settings: object) -> dict:
        settings = {"robust": False, "tolerance": 0.1, "show_progress": False}
        settings.update(extra_settings)
        return batch_dtw(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS, reference_batch=2, settings=settings)

    def test_distances_are_reported_for_every_batch(self, dryer_data: dict) -> None:
        outputs = self._run(dryer_data)
        distances = outputs["distances"]

        assert list(distances.columns) == ["Distance", "Normalized distance"]
        assert len(distances) == len(outputs["aligned_batch_objects"]) == 71
        assert distances.index.name == "batch_id"
        assert (distances >= 0).to_numpy().all()

    def test_the_reference_batch_has_zero_distance_to_itself(self, dryer_data: dict) -> None:
        distances = self._run(dryer_data)["distances"]

        assert distances.loc[2, "Distance"] == pytest.approx(0.0)
        assert distances.loc[2, "Normalized distance"] == pytest.approx(0.0)

    def test_distances_agree_with_the_result_objects(self, dryer_data: dict) -> None:
        """They are read from the DTWresults, not recomputed, so they must match exactly."""
        outputs = self._run(dryer_data)

        for batch_id, result in outputs["aligned_batch_objects"].items():
            assert outputs["distances"].loc[batch_id, "Distance"] == result.distance
            assert outputs["distances"].loc[batch_id, "Normalized distance"] == result.normalized_distance

    def test_normalizing_changes_the_ranking_of_unequal_length_batches(self, dryer_data: dict) -> None:
        """The normalized column divides by the steps of the path, so it is the comparable one."""
        distances = self._run(dryer_data)["distances"]
        lengths = {bid: df.shape[0] for bid, df in dryer_data.items()}

        assert min(lengths.values()) != max(lengths.values()), "fixture must hold unequal lengths"
        # The two orderings are not the same, which is the point of reporting both.
        assert list(distances["Distance"].nlargest(10).index) != list(
            distances["Normalized distance"].nlargest(10).index
        )


class TestBatchDtwWeightingSetting:
    """`settings["weighting"]` selects how deviations accumulate (#199).

    The default stays "quadratic", the published Kassidas choice, whose reciprocal is an
    inverse-variance weight and so matches the Mahalanobis form of the weighted DTW
    distance. "absolute" is offered for comparison.
    """

    def _weights(self, dryer_data: dict, **extra_settings: object) -> pd.DataFrame:
        settings = {"robust": False, "tolerance": 0.1, "show_progress": False}
        settings.update(extra_settings)
        return batch_dtw(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS, reference_batch=2, settings=settings)[
            "weight_history"
        ]

    def test_the_default_is_quadratic_and_unchanged(self, dryer_data: dict) -> None:
        """Pinned against the values this produced before the setting existed."""
        implicit = self._weights(dryer_data)
        explicit = self._weights(dryer_data, weighting="quadratic")

        assert implicit.iloc[-1].to_numpy() == pytest.approx(explicit.iloc[-1].to_numpy(), rel=1e-12)
        # Captured from this fixture; rel=1e-6 is far tighter than the ~50% the
        # "absolute" functional moves these by, while leaving room for platform float
        # noise in an iterative DTW across the CI matrix.
        assert implicit.iloc[-1].to_numpy() == pytest.approx(
            [
                0.48684365176347233,
                1.372434900728356,
                0.987884606056083,
                0.915196609356401,
                1.2376402320956883,
            ],
            rel=1e-6,
        )

    def test_absolute_gives_a_different_fixed_point(self, dryer_data: dict) -> None:
        """Measured, not assumed: it widens the weight spread here rather than flattening it."""
        quadratic = self._weights(dryer_data).iloc[-1].to_numpy()
        absolute = self._weights(dryer_data, weighting="absolute").iloc[-1].to_numpy()

        assert absolute != pytest.approx(quadratic, rel=1e-6)
        spread = lambda weights: weights.max() / weights.min()  # noqa: E731
        assert spread(absolute) > spread(quadratic)

    def test_an_unrecognised_weighting_is_rejected(self, dryer_data: dict) -> None:
        """Without this it fell silently into the absolute branch."""
        with pytest.raises(ValueError, match=r"weighting'\]='geometric' is not recognized"):
            self._weights(dryer_data, weighting="geometric")


class TestFullBand:
    """The default band, which must reproduce the behavior from before #197."""

    def test_it_admits_every_reference_row(self) -> None:
        band = full_band(n_test=4, n_ref=7)

        assert band.shape == (4, 2)
        assert band.dtype == np.int64
        assert band[:, 0].tolist() == [0, 0, 0, 0]
        assert band[:, 1].tolist() == [7, 7, 7, 7]

    def test_it_is_what_band_none_resolves_to(self) -> None:
        assert np.array_equal(resolve_band(None, 5, 9), full_band(5, 9))

    def test_the_default_cost_matrix_is_unchanged_by_the_band_machinery(self) -> None:
        """Passing the full band explicitly must give bit-identical numbers to passing nothing."""
        rng = np.random.default_rng(7)
        test, ref, weights = rng.normal(size=(23, 3)), rng.normal(size=(31, 3)), np.eye(3)

        implicit = distance_matrix(test, ref, weights)
        explicit = distance_matrix(test, ref, weights, band=full_band(23, 31))

        assert np.array_equal(implicit, explicit, equal_nan=True)
        assert not np.isnan(implicit).any(), "an unconstrained matrix has no unreachable cells"


class TestSakoeChibaBand:
    """A fixed-width corridor around the diagonal (#197)."""

    def test_it_centres_on_the_diagonal_between_unequal_lengths(self) -> None:
        """With 5 test samples and 9 reference rows the center advances 2 rows per sample."""
        band = sakoe_chiba_band(n_test=5, n_ref=9, window=2)

        centres = (band[:, 0] + band[:, 1] - 1) / 2
        assert centres.tolist() == [1.0, 2.0, 4.0, 6.0, 7.0]

    def test_both_corners_are_always_admitted(self) -> None:
        for n_test, n_ref, window in ((10, 10, 1), (10, 40, 1), (40, 10, 1), (3, 97, 0.01)):
            band = sakoe_chiba_band(n_test, n_ref, window)
            assert band[0, 0] == 0, (n_test, n_ref, window)
            assert band[-1, 1] == n_ref, (n_test, n_ref, window)

    def test_the_radius_is_floored_at_the_diagonal_step(self) -> None:
        """A one-row corridor across a steep diagonal would leave gaps no path can cross."""
        band = sakoe_chiba_band(n_test=5, n_ref=41, window=1)

        validate_band(band, 5, 41)  # would raise if the flooring were absent
        assert (band[:, 1] - band[:, 0]).min() > 1

    def test_an_integer_window_counts_rows_and_a_float_counts_fraction(self) -> None:
        rows = sakoe_chiba_band(n_test=21, n_ref=21, window=2)
        fraction = sakoe_chiba_band(n_test=21, n_ref=21, window=0.1)  # 0.1 * 20 = 2 rows

        assert np.array_equal(rows, fraction)

    def test_a_bool_window_is_rejected(self) -> None:
        """`True` would silently mean a one-row radius."""
        with pytest.raises(TypeError, match="must be an int"):
            sakoe_chiba_band(10, 10, window=True)

    @pytest.mark.parametrize(
        ("window", "message"), [(0, "at least 1"), (-3, "at least 1"), (0.0, r"\(0, 1\]"), (1.5, r"\(0, 1\]")]
    )
    def test_a_window_outside_its_range_is_rejected(self, window: float, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            sakoe_chiba_band(10, 10, window=window)

    def test_a_wide_enough_window_recovers_the_unconstrained_distance(self) -> None:
        rng = np.random.default_rng(11)
        test, ref, weights = rng.normal(size=(30, 3)), rng.normal(size=(34, 3)), np.eye(3)

        unconstrained = backtrack_optimal_path(distance_matrix(test, ref, weights))[1]
        wide = backtrack_optimal_path(distance_matrix(test, ref, weights, band=sakoe_chiba(1.0)))[1]

        assert wide == unconstrained

    def test_a_narrow_window_can_only_cost_more(self) -> None:
        """The corridor is a subset of the search space, so the optimum cannot improve."""
        rng = np.random.default_rng(11)
        test, ref, weights = rng.normal(size=(30, 3)), rng.normal(size=(34, 3)), np.eye(3)

        unconstrained = backtrack_optimal_path(distance_matrix(test, ref, weights))[1]
        narrow = backtrack_optimal_path(distance_matrix(test, ref, weights, band=sakoe_chiba(2)))[1]

        assert narrow > unconstrained

    def test_out_of_band_cells_are_left_unreachable(self) -> None:
        rng = np.random.default_rng(3)
        test, ref, weights = rng.normal(size=(20, 2)), rng.normal(size=(20, 2)), np.eye(2)

        D = distance_matrix(test, ref, weights, band=sakoe_chiba(3))

        assert np.isnan(D).any(), "a constrained matrix has unreachable cells"
        assert not np.isnan(D[0, 0])
        assert not np.isnan(D[-1, -1])


class TestItakuraBand:
    """A slope-bounded parallelogram (#197)."""

    def test_the_corner_columns_are_one_cell_wide(self) -> None:
        band = resolve_band(itakura(max_slope=2.0), n_test=12, n_ref=12)

        assert band[0].tolist() == [0, 1]
        assert band[-1].tolist() == [11, 12]

    def test_it_is_widest_in_the_middle(self) -> None:
        """A fixed-width corridor does not do this, which is what separates the two."""
        widths = np.diff(itakura_band(n_test=21, n_ref=21, max_slope=2.0), axis=1).ravel()

        assert widths.argmax() not in (0, len(widths) - 1)
        assert widths[len(widths) // 2] > widths[0]

    def test_no_column_is_empty_for_unequal_lengths(self) -> None:
        """Rounding the edges inwards empties a column whose corridor is under one row wide."""
        band = itakura_band(n_test=40, n_ref=97, max_slope=2.0)

        validate_band(band, 40, 97)
        assert (band[:, 1] - band[:, 0]).min() >= 1

    def test_a_slope_below_one_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"at least 1\.0"):
            itakura_band(10, 10, max_slope=0.9)

    def test_very_unequal_lengths_are_refused_and_point_at_sakoe_chiba(self) -> None:
        """Its corner columns are one cell wide, so a steep climb has nowhere to start."""
        with pytest.raises(ValueError, match=r"at any slope.*Sakoe-Chiba"):
            itakura_band(n_test=2, n_ref=40, max_slope=5.0)

    @pytest.mark.parametrize(("n_test", "n_ref"), [(3, 12), (5, 40), (12, 97), (40, 97)])
    def test_the_slope_the_refusal_advises_is_actually_accepted(self, n_test: int, n_ref: int) -> None:
        """A threshold quoted from a closed form and then rounded for display can fall below it."""
        with pytest.raises(ValueError, match="Use max_slope") as caught:
            itakura_band(n_test, n_ref, max_slope=1.0)

        advised = float(str(caught.value).split("Use max_slope >= ")[-1].rstrip("."))
        itakura_band(n_test, n_ref, max_slope=advised)  # must not raise


class TestBandValidation:
    """`validate_band` rejects a corridor no monotone warping path can follow (#197)."""

    def test_the_wrong_shape_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"shape \(4, 2\)"):
            validate_band(np.zeros((3, 2), dtype=np.int64), n_test=4, n_ref=6)

    def test_an_empty_column_is_rejected(self) -> None:
        band = full_band(4, 6)
        band[2] = [3, 3]
        with pytest.raises(ValueError, match="empty at test sample 2"):
            validate_band(band, 4, 6)

    def test_non_monotone_bounds_are_rejected(self) -> None:
        band = np.array([[0, 6], [2, 6], [1, 6], [0, 6]], dtype=np.int64)
        with pytest.raises(ValueError, match="non-decreasing"):
            validate_band(band, 4, 6)

    def test_a_band_missing_the_starting_cell_is_rejected(self) -> None:
        band = full_band(4, 6)
        band[:, 0] = 1
        with pytest.raises(ValueError, match="starting cell"):
            validate_band(band, 4, 6)

    def test_a_band_missing_the_final_cell_is_rejected(self) -> None:
        band = full_band(4, 6)
        band[:, 1] = 5
        with pytest.raises(ValueError, match="final cell"):
            validate_band(band, 4, 6)

    def test_a_disconnected_band_is_rejected(self) -> None:
        """A path steps at most one row per column, so a jump leaves it stranded."""
        band = np.array([[0, 2], [4, 6], [4, 6], [4, 6]], dtype=np.int64)
        with pytest.raises(ValueError, match="disconnected between test samples 0 and 1"):
            validate_band(band, 4, 6)

    def test_rows_outside_the_reference_are_rejected(self) -> None:
        band = np.array([[0, 9], [0, 9], [0, 9], [0, 9]], dtype=np.int64)
        with pytest.raises(ValueError, match=r"within \[0, 6\]"):
            validate_band(band, 4, 6)

    def test_a_float_band_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="integer row bounds"):
            resolve_band(np.zeros((4, 2)), 4, 6)


class TestBacktrackingUnreachableCells:
    """Out-of-band cells are NaN, and NaN used to reach a bare `AssertionError` (#197)."""

    def test_an_unreachable_final_cell_raises_a_named_error(self) -> None:
        D = np.array([[0.0, 1.0], [1.0, np.nan]])

        with pytest.raises(ValueError, match="not reachable"):
            backtrack_optimal_path(D)

    def test_an_unreachable_interior_cell_raises_rather_than_asserting(self) -> None:
        D = np.array([[0.0, np.nan, np.nan], [np.nan, np.nan, np.nan], [np.nan, np.nan, 1.0]])

        with pytest.raises(ValueError, match="no reachable predecessor"):
            backtrack_optimal_path(D)

    def test_ties_still_prefer_the_diagonal_then_the_horizontal(self) -> None:
        """The finite-only selection must not change the unconstrained tie order."""
        D = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

        path, _distance = backtrack_optimal_path(D)

        # All costs equal, so every step takes the diagonal: a two-step path.
        assert path.tolist() == [[0, 0], [1, 1], [2, 2]]


class TestBatchDtwBandSetting:
    """`settings["band"]` constrains the warping path for the whole alignment (#197)."""

    def _run(self, dryer_data: dict, **extra_settings: object) -> dict:
        settings: dict = {"robust": False, "tolerance": 0.1, "show_progress": False}
        settings.update(extra_settings)
        return batch_dtw(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS, reference_batch=2, settings=settings)

    def test_the_default_places_no_constraint(self, dryer_data: dict) -> None:
        implicit = self._run(dryer_data)["weight_history"].iloc[-1].to_numpy()
        explicit = self._run(dryer_data, band=None)["weight_history"].iloc[-1].to_numpy()

        assert implicit == pytest.approx(explicit, rel=1e-12)
        # The same pinned values as the unbanded alignment produces; see
        # TestBatchDtwWeightingSetting.
        assert implicit == pytest.approx(
            [0.48684365176347233, 1.372434900728356, 0.987884606056083, 0.915196609356401, 1.2376402320956883],
            rel=1e-6,
        )

    def test_a_wide_corridor_reproduces_the_unconstrained_alignment(self, dryer_data: dict) -> None:
        """The dryer batches run 89 to 201 samples; a 50% window contains every true warp."""
        unconstrained = self._run(dryer_data)["weight_history"].iloc[-1].to_numpy()
        wide = self._run(dryer_data, band=sakoe_chiba(0.5))["weight_history"].iloc[-1].to_numpy()

        assert wide == pytest.approx(unconstrained, rel=1e-9)

    def test_narrowing_the_corridor_degrades_the_alignment(self, dryer_data: dict) -> None:
        """Measured on this fixture: excluding the true warp makes every batch fit worse."""
        worst = [
            self._run(dryer_data, band=band)["distances"]["Normalized distance"].max()
            for band in (None, sakoe_chiba(0.2), sakoe_chiba(0.1), sakoe_chiba(0.05))
        ]

        assert worst == sorted(worst), f"expected monotone degradation, got {worst}"
        # Batch 23 is the worst in each run: 137 samples against the reference's 129. The distances are
        # those pinned before, divided by the 185 and 142 steps of the two paths, not by 137 + 129.
        assert worst[0] == pytest.approx(0.0714267 * (137 + 129) / 185, rel=1e-4)
        assert worst[-1] == pytest.approx(0.235022 * (137 + 129) / 142, rel=1e-4)

    def test_a_band_of_the_wrong_kind_is_rejected_once(self, dryer_data: dict) -> None:
        with pytest.raises(TypeError, match="is not a band constraint"):
            self._run(dryer_data, band="sakoe-chiba")

    def test_an_impossible_band_explains_itself(self, dryer_data: dict) -> None:
        """The per-batch handler used to discard the cause, which is the actionable part."""
        with pytest.raises(ValueError, match=r"Failed on batch .*starting cell"):
            self._run(dryer_data, band=lambda n_test, n_ref: np.full((n_test, 2), [1, n_ref], dtype=np.int64))


class TestDetermineScalingRobustRange:
    """`settings["robust_range"]` chooses the robust per-batch range (#198).

    The old TODO asked whether `f_iqr` would work here instead of q98 - q02. It does,
    but it is not interchangeable, so it is offered rather than substituted.
    """

    def test_the_default_is_q98_minus_q02(self, dryer_data: dict) -> None:
        implicit = determine_scaling(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS)
        explicit = determine_scaling(
            dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS, settings={"robust_range": "q98-q02"}
        )

        assert np.array_equal(implicit.to_numpy(), explicit.to_numpy(), equal_nan=True)

    def test_the_iqr_is_narrower_on_every_tag(self, dryer_data: dict) -> None:
        """It spans the middle half of a batch, against nearly all of it."""
        wide = determine_scaling(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS)["Range"]
        iqr = determine_scaling(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS, settings={"robust_range": "iqr"})[
            "Range"
        ]

        narrower = iqr.loc[_DRYER_ALIGN_COLUMNS] < wide.loc[_DRYER_ALIGN_COLUMNS]
        assert narrower.all(), f"expected the IQR to be narrower everywhere, got {iqr / wide}"

    def test_the_two_are_not_a_uniform_rescale(self, dryer_data: dict) -> None:
        """The default is not simply switched because the tags move by different factors."""
        wide = determine_scaling(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS)["Range"]
        iqr = determine_scaling(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS, settings={"robust_range": "iqr"})[
            "Range"
        ]

        ratio = (wide / iqr).loc[_DRYER_ALIGN_COLUMNS]
        assert ratio.max() / ratio.min() > 1.5, f"expected tag-dependent ratios, got {ratio.to_dict()}"

    def test_robust_false_ignores_the_setting(self, dryer_data: dict) -> None:
        raw = determine_scaling(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS, settings={"robust": False})
        also_raw = determine_scaling(
            dryer_data,
            columns_to_align=_DRYER_ALIGN_COLUMNS,
            settings={"robust": False, "robust_range": "iqr"},
        )

        assert np.array_equal(raw.to_numpy(), also_raw.to_numpy(), equal_nan=True)

    def test_an_unrecognized_range_is_rejected(self, dryer_data: dict) -> None:
        with pytest.raises(ValueError, match=r"robust_range'\]='mad' is not recognized"):
            determine_scaling(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS, settings={"robust_range": "mad"})


class TestDetermineScalingZeroRangeWarning:
    """A batch in which a tag is flat has no range for it; that is no longer silent (#198).

    `docs/development/error_handling.rst` names a dropped constant column as a
    `warnings.warn` case, and the IQR option makes it more likely: a tag holding one
    value for over half a batch has no interquartile spread at all.
    """

    def test_a_tag_flat_in_some_batches_is_reported_once_for_the_whole_call(self, dryer_data: dict) -> None:
        with pytest.warns(UserWarning, match="tags with a zero range") as caught:
            determine_scaling(dryer_data)

        assert len(caught) == 1, "one aggregated warning, not one per batch"
        assert "'DifferentialPressure' (16 of 71 batches)" in str(caught[0].message)

    def test_the_identifier_column_is_not_reported_because_it_is_not_aligned(self, dryer_data: dict) -> None:
        """It used to head this warning on every default call, before it was excluded.

        `batch_id` is flat in every batch, so column resolution now drops it and it never
        reaches the zero-range substitution. `DifferentialPressure` is the real case: flat
        in 16 of the 71 batches and varying in the rest, so it is aligned and reported.
        """
        with pytest.warns(UserWarning, match="tags with a zero range") as caught:
            determine_scaling(dryer_data)

        assert "batch_id" not in str(caught[0].message)

    def test_tags_that_vary_produce_no_warning(self, dryer_data: dict) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            determine_scaling(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS)

    def test_the_iqr_collapses_more_often_than_q98_q02(self, dryer_data: dict) -> None:
        """Measured on this fixture: the same tag, in more batches."""
        columns = [*_DRYER_ALIGN_COLUMNS, "DifferentialPressure"]

        def collapse_count(robust_range: str) -> int:
            with pytest.warns(UserWarning, match="DifferentialPressure") as caught:
                determine_scaling(dryer_data, columns_to_align=columns, settings={"robust_range": robust_range})
            return int(str(caught[0].message).split("(")[1].split(" of ")[0])

        assert collapse_count("q98-q02") == 16
        assert collapse_count("iqr") == 21


class TestBatchDtwTermination:
    """A tighter tolerance runs more iterations, and the weights settle (#197)."""

    def _history(self, dryer_data: dict, tolerance: float) -> pd.DataFrame:
        return batch_dtw(
            dryer_data,
            columns_to_align=_DRYER_ALIGN_COLUMNS,
            reference_batch=2,
            settings={"robust": False, "tolerance": tolerance, "show_progress": False},
        )["weight_history"]

    @pytest.mark.slow
    def test_a_tighter_tolerance_runs_more_iterations(self, dryer_data: dict) -> None:
        counts = [self._history(dryer_data, tolerance).shape[0] for tolerance in (1.0, 0.06, 0.01)]

        assert counts == [1, 3, 11]

    @pytest.mark.slow
    def test_every_run_starts_from_unit_weights(self, dryer_data: dict) -> None:
        for tolerance in (1.0, 0.06, 0.01):
            history = self._history(dryer_data, tolerance)
            assert history.iloc[0].to_numpy() == pytest.approx([1, 1, 1, 1, 1])

    @pytest.mark.slow
    def test_the_iterations_are_a_prefix_of_the_tighter_run(self, dryer_data: dict) -> None:
        """The same fixed-point iteration, stopped earlier: tolerance only decides when."""
        loose = self._history(dryer_data, 0.06).to_numpy()
        tight = self._history(dryer_data, 0.01).to_numpy()

        assert loose == pytest.approx(tight[: loose.shape[0], :], rel=1e-9)


class TestNonNumericBatchIdentifiers:
    """Batch identifiers need not be numbers, and the identifier column is not a tag (#197)."""

    @staticmethod
    def _with_string_ids(dryer_data: dict) -> dict:
        """Relabel the bundled batches with string identifiers, changing nothing else."""
        relabelled = {}
        for batch_id, batch in dryer_data.items():
            frame = batch.copy()
            frame["batch_id"] = f"B{batch_id}"
            relabelled[f"B{batch_id}"] = frame
        return relabelled

    def _run(self, batches: dict, reference: object) -> dict:
        return batch_dtw(
            batches,
            columns_to_align=_DRYER_ALIGN_COLUMNS,
            reference_batch=reference,
            settings={"show_progress": False, "maximum_iterations": 4, "tolerance": 0.1, "robust": False},
        )

    @pytest.mark.slow
    def test_string_identifiers_align_to_the_same_numbers_as_integer_ones(self, dryer_data: dict) -> None:
        """Two failures used to sit on this path: a TypeError in each of two functions."""
        integers = self._run(dryer_data, 2)
        strings = self._run(self._with_string_ids(dryer_data), "B2")

        assert integers["weight_history"].iloc[-1].to_numpy() == pytest.approx(
            strings["weight_history"].iloc[-1].to_numpy(), rel=1e-12
        )
        # Compared as sets: string keys order differently from integer ones, and the
        # ordering of the output dict is not what this test is about.
        assert set(strings["aligned_batch_dfdict"]) == {f"B{key}" for key in integers["aligned_batch_dfdict"]}
        for key, aligned in integers["aligned_batch_dfdict"].items():
            assert strings["aligned_batch_dfdict"][f"B{key}"][_DRYER_ALIGN_COLUMNS].to_numpy() == pytest.approx(
                aligned[_DRYER_ALIGN_COLUMNS].to_numpy(), rel=1e-12
            )

    def test_determine_scaling_takes_the_minimum_only_over_the_aligned_columns(self, dryer_data: dict) -> None:
        """Over every column it raised on a string identifier, and reported rows never scaled."""
        scale_df = determine_scaling(
            self._with_string_ids(dryer_data), columns_to_align=_DRYER_ALIGN_COLUMNS, settings={"robust": False}
        )

        assert list(scale_df.index) == _DRYER_ALIGN_COLUMNS
        assert not scale_df.isna().to_numpy().any(), "no row should carry a Minimum without a Range"

    def test_align_with_path_carries_a_label_column_through_unaveraged(self) -> None:
        """Averaging an identifier is meaningless even when it happens to be a number."""
        batch = pd.DataFrame({"batch_id": ["B7"] * 4, "temp": [10.0, 20.0, 30.0, 40.0]})
        # Rows 1 and 2 of the batch both map to reference index 1, so they are averaged.
        md_path = np.array([[0, 0], [1, 1], [1, 2], [2, 3]])

        synced = align_with_path(md_path, batch)

        assert list(synced.columns) == ["batch_id", "temp"]
        assert list(synced["batch_id"]) == ["B7", "B7", "B7"]
        assert synced["temp"].tolist() == [10.0, 25.0, 40.0]


class TestInterpolationAxisResolution:
    """The resampled percentage axis takes any resolution (#197)."""

    def _rows(self, dryer_data: dict, maximum: float, delta: float) -> int:
        subset = {key: dryer_data[key] for key in list(dryer_data)[:4]}
        outputs = batch_dtw(
            subset,
            columns_to_align=_DRYER_ALIGN_COLUMNS,
            reference_batch=next(iter(subset)),
            settings={
                "show_progress": False,
                "maximum_iterations": 3,
                "interpolate_time_axis_maximum": maximum,
                "interpolate_time_axis_delta": delta,
            },
        )
        return len(next(iter(outputs["aligned_batch_dfdict"].values())))

    @pytest.mark.slow
    @pytest.mark.parametrize(
        ("maximum", "delta", "expected"), [(100, 1, 100), (100, 0.5, 200), (100, 2, 50), (50, 1, 50)]
    )
    def test_a_delta_that_divides_the_maximum(
        self, dryer_data: dict, maximum: float, delta: float, expected: int
    ) -> None:
        assert self._rows(dryer_data, maximum, delta) == expected

    @pytest.mark.slow
    @pytest.mark.parametrize(("maximum", "delta", "expected"), [(100, 0.3, 334), (100, 7, 15)])
    def test_a_delta_that_does_not_divide_the_maximum(
        self, dryer_data: dict, maximum: float, delta: float, expected: int
    ) -> None:
        """These raised a bare AssertionError, and under `python -O` extrapolated silently."""
        assert self._rows(dryer_data, maximum, delta) == expected

    @pytest.mark.parametrize(
        ("maximum", "delta", "message"),
        [
            (100, 0, "must both be positive"),
            (0, 1, "must both be positive"),
            (100, -1, "must both be positive"),
            (10, 10, "must be smaller than"),
            (10, 20, "must be smaller than"),
        ],
    )
    def test_an_axis_that_cannot_be_built_is_rejected_up_front(
        self, dryer_data: dict, maximum: float, delta: float, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            self._rows(dryer_data, maximum, delta)


class TestBatchWeighting:
    """`settings["batch_weighting"]` downweights badly aligned batches (#199)."""

    def _run(self, dryer_data: dict, batch_weighting: str) -> dict:
        return batch_dtw(
            dryer_data,
            columns_to_align=_DRYER_ALIGN_COLUMNS,
            reference_batch=2,
            settings={
                "robust": False,
                "tolerance": 0.1,
                "show_progress": False,
                "batch_weighting": batch_weighting,
            },
        )

    def test_equal_weighting_gives_every_batch_exactly_one(self, dryer_data: dict) -> None:
        """Exactly 1.0, so multiplying by it is a no-op and the default cannot drift."""
        aligned = self._run(dryer_data, "equal")["aligned_batch_objects"]

        weights = _batch_weights(aligned, "equal")
        assert weights.tolist() == [1.0] * len(aligned)

    def test_the_default_is_equal_weighting(self, dryer_data: dict) -> None:
        implicit = batch_dtw(
            dryer_data,
            columns_to_align=_DRYER_ALIGN_COLUMNS,
            reference_batch=2,
            settings={"robust": False, "tolerance": 0.1, "show_progress": False},
        )["weight_history"]

        assert implicit.iloc[-1].to_numpy() == pytest.approx(
            self._run(dryer_data, "equal")["weight_history"].iloc[-1].to_numpy(), rel=1e-12
        )

    def test_huber_downweights_the_batches_the_distances_output_flags(self, dryer_data: dict) -> None:
        """The diagnostic from #570 and the weighting must agree on which batches are worst."""
        outputs = self._run(dryer_data, "huber")
        aligned = outputs["aligned_batch_objects"]

        weights = pd.Series(_batch_weights(aligned, "huber"), index=list(aligned))
        worst_by_distance = set(outputs["distances"]["Normalized distance"].nlargest(3).index)

        assert set(weights.nsmallest(3).index) == worst_by_distance

    def test_huber_leaves_the_bulk_of_batches_at_full_weight(self, dryer_data: dict) -> None:
        """A robust weight should touch the tail, not reshape the whole set."""
        aligned = self._run(dryer_data, "huber")["aligned_batch_objects"]

        weights = _batch_weights(aligned, "huber")
        at_full_weight = int((weights >= weights.max() - 1e-12).sum())
        assert at_full_weight > len(weights) / 2
        assert at_full_weight < len(weights), "something must be downweighted on this fixture"

    def test_no_batch_is_ever_silenced(self, dryer_data: dict) -> None:
        """Huber never reaches zero, so a downweighted batch can recover next iteration."""
        aligned = self._run(dryer_data, "huber")["aligned_batch_objects"]

        assert _batch_weights(aligned, "huber").min() > 0.0

    def test_the_weights_average_to_one(self, dryer_data: dict) -> None:
        """Which keeps the accumulated deviations on the magnitude equal weighting gives."""
        aligned = self._run(dryer_data, "huber")["aligned_batch_objects"]

        assert float(np.mean(_batch_weights(aligned, "huber"))) == pytest.approx(1.0)

    def test_huber_changes_the_variable_weights(self, dryer_data: dict) -> None:
        equal = self._run(dryer_data, "equal")["weight_history"].iloc[-1].to_numpy()
        huber = self._run(dryer_data, "huber")["weight_history"].iloc[-1].to_numpy()

        assert huber != pytest.approx(equal, rel=1e-6)

    @staticmethod
    def _results(distances: list[float]) -> dict:
        """Build the minimal stand-ins: one attribute is all `_batch_weights` reads."""

        class _Result:
            def __init__(self, distance: float) -> None:
                self.normalized_distance = distance

        return {index: _Result(distance) for index, distance in enumerate(distances)}

    def test_indistinguishable_batches_fall_back_to_equal_weights(self) -> None:
        """A zero MAD means there is nothing to tell apart, not a reason to divide by zero."""
        assert _batch_weights(self._results([0.5] * 5), "huber").tolist() == [1.0] * 5

    def test_all_non_finite_distances_fall_back_to_equal_weights(self) -> None:
        """With no usable distance there is no basis to rank batches, so none is penalized."""
        assert _batch_weights(self._results([float("nan")] * 4), "huber").tolist() == [1.0] * 4

    def test_a_single_non_finite_distance_is_floored_not_dropped(self) -> None:
        """That batch still counts, at the floor, rather than vanishing from the sum."""
        weights = _batch_weights(self._results([0.01, 0.011, 0.012, 0.013, float("nan")]), "huber")

        assert len(weights) == 5
        assert weights[-1] > 0.0
        assert weights[-1] == weights.min()

    def test_no_batches_gives_no_weights(self) -> None:
        """`zip(..., strict=True)` in the caller needs the lengths to agree even at zero."""
        for batch_weighting in ("equal", "huber"):
            assert _batch_weights({}, batch_weighting).tolist() == []

    def test_an_unrecognized_batch_weighting_is_rejected(self, dryer_data: dict) -> None:
        with pytest.raises(ValueError, match=r"batch_weighting'\]='tukey' is not recognized"):
            self._run(dryer_data, "tukey")


class TestBatchScaler:
    """The fit / transform wrapper over the scaling functions (#199)."""

    def test_it_matches_the_functions_it_wraps(self, dryer_data: dict) -> None:
        scaler = BatchScaler(columns_to_align=_DRYER_ALIGN_COLUMNS)
        scaled = scaler.fit_transform(dryer_data)

        scale_df = determine_scaling(dryer_data, columns_to_align=_DRYER_ALIGN_COLUMNS)
        expected = apply_scaling(dryer_data, scale_df, columns_to_align=_DRYER_ALIGN_COLUMNS)

        assert np.array_equal(scaler.scale_df_.to_numpy(), scale_df.to_numpy(), equal_nan=True)
        for batch_id, frame in expected.items():
            assert np.array_equal(scaled[batch_id].to_numpy(), frame.to_numpy())

    def test_it_round_trips(self, dryer_data: dict) -> None:
        scaler = BatchScaler(columns_to_align=_DRYER_ALIGN_COLUMNS)
        restored = scaler.inverse_transform(scaler.fit_transform(dryer_data))

        for batch_id, frame in dryer_data.items():
            assert restored[batch_id].to_numpy() == pytest.approx(frame[_DRYER_ALIGN_COLUMNS].to_numpy(), abs=1e-10)

    def test_it_accepts_a_melted_frame_when_the_batch_column_is_named(self, dryer_data: dict) -> None:
        """The DataFrame input case the functions reject outright."""
        melted = pd.concat(dryer_data.values(), ignore_index=True)

        from_frame = BatchScaler(columns_to_align=_DRYER_ALIGN_COLUMNS, batch_col="batch_id").fit_transform(melted)
        from_dict = BatchScaler(columns_to_align=_DRYER_ALIGN_COLUMNS).fit_transform(dryer_data)

        assert set(from_frame) == set(from_dict)
        for batch_id, frame in from_dict.items():
            assert np.array_equal(from_frame[batch_id].to_numpy(), frame.to_numpy())

    def test_a_frame_without_a_batch_column_says_what_to_do(self, dryer_data: dict) -> None:
        melted = pd.concat(dryer_data.values(), ignore_index=True)

        with pytest.raises(TypeError, match="no `batch_col`"):
            BatchScaler(columns_to_align=_DRYER_ALIGN_COLUMNS).fit(melted)

    def test_transform_before_fit_raises(self, dryer_data: dict) -> None:
        with pytest.raises(NotFittedError):
            BatchScaler().transform(dryer_data)

    def test_it_follows_the_sklearn_estimator_contract(self, dryer_data: dict) -> None:
        scaler = BatchScaler(columns_to_align=_DRYER_ALIGN_COLUMNS).fit(dryer_data)

        assert sorted(BatchScaler().get_params()) == ["batch_col", "columns_to_align", "robust", "robust_range"]
        assert scaler.n_features_in_ == len(_DRYER_ALIGN_COLUMNS)
        assert scaler.columns_to_align_ == _DRYER_ALIGN_COLUMNS
        # `clone` must give back an unfitted estimator with the same parameters.
        cloned = clone(scaler)
        assert not hasattr(cloned, "scale_df_")
        assert cloned.get_params() == scaler.get_params()

    def test_the_settings_reach_determine_scaling(self, dryer_data: dict) -> None:
        wide = BatchScaler(columns_to_align=_DRYER_ALIGN_COLUMNS).fit(dryer_data)
        iqr = BatchScaler(columns_to_align=_DRYER_ALIGN_COLUMNS, robust_range="iqr").fit(dryer_data)
        raw = BatchScaler(columns_to_align=_DRYER_ALIGN_COLUMNS, robust=False).fit(dryer_data)

        assert (iqr.scale_df_["Range"] < wide.scale_df_["Range"]).all()
        assert not np.array_equal(raw.scale_df_["Range"].to_numpy(), wide.scale_df_["Range"].to_numpy())


class TestCostMatrixDiagonal:
    """The cost matrix computes only the diagonal it needs (#199 follow-up)."""

    @staticmethod
    def _textbook(test: np.ndarray, ref: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Build the cost matrix from the literal Mahalanobis expression, as a reference."""
        columns = [np.diag((row - ref) @ weights @ (row - ref).T) for row in test]
        return np.column_stack(columns)

    def test_it_agrees_with_the_literal_mahalanobis_expression(self) -> None:
        rng = np.random.default_rng(0)
        test, ref = rng.normal(size=(40, 5)), rng.normal(size=(47, 5))
        weights = np.diag(rng.uniform(0.5, 2.0, 5))

        accumulated = distance_matrix(test, ref, weights)
        # `distance_matrix` returns the accumulated cost, so compare the entry that has
        # not yet been accumulated into: the top-left corner is the raw cost there.
        expected = self._textbook(test, ref, weights)
        assert accumulated[0, 0] == pytest.approx(expected[0, 0], rel=1e-12)
        # And the first row accumulates left to right over the raw costs.
        assert accumulated[0, :].tolist() == pytest.approx(np.cumsum(expected[0, :]).tolist(), rel=1e-12)

    @pytest.mark.parametrize(("n_test", "n_ref", "n_tags"), [(50, 57, 3), (200, 193, 5), (120, 120, 11)])
    def test_the_warping_path_is_unchanged_by_the_row_wise_form(self, n_test: int, n_ref: int, n_tags: int) -> None:
        """The per-row diagonal sums in a different order, so this pins that it does not matter."""
        rng = np.random.default_rng(n_test)
        test, ref = rng.normal(size=(n_test, n_tags)), rng.normal(size=(n_ref, n_tags))
        weights = np.diag(rng.uniform(0.5, 2.0, n_tags))

        expected_cost = self._textbook(test, ref, weights)
        accumulated = np.full((n_ref, n_test), np.nan)
        accumulated[0, 0] = expected_cost[0, 0]
        accumulated[0, 1:] = np.cumsum(expected_cost[0, :])[1:]
        accumulated[1:, 0] = np.cumsum(expected_cost[:, 0])[1:]
        for column in range(1, n_test):
            for row in range(1, n_ref):
                accumulated[row, column] = expected_cost[row, column] + np.nanmin(
                    [accumulated[row, column - 1], accumulated[row - 1, column - 1], accumulated[row - 1, column]]
                )

        by_kernel, _ = backtrack_optimal_path(distance_matrix(test, ref, weights))
        by_textbook, _ = backtrack_optimal_path(accumulated)
        assert np.array_equal(by_kernel, by_textbook)

    def test_it_does_not_build_the_square_product(self) -> None:
        """A tall reference against few tags would allocate gigabytes under the old form."""
        rng = np.random.default_rng(1)
        test, ref = rng.normal(size=(30, 2)), rng.normal(size=(4000, 2))
        weights = np.eye(2)

        accumulated = distance_matrix(test, ref, weights)

        assert accumulated.shape == (4000, 30)
        assert np.isfinite(accumulated[-1, -1])


class TestColumnResolution:
    """Only columns that carry a trajectory are aligned (#199)."""

    @staticmethod
    def _batches(**columns: object) -> dict:
        """Two batches, each holding the given columns; scalars become constant columns."""
        return {
            batch_id: pd.DataFrame(
                {name: (value if isinstance(value, list) else [value] * 4) for name, value in columns.items()}
            )
            for batch_id in (1, 2)
        }

    def test_a_non_numeric_column_is_skipped_by_default(self) -> None:
        batches = self._batches(temp=[10.0, 11.0, 12.0, 13.0], operator="alice")

        scale_df = determine_scaling(batches)

        assert list(scale_df.index) == ["temp"]

    def test_a_non_numeric_column_named_explicitly_raises(self) -> None:
        """The caller asked for it by name, so dropping it silently would hide the mistake."""
        batches = self._batches(temp=[10.0, 11.0, 12.0, 13.0], operator="alice")

        # The dtype the message names is object under pandas 2 and str under pandas 3.
        with pytest.raises(ValueError, match=r"can only align numeric columns.*'operator' \((object|str)\)"):
            determine_scaling(batches, columns_to_align=["temp", "operator"])

    def test_a_column_flat_in_every_batch_is_skipped(self) -> None:
        """An identifier looks exactly like this, and it is numeric, so dtype alone misses it."""
        batches = self._batches(temp=[10.0, 11.0, 12.0, 13.0], batch_id=7)

        scale_df = determine_scaling(batches)

        assert list(scale_df.index) == ["temp"]

    def test_a_column_flat_in_only_the_first_batch_is_kept(self) -> None:
        """Every batch is checked, so a tag that starts flat but moves later still counts."""
        batches = {
            1: pd.DataFrame({"temp": [10.0, 11.0, 12.0], "pressure": [5.0, 5.0, 5.0]}),
            2: pd.DataFrame({"temp": [10.0, 11.0, 12.0], "pressure": [5.0, 6.0, 7.0]}),
        }

        scale_df = determine_scaling(batches)

        assert sorted(scale_df.index) == ["pressure", "temp"]

    def test_a_constant_column_named_explicitly_is_left_alone(self) -> None:
        """Constant over these batches does not mean constant in general; the caller may know."""
        batches = self._batches(temp=[10.0, 11.0, 12.0, 13.0], setpoint=50.0)

        with pytest.warns(UserWarning, match="zero range"):
            scale_df = determine_scaling(batches, columns_to_align=["temp", "setpoint"])

        assert sorted(scale_df.index) == ["setpoint", "temp"]

    def test_no_alignable_column_raises_and_lists_what_was_there(self) -> None:
        batches = self._batches(label="a", identifier=3)

        with pytest.raises(ValueError, match=r"found no column to align.*\['label', 'identifier'\]"):
            determine_scaling(batches)

    def test_an_all_nan_column_counts_as_flat(self) -> None:
        """No usable value means no spread, so it carries nothing to align."""
        batches = self._batches(temp=[10.0, 11.0, 12.0, 13.0], broken=[np.nan] * 4)

        scale_df = determine_scaling(batches)

        assert list(scale_df.index) == ["temp"]

    def test_a_column_absent_from_some_batches_is_judged_on_the_rest(self) -> None:
        batches = {
            1: pd.DataFrame({"temp": [10.0, 11.0, 12.0]}),
            2: pd.DataFrame({"temp": [10.0, 11.0, 12.0], "extra": [1.0, 2.0, 3.0]}),
        }

        # `extra` is absent from the first batch, so it is not in the resolved set, which
        # comes from that batch's columns. The point is that checking spread across every
        # batch does not raise on the batch where the column is missing.
        assert list(determine_scaling(batches).index) == ["temp"]


#: The value of a flat tag in each of three batches: the same in all of them, or one per batch.
_FLAT_TAG_LEVELS = {"one-value-in-every-batch": (5.0, 5.0, 5.0), "one-value-per-batch": (5.0, 6.0, 7.0)}


class TestBatchDtwTagWithNoVariance:
    """A tag that does not vary within any batch gets zero weight in the alignment (#1184).

    Its deviation from the average trajectory is zero, or the same at every sample, so it says
    nothing about timing. Kassidas' reciprocal weight gave the flat tag all the weight instead.
    """

    @staticmethod
    def _batches(levels: tuple) -> dict:
        """Three warped batches of unequal length, with a flat tag ``c`` at ``levels[i]`` in batch ``i``."""
        return {
            name: _warped_batch(n_samples).assign(c=level)
            for (name, n_samples), level in zip([("x", 30), ("y", 36), ("z", 42)], levels, strict=True)
        }

    @pytest.mark.parametrize("levels", list(_FLAT_TAG_LEVELS.values()), ids=list(_FLAT_TAG_LEVELS))
    def test_it_gets_zero_weight_and_changes_nothing_else(self, levels: tuple) -> None:
        batches = self._batches(levels)
        settings = {"show_progress": False}
        without = batch_dtw({key: batch[["a", "b"]] for key, batch in batches.items()}, ["a", "b"], "y", settings)

        with pytest.warns(UserWarning, match=r"batch_dtw: .* no variance within any batch.* zero weight: 'c'\."):
            named = batch_dtw(batches, ["a", "b", "c"], "y", settings)

        assert (named["weight_history"]["c"] == 0).all()
        pd.testing.assert_frame_equal(named["weight_history"][["a", "b"]], without["weight_history"])
        pd.testing.assert_frame_equal(named["distances"], without["distances"])

    @pytest.mark.parametrize("levels", list(_FLAT_TAG_LEVELS.values()), ids=list(_FLAT_TAG_LEVELS))
    def test_the_last_average_batch_keeps_it(self, levels: tuple) -> None:
        """The tag is aligned and returned with the others, so the average trajectory holds it too."""
        batches = self._batches(levels)
        settings = {"show_progress": False}
        without = batch_dtw({key: batch[["a", "b"]] for key, batch in batches.items()}, ["a", "b"], "y", settings)
        with pytest.warns(UserWarning, match="zero weight"):
            average = batch_dtw(batches, ["a", "b", "c"], "y", settings)["last_average_batch"]

        assert list(average.columns) == ["a", "b", "c"]
        pd.testing.assert_frame_equal(average[["a", "b"]], without["last_average_batch"])
        assert average["c"].to_numpy() == pytest.approx(np.mean(levels))

    def test_no_tag_that_varies_is_refused(self) -> None:
        """With nothing to weight there is nothing to align on, so it is refused rather than aligned at random."""
        batches = {key: batch[["c"]] for key, batch in self._batches((5.0, 6.0, 7.0)).items()}

        with pytest.raises(ValueError, match=r"There is no variance in columns_to_align: 'c' does not vary"):
            batch_dtw(batches, ["c"], "y", {"show_progress": False})


class TestScaleOfAFlatBatch:
    """A batch in which a tag is flat says nothing of its range, in any units (BAT-12)."""

    @staticmethod
    def _campaign(units: float, n_flat: int) -> dict:
        """Ten batches; ``p`` is flat in the first few and rises by 0.01 in the others."""
        rise = np.linspace(0.0, 0.01, 51)
        return {
            i: pd.DataFrame({"p": units * (np.zeros(51) if i < n_flat else rise), "q": np.linspace(0.0, 1.0, 51)})
            for i in range(10)
        }

    @pytest.mark.parametrize("units", [1.0, 1000.0, 1e-6])
    @pytest.mark.parametrize("n_flat", [1, 6, 9])
    @pytest.mark.parametrize(("robust", "expected"), [(True, 0.0096), (False, 0.01)])
    def test_the_range_is_that_of_the_batches_that_move(
        self, robust: bool, expected: float, n_flat: int, units: float
    ) -> None:
        """By hand: q98 - q02 of a ramp of 0.01 is 0.0096, and its maximum less its minimum 0.01."""
        with pytest.warns(UserWarning, match=rf"'p' \({n_flat} of 10 batches\)"):
            scaling = determine_scaling(self._campaign(units, n_flat), settings={"robust": robust})
        assert scaling.loc["p", "Range"] == pytest.approx(units * expected, rel=1e-9)

    def test_a_tag_flat_in_every_batch_keeps_a_range_of_one(self) -> None:
        with pytest.warns(UserWarning, match=r"'p' \(10 of 10 batches\)"):
            scaling = determine_scaling(self._campaign(1000.0, 10), columns_to_align=["p", "q"])
        assert scaling["Range"].to_dict() == {"p": 1.0, "q": pytest.approx(0.96)}

    def test_the_dryer_range_is_that_of_the_55_batches_that_move(self, dryer_data: dict) -> None:
        tag = "DifferentialPressure"
        per_batch = np.array([np.ptp(batch[tag].to_numpy()) for batch in dryer_data.values()])
        assert (per_batch > 0).sum() == 55
        with pytest.warns(UserWarning, match="16 of 71"):
            scaling = determine_scaling(dryer_data, columns_to_align=[tag], settings={"robust": False})
        assert scaling.loc[tag, "Range"] == pytest.approx(per_batch[per_batch > 0].mean(), rel=1e-12)


@pytest.mark.parametrize("n_test", [25, 50, 100, 200])
def test_the_normalized_distance_does_not_depend_on_the_length_of_the_batch(n_test: int) -> None:
    """A batch that is 0.1 off a flat reference at every sample has a mean local distance of 0.01 (BAT-03)."""
    result = dtw_core(pd.DataFrame({"a": np.full(n_test, 0.1)}), pd.DataFrame({"a": np.zeros(50)}), np.eye(1))
    assert result.normalized_distance == pytest.approx(0.01, rel=1e-12)
    assert result.distance == pytest.approx(0.01 * max(n_test, 50), rel=1e-12)


@pytest.mark.parametrize("cap", [3, 5])
def test_batch_dtw_stops_at_maximum_iterations_and_says_so(cap: int, caplog: pytest.LogCaptureFixture) -> None:
    """The iterations are counted from the log, one line each; the weights still move at tolerance 0 (BAT-02)."""
    batches = {"x": _warped_batch(30), "y": _warped_batch(36) + 0.1, "z": _warped_batch(42)}
    settings = {"show_progress": False, "tolerance": 0, "maximum_iterations": cap}
    with (
        caplog.at_level(logging.DEBUG, logger="process_improve.batch.preprocessing"),
        pytest.warns(RuntimeWarning, match=rf"stopped after {cap} iterations.*above the tolerance of 0"),
    ):
        outputs = batch_dtw(batches, ["a", "b"], "y", settings)
    assert sum(message.startswith("batch_dtw: iteration") for message in caplog.messages) == cap
    assert len(outputs["weight_history"]) == cap


def test_batch_dtw_that_converges_does_not_warn() -> None:
    batches = {"x": _warped_batch(30), "y": _warped_batch(36) + 0.1, "z": _warped_batch(42)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        batch_dtw(batches, ["a", "b"], "y", {"show_progress": False, "tolerance": 5, "maximum_iterations": 3})


@pytest.mark.parametrize("function", ["resample_to_reference", "batch_dtw"])
def test_the_docs_say_which_interpolation_stays_inside_the_range(function: str) -> None:
    """The sentence, against a run of each kind on a valve that is 0 or 1 (BAT-07)."""
    valve = {
        name: pd.DataFrame({"v": np.r_[np.zeros(n // 3), np.ones(n - n // 3)], "w": np.linspace(0, 1, n)})
        for name, n in {"A": 30, "B": 41, "C": 36}.items()
    }
    setting = {"resample_to_reference": "interpolate_kind", "batch_dtw": "interpolate_method"}[function]

    def extremes(**chosen: str) -> tuple[float, float]:
        if function == "batch_dtw":
            settings = {"show_progress": False, "tolerance": 5, **chosen}
            aligned = batch_dtw(valve, ["v", "w"], "A", settings)["aligned_batch_dfdict"]
        else:
            aligned = resample_to_reference(valve, ["v", "w"], "A", chosen)
        values = np.concatenate([frame["v"].to_numpy() for frame in aligned.values()])
        return float(values.min()), float(values.max())

    low, high = extremes()
    assert low < -0.03
    assert high > 1.03
    text = " ".join({"batch_dtw": batch_dtw, "resample_to_reference": resample_to_reference}[function].__doc__.split())
    assert "can go past the values the batch had" in text
    assert '``"linear"``, ``"nearest"`` and ``"previous"`` stay inside the range of the batch' in text
    for kind in ("linear", "nearest", "previous"):
        low, high = extremes(**{setting: kind})
        assert low >= -1e-12
        assert high <= 1 + 1e-12


def test_the_docs_of_find_reference_batch_state_the_rule_it_applies(dryer_data: dict) -> None:
    """A setting it never read is no longer listed, and is still accepted (BAT-27)."""
    text = " ".join(find_reference_batch.__doc__.split())
    assert "SPE is below the model's SPE limit at a confidence level of 50%" in text
    assert "50% of the model limit" not in text
    assert '"method"' not in text
    few = {batch_id: dryer_data[batch_id] for batch_id in list(dryer_data)[:20]}
    chosen = [
        find_reference_batch(few, _DRYER_ALIGN_COLUMNS, {"judged_rows": "fitted", **extra})
        for extra in ({}, {"subsample": 7})
    ]
    assert chosen[0] == chosen[1]


def test_the_docs_of_the_itakura_band_state_the_flat_runs_it_admits() -> None:
    """The two numbers in the docstring, counted cell by cell: 51 samples on one row, against 21 (REST-10)."""

    def longest_flat_run(band: np.ndarray) -> int:
        return max(sum(low <= row < high for low, high in band.tolist()) for row in range(101))

    assert longest_flat_run(itakura_band(101, 101, 2.0)) == 51
    assert longest_flat_run(sakoe_chiba_band(101, 101, 0.1)) == 21
    text = " ".join(itakura_band.__doc__.split())
    assert "``max_slope=2.0`` admits a flat run of 51 samples" in text
    assert "``window=0.1`` one of 21" in text
    assert "forbids" not in text
