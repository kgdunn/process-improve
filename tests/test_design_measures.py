"""Measures read off a design's coded runs: its models, the cost of losing a run, its projections, its fingerprint."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from process_improve.experiments import Factor, compare_designs, design_measures, generate_design
from process_improve.experiments.design_measures import (
    design_classes,
    estimable_models,
    fds_curve,
    fingerprint,
    leverages,
    model_matrix,
    projectivity,
    quadratic_projection,
    relabelling,
    run_loss,
    same_design,
)

SQUARE = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=float)


def coded(design_type: str, k: int, **options) -> np.ndarray:
    """Return a design the library makes, its runs in coded units in standard order."""
    factors = [Factor(name="ABCDEFGHJKLMN"[i], low=-1, high=1) for i in range(k)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a definitive screening design's error degrees of freedom: not tested here
        result = generate_design(factors, design_type=design_type, **options)
    runs = result.design[[f.name for f in factors]].to_numpy(dtype=float)
    return runs[np.argsort(result.run_order)]


# --------------------------------------------------------------------------- the model matrix
def test_the_model_matrix_adds_the_terms_of_each_model_in_turn():
    assert model_matrix(SQUARE, ["numeric"] * 2, "main_effects").shape == (4, 3)
    assert model_matrix(SQUARE, ["numeric"] * 2, "interactions").shape == (4, 4)
    assert model_matrix(SQUARE, ["numeric"] * 2, "quadratic").shape == (4, 6)


def test_a_categorical_factor_enters_with_a_column_per_extra_level():
    runs = np.array([[s, t] for s in (-1.0, 0.0, 1.0) for t in (-1.0, 1.0)])
    matrix = model_matrix(runs, ["categorical", "numeric"], "quadratic")
    assert matrix.shape == (6, 1 + 2 + 1 + 2 + 1), "intercept, two supplier columns, T, their products, T squared"
    assert estimable_models(runs, ["categorical", "numeric"]) == {
        "main_effects": True,
        "interactions": True,
        "quadratic": False,
    }


def test_a_mixture_or_a_missing_setting_has_no_model_matrix():
    simplex = np.eye(3)
    assert model_matrix(simplex, ["mixture"] * 3, "main_effects") is None
    assert set(estimable_models(simplex, ["mixture"] * 3).values()) == {None}
    gap = np.array([[-1, 1], [1, np.nan], [-1, -1], [1, 1]])
    assert set(estimable_models(gap, ["numeric"] * 2).values()) == {None}


def test_a_two_level_factorial_estimates_interactions_but_no_squares():
    assert estimable_models(SQUARE, ["numeric"] * 2) == {"main_effects": True, "interactions": True, "quadratic": False}
    assert estimable_models(SQUARE[:, :1], ["categorical"]) == {
        "main_effects": True,
        "interactions": None,
        "quadratic": None,
    }


# --------------------------------------------------------------------------- losing a run
def test_leverages_add_up_to_the_number_of_coefficients():
    runs = coded("d_optimal", 3, model_type="quadratic", budget=14)
    matrix = model_matrix(runs, ["numeric"] * 3, "quadratic")
    assert leverages(matrix).sum() == pytest.approx(matrix.shape[1])


def test_losing_a_run_scales_the_determinant_by_one_less_its_leverage():
    """The claim the measure rests on: det(X'X) without run i is det(X'X) times (1 - h_i)."""
    runs = coded("d_optimal", 3, model_type="quadratic", budget=14)
    matrix = model_matrix(runs, ["numeric"] * 3, "quadratic")
    h = leverages(matrix)
    whole = np.linalg.det(matrix.T @ matrix)
    for i in range(len(matrix)):
        rest = np.delete(matrix, i, axis=0)
        assert np.linalg.det(rest.T @ rest) == pytest.approx(whole * (1 - h[i]), rel=1e-6, abs=1e-6)
    found = run_loss(runs, ["numeric"] * 3, "quadratic")
    assert found["worst_d_ratio"] == pytest.approx((1 - h.max()) ** (1 / matrix.shape[1]), abs=1e-4)


def test_no_run_of_a_saturated_plackett_burman_design_can_be_lost():
    runs = coded("plackett_burman", 11, n_center_points=0)
    found = run_loss(runs, ["numeric"] * 11, "main_effects")
    assert (found["survives"], found["critical_runs"], found["worst_d_ratio"]) == (False, 12, 0.0)
    assert found["leverage"] == [1.0] * 12


def test_a_center_run_lets_a_two_by_two_factorial_lose_any_run():
    with_center = np.vstack([SQUARE, [0, 0]])
    found = run_loss(with_center, ["numeric"] * 2, "interactions")
    assert (found["survives"], found["critical_runs"]) == (True, 0)
    assert found["leverage"] == [0.95, 0.95, 0.95, 0.95, 0.2]


def test_nothing_is_left_after_the_loss_of_a_critical_run():
    """The only center run of a rotatable design: rounding error, to the power 1/6, was read as 0.3% left."""
    corners = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=float)
    axial = np.sqrt(2) * np.vstack([np.eye(2), -np.eye(2)])
    found = run_loss(np.vstack([corners, axial, np.zeros((1, 2))]), ["numeric"] * 2, "quadratic")
    assert (found["critical_runs"], found["worst_d_ratio"]) == (1, 0.0)


def test_a_model_the_design_does_not_estimate_has_no_run_loss():
    assert run_loss(SQUARE, ["numeric"] * 2, "quadratic") is None
    assert run_loss(np.eye(3), ["mixture"] * 3, "main_effects") is None


# --------------------------------------------------------------------------- the prediction variance
def test_the_fds_curve_rises_between_the_least_and_the_largest_prediction_variance():
    """For a 2^2 in main effects, the variance at x is (1 + x1^2 + x2^2) / 4: from 0.25 at the center to 0.75."""
    curve = fds_curve(SQUARE, ["numeric"] * 2, "main_effects")
    assert len(curve) == 21
    assert curve == sorted(curve)
    assert 0.25 <= curve[0] < 0.26
    assert 0.74 < curve[-1] <= 0.75


def test_the_curve_ends_at_most_at_the_largest_prediction_variance_compare_designs_finds():
    runs = coded("ccd", 3, alpha="face_centered", n_center_points=3)
    g = compare_designs({"ccd": runs}, "quadratic").values["ccd [n=17]"]["g"]
    curve = fds_curve(runs, ["numeric"] * 3, "quadratic")
    assert 0.8 * g < curve[-1] <= g * (1 + 1e-3), "G is searched over a grid with the corners; the curve, over a sample"


def test_replicating_a_design_halves_its_prediction_variance_everywhere():
    once = fds_curve(SQUARE, ["numeric"] * 2, "interactions")
    twice = fds_curve(np.vstack([SQUARE, SQUARE]), ["numeric"] * 2, "interactions")
    assert twice == pytest.approx([v / 2 for v in once], rel=1e-3)


def test_the_curve_is_the_same_for_the_same_seed():
    runs = coded("dsd", 4, n_center_points=1)
    first = fds_curve(runs, ["numeric"] * 4, "main_effects", random_state=3)
    assert first == fds_curve(runs, ["numeric"] * 4, "main_effects", random_state=np.random.default_rng(3))
    assert first != fds_curve(runs, ["numeric"] * 4, "main_effects", random_state=4)


def test_a_design_of_other_factors_or_a_model_it_cannot_fit_has_no_curve():
    assert fds_curve(SQUARE, ["numeric", "categorical"], "main_effects") is None
    assert fds_curve(np.eye(3), ["mixture"] * 3, "main_effects") is None
    assert fds_curve(SQUARE, ["numeric"] * 2, "quadratic") is None


# --------------------------------------------------------------------------- projections
def test_every_three_factors_of_a_definitive_screening_design_fit_the_full_quadratic():
    assert quadratic_projection(coded("dsd", 6, n_center_points=1), ["numeric"] * 6) == 3


def test_a_central_composite_design_projects_onto_every_factor_at_once():
    assert quadratic_projection(coded("ccd", 3, alpha="face_centered", n_center_points=3), ["numeric"] * 3) == 3


def test_a_two_level_design_fits_no_square_and_a_mixture_has_no_projection():
    assert quadratic_projection(SQUARE, ["numeric"] * 2) == 0
    assert quadratic_projection(np.eye(3), ["mixture"] * 3) is None
    assert quadratic_projection(SQUARE, ["categorical"] * 2) is None


def test_a_capped_search_returns_the_largest_size_it_checked_in_full():
    runs = coded("dsd", 6, n_center_points=1)
    assert quadratic_projection(runs, ["numeric"] * 6, most=6) == 1, "6 one-factor projections, but 15 two-factor ones"


@pytest.mark.parametrize(
    ("runs", "found"),
    [
        (np.array([[-1, -1, 1], [1, -1, -1], [-1, 1, -1], [1, 1, 1]], dtype=float), 2),
        (coded("full_factorial", 3, n_center_points=0), 3),
        (coded("plackett_burman", 11, n_center_points=0), 3),
        (coded("fractional_factorial", 7, resolution=4, n_center_points=0), 3),
        (coded("fractional_factorial", 5, resolution=5, n_center_points=3), 4),
    ],
    ids=["half-fraction", "full-factorial", "plackett-burman-12", "resolution-IV", "resolution-V-with-centers"],
)
def test_projectivity_is_the_most_factors_every_projection_holds_in_full(runs, found):
    assert projectivity(runs) == found


def test_a_design_with_three_levels_has_no_projectivity():
    assert projectivity(coded("dsd", 6, n_center_points=1)) is None
    assert projectivity(np.array([[-1, np.nan], [1, 1]])) is None


# --------------------------------------------------------------------------- the same design
def _shuffled(runs: np.ndarray, seed: int) -> np.ndarray:
    """Return the design with its runs and factors put in another order, and some factors' signs swapped."""
    rng = np.random.default_rng(seed)
    out = runs[rng.permutation(len(runs))][:, rng.permutation(runs.shape[1])]
    return out * rng.choice([-1, 1], size=runs.shape[1])


@pytest.mark.parametrize(
    "runs",
    [
        coded("fractional_factorial", 6, resolution=4, n_center_points=0),
        coded("plackett_burman", 7, n_center_points=0),
        coded("ccd", 3, alpha="rotatable", n_center_points=2),
    ],
    ids=["fraction", "plackett-burman", "ccd"],
)
def test_a_reordered_relabelled_design_is_the_same_design(runs):
    other = _shuffled(runs, seed=7)
    assert fingerprint(other) == fingerprint(runs)
    assert same_design(runs, other)


def test_two_fractions_of_different_resolution_are_not_the_same_design():
    four = coded("fractional_factorial", 6, resolution=4, n_center_points=0)
    three = coded("fractional_factorial", 6, generators=["E=AB", "F=CD"], n_center_points=0)
    assert len(four) == len(three) == 16
    assert fingerprint(four) != fingerprint(three)
    assert not same_design(four, three)


def test_fractions_that_differ_only_in_a_long_word_are_told_apart_without_a_search(monkeypatch):
    """I = ABCDEF and I = ABCDE share every sum of up to four columns, so they share a fingerprint (#1681).

    The sums of five or six columns differ, and say so before the search for a relabelling, which would
    otherwise try every assignment of the six columns and their signs.
    """
    six = coded("fractional_factorial", 6, generators=["F=ABCDE"], n_center_points=0)
    five = coded("fractional_factorial", 6, generators=["F=ABCD"], n_center_points=0)
    assert fingerprint(six) == fingerprint(five)
    monkeypatch.setattr(design_measures, "relabelling", lambda *_, **__: pytest.fail("searched"))
    assert not same_design(six, five)


def test_the_relabelling_ignores_a_gap_in_a_column_it_does_not_use():
    array = coded("plackett_burman", 7, n_center_points=0)
    array[0, 6] = np.nan
    assert relabelling(array[:, [4, 1]], array) is not None
    assert relabelling(array[:, [6]], array) is None


def test_a_fold_over_in_its_own_units_is_the_same_design_in_any_run_order():
    """Its odd sums cancel to rounding that differs with the run order, of the size of the settings' products."""
    half = np.array([[-26.9, 36.1, 14.1, 40.1, 9.1], [18.1, -9.9, 25.1, -30.9, -27.9], [-10.9, 17.1, -0.9, 28.1, 36.1]])
    runs = np.vstack([half, -half])
    assert same_design(runs, runs[[0, 3, 1, 4, 2, 5]])
    huge = np.array([[1e70] * 5, [-1e70] * 5])  # products past the largest float: the search decides
    assert same_design(huge, huge)


def test_two_settings_within_rounding_of_one_another_are_two_levels():
    assert projectivity(np.array([[1.0], [1.0000001]])) == 1


def test_designs_of_other_sizes_or_with_a_gap_are_not_the_same_design():
    assert not same_design(SQUARE, SQUARE[:3])
    assert not same_design(SQUARE, np.array([[-1, -1], [1, -1], [-1, 1], [1, np.nan]]))
    assert fingerprint(np.array([[np.nan]])) is None


def test_a_relabelling_can_use_some_columns_of_an_orthogonal_array():
    """Three factors assigned to columns of the L8, as a source assigns them, the others left for interactions."""
    array = coded("plackett_burman", 7, n_center_points=0)
    chosen = array[:, [4, 1, 6]] * [1, -1, 1]
    found = relabelling(chosen, array)
    assert found is not None
    np.testing.assert_array_equal(
        np.sort(chosen, axis=0), np.sort(np.column_stack([array[:, c] * s for c, s in found]), axis=0)
    )


def test_a_search_that_runs_out_of_steps_finds_nothing():
    runs = coded("fractional_factorial", 6, resolution=4, n_center_points=0)
    assert relabelling(_shuffled(runs, seed=3), runs, most=1) is None


def test_designs_are_grouped_into_classes_of_one_design(monkeypatch):
    runs = coded("fractional_factorial", 6, resolution=4, n_center_points=0)
    other = coded("fractional_factorial", 6, generators=["E=AB", "F=CD"], n_center_points=0)
    classes = design_classes({"a": runs, "b": _shuffled(runs, seed=1), "c": other, "gap": np.full((2, 2), np.nan)})
    assert classes["a"] == classes["b"] != classes["c"]
    assert "gap" not in classes
    # Two designs that share a fingerprint but are not one go in classes of their own.
    monkeypatch.setattr(design_measures, "fingerprint", lambda _runs: "same")
    assert design_classes({"a": runs, "c": other, "b": _shuffled(runs, seed=1)}) == {
        "a": "same",
        "c": "same-2",
        "b": "same",
    }


# --------------------------------------------------------------------------- what the runs are made of
def test_a_definitive_screening_design_s_zeros_centre_run_and_mirror_pairs() -> None:
    """The six-factor DSD with three center runs: two zeros per column, four per interaction, center runs left out."""
    runs = coded("dsd", 6, n_center_points=3)
    found = design_measures.design_structure(runs, list("ABCDEF"))
    assert (found["n_center_runs"], found["zeros"]["n0ME"], found["zeros"]["n0IE"]) == (3, 2, 4)
    assert (found["mirror_pairs"], found["foldover"], found["n_three_level"]) == (6, True, 6)
    assert {level: counts["A"] for level, counts in found["level_counts"].items()} == {"-1": 5, "0": 5, "1": 5}
    assert [len(group) for group in found["replicated"]] == [3]  # the center runs


def test_mixed_levels_replicates_and_blocks() -> None:
    runs = np.array([[0, -1], [0, 1], [1, -1], [-1, 1], [0, -1], [0, -1]], dtype=float)
    found = design_measures.design_structure(runs, ["Q", "C"], blocks=np.array([1, 1, 1, 2, 2, 2]))
    assert (found["n_two_level"], found["n_three_level"], found["n_center_runs"]) == (1, 1, 4)
    assert found["replicated"] == [[0, 4, 5]]
    assert found["block_sizes"] == {1: 3, 2: 3}
    assert not found["blocks_balanced"]
    assert found["zeros"]["n0IE"] is None  # no pair of three-level factors


def test_unequal_zero_counts_have_no_common_value() -> None:
    runs = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0], [-1, 0, -1], [0, -1, -1], [-1, -1, 1], [1, -1, -1]], dtype=float)
    found = design_measures.design_structure(runs)
    assert found["zeros"]["main_effects"] == {"x1": 2, "x2": 2, "x3": 1}
    assert found["zeros"]["n0ME"] is None
    assert not found["foldover"]
