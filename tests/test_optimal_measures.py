# (c) Kevin Dunn, 2010-2026. MIT License.
"""The D-optimal design measure, checked against measures known in closed form and the equivalence theorem."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import optimal_measures
from process_improve.experiments.optimal_measures import optimal_measure

SQUARE = {"x1": [-1, 0, 1], "x2": [-1, 0, 1]}


def test_the_second_order_measure_on_the_square_is_fedorovs() -> None:
    """Box and Draper (2007), Section 14.4: 14.6% at each vertex, 8.0% at each edge midpoint, 9.6% at the centre."""
    measure = optimal_measure(SQUARE)

    points = measure["support_points"]
    corners = (points["x1"] != 0) & (points["x2"] != 0)
    centre = (points["x1"] == 0) & (points["x2"] == 0)
    np.testing.assert_allclose(points.loc[corners, "fraction"], 0.145791, atol=1e-6)
    np.testing.assert_allclose(points.loc[~corners & ~centre, "fraction"], 0.080161, atol=1e-6)
    np.testing.assert_allclose(points.loc[centre, "fraction"], 0.096193, atol=1e-6)
    assert points["fraction"].sum() == pytest.approx(1.0)
    assert measure["determinant"] == pytest.approx(0.011427, abs=5e-7)
    assert measure["n_parameters"] == 6
    assert measure["max_variance"] == pytest.approx(6.0, rel=1e-8)
    assert measure["d_efficiency"] is None


def test_the_measure_satisfies_the_equivalence_theorem_on_a_fine_grid() -> None:
    """No setting has a prediction variance above p, and each that carries runs has exactly p."""
    levels = np.linspace(-1, 1, 11)
    measure = optimal_measure({"x1": levels, "x2": levels, "x3": levels}, model="quadratic")

    points = measure["support_points"]
    assert set(np.unique(points[["x1", "x2", "x3"]])) <= {-1.0, 0.0, 1.0}
    assert measure["max_variance"] == pytest.approx(10.0, rel=1e-8)


@pytest.mark.parametrize(
    ("model", "levels", "fractions"),
    [
        ("main_effects", [-1, -0.5, 0, 0.5, 1], {-1.0: 0.5, 1.0: 0.5}),
        ("quadratic", list(np.linspace(-1, 1, 21)), {-1.0: 1 / 3, 0.0: 1 / 3, 1.0: 1 / 3}),
        (
            "x + I(x**2) + I(x**3)",
            sorted([*np.linspace(-1, 1, 41), -(5**-0.5), 5**-0.5]),
            {-1.0: 0.25, -(5**-0.5): 0.25, 5**-0.5: 0.25, 1.0: 0.25},
        ),
    ],
)
def test_measures_known_in_closed_form(model: str, levels: list, fractions: dict) -> None:
    """A polynomial of degree m on [-1, 1] puts 1/(m + 1) at each zero of (1 - x^2) P'_m(x) (Guest, 1958)."""
    points = optimal_measure({"x": levels}, model=model)["support_points"]

    # A grid point next to an optimal one is almost as good, and may keep a little of its weight.
    near = [points.loc[(points["x"] - x).abs() < 0.03, "fraction"].sum() for x in sorted(fractions)]
    np.testing.assert_allclose(near, [fractions[x] for x in sorted(fractions)], atol=1e-4)
    assert sum(near) == pytest.approx(1.0)


def test_an_exact_design_is_compared_with_the_measure() -> None:
    """Box and Draper's 13 runs, two at each corner and one at each other point of the 3x3, come close to it."""
    runs = pd.DataFrame(
        [(x1, x2) for x1 in (-1, 0, 1) for x2 in (-1, 0, 1) for _ in range(2 if x1 and x2 else 1)], columns=["x1", "x2"]
    )

    assert optimal_measure(SQUARE, design=runs)["d_efficiency"] == pytest.approx(0.9977, abs=1e-4)
    full = pd.DataFrame([(x1, x2) for x1 in (-1, 0, 1) for x2 in (-1, 0, 1)], columns=["x1", "x2"])
    np.testing.assert_allclose(optimal_measure(SQUARE, design=full)["d_efficiency"] ** 6, 0.98e-2 / 0.011427, rtol=0.01)
    assert optimal_measure(SQUARE, design=runs.iloc[:3])["d_efficiency"] == 0.0


def test_a_table_of_candidates_and_a_categorical_factor() -> None:
    """Over two lines, one per level of a categorical factor, the measure splits the runs between their ends."""
    candidates = pd.DataFrame({"x": [-1.0, 0.0, 1.0] * 2, "kind": ["a"] * 3 + ["b"] * 3})

    points = optimal_measure(candidates, model="main_effects")["support_points"]

    assert len(points) == 4
    np.testing.assert_allclose(points["fraction"], 0.25)


def test_a_category_that_no_candidate_has_is_ignored() -> None:
    """An unused category made the model's columns linearly dependent, and the error blamed the candidates."""
    kind = pd.Categorical(["a"] * 3 + ["b"] * 3, categories=["a", "b", "c"])
    candidates = pd.DataFrame({"x": [-1.0, 0.0, 1.0] * 2, "kind": kind})
    design = candidates.iloc[[0, 2, 3, 5]]

    measure = optimal_measure(candidates, model="main_effects", design=design)

    np.testing.assert_allclose(measure["support_points"]["fraction"], 0.25)
    assert measure["d_efficiency"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="level that no candidate has"):
        optimal_measure(candidates, model="main_effects", design=design.assign(kind=["a", "a", "b", "c"]))


def test_a_design_that_leaves_out_a_level_is_singular_and_categories_in_another_order_are_read_as_values() -> None:
    kind = pd.Categorical(["a"] * 3 + ["b"] * 3, categories=["a", "b"])
    candidates = pd.DataFrame({"x": [-1.0, 0.0, 1.0] * 2, "kind": kind})
    assert optimal_measure(candidates, model="main_effects", design=candidates.iloc[[0, 1, 2]])["d_efficiency"] == 0.0
    reordered = candidates.iloc[[0, 2, 3, 5]].assign(kind=lambda d: d["kind"].cat.reorder_categories(["b", "a"]))
    assert optimal_measure(candidates, model="main_effects", design=reordered)["d_efficiency"] == pytest.approx(1.0)


def test_the_order_of_the_candidates_does_not_change_the_measure() -> None:
    """A support point's variance, which reaches p at the optimum, can round below the bound and was dropped."""
    candidates = pd.DataFrame({"x": [-1.0, 0.0, 1.0] * 2, "kind": ["a"] * 3 + ["b"] * 3})

    for order in itertools.islice(itertools.permutations(range(6)), None, None, 12):
        points = optimal_measure(candidates.iloc[list(order)], model="main_effects")["support_points"]
        assert len(points) == 4, order
        np.testing.assert_allclose(points["fraction"], 0.25)


def test_a_mixture_model() -> None:
    """The Scheffe quadratic on the {3, 2} lattice puts a sixth of the runs at each vertex and midpoint."""
    lattice = pd.DataFrame(
        [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (1 / 3, 1 / 3, 1 / 3)],
        columns=["a", "b", "c"],
    )

    points = optimal_measure(lattice, model="scheffe_quadratic")["support_points"]

    assert len(points) == 6
    np.testing.assert_allclose(points["fraction"], 1 / 6, atol=1e-6)


def test_a_fine_grid_converges() -> None:
    """The multiplicative steps alone stop at 20,000 short of the optimum here; with the exchange they converge."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        measure = optimal_measure({"x": np.linspace(-1, 1, 201)}, model="x + I(x**2) + I(x**3)")

    points = measure["support_points"]
    near = [points.loc[(points["x"] - x).abs() < 0.01, "fraction"].sum() for x in (-1, -(5**-0.5), 5**-0.5, 1)]
    np.testing.assert_allclose(near, 0.25, atol=1e-5)  # +-1/sqrt(5) falls between two settings, which split its run
    assert measure["max_variance"] <= 4 * (1 + 1e-9)


def test_factors_far_from_zero_give_the_measure_of_coded_ones() -> None:
    """The fractions do not depend on the units, though T and T**2 are all but collinear over 1000 to 1002."""
    measure = optimal_measure({"T": [1000, 1001, 1002], "P": [3, 4, 5]})
    coded = optimal_measure(SQUARE)

    np.testing.assert_allclose(measure["support_points"]["fraction"], coded["support_points"]["fraction"], rtol=1e-6)
    assert measure["max_variance"] == pytest.approx(6.0, rel=1e-8)
    assert measure["determinant"] == pytest.approx(coded["determinant"], rel=1e-6)


def test_the_steps_stop_at_their_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(optimal_measures, "_MAX_STEPS", 0)

    with pytest.warns(RuntimeWarning, match="have not converged after 0 steps"):
        measure = optimal_measure(SQUARE)

    np.testing.assert_allclose(measure["support_points"]["fraction"], 1 / 9)
    assert measure["max_variance"] > 6.0


@pytest.mark.parametrize(
    ("candidates", "kwargs", "message"),
    [
        ({}, {}, "candidates is a DataFrame of settings or a mapping"),
        ([[-1, 1]], {}, "candidates is a DataFrame of settings or a mapping"),
        ({"x": []}, {}, "candidates needs at least one setting"),
        (pd.DataFrame({"x": [0.0, np.nan]}), {}, "with no setting missing"),
        (pd.DataFrame({"x": [0.0, np.inf, 1.0]}), {}, "holds a setting that is not finite"),
        ({"x": [-1, 1]}, {"model": "quadratic"}, "The 2 candidate settings cannot estimate the 3 terms"),
        (SQUARE, {"design": pd.DataFrame({"x1": [0.0]})}, "design has no column for 'x2'"),
        ({"x": [-1, -1, 1]}, {"model": "main_effects"}, "candidates holds a setting more than once"),
        ({"fraction": [-1, 0, 1], "x": [-1, 0, 1]}, {}, "'fraction' names the column of the fractions"),
        (SQUARE, {"design": pd.DataFrame({"x1": [0.0, np.nan], "x2": [0.0, 0.0]})}, "design needs at least one"),
        (SQUARE, {"design": pd.DataFrame({"x1": [0.0, np.inf], "x2": [0.0, 0.0]})}, "design holds a setting that is"),
        (SQUARE, {"design": pd.DataFrame({"x1": [], "x2": []})}, "design needs at least one setting"),
        (
            pd.DataFrame({"x": [-1.0, 1.0] * 2, "kind": ["a", "a", "b", "b"]}),
            {"model": "main_effects", "design": pd.DataFrame({"x": [0.0], "kind": ["c"]})},
            "design has a level that no candidate has",
        ),
    ],
)
def test_what_is_refused(candidates: object, kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        optimal_measure(candidates, **kwargs)  # type: ignore[arg-type]


def test_a_design_that_is_not_a_table_is_refused() -> None:
    with pytest.raises(TypeError, match="design is a DataFrame of runs"):
        optimal_measure(SQUARE, design=[[0.0, 0.0]])  # type: ignore[arg-type]


def test_a_support_point_a_rounding_error_below_the_bound_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rounding can leave the excess at 0 and a support point's variance a hair below the number of terms."""
    exact = optimal_measures._variances

    def rounded(basis: np.ndarray, fractions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inverse, variances = exact(basis, fractions)
        n_parameters = basis.shape[1]
        near = np.flatnonzero(np.abs(variances - n_parameters) < 1e-6)
        variances[near] = n_parameters
        if near.size:
            variances[near[0]] = np.nextafter(n_parameters, 0)
        return inverse, variances

    monkeypatch.setattr(optimal_measures, "_variances", rounded)
    candidates = pd.DataFrame({"x": [-1.0, 0.0, 1.0] * 2, "kind": ["a"] * 3 + ["b"] * 3})

    points = optimal_measure(candidates, model="main_effects")["support_points"]

    assert len(points) == 4
    np.testing.assert_allclose(points["fraction"], 0.25, atol=1e-6)
