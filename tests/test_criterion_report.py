"""The I and G values that an optimal design reports are of the design and the region, not of the search's sample.

The searches score a design over points drawn in the region. The value reported is worked from the region's moments
(I), or by a climb from the best points (G), and the design returned is the search's own. The values are checked
against closed forms, against ``evaluate_design`` with the same integral, and against fine grids written out here.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import _criterion_report, evaluate_design, generate_design
from process_improve.experiments._criterion_report import ReportedModel, largest_prediction_variance
from process_improve.experiments.designs_constrained import (
    ConstrainedOptions,
    Criterion,
    _Region,
    _reported_model,
    constrained_optimal_design,
    region_criterion_metadata,
)
from process_improve.experiments.factor import DesignResult, Factor
from process_improve.experiments.region import DesignRegion


def box(names: str) -> list[Factor]:
    return [Factor(name=name, low=0, high=10) for name in names]


def blend(names: str, high: float = 1.0, group: str | None = None) -> list[Factor]:
    return [Factor(name=name, type="mixture", low=0.0, high=high, group=group) for name in names]


CATALYST = Factor(name="K", type="categorical", levels=["c", "a", "b"])


def exact_average(design: DesignResult, factors: list[Factor], constraints: list[str], model: str | None) -> float:
    """Return the average prediction variance that ``evaluate_design`` works out over the region."""
    whole_box = not constraints and all(f.type != "mixture" for f in factors)
    region = "cuboidal" if whole_box else DesignRegion(factors, constraints)
    found = evaluate_design(
        design, model=model, metric="average_prediction_variance", integration="exact", region=region
    )
    assert "average_prediction_variance" not in found.get("notes", {}), "the average was sampled"
    return found["average_prediction_variance"]


# ---------------------------------------------------------------------------
# I-optimality
# ---------------------------------------------------------------------------


def test_the_reported_average_is_the_closed_form():
    """One factor, a quadratic model, the runs -1, 0, 0, 1: the variance is 1/2 - x^2/2 + x^4."""
    design = generate_design(box("A"), "i_optimal", budget=4, model_type="quadratic", random_state=1)
    assert sorted(design.design["A"]) == [-1.0, 0.0, 0.0, 1.0]
    # whose average over [-1, 1] is 1/2 - 1/6 + 1/5
    assert design.metadata["trace_criterion"] == pytest.approx(8 / 15, rel=1e-9)
    assert design.metadata["integration"] == "exact"


REGIONS = {
    "box": (box("ABC"), [], "quadratic", 12, "quadratic"),
    "box and levels": ([*box("AB"), CATALYST], [], "interactions", 14, "interactions"),
    "cut box": (box("AB"), ["A + B <= 13"], "quadratic", 9, "quadratic"),
    "cut box and levels": ([CATALYST, *box("AB")], ["A + 2*B <= 21"], "main_effects", 9, "main_effects"),
    "blends": (blend("ABC", high=0.7), [], "scheffe_quadratic", 9, None),
    "cut blends": (blend("ABC"), ["A + B <= 0.8"], "scheffe_cubic", 13, None),
    "blends and process": ([*blend("AB"), *box("T"), CATALYST], [], "interactions", 14, None),
}


@pytest.mark.parametrize("name", REGIONS)
def test_the_reported_average_is_that_of_evaluate_design(name):
    factors, constraints, model_type, budget, model = REGIONS[name]
    design = generate_design(
        factors, "i_optimal", budget=budget, model_type=model_type, constraints=constraints or None, random_state=1
    )
    assert design.metadata["integration"] == "exact"
    expected = exact_average(design, factors, constraints, model)
    assert design.metadata["trace_criterion"] == pytest.approx(expected, rel=1e-9)


def test_the_reported_average_of_a_crossed_mixture_model_is_that_of_evaluate_design():
    factors = [*blend("AB", high=0.5, group="g"), *blend("CD", high=0.5, group="h")]
    limits = ["A + B >= 0.5", "A + B <= 0.5"]
    design = generate_design(
        factors, "i_optimal", budget=12, model_type="scheffe_quadratic * scheffe_quadratic", constraints=limits
    )
    assert design.metadata["integration"] == "exact"
    expected = exact_average(design, factors, limits, design.metadata["formula"])
    assert design.metadata["trace_criterion"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("criterion", "key", "metric", "found"),
    [
        ("i_optimal", "trace_criterion", "average_prediction_variance", "average_prediction_variance"),
        ("g_optimal", "max_prediction_variance", "g_efficiency", "max_prediction_variance"),
    ],
)
def test_the_reported_values_of_a_replicated_design_are_of_all_its_runs(criterion, key, metric, found):
    options = {"budget": 14, "n_replicates": 2, "model_type": "main_effects", "random_state": 1}
    design = generate_design(box("AB"), criterion, **options)
    assert design.n_runs == 14
    expected = evaluate_design(design, model="main_effects", metric=metric, integration="exact")[found]
    assert design.metadata[key] == pytest.approx(expected, rel=1e-9)


def quadratic_in_three(x: np.ndarray) -> np.ndarray:
    """Return the model rows of the quadratic model in three factors."""
    pairs = [x[:, i] * x[:, j] for i, j in itertools.combinations(range(3), 2)]
    return np.column_stack([np.ones(len(x)), x, *pairs, x**2])


def test_seeds_that_give_one_design_report_one_value():
    """Before, seeds 1, 2 and 3 gave one design and reported 0.50593, 0.50713 and 0.50946; its value is 0.50615."""
    nodes, weights = np.polynomial.legendre.leggauss(3)  # exact to degree 5 in each factor, where degree 4 is needed
    at = quadratic_in_three(np.array(list(itertools.product(nodes, repeat=3))))
    moments = (at * (np.prod(list(itertools.product(weights / 2, repeat=3)), axis=1))[:, None]).T @ at
    reported = {}
    for seed in range(1, 4):
        design = generate_design(box("ABC"), "i_optimal", budget=12, model_type="quadratic", random_state=seed)
        x = quadratic_in_three(design.design[list("ABC")].to_numpy(float))
        assert design.metadata["trace_criterion"] == pytest.approx(np.trace(np.linalg.inv(x.T @ x) @ moments), rel=1e-9)
        spectrum = tuple(np.linalg.eigvalsh(x.T @ x).round(6))  # one design has one, whichever way its factors turn
        reported.setdefault(spectrum, []).append(design.metadata["trace_criterion"])
    assert all(np.ptp(values) < 1e-9 for values in reported.values())


def test_the_reported_average_of_a_design_in_blocks_is_adjusted_for_the_blocks():
    """``trace(S^-1 W)``, S the information on the factors' terms with the block means taken out."""
    options = ConstrainedOptions("main_effects", "i_optimal", n_blocks=3)
    runs, meta = constrained_optimal_design(box("AB"), 11, [], options, random_state=2)
    block = np.eye(3)[np.asarray(meta["block_labels"]) - 1]
    # The model's intercept is the average block, so the blocks are the deviations from it.
    x = np.column_stack([np.ones(11), runs, block[:, :2] - block[:, 2:]])
    of_the_factors = np.linalg.inv(x.T @ x)[:3, :3]
    assert meta["trace_criterion"] == pytest.approx(np.trace(of_the_factors @ np.diag([1, 1 / 3, 1 / 3])), rel=1e-9)


@pytest.mark.parametrize(
    ("factors", "constraints"),
    [
        (box("AB"), ["A * B <= 50"]),
        ([Factor(name="A", low=0, high=10, min_when_used=3), *box("B")], None),
        ([*box("A"), CATALYST], ["not (K == 'a' and A > 5)"]),
    ],
    ids=["curved limit", "a factor that can be left out", "a rule on a level"],
)
def test_a_region_without_a_quadrature_keeps_the_sampled_values_and_says_so(factors, constraints):
    options = {"budget": 9, "model_type": "main_effects", "constraints": constraints, "random_state": 0}
    average = generate_design(factors, "i_optimal", **options).metadata
    assert average["integration"] == "sample"
    assert average["trace_criterion"] > 0
    largest = generate_design(factors, "g_optimal", **options).metadata
    assert largest["max_search"] == "sample"
    assert largest["max_prediction_variance"] > 0


def test_a_quadrature_past_the_points_allowed_keeps_the_sampled_average(monkeypatch):
    monkeypatch.setattr(_criterion_report, "QUADRATURE_MOST_POINTS", 5)
    options = {"budget": 9, "model_type": "scheffe_quadratic", "random_state": 0}
    assert generate_design(blend("ABC"), "i_optimal", **options).metadata["integration"] == "sample"


@pytest.mark.parametrize("mixture", [False, True])
def test_the_values_over_the_callers_candidates_are_those_of_the_candidates(mixture):
    grid = np.array(list(itertools.product((0.0, 0.25, 0.5, 1.0), repeat=2)))
    points = np.column_stack([grid, 1 - grid.sum(axis=1)])[grid.sum(axis=1) <= 1] if mixture else 10 * grid
    factors = blend("ABC") if mixture else box("AB")
    candidates = pd.DataFrame(points, columns=[f.name for f in factors])
    options = {"budget": 6, "model_type": "main_effects", "candidates": candidates, "random_state": 0}

    def rows(settings: np.ndarray) -> np.ndarray:
        return settings if mixture else np.column_stack([np.ones(len(settings)), settings])

    for criterion, key, how, over in (
        ("i_optimal", "trace_criterion", "integration", np.mean),
        ("g_optimal", "max_prediction_variance", "max_search", np.max),
    ):
        design = generate_design(factors, criterion, **options)
        x = rows(design.design_actual[list(candidates)].to_numpy(float))
        variance = np.einsum("ij,jk,ik->i", rows(points), np.linalg.inv(x.T @ x), rows(points))
        assert design.metadata[how] == "candidates"
        assert design.metadata[key] == pytest.approx(over(variance), rel=1e-9)


# ---------------------------------------------------------------------------
# G-optimality
# ---------------------------------------------------------------------------


def quadratic_rows(x: np.ndarray) -> np.ndarray:
    a, b = x.T
    return np.column_stack([np.ones(len(x)), a, b, a * b, a**2, b**2])


def variance_of(x: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return the prediction variance of the quadratic model in two factors, from its definition."""
    rows, at = quadratic_rows(x), quadratic_rows(points)
    return np.einsum("ij,jk,ik->i", at, np.linalg.inv(rows.T @ rows), at)


def refined_grid_maximum(x: np.ndarray, inside=lambda _points: True) -> float:
    """Return the largest variance over the square: on a grid, then on ever finer grids about the best of its points."""
    axis = np.linspace(-1, 1, 101)
    points = np.array(list(itertools.product(axis, axis)))
    points = points[np.broadcast_to(inside(points), len(points))]
    variance = variance_of(x, points)
    best = float(variance.max())
    for centre in points[np.argsort(-variance)[:10]]:
        here, width = centre, 0.02
        for _ in range(12):
            near = np.clip(here + width * np.array(list(itertools.product(np.linspace(-1, 1, 9), repeat=2))), -1, 1)
            near = near[np.broadcast_to(inside(near), len(near))]
            found = variance_of(x, near)
            here, width, best = near[found.argmax()], width / 3, max(best, float(found.max()))
    return best


def climbed(factors: list[Factor], runs: np.ndarray, model_type: str, starts: np.ndarray) -> float | None:
    model = _reported_model(_Region(factors, [], []), model_type, [])
    names = [f.name for f in factors]
    design_rows = model.rows(dict(zip(names, runs.T, strict=True)))
    return largest_prediction_variance(model, design_rows, [dict(zip(names, starts.T, strict=True))])


def test_the_maximum_of_a_first_order_model_is_at_the_corners():
    """Four runs at the corners of the square: the variance is (1 + x1^2 + x2^2) / 4, at most 3/4."""
    corners = np.array(list(itertools.product([-1.0, 1.0], repeat=2)))
    inside = np.random.default_rng(0).uniform(-0.5, 0.5, (20, 2))
    assert climbed(box("AB"), corners, "main_effects", inside) == pytest.approx(3 / 4, rel=1e-9)


def test_the_maximum_of_a_quadratic_model_is_that_of_a_fine_grid():
    """Unbalanced runs: the largest variance of all nine is at a corner, and of seven of them it is not."""
    runs = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1], [-1, 0.2], [1, 0.1], [0, -1], [0.1, 1], [0, 0]])
    starts = np.vstack([np.random.default_rng(1).uniform(-1, 1, (50, 2)), list(itertools.product([-1, 1], repeat=2))])
    for design in (runs, runs[[0, 1, 2, 3, 8, 7, 5]]):
        found = climbed(box("AB"), design, "quadratic", starts)
        assert found == pytest.approx(refined_grid_maximum(design), rel=1e-6)
        assert found >= variance_of(design, starts).max() * (1 - 1e-9)  # the first design's largest is at a start


@pytest.mark.slow
@pytest.mark.parametrize("constraints", [None, ["A + B <= 13"]], ids=["box", "cut box"])
def test_the_reported_maximum_is_that_over_the_region(constraints):
    """Before, 0.95373 over the box, where the largest value is 0.95479: the sample falls short of it."""
    design = generate_design(
        box("AB"), "g_optimal", budget=8, model_type="quadratic", constraints=constraints, random_state=2
    )
    runs = design.design[["A", "B"]].to_numpy(float)
    limit = (lambda x: x.sum(axis=1) <= 0.6 + 1e-12) if constraints else (lambda _points: True)
    assert design.metadata["max_search"] == "optimize"
    assert design.metadata["max_prediction_variance"] == pytest.approx(refined_grid_maximum(runs, limit), rel=1e-6)


@pytest.mark.slow
def test_the_reported_maximum_over_blends_is_that_of_a_fine_grid():
    design = generate_design(
        blend("ABC"),
        "g_optimal",
        budget=8,
        model_type="scheffe_quadratic",
        constraints=["A + B <= 0.8"],
        random_state=1,
    )
    grid = np.array([(i, j, 200 - i - j) for i in range(201) for j in range(201 - i) if i + j <= 160]) / 200

    def rows(x: np.ndarray) -> np.ndarray:
        return np.column_stack([x, x[:, 0] * x[:, 1], x[:, 0] * x[:, 2], x[:, 1] * x[:, 2]])

    x = rows(design.design[list("ABC")].to_numpy(float))
    variance = np.einsum("ij,jk,ik->i", rows(grid), np.linalg.inv(x.T @ x), rows(grid))
    assert design.metadata["max_search"] == "optimize"
    assert variance.max() * (1 - 1e-9) <= design.metadata["max_prediction_variance"] < variance.max() * (1 + 1e-3)


@pytest.mark.parametrize("criterion", [Criterion.i(np.eye(2)), Criterion.g(np.eye(2))], ids=["I", "G"])
def test_a_design_that_cannot_estimate_the_model_keeps_the_infinite_value(criterion):
    """No average is worked over the region from a singular X'X; the engine that called refuses the design."""
    [value] = region_criterion_metadata(criterion, -np.inf, np.ones((2, 2)), None).values()
    assert value == np.inf


def test_the_reported_maximum_over_blends_with_a_held_component():
    """C is held at 0.2, so the blends are a line, A from 0 to 0.8, and B what is left of it."""
    region = DesignRegion(blend("ABC"), ["0.2 <= C <= 0.2"])
    runs = np.array([[0.0, 0.8, 0.2], [0.8, 0.0, 0.2], [0.8, 0.0, 0.2]])
    model = ReportedModel(region, {}, lambda points: np.column_stack([points["A"], points["B"]]), degree=1)
    middle = {"A": np.array([0.3]), "B": np.array([0.5]), "C": np.array([0.2])}
    found = largest_prediction_variance(model, runs[:, :2], [middle])
    assert found == pytest.approx(1.0, rel=1e-9)  # at A = 0, where one run is; 1/2 at the other end


@pytest.mark.slow
def test_a_limit_on_the_process_factors_is_kept_beside_the_blends():
    """Two blends by a process factor held to T <= 5: no value from beyond the limit is reported."""
    factors = [*blend("AB"), *box("T")]
    design = generate_design(factors, "g_optimal", budget=8, constraints=["T <= 5"], random_state=0)
    a, t = (axis.ravel() for axis in np.meshgrid(np.linspace(0, 1, 201), np.linspace(-1, 0, 201)))

    def rows(a: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.column_stack([a, 1 - a, a * (1 - a), a * t, (1 - a) * t])

    x = rows(design.design["A"].to_numpy(float), design.design["T"].to_numpy(float))
    variance = np.einsum("ij,jk,ik->i", rows(a, t), np.linalg.inv(x.T @ x), rows(a, t))
    assert design.metadata["max_search"] == "optimize"
    assert design.metadata["max_prediction_variance"] == pytest.approx(variance.max(), rel=1e-4)
    assert design.metadata["max_prediction_variance"] >= variance.max() * (1 - 1e-9)


@pytest.mark.slow
def test_a_curved_limit_on_the_process_factors_keeps_the_sampled_maximum():
    factors = [*blend("AB"), *box("TP")]
    design = generate_design(factors, "g_optimal", budget=10, constraints=["T * P <= 50"], random_state=0)
    assert design.metadata["max_search"] == "sample"


def test_levels_alone_have_their_maximum_among_the_runs():
    """Six runs over three levels, two at each: the variance of a level's mean is 1/2."""
    design = generate_design([CATALYST], "g_optimal", budget=6, model_type="main_effects", random_state=0)
    assert design.metadata["max_prediction_variance"] == pytest.approx(1 / 2, rel=1e-9)
    average = generate_design([CATALYST], "i_optimal", budget=6, model_type="main_effects", random_state=0)
    assert average.metadata["trace_criterion"] == pytest.approx(1 / 2, rel=1e-9)
