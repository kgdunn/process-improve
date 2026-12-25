"""optimize_responses on a Scheffe model: the stationary point is a blend, found on the simplex."""

from __future__ import annotations

import itertools
import json
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from process_improve.experiments import DesignRegion, Factor, analyze_experiment, optimize_responses
from process_improve.experiments._analyses.mixture import what_the_runs_hold
from process_improve.experiments.optimization import _in_proportions, _matrix_over
from process_improve.experiments.sequential import steepest_path
from process_improve.experiments.visualization.plots import create_plot
from process_improve.tool_spec import execute_tool_call

#: A Scheffe quadratic model of a three-plasticizer formulation (#1584): p1, p2, p3, then p1:p2, p1:p3, p2:p3.
PLASTICIZERS = (["p1", "p2", "p3"], [-50.1465, -282.198, -911.648], [317.363, 1464.330, 1846.218])


def _scheffe(names: list[str], linear: list[float], cross: list[float]) -> dict:
    """Return a fitted Scheffe model: a term for each component and, with *cross*, for each pair."""
    terms = [{"term": name, "coefficient": value} for name, value in zip(names, linear, strict=True)]
    pairs = itertools.combinations(names, 2)
    terms += [{"term": f"{a}:{b}", "coefficient": value} for (a, b), value in zip(pairs, cross, strict=bool(cross))]
    return {"coefficients": terms, "factor_names": list(names), "response_name": "y"}


def _stationary(model: dict, **options: object) -> dict:
    return optimize_responses([model], method="stationary_point", **options)["stationary_point"]


def _by_lagrange_multiplier(linear: list[float], cross: list[float]) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve ``b + 2Bx = lambda 1`` with ``1'x = 1``; return the blend, its response, and the curvature's signs.

    The signs are those of the Hessian with the last component eliminated: another basis of
    the simplex, and not an orthonormal one, so only the signs carry over (Sylvester's law).
    """
    q = len(linear)
    b, B = np.array(linear, dtype=float), np.zeros((q, q))
    for (i, j), value in zip(itertools.combinations(range(q), 2), cross, strict=True):
        B[i, j] = B[j, i] = value / 2
    bordered = np.block([[2 * B, np.ones((q, 1))], [np.ones((1, q)), np.zeros((1, 1))]])
    x = np.linalg.solve(bordered, np.concatenate([-b, [1.0]]))[:q]
    eliminate = np.vstack([np.eye(q - 1), -np.ones((1, q - 1))])
    return x, float(b @ x + x @ B @ x), np.sign(np.linalg.eigvalsh(eliminate.T @ B @ eliminate))


def test_the_stationary_blend_of_a_three_component_formulation() -> None:
    """The point was (0.656, -0.027, 0.040), a "saddle"; on the simplex it is a maximum of 19.57."""
    found = _stationary(_scheffe(*PLASTICIZERS))
    blend = np.array(list(found["stationary_point_coded"].values()))
    assert blend == pytest.approx([0.63505, 0.15568, 0.20927], abs=5e-6)
    assert blend.sum() == pytest.approx(1.0, abs=1e-12)
    assert found["predicted_response"] == pytest.approx(19.5704, abs=1e-4)
    assert found["classification"] == "maximum"
    assert found["eigenvalues"] == pytest.approx(
        [-1064.0457, -145.2579], abs=1e-4
    )  # two: the simplex has two directions
    assert found["inside_design_space"] is True
    assert found["constraint"] == "the components sum to 1"
    assert "stationary_point_actual" not in found  # the blend is in proportions already


def test_no_blend_nearby_does_better() -> None:
    """A maximum on the simplex: every small step that keeps the total lowers the response."""
    names, linear, cross = PLASTICIZERS
    found = _stationary(_scheffe(names, linear, cross))
    blend = np.array(list(found["stationary_point_coded"].values()))

    def response(x: np.ndarray) -> float:
        pairs = itertools.combinations(range(3), 2)
        return float(np.dot(linear, x) + sum(c * x[i] * x[j] for (i, j), c in zip(pairs, cross, strict=True)))

    assert response(blend) == pytest.approx(found["predicted_response"])
    rng = np.random.default_rng(1)
    for _ in range(200):
        step = rng.normal(size=3)
        step -= step.mean()  # keeps the total
        assert response(blend + 0.01 * step / np.linalg.norm(step)) < response(blend)


@pytest.mark.parametrize("q", [3, 4, 5])
def test_the_blend_is_the_solution_by_lagrange_multiplier(q: int) -> None:
    """Random models of three to five components: the point, its response and its kind, to rounding."""
    rng = np.random.default_rng(q)
    names = [f"x{i}" for i in range(q)]
    kinds = set()
    for _ in range(60):
        linear, cross = rng.normal(0, 5, q), rng.normal(0, 10, q * (q - 1) // 2)
        found = _stationary(_scheffe(names, list(linear), list(cross)))
        blend, response, signs = _by_lagrange_multiplier(list(linear), list(cross))
        scale = max(1.0, float(np.abs(blend).max()))
        assert np.array(list(found["stationary_point_coded"].values())) == pytest.approx(blend, abs=1e-9 * scale)
        assert found["predicted_response"] == pytest.approx(response, rel=1e-9, abs=1e-9)
        kind = "maximum" if (signs < 0).all() else "minimum" if (signs > 0).all() else "saddle_point"
        assert found["classification"] == kind
        assert np.sign(sorted(found["eigenvalues"])) == pytest.approx(np.sort(signs))
        assert found["inside_design_space"] is bool((blend >= -1e-9).all())
        kinds.add(kind)
    assert "saddle_point" in kinds


def test_a_stationary_blend_off_the_simplex_is_not_inside() -> None:
    """The surface peaks where a component would be negative: the best blend is then on an edge."""
    found = _stationary(_scheffe(["x1", "x2", "x3"], [15.0, 8.0, 6.0], [10.0, 22.0, 4.0]))
    blend = found["stationary_point_coded"]
    assert sum(blend.values()) == pytest.approx(1.0)
    assert blend["x2"] < 0
    assert found["classification"] == "maximum"
    assert found["inside_design_space"] is False


def test_a_mixture_region_decides_whether_the_blend_is_inside() -> None:
    """The blend has 20.9% of p3: inside a region that allows up to 27.4%, outside one that stops at 20%."""

    def region(high: float) -> DesignRegion:
        return DesignRegion(
            [
                Factor(name="p1", type="mixture", low=0.409, high=0.849),
                Factor(name="p2", type="mixture", low=0.0, high=0.252),
                Factor(name="p3", type="mixture", low=0.151, high=high),
            ]
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a mixture region is used here, so no warning that it is ignored
        wide = _stationary(_scheffe(*PLASTICIZERS), region=region(0.274))
        narrow = _stationary(_scheffe(*PLASTICIZERS), region=region(0.20))
    assert wide["inside_design_space"] is True
    assert narrow["inside_design_space"] is False
    assert narrow["stationary_point_coded"] == wide["stationary_point_coded"]


def test_a_ridge_of_blends_reports_the_one_nearest_the_centroid() -> None:
    """Only x1 matters to the curvature: any split of the rest between x2 and x3 is as good.

    With ``y = 10 x1 + 8 (x2 + x3) + 4 x1 (x2 + x3)`` the response is ``8 + 6 x1 - 4 x1^2`` on the
    simplex: a maximum of 10.25 at ``x1 = 0.75``, whatever the split of the other 0.25.
    """
    found = _stationary(_scheffe(["x1", "x2", "x3"], [10.0, 8.0, 8.0], [4.0, 4.0, 0.0]))
    assert found["classification"] == "stationary_ridge"
    assert found["ridge_of"] == "maxima"
    assert list(found["stationary_point_coded"].values()) == pytest.approx([0.75, 0.125, 0.125])
    assert found["predicted_response"] == pytest.approx(10.25)


def test_a_rising_ridge_of_blends_has_no_stationary_point() -> None:
    """The same surface with x2 worth more than x3: the response keeps rising along the split."""
    found = _stationary(_scheffe(["x1", "x2", "x3"], [10.0, 9.0, 8.0], [4.0, 4.0, 0.0]))
    assert found["classification"] == "rising_ridge"
    assert "desirability" in found["error"]


def test_canonical_analysis_gives_the_blend_and_no_canonical_forms() -> None:
    """The canonical forms are written for factors that move one at a time."""
    out = optimize_responses([_scheffe(*PLASTICIZERS)], method="canonical_analysis")
    assert "do not describe it" in out["canonical_analysis"]["error"]
    assert out["stationary_point"]["classification"] == "maximum"
    assert sum(out["stationary_point"]["stationary_point_coded"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["steepest_ascent", "steepest_descent", "ridge_analysis"])
def test_methods_that_leave_the_simplex_refuse_a_blend(method: str) -> None:
    """A gradient step or a sphere around the center moves each component on its own."""
    with pytest.raises(ValueError, match="would leave the simplex"):
        optimize_responses([_scheffe(*PLASTICIZERS)], method=method)


def test_a_mixture_model_crossed_with_a_process_factor_is_refused() -> None:
    """The factor z has no term of its own, so the model is not a blend of all its factors."""
    model = _scheffe(["x1", "x2"], [5.0, 3.0], [2.0])
    model["coefficients"] += [{"term": "x1:z", "coefficient": 1.0}, {"term": "x2:z", "coefficient": -1.0}]
    model["factor_names"].append("z")
    with pytest.raises(ValueError, match=r"\['z'\] have no term of their own"):
        _stationary(model)


def test_a_region_that_is_not_a_mixture_of_the_models_factors_is_refused() -> None:
    """A box region cannot say where a blend may lie."""
    names = PLASTICIZERS[0]
    box = DesignRegion([Factor(name=name, low=0.0, high=1.0) for name in names])
    with pytest.raises(ValueError, match="cannot read it as a blend"):
        _stationary(_scheffe(*PLASTICIZERS), region=box)


@pytest.mark.parametrize(
    "extra", [{"term": "Intercept", "coefficient": 40.0}, {"term": "I(A ** 2)", "coefficient": -3.0}]
)
def test_a_model_with_an_intercept_or_a_square_is_solved_as_before(extra: dict) -> None:
    """Not a Scheffe model: the factors move one at a time, and the point is where the gradient is zero."""
    terms = [("A", 5.0), ("B", -2.0), ("A:B", 1.5), ("I(B ** 2)", -1.5)]
    coefficients = [extra, *({"term": term, "coefficient": value} for term, value in terms)]
    found = _stationary({"coefficients": coefficients, "factor_names": ["A", "B"], "response_name": "y"})
    assert "constraint" not in found
    a, b = found["stationary_point_coded"].values()
    square = extra["coefficient"] if extra["term"].startswith("I(") else 0.0
    assert 5.0 + 1.5 * b + 2 * square * a == pytest.approx(0.0, abs=1e-9)  # dy/dA
    assert -2.0 + 1.5 * a - 3.0 * b == pytest.approx(0.0, abs=1e-9)  # dy/dB


def test_the_tool_solves_a_blend_on_the_simplex() -> None:
    """An agent that passes a fitted mixture model gets a blend back."""
    out = execute_tool_call(
        "optimize_responses", {"fitted_models": [_scheffe(*PLASTICIZERS)], "method": "stationary_point"}
    )
    found = out["stationary_point"]
    assert sum(found["stationary_point_coded"].values()) == pytest.approx(1.0)
    assert found["classification"] == "maximum"


# ---------------------------------------------------------------------------
# Without a region, the best blend and the front of blends are blends too (EX7A-04)
# ---------------------------------------------------------------------------

#: The yarn of three components: Scheffe's quadratic model of its elongation.
YARN = (["x1", "x2", "x3"], [11.7, 9.4, 16.4], [19.0, 11.4, -9.6])
#: Every blend of three components in steps of 0.01.
BLENDS = np.array([(i, j, 100 - i - j) for i in range(101) for j in range(101 - i)]) / 100
GOAL = {"goal": "maximize", "low": 9.0, "high": 30.0}


def _elongation(x: np.ndarray) -> np.ndarray:
    pairs = np.column_stack([x[:, 0] * x[:, 1], x[:, 0] * x[:, 2], x[:, 1] * x[:, 2]])
    return x @ np.array(YARN[1]) + pairs @ np.array(YARN[2])


def _assert_blend(coded: dict[str, float]) -> None:
    assert sum(coded.values()) == pytest.approx(1.0)
    assert min(coded.values()) >= -1e-9


def test_the_best_blend_is_a_blend() -> None:
    """It was 100% of each component, at a response of 58.3; the best blend of the grid has 17.38."""
    found = optimize_responses([_scheffe(*YARN)], [GOAL])["desirability"]
    _assert_blend(found["optimal_coded"])
    assert found["constraint"] == "the components sum to 1"
    best = _elongation(BLENDS).max()
    assert best <= found["predicted_responses"]["y"] <= best + 0.01


def test_a_cubic_blend_model_is_searched_on_the_simplex_too() -> None:
    model = _scheffe(*YARN)
    model["coefficients"] += [
        {"term": "x1:x2:x3", "coefficient": 60.0},
        {"term": "I(x1 * x2 * (x1 - x2))", "coefficient": 5.0},
    ]
    x1, x2, x3 = BLENDS.T
    best = (_elongation(BLENDS) + 60 * x1 * x2 * x3 + 5 * x1 * x2 * (x1 - x2)).max()
    found = optimize_responses([model], [GOAL])["desirability"]
    _assert_blend(found["optimal_coded"])
    assert best <= found["predicted_responses"]["y"] <= best + 0.01


def test_a_front_of_blends_holds_blends_that_no_blend_dominates() -> None:
    cost = _scheffe(YARN[0], [2.0, 1.0, 5.0], [0.0, 0.0, 0.0])
    cost["response_name"] = "cost"
    goals = [{"response": "y", "goal": "maximize"}, {"response": "cost", "goal": "minimize"}]
    found = optimize_responses([_scheffe(*YARN), cost], goals, method="pareto_front")["pareto_front"]
    assert found["constraint"] == "the components sum to 1"
    grid = np.column_stack([_elongation(BLENDS), -(BLENDS @ [2.0, 1.0, 5.0])])
    assert len(found["front"]) > 5
    for entry in found["front"]:
        _assert_blend(entry["coded"])
        own = np.array([entry["responses"]["y"], -entry["responses"]["cost"]])
        assert not ((grid >= own - 1e-9).all(axis=1) & (grid > own + 1e-6).any(axis=1)).any()


def test_search_bounds_limit_the_components() -> None:
    found = optimize_responses([_scheffe(*YARN)], [GOAL], search_bounds={"x3": (0.0, 0.5)})["desirability"]
    _assert_blend(found["optimal_coded"])
    best = _elongation(BLENDS[BLENDS[:, 2] <= 0.5]).max()
    assert best <= found["predicted_responses"]["y"] <= best + 0.01


def _fitted(model: str | None, *, process: bool = False) -> dict:
    """Fit the yarn's blends, optionally each at a process factor z of -1 and +1."""
    runs = pd.DataFrame(BLENDS[::250], columns=YARN[0]).assign(y=_elongation(BLENDS[::250]))
    if process:
        runs = pd.concat([runs.assign(z=z, y=runs["y"] + z * runs["x1"]) for z in (-1.0, 1.0)], ignore_index=True)
    return analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients")


def test_a_linear_blend_model_is_known_by_its_components() -> None:
    """The fit names its components; the form of the model, no intercept, says nothing on its own."""
    fit = _fitted("scheffe_linear")
    assert fit["mixture_components"] == YARN[0]
    found = optimize_responses([fit], [{"goal": "maximize", "low": 0.0, "high": 40.0}])["desirability"]
    slopes = {entry["term"]: entry["coefficient"] for entry in fit["coefficients"]}
    assert found["optimal_coded"] == pytest.approx({n: float(n == max(slopes, key=slopes.get)) for n in YARN[0]})
    for method in ("steepest_ascent", "ridge_analysis"):
        with pytest.raises(ValueError, match="would leave the simplex"):
            optimize_responses([fit], method=method)


@pytest.mark.parametrize("method", ["desirability", "pareto_front", "stationary_point"])
def test_a_mixture_with_a_process_factor_needs_its_region(method: str) -> None:
    """The fit names the components, and z, which has a term of its own, is not one of them."""
    fits = [_fitted("scheffe_linear", process=True) | {"response_name": name} for name in ("y", "again")]
    goals = [{"response": name, **GOAL} for name in ("y", "again")]
    with pytest.raises(ValueError, match=r"\['z'\] have no term of their own, or are not components.*with the region"):
        optimize_responses(fits[:1] if method == "stationary_point" else fits, goals, method=method)
    region = DesignRegion([*(Factor(name=name, type="mixture") for name in YARN[0]), Factor(name="z", low=-1, high=1)])
    found = optimize_responses(fits, goals, region=region)["desirability"]
    _assert_blend({name: found["optimal_coded"][name] for name in YARN[0]})


def test_a_blend_model_beside_one_with_an_intercept_is_refused() -> None:
    names = ["A", "B"]
    blend = _scheffe(names, [5.0, 3.0], [2.0])
    other = {
        "response_name": "z",
        "factor_names": names,
        "coefficients": [{"term": "Intercept", "coefficient": 1.0}, {"term": "A", "coefficient": 1.0}],
    }
    goals = [{"response": name, **GOAL} for name in ("y", "z")]
    with pytest.raises(ValueError, match="an intercept of 0 in the model without one"):
        optimize_responses([blend, other], goals)
    free = {**blend, "coefficients": [{"term": "Intercept", "coefficient": 0.0}, *blend["coefficients"]]}
    assert "constraint" not in optimize_responses([free, other], goals)["desirability"]


def test_a_first_order_model_without_an_intercept_is_not_taken_for_a_blend() -> None:
    model = _scheffe(["A", "B"], [5.0, 3.0], [])
    found = optimize_responses([model], [{"goal": "maximize", "low": 0.0, "high": 9.0}])["desirability"]
    assert found["optimal_coded"] == pytest.approx({"A": 1.0, "B": 1.0})
    assert "constraint" not in found


# ---------------------------------------------------------------------------
# What a fit says of itself comes before its form, and the blend searched is the one reported
# ---------------------------------------------------------------------------

#: Ten blends without noise, y = 10 x1 + 5 x2 + 8 x3 + 12 x1 x3, whose best is 12.083 at (0.583, 0, 0.417).
TEN = pd.DataFrame(
    [
        (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5),
        (1 / 3, 1 / 3, 1 / 3), (2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3),
    ],
    columns=YARN[0],
).assign(y=lambda d: 10 * d["x1"] + 5 * d["x2"] + 8 * d["x3"] + 12 * d["x1"] * d["x3"])  # fmt: skip
WIDE = {"goal": "maximize", "low": 0.0, "high": 30.0}


def _columns_of(model: str, blends: np.ndarray) -> np.ndarray:
    """Return the columns of a named model over blends; its fitted values do not depend on their scale."""
    columns = [np.ones(len(blends)), *blends.T]
    if model != "main_effects":
        columns += [blends[:, i] * blends[:, j] for i, j in itertools.combinations(range(3), 2)]
    if model == "quadratic":
        columns += list(blends.T**2)
    return np.column_stack(columns)


@pytest.mark.filterwarnings("ignore")  # an intercept beside components that sum to 1 is one term too many
@pytest.mark.parametrize("with_region", [False, True])
@pytest.mark.parametrize("coding", ["coded", "actual"])
@pytest.mark.parametrize("model", ["main_effects", "interactions", "quadratic"])
def test_a_named_model_of_blends_gives_the_best_blend_of_its_own_fit(
    model: str, coding: str, with_region: bool
) -> None:
    """Against that model fitted by least squares here, over a grid of the simplex in steps of 0.01.

    In coded units a component runs from -1 to +1. Read as proportions those settings gave 5.59 for a best of 11.18.
    """
    fit = analyze_experiment(TEN, response_column="y", model=model, coding=coding, analysis_type="coefficients")
    region = DesignRegion([Factor(name=name, type="mixture") for name in YARN[0]]) if with_region else None
    found = optimize_responses([fit], [WIDE], region=region)["desirability"]
    _assert_blend(found["optimal_actual"])
    assert found["optimal_coded"] == found["optimal_actual"]
    theta = np.linalg.lstsq(_columns_of(model, TEN[YARN[0]].to_numpy()), TEN["y"], rcond=None)[0]
    best = float((_columns_of(model, BLENDS) @ theta).max())
    assert best - 1e-9 <= found["predicted_responses"]["y"] <= best + 0.001
    x = np.array([[found["optimal_actual"][name] for name in YARN[0]]])
    assert found["predicted_responses"]["y"] == pytest.approx((_columns_of(model, x) @ theta).item())
    (carried,) = found["responses"]  # what the profiler and the overlay plot draw from is in proportions as well
    assert "factor_coding" not in carried


@pytest.mark.filterwarnings("ignore")
def test_a_front_and_a_stationary_blend_of_coded_fits_are_those_of_the_scheffe_fit() -> None:
    runs = TEN.assign(cost=2 * TEN["x1"] + TEN["x2"] + 4 * TEN["x3"])

    def fits(model: str | None) -> list[dict]:
        return [
            analyze_experiment(runs[[*YARN[0], y]], response_column=y, model=model, analysis_type="coefficients")
            for y in ("y", "cost")
        ]

    coded, scheffe = fits("interactions"), fits("scheffe_quadratic")
    assert (coded[0]["coding"], scheffe[0]["coding"]) == ("coded", "actual")
    goals = [{"response": "y", "goal": "maximize"}, {"response": "cost", "goal": "minimize"}]
    ours, theirs = (optimize_responses(f, goals, method="pareto_front")["pareto_front"] for f in (coded, scheffe))
    assert len(ours["front"]) == len(theirs["front"]) > 5
    for one, other in zip(ours["front"], theirs["front"], strict=True):
        assert one["responses"] == pytest.approx(other["responses"], rel=1e-4)
    one, other = _stationary(coded[0]), _stationary(scheffe[0])
    assert one["stationary_point_coded"] == pytest.approx(other["stationary_point_coded"], abs=1e-6)
    assert one["constraint"] == "the components sum to 1"
    with pytest.raises(ValueError, match="would leave the simplex"):
        optimize_responses(coded[:1], method="steepest_ascent")


def test_a_component_in_coded_units_keeps_its_predictions_and_their_scatter() -> None:
    """A model of a component from 0.2 to 0.6 and a process factor, written out in the proportion.

    With w = (x - 0.4) / 0.2 the terms 1, w, w^2 and w z are linear in 1, x, x^2, z and x z.
    """
    rng = np.random.default_rng(3)
    spread = rng.normal(size=(4, 4))
    model = {
        "factor_names": ["x", "z"],
        "coefficients": [
            {"term": term, "coefficient": value}
            for term, value in (("Intercept", 3.0), ("x", 2.0), ("I(x ** 2)", -1.5), ("x:z", 0.7))
        ],
        "coding": "coded",
        "factor_coding": {"x": {"low": 0.2, "high": 0.6}, "z": {"low": 10.0, "high": 20.0}},
        "unscaled_covariance": (spread @ spread.T).tolist(),
    }
    changed = _in_proportions(model, ["x"])
    assert changed["factor_coding"] == {"z": {"low": 10.0, "high": 20.0}}
    assert [entry["term"] for entry in changed["coefficients"]] == ["Intercept", "x", "I(x ** 2)", "x:z", "z"]
    points = pd.DataFrame(rng.uniform(-1, 1, size=(20, 2)), columns=["x", "z"])
    in_proportions = points.assign(x=0.4 + 0.2 * points["x"])
    before, theta = _matrix_over(model, points, "y")
    after, new = _matrix_over(changed, in_proportions, "y")
    np.testing.assert_allclose(after @ new, before @ theta)
    np.testing.assert_allclose(
        np.einsum("ij,jk,ik->i", after, np.array(changed["unscaled_covariance"]), after),
        np.einsum("ij,jk,ik->i", before, np.array(model["unscaled_covariance"]), before),
    )
    del model["unscaled_covariance"]
    assert "unscaled_covariance" not in _in_proportions(model, ["x"])


@pytest.mark.parametrize(("middle", "coding"), [(0.0, "coded"), (50.0, "coded"), (0.0, "actual")])
def test_a_process_model_without_an_intercept_is_not_a_blend(middle: float, coding: str) -> None:
    """Y = A + 2B + AB over a 2x2 factorial: 4 at (1, 1), and 2 at the "blend" (0, 1) that its form alone suggests."""
    runs = pd.DataFrame(list(itertools.product((-1.0, 1.0), repeat=2)) * 2, columns=["A", "B"])
    runs["y"] = runs["A"] + 2 * runs["B"] + runs["A"] * runs["B"]
    if middle:
        runs["A"] = middle + 10 * runs["A"]
    fit = analyze_experiment(
        runs, response_column="y", model="y ~ A*B - 1", coding=coding, analysis_type="coefficients"
    )
    assert fit["mixture_components"] == []
    corners = {(a, b): a + 2 * b + a * b for a, b in itertools.product((-1.0, 1.0), repeat=2)}
    for goal, pick in (("maximize", max), ("minimize", min)):
        found = optimize_responses([fit], [{"goal": goal, "low": -5.0, "high": 5.0}])["desirability"]
        assert "constraint" not in found
        if goal == "maximize":  # the least, -2, is along the whole edge B = -1
            assert tuple(found["optimal_coded"].values()) == pytest.approx(pick(corners, key=corners.get))
        assert found["predicted_responses"]["y"] == pytest.approx(pick(corners.values()))
    goals = [{"response": name, "goal": "maximize"} for name in ("y", "z")]
    front = optimize_responses([fit, {**fit, "response_name": "z"}], goals, method="pareto_front")["pareto_front"]
    assert [entry["responses"] for entry in front["front"]] == [pytest.approx({"y": 4.0, "z": 4.0})]
    point = _stationary(fit)  # dy/dA = 1 + B and dy/dB = 2 + A
    assert point["stationary_point_coded"] == pytest.approx({"A": -2.0, "B": -1.0})
    canonical = optimize_responses([fit], method="canonical_analysis")["canonical_analysis"]
    assert canonical["eigenvalues"] == pytest.approx([0.5, -0.5]) or canonical["eigenvalues"] == pytest.approx(
        [-0.5, 0.5]
    )
    path = optimize_responses([fit], method="steepest_ascent")["steepest_path"]
    assert path["steps"][1]["coded"] == pytest.approx({"A": 0.5 / 5**0.5, "B": 1 / 5**0.5})
    circle = np.linspace(0, 2 * np.pi, 100_001)
    best = (np.cos(circle) + 2 * np.sin(circle) + np.cos(circle) * np.sin(circle)).max()
    ridge = optimize_responses([fit], method="ridge_analysis", radii=[1.0])["ridge_analysis"]["path"]
    assert ridge[0]["predicted_response"] == pytest.approx(best)


def test_the_product_alone_is_a_process_model_too() -> None:
    """Y ~ A:B - 1 was refused as a blend whose A and B have no term of their own."""
    runs = pd.DataFrame(list(itertools.product((-1.0, 1.0), repeat=2)) * 2, columns=["A", "B"])
    runs["y"] = 3 * runs["A"] * runs["B"]
    for coding in ("coded", "actual"):
        fit = analyze_experiment(
            runs, response_column="y", model="y ~ A:B - 1", coding=coding, analysis_type="coefficients"
        )
        found = optimize_responses([fit], [{"goal": "maximize", "low": -5.0, "high": 5.0}])["desirability"]
        assert found["predicted_responses"]["y"] == pytest.approx(3.0)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("coding", [None, "coded"])
def test_a_fit_stored_before_it_named_its_components_is_read_as_it_was(coding: str | None) -> None:
    """Without the key a Scheffe fit is known by its form, and a coded one by its mixture region."""
    model = None if coding is None else "interactions"
    fit = analyze_experiment(TEN, response_column="y", model=model, coding=coding, analysis_type="coefficients")
    stored = {key: value for key, value in fit.items() if key != "mixture_components"}
    region = DesignRegion([Factor(name=name, type="mixture") for name in YARN[0]])
    options = {} if coding is None else {"region": region}
    now, then = _stationary(fit), _stationary(stored, **options)
    assert then["stationary_point_coded"] == pytest.approx(now["stationary_point_coded"], abs=1e-6)
    assert then["constraint"] == "the components sum to 1"
    best = [optimize_responses([f], [WIDE], **options)["desirability"] for f in (fit, stored)]
    assert best[1]["predicted_responses"] == pytest.approx(best[0]["predicted_responses"])


@pytest.mark.parametrize("wrong", [["x1", "x2", "x3", "x9"], ["x9"], "x1"])
@pytest.mark.parametrize("method", ["desirability", "stationary_point"])
def test_components_that_are_not_factors_are_refused(wrong: list[str] | str, method: str) -> None:
    model = {**_scheffe(*YARN), "mixture_components": wrong}
    region = DesignRegion([Factor(name=name, type="mixture") for name in YARN[0]])
    for options in ({}, {"region": region}):
        with pytest.raises(ValueError, match="mixture_components is a list of the model's factors"):
            optimize_responses([model], [GOAL], method=method, **options)
    with pytest.raises(ValueError, match="mixture_components is a list of the model's factors"):
        steepest_path(model)


def test_components_other_than_the_regions_are_refused() -> None:
    model = {**_scheffe(*YARN), "mixture_components": ["x1", "x2"]}
    region = DesignRegion([Factor(name=name, type="mixture") for name in YARN[0]])
    with pytest.raises(ValueError, match=r"are \['x1', 'x2'\], and the region's are \['x1', 'x2', 'x3'\]"):
        optimize_responses([model], [GOAL], region=region)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("with_region", [False, True])
@pytest.mark.parametrize("kind", ["process", "scheffe_quadratic", "main_effects", "interactions"])
def test_the_intervals_at_the_optimum_are_of_the_setting_reported(kind: str, with_region: bool) -> None:
    """The fitted object is on the coded factors, so a component goes to it coded: 6.82 stood beside 12.11."""
    rng = np.random.default_rng(11)
    names = ["A", "B"] if kind == "process" else YARN[0]
    if kind == "process":
        runs = pd.DataFrame(list(itertools.product((40.0, 50.0, 60.0), (1.0, 2.0, 3.0))), columns=names)
        runs["y"] = 5 + 0.2 * runs["A"] - runs["B"] + rng.normal(0, 0.1, 9)
        region = DesignRegion([Factor(name="A", low=40, high=60), Factor(name="B", low=1, high=3)])
    else:
        runs = pd.concat([TEN, TEN], ignore_index=True)
        runs["y"] += rng.normal(0, 0.1, 20)
        region = DesignRegion([Factor(name=name, type="mixture") for name in names])
    fit = analyze_experiment(
        runs, response_column="y", model="interactions" if kind == "process" else kind, analysis_type="coefficients"
    )
    coded = runs.copy()
    for name, ends in (fit.get("factor_coding") or {}).items():
        coded[name] = (2 * runs[name] - ends["low"] - ends["high"]) / (ends["high"] - ends["low"])
    right = f"({' + '.join(names)})" + ("" if kind == "main_effects" else " ** 2")
    results = smf.ols(f"y ~ {right}" + (" - 1" if kind.startswith("scheffe") else ""), coded).fit()
    options = {"region": region} if with_region else {}
    found = optimize_responses([fit], [WIDE], fitted_results=[results], **options)["desirability"]
    interval = found["response_intervals"]["y"]
    assert interval["predicted"] == pytest.approx(found["predicted_responses"]["y"], rel=1e-9)
    for kind_of in ("confidence_interval", "prediction_interval"):
        low, high = interval[kind_of]
        assert low < found["predicted_responses"]["y"] < high


def test_a_scheffe_fit_to_runs_that_do_not_sum_to_one_does_not_say_which_it_is() -> None:
    """Its form is read as before: proportions rounded so far that a run sums to 1.03 are still of a blend."""
    rough = TEN.assign(x1=TEN["x1"].round(1), x2=TEN["x2"].round(1), x3=TEN["x3"].round(1))
    assert rough[YARN[0]].sum(axis=1).min() < 0.95
    with pytest.warns(UserWarning, match="do not sum to 1"):
        fit = analyze_experiment(rough, response_column="y", model="scheffe_quadratic", analysis_type="coefficients")
    assert "mixture_components" not in fit
    assert _stationary(fit)["constraint"] == "the components sum to 1"


# ---------------------------------------------------------------------------
# A fit says what its runs show, and one that cannot be placed is refused
# ---------------------------------------------------------------------------

#: The plots that draw a model over the coded box of its factors.
BOX_PLOTS = (
    "contour", "perturbation", "profiler", "ridge_trace", "desirability_contour", "overlay", "cube_plot",
)  # fmt: skip
FULL = "y ~ x1 + x2 + x3 + x1:x2 + x1:x3 + x2:x3 - 1"


def _off_one(case: str) -> tuple[dict, str]:
    """Return a fit to blends that are not plainly proportions, and the words that refuse it."""
    runs = pd.concat([TEN, TEN.assign(y=TEN["y"] + 0.1)], ignore_index=True)
    if case == "percent":
        runs[YARN[0]] *= 100
        words = r"hold the total of \['x1', 'x2', 'x3'\] at 100, .* each divided by 100"
    elif case == "one decimal":
        runs[YARN[0]] = runs[YARN[0]].round(1)
        words = r"\['x1', 'x2', 'x3'\] sum to between 0\.9 and 1\.1 in the runs"
    else:
        runs = pd.concat([runs.assign(z=0.0), runs.assign(z=1.0, y=runs["y"] + 2 * runs["x1"])], ignore_index=True)
        words = "blend"
    formula = FULL if case != "z at 0 and 1" else "y ~ x1 + x2 + x3 + x1:x3 + x1:z - 1"
    return analyze_experiment(runs, response_column="y", model=formula, analysis_type="coefficients"), words


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("case", ["percent", "one decimal", "z at 0 and 1"])
def test_a_blend_off_a_total_of_one_is_answered_by_no_method_and_no_plot(case: str) -> None:
    """The fits were called process factors: the path ended at -54%, -142% and -70%, and every plot drew a cube."""
    fit, words = _off_one(case)
    stored = json.loads(json.dumps(fit))
    for method in (
        "steepest_ascent", "steepest_descent", "ridge_analysis", "stationary_point", "canonical_analysis",
        "desirability",
    ):  # fmt: skip
        with pytest.raises(ValueError, match=words):
            optimize_responses([stored], [WIDE], method=method)
    with pytest.raises(ValueError, match=words):
        optimize_responses([stored, {**stored, "response_name": "z"}], [WIDE, WIDE], method="pareto_front")
    for given in (stored, {"y": stored, "again": stored}):
        with pytest.raises(ValueError, match=words):
            steepest_path(given)
    for plot_type in BOX_PLOTS:
        with pytest.raises(ValueError, match=words):
            create_plot(plot_type, analysis_results=stored, factors_to_plot=["x1", "x2"]).to_spec()


@pytest.mark.filterwarnings("ignore")
def test_a_process_factor_at_zero_and_one_does_not_hide_the_components() -> None:
    """With its region the best blend is found; the model in coded units has an intercept, so nothing is lost."""
    fit, _ = _off_one("z at 0 and 1")
    assert fit["mixture_components"] == YARN[0]
    runs = pd.concat([TEN.assign(z=0.0), TEN.assign(z=1.0, y=TEN["y"] + 2 * TEN["x1"])], ignore_index=True)
    full = analyze_experiment(runs, response_column="y", model="interactions", analysis_type="coefficients")
    region = DesignRegion([*(Factor(name=n, type="mixture") for n in YARN[0]), Factor(name="z", low=0, high=1)])
    found = optimize_responses([full], [WIDE], region=region)["desirability"]
    best = max(10 * a + 8 * (1 - a) + 12 * a * (1 - a) + 2 * a for a in np.linspace(0, 1, 1001))
    _assert_blend({name: found["optimal_coded"][name] for name in YARN[0]})
    assert found["predicted_responses"]["y"] == pytest.approx(best, abs=1e-3)


#: Eight blends with each proportion rounded to one decimal: their totals are 0.9, 1.0 and 1.1.
ROUGH = {
    "x1": [0.2, 0.5, 0.3, 0.6, 0.1, 0.4, 0.7, 0.3],
    "x2": [0.4, 0.2, 0.5, 0.3, 0.2, 0.1, 0.2, 0.3],
    "x3": [0.5, 0.3, 0.3, 0.1, 0.6, 0.6, 0.2, 0.3],
}


@pytest.mark.filterwarnings("ignore")
def test_blends_rounded_until_their_total_moves_are_not_called_process_factors() -> None:
    """They were: the steepest ascent, which main refuses for a model of this form, then left the simplex."""
    runs = pd.DataFrame(ROUGH)
    runs["y"] = 10 * runs["x1"] + 5 * runs["x2"] + 8 * runs["x3"] + 12 * runs["x1"] * runs["x3"]
    fit = analyze_experiment(runs, response_column="y", model=FULL, analysis_type="coefficients")
    assert "mixture_components" not in fit
    assert "constant_total" not in fit
    for method in ("steepest_ascent", "steepest_descent", "ridge_analysis"):
        with pytest.raises(ValueError, match="of a blend, whose components sum to 1"):
            optimize_responses([fit], [WIDE], method=method)


@pytest.mark.parametrize(
    ("columns", "scheffe_form", "expected"),
    [
        ({"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1]}, True, {"mixture_components": []}),
        ({"A": [0.2, 0.4, 0.2, 0.4], "B": [0.4, 0.4, 0.8, 0.8]}, True, {"mixture_components": []}),
        ({"T": [100, 101, 100, 101], "P": [50, 50, 51, 51]}, True, {"mixture_components": []}),
        ({"T": [100, 101, 102, 103], "P": [5, 5, 5, 5]}, True, {"mixture_components": []}),
        # the indicators of three labels: a sum of 1, and no blend
        ({"a": [1, 0, 0, 1], "b": [0, 1, 0, 0], "c": [0, 0, 1, 0]}, True, {}),
        ({"a": [0, 1, 0, 1], "b": [0, 0, 1, 1]}, True, {"mixture_components": []}),
        # a mixture beside a factor of its own at 0 and 1
        (
            {"a": [1, 0, 0.5, 1, 0, 0.5], "b": [0, 1, 0.5, 0, 1, 0.5], "z": [0, 0, 0, 1, 1, 1]},
            False,
            {"mixture_components": ["a", "b"]},
        ),
        (
            {"a": [70, 40, 10, 25], "b": [30, 60, 90, 75]},
            False,
            {"constant_total": {"factors": ["a", "b"], "low": 100.0, "high": 100.0}},
        ),
        # 2 a + b is 10 in every run: the factors do not enter alike, so their own total says nothing
        (
            {"a": [1, 2, 3, 4], "b": [8, 6, 4, 2]},
            False,
            {"constant_total": {"factors": ["a", "b"], "low": None, "high": None}},
        ),
        # with no more runs than factors some sum is always constant
        ({"a": [1, 2], "b": [8, 5]}, True, {}),
        # nearly a constant total, in a model with an intercept
        ({"a": [0.7, 0.4, 0.1, 0.3], "b": [0.3, 0.7, 0.9, 0.7]}, False, {}),
        # proportions rounded to one decimal, with totals from 0.9 to 1.1: neither held nor free
        (ROUGH, True, {}),
        (ROUGH, False, {}),
    ],
)
def test_what_the_runs_show_of_a_total(columns: dict, scheffe_form: bool, expected: dict) -> None:
    runs = pd.DataFrame(columns).astype(float)
    assert what_the_runs_hold(runs, list(columns), scheffe_form=scheffe_form) == expected


@pytest.mark.parametrize("unit", [1, 3, 7, 10, 100, 0.1, 0.001])
def test_a_total_at_a_bound_is_read_alike_in_every_unit(unit: float) -> None:
    """Ten blends to one decimal move their total by 0.2 of a part, the bound: read by the rounding of the unit.

    In units of 3 the runs showed nothing where in units of 1 they showed a total, and on another processor the two
    changed places: the refusal of a fit to such runs then named the total on one machine and not on the next.
    """
    runs = TEN[YARN[0]].round(1) * unit
    held = what_the_runs_hold(runs, YARN[0], scheffe_form=True)["constant_total"]
    assert held["factors"] == YARN[0]
    assert (held["low"], held["high"]) == pytest.approx((0.9 * unit, 1.1 * unit))


def test_a_combination_that_is_not_a_total_is_refused_by_its_factors() -> None:
    runs = pd.DataFrame({"a": [1.0, 2, 3, 4] * 2, "b": [8.0, 6, 4, 2] * 2})
    runs["y"] = runs["a"] ** 2 + np.arange(8) / 100
    fit = analyze_experiment(runs, response_column="y", model="y ~ a + I(a ** 2) + b - 1", analysis_type="coefficients")
    with pytest.raises(ValueError, match=r"combination of the factors \['a', 'b'\] constant.*Leave one of them out"):
        optimize_responses([fit], [WIDE])


def _stored(fit: dict) -> dict:
    """Return a fit as an earlier version stored it: through JSON, without the key it did not write."""
    return {key: value for key, value in json.loads(json.dumps(fit)).items() if key != "mixture_components"}


def test_a_stored_process_fit_is_searched_as_it_was() -> None:
    """In actual units at -1 and +1 it was read as a blend: 0.547 at a "total of 1" for a best of 1.947."""
    runs = pd.DataFrame(list(itertools.product((-1.0, 0.0, 1.0), repeat=2)), columns=["A", "B"])
    runs["y"] = runs["A"] + 2 * runs["B"] + runs["A"] * runs["B"]
    for coding in ("coded", "actual"):
        fit = _stored(
            analyze_experiment(
                runs, response_column="y", model="y ~ A*B - 1", coding=coding, analysis_type="coefficients"
            )
        )
        found = optimize_responses([fit], [{"goal": "maximize", "low": -5.0, "high": 5.0}])["desirability"]
        assert found["predicted_responses"]["y"] == pytest.approx(4.0)
        assert "constraint" not in found
        assert steepest_path(fit)["direction_vector"] == pytest.approx({"A": 1 / 5**0.5, "B": 2 / 5**0.5})


@pytest.mark.parametrize("model", ["scheffe_linear", "scheffe_quadratic"])
def test_a_stored_scheffe_fit_is_known_by_the_name_of_its_model(model: str) -> None:
    fit = _stored(analyze_experiment(TEN, response_column="y", model=model, analysis_type="coefficients"))
    found = optimize_responses([fit], [WIDE])["desirability"]
    _assert_blend(found["optimal_coded"])
    theta = {entry["term"]: entry["coefficient"] for entry in fit["coefficients"]}
    x = dict(zip(YARN[0], BLENDS.T, strict=True))
    best = sum(value * np.prod([x[part] for part in term.split(":")], axis=0) for term, value in theta.items()).max()
    assert best - 1e-9 <= found["predicted_responses"]["y"] <= best + 0.001
    for refused in (lambda: optimize_responses([fit], method="steepest_ascent"), lambda: steepest_path(fit)):
        with pytest.raises(ValueError, match="would leave the simplex"):
            refused()
