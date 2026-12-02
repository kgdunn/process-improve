"""optimize_responses on a Scheffe model: the stationary point is a blend, found on the simplex."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

from process_improve.experiments import DesignRegion, Factor, optimize_responses
from process_improve.tool_spec import execute_tool_call

#: A Scheffe quadratic model of a three-plasticizer formulation (#1584): p1, p2, p3, then p1:p2, p1:p3, p2:p3.
PLASTICIZERS = (["p1", "p2", "p3"], [-50.1465, -282.198, -911.648], [317.363, 1464.330, 1846.218])


def _scheffe(names: list[str], linear: list[float], cross: list[float]) -> dict:
    """Return a fitted Scheffe quadratic model: a term for each component and for each pair."""
    terms = [{"term": name, "coefficient": value} for name, value in zip(names, linear, strict=True)]
    pairs = itertools.combinations(names, 2)
    terms += [{"term": f"{a}:{b}", "coefficient": value} for (a, b), value in zip(pairs, cross, strict=True)]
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
