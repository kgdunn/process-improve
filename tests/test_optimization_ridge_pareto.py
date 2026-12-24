"""Ridge analysis and Pareto front for response surfaces (#208).

Both replace stubs. The tests check them against independent ground truth rather
than against their own output: the ridge against a dense sample of each sphere,
the front against a dense grid of the design region.
"""

from __future__ import annotations

import itertools
import threading
import warnings

import numpy as np
import pytest
import scipy.linalg

from process_improve.experiments.optimization import (
    _extract_b_and_B,
    _farthest_on_restrictions,
    _non_dominated,
    _pareto_front,
    _ridge_analysis,
    _RidgeAt,
    _simplex_weights,
    optimize_responses,
    restriction_basis,
)

TERMS_2D = ("Intercept", "A", "B", "I(A ** 2)", "I(B ** 2)", "A:B")


def coefficients(values: tuple[float, ...], terms: tuple[str, ...] = TERMS_2D) -> list[dict[str, object]]:
    """Build the coefficient list ``analyze_experiment`` returns, from bare numbers."""
    return [{"term": term, "coefficient": float(value)} for term, value in zip(terms, values, strict=True)]


def model(name: str, values: tuple[float, ...]) -> dict[str, object]:
    """Build the fitted-model dict ``optimize_responses`` consumes."""
    return {"response_name": name, "factor_names": ["A", "B"], "coefficients": coefficients(values)}


def best_on_sphere(
    coefs: list[dict[str, object]],
    names: list[str],
    radius: float,
    *,
    maximise: bool,
    n: int = 200_000,
) -> float:
    """Sample the sphere densely and return the best predicted response on it."""
    b0, b, B = _extract_b_and_B(coefs, names)
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(n, len(names)))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    x = directions * radius
    y = b0 + x @ b + np.einsum("ij,jk,ik->i", x, B, x)
    return float(np.max(y) if maximise else np.min(y))


# ---------------------------------------------------------------------------
# Ridge analysis
# ---------------------------------------------------------------------------

# Each case names the shape of surface it covers; together they exercise the
# ordinary path, a saddle, three factors, and both hard cases.
RIDGE_CASES = {
    "interior maximum": (
        coefficients((40.0, 5.25, -2.0, -3.0, -1.5, 1.5)),
        ["A", "B"],
    ),
    "saddle": (
        coefficients((10.0, 1.0, 0.5, 2.0, -3.0, 0.4)),
        ["A", "B"],
    ),
    "three factors, rising ridge": (
        coefficients(
            (5.0, 2.0, -1.0, 0.3, -1.0, -1.05, -0.2, 1.9),
            ("Intercept", "A", "B", "C", "I(A ** 2)", "I(B ** 2)", "I(C ** 2)", "A:B"),
        ),
        ["A", "B", "C"],
    ),
    "hard case: stationary point at the center": (
        coefficients((7.0, 0.0, 0.0, -1.0, -4.0, 0.0)),
        ["A", "B"],
    ),
    "hard case: b orthogonal to the leading eigenvector": (
        coefficients((7.0, 0.0, 3.0, -1.0, -4.0, 0.0)),
        ["A", "B"],
    ),
}


@pytest.mark.parametrize("case", sorted(RIDGE_CASES))
@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_ridge_point_is_the_optimum_on_its_sphere(case: str, direction: str) -> None:
    """Every point on the path beats 200,000 samples of the same sphere.

    This is the property that matters and the one a grid search over the Lagrange
    multiplier does not have: the returned point is *the* constrained optimum,
    not a good point rescaled onto the right radius.
    """
    coefs, names = RIDGE_CASES[case]
    maximise = direction == "maximize"
    result = _ridge_analysis(coefs, names, direction=direction, n_radii=6, max_radius=1.5)

    for point in result["path"][1:]:
        x = np.array([point["coded"][n] for n in names])
        assert np.linalg.norm(x) == pytest.approx(point["radius"], abs=1e-9), "the point must lie on its sphere"
        sampled = best_on_sphere(coefs, names, point["radius"], maximise=maximise)
        if maximise:
            assert point["predicted_response"] >= sampled - 1e-9
        else:
            assert point["predicted_response"] <= sampled + 1e-9


def test_ridge_radii_and_multiplier_are_monotone() -> None:
    """Radii ascend from the center, and the multiplier falls as the sphere grows.

    The monotone multiplier is what makes the root-find well posed, so a break in
    it means the solver has wandered inside the spectrum and is returning saddle
    points rather than maxima.
    """
    coefs, names = RIDGE_CASES["interior maximum"]
    path = _ridge_analysis(coefs, names, n_radii=8, max_radius=1.2)["path"]

    radii = [point["radius"] for point in path]
    assert radii == sorted(radii)
    assert radii[0] == 0.0

    mus = [point["mu"] for point in path[1:]]
    assert all(later < earlier for earlier, later in itertools.pairwise(mus))

    largest_eigenvalue = max(_ridge_analysis(coefs, names, max_radius=1.0)["eigenvalues"])
    assert all(mu > largest_eigenvalue for mu in mus), "a constrained maximum needs mu above the spectrum"


def test_ridge_turns_over_at_the_stationary_point() -> None:
    """Past the stationary point the constraint stops helping, so the ridge falls.

    The reported ``stationary_point_radius`` is where that happens, and it is the
    practical read of the whole trace: moving further than that buys nothing.
    """
    coefs, names = RIDGE_CASES["interior maximum"]
    result = _ridge_analysis(coefs, names, n_radii=40, max_radius=1.5)
    radius_at_peak = max(result["path"], key=lambda point: point["predicted_response"])["radius"]

    assert result["stationary_point_radius"] == pytest.approx(0.8508, abs=1e-3)
    assert radius_at_peak == pytest.approx(result["stationary_point_radius"], abs=0.04)


def test_ridge_from_a_centred_stationary_point_follows_an_eigenvector() -> None:
    """With ``b = 0`` there is no interior multiplier; the ridge is an eigenvector.

    This is the hard case of the trust-region subproblem. The surface here is
    ``7 - A**2 - 4*B**2``, so the flattest direction is A and the ridge of maxima
    runs along it.
    """
    coefs, names = RIDGE_CASES["hard case: stationary point at the center"]
    path = _ridge_analysis(coefs, names, direction="maximize", n_radii=4, max_radius=1.0)["path"]

    for point in path[1:]:
        assert abs(point["coded"]["A"]) == pytest.approx(point["radius"], abs=1e-9)
        assert point["coded"]["B"] == pytest.approx(0.0, abs=1e-9)
        assert point["predicted_response"] == pytest.approx(7.0 - point["radius"] ** 2, abs=1e-9)


def test_ridge_needs_curvature() -> None:
    """A first-order model has no ridge, and the message says what to use instead."""
    first_order = coefficients((10.0, 2.0, -1.0), ("Intercept", "A", "B"))
    result = _ridge_analysis(first_order, ["A", "B"])
    assert "steepest_ascent" in result["error"]
    assert "path" not in result


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"direction": "sideways"}, "must be 'maximize' or 'minimize'"),
        ({"n_radii": 0}, "at least 1"),
        ({"max_radius": 0.0}, "must be positive"),
    ],
)
def test_ridge_rejects_bad_arguments(kwargs: dict, match: str) -> None:
    coefs, names = RIDGE_CASES["interior maximum"]
    with pytest.raises(ValueError, match=match):
        _ridge_analysis(coefs, names, **kwargs)


def test_ridge_through_optimize_responses_reports_actual_units() -> None:
    """``search_bounds`` sets how far the trace goes, and ranges add actual units."""
    result = optimize_responses(
        fitted_models=[model("yield", (40.0, 5.25, -2.0, -3.0, -1.5, 1.5))],
        method="ridge_analysis",
        n_steps=4,
        search_bounds=(-1.41, 1.41),
        factor_ranges={"A": {"low": 150.0, "high": 200.0}, "B": {"low": 2.0, "high": 4.0}},
    )["ridge_analysis"]

    assert result["max_radius"] == pytest.approx(1.41)
    assert len(result["path"]) == 5
    assert result["path"][0]["actual"] == {"A": 175.0, "B": 3.0}

    furthest = result["path"][-1]
    assert furthest["actual"]["A"] == pytest.approx(175.0 + furthest["coded"]["A"] * 25.0)


#: Hoerl's surface, Box and Draper (2007) Section 12.3: y = 80 + 0.1 x1 + 0.2 x2 + 0.2 x1^2 + 0.1 x2^2 + x1 x2.
HOERL = (80.0, 0.1, 0.2, 0.2, 0.1, 1.0)


def test_a_multiplier_gives_box_and_drapers_point() -> None:
    """Eq. (12.3.4), x = -(B - mu I)^-1 b / 2: mu = 0.8 is (0.50, 0.50), and path 3 at mu = 0.2 is (-0.22, -0.10)."""
    path = optimize_responses([model("y", HOERL)], method="ridge_analysis", multipliers=[0.8, 0.2])["ridge_analysis"]
    first, third = path["path"]
    assert [first["coded"]["A"], first["coded"]["B"]] == pytest.approx([0.5, 0.5])
    assert first["radius"] == pytest.approx(0.5**0.5)
    assert first["predicted_response"] == pytest.approx(80.475)
    assert [third["coded"]["A"], third["coded"]["B"], third["radius"]] == pytest.approx([-0.22, -0.10, 0.242], abs=5e-3)
    assert third["predicted_response"] == pytest.approx(79.99, abs=5e-3)
    assert path["max_radius"] == pytest.approx(0.5**0.5)


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_the_multipliers_of_chosen_radii_give_the_same_points(direction: str) -> None:
    """Radii and multipliers are two ways into one path: each radius's multiplier gives back its point."""
    fit = [model("yield", (40.0, 5.25, -2.0, -3.0, -1.5, 1.5))]
    by_radius = optimize_responses(fit, method="ridge_analysis", radii=[0.0, 0.3, 1.2], ridge_direction=direction)
    path = by_radius["ridge_analysis"]["path"]
    assert [entry["radius"] for entry in path] == [0.0, 0.3, 1.2]
    assert path[0]["mu"] == (np.inf if direction == "maximize" else -np.inf), "the multiplier's limit at radius 0"
    by_multiplier = optimize_responses(fit, method="ridge_analysis", multipliers=[e["mu"] for e in path[1:]])
    for entry, again in zip(path[1:], by_multiplier["ridge_analysis"]["path"], strict=True):
        assert again["radius"] == pytest.approx(entry["radius"])
        assert again["coded"] == pytest.approx(entry["coded"])


def test_hoerls_paths_are_told_apart_and_their_start_is_box_and_drapers() -> None:
    """Section 12.3: paths 2 and 3 begin at R = 0.19685, mu = -0.00286, the point (-0.196, -0.021)."""
    ridge = optimize_responses([model("y", HOERL)], method="ridge_analysis", multipliers=[0.8, 0.5, 0.2, -0.2, -0.5])[
        "ridge_analysis"
    ]
    kinds = [entry["kind"] for entry in ridge["path"]]
    assert kinds == ["maximum", "local maximum", "local maximum", "local minimum", "minimum"]
    [start] = ridge["path_starts"]
    assert start["between"] == pytest.approx(ridge["eigenvalues"])
    assert (start["mu"], start["radius"]) == pytest.approx((-0.00286, 0.19685), abs=5e-6)
    assert [start["coded"]["A"], start["coded"]["B"]] == pytest.approx([-0.196, -0.021], abs=5e-4)
    at_start = optimize_responses([model("y", HOERL)], method="ridge_analysis", multipliers=[start["mu"]])
    assert at_start["ridge_analysis"]["path"][0]["kind"] == "degenerate", "the two paths meet there"


def test_each_kind_is_what_the_response_does_around_the_circle() -> None:
    """On the circle of radius 0.5 the response has four turning points: the kind of each is read off its neighbours."""
    b0, b, big_b = _extract_b_and_B(coefficients(HOERL), ["A", "B"])
    angle = np.linspace(0.0, 2 * np.pi, 200_000, endpoint=False)
    x = 0.5 * np.column_stack([np.cos(angle), np.sin(angle)])
    y = b0 + x @ b + np.einsum("ij,jk,ik->i", x, big_b, x)
    before, after = np.roll(y, 1), np.roll(y, -1)
    turning = np.flatnonzero(((y > before) & (y > after)) | ((y < before) & (y < after)))
    assert len(turning) == 4
    expected = {}
    for i in turning:
        top = y[i] > before[i]
        extreme = y[i] == (y.max() if top else y.min())
        # The multiplier of the point: (B - mu I) x = -b / 2, so mu = x'(B x + b / 2) / |x|^2.
        mu = float(x[i] @ (big_b @ x[i] + b / 2) / (x[i] @ x[i]))
        expected[mu] = ("" if extreme else "local ") + ("maximum" if top else "minimum")
    ridge = optimize_responses([model("y", HOERL)], method="ridge_analysis", multipliers=list(expected))
    assert [entry["kind"] for entry in ridge["ridge_analysis"]["path"]] == list(expected.values())
    assert all(entry["radius"] == pytest.approx(0.5, abs=1e-4) for entry in ridge["ridge_analysis"]["path"])


def test_three_factors_have_two_path_starts_each_the_nearest_point_between_its_eigenvalues() -> None:
    """Between each two eigenvalues the radius of x(mu) comes down to one smallest value: a dense grid finds no less."""
    terms = ("Intercept", "A", "B", "C", "I(A ** 2)", "I(B ** 2)", "I(C ** 2)", "A:B", "A:C", "B:C")
    values = (50.0, 1.0, -0.5, 0.8, -2.0, 0.5, 1.5, 0.6, -0.4, 0.3)
    fit = {"response_name": "y", "factor_names": ["A", "B", "C"], "coefficients": coefficients(values, terms)}
    ridge = optimize_responses([fit], method="ridge_analysis")["ridge_analysis"]
    _, b, big_b = _extract_b_and_B(fit["coefficients"], ["A", "B", "C"])
    eigenvalues = ridge["eigenvalues"]
    starts = ridge["path_starts"]
    assert [s["between"] for s in starts] == [eigenvalues[:2], eigenvalues[1:]]
    for start in starts:
        low, high = start["between"]
        grid = np.linspace(low, high, 20_002)[1:-1]
        radii = [np.linalg.norm(np.linalg.solve(big_b - mu * np.eye(3), -b / 2)) for mu in grid]
        assert start["radius"] <= min(radii) + 1e-12
        assert start["radius"] == pytest.approx(min(radii), rel=1e-6)
        point = np.array([start["coded"][name] for name in "ABC"])
        assert np.linalg.norm(point) == pytest.approx(start["radius"])
        assert (big_b - start["mu"] * np.eye(3)) @ point == pytest.approx(-b / 2), "a stationary point on its sphere"


@pytest.mark.parametrize(
    ("values", "why"),
    [
        ((10.0, 1.0, 0.0, -1.0, 2.0, 0.0), "b is along one eigenvector only, so the radius has no smallest value"),
        ((10.0, 1.0, 1.0, 1.0, 1.0, 0.0), "equal eigenvalues leave no gap"),
    ],
)
def test_a_gap_without_a_smallest_radius_has_no_path_start(values: tuple[float, ...], why: str) -> None:
    ridge = optimize_responses([model("y", values)], method="ridge_analysis")["ridge_analysis"]
    assert ridge["path_starts"] == [], why


def test_a_path_start_about_a_focus_is_measured_from_it() -> None:
    """About a focus f the linear part is b + 2 B f: the start is stationary for it, and nearest f in its gap."""
    focus = np.array([0.3, -0.4])
    ridge = optimize_responses([model("y", HOERL)], method="ridge_analysis", focus={"A": 0.3, "B": -0.4})
    [start] = ridge["ridge_analysis"]["path_starts"]
    offset = np.array([start["coded"]["A"], start["coded"]["B"]]) - focus
    assert np.linalg.norm(offset) == pytest.approx(start["radius"])
    _, b, big_b = _extract_b_and_B(coefficients(HOERL), ["A", "B"])
    shifted = b + 2 * big_b @ focus
    np.testing.assert_allclose((big_b - start["mu"] * np.eye(2)) @ offset, -shifted / 2, atol=1e-10)
    low, high = start["between"]
    grid = np.linspace(low, high, 20_002)[1:-1]
    radii = [np.linalg.norm(np.linalg.solve(big_b - mu * np.eye(2), -shifted / 2)) for mu in grid]
    assert start["radius"] <= min(radii) + 1e-12


def test_each_kind_about_a_focus_is_what_the_response_does_around_its_circle() -> None:
    """The kinds are read on circles about the focus, not about the design centre."""
    focus = np.array([0.3, -0.4])
    b0, b, big_b = _extract_b_and_B(coefficients(HOERL), ["A", "B"])
    angle = np.linspace(0.0, 2 * np.pi, 200_000, endpoint=False)
    ridge = optimize_responses(
        [model("y", HOERL)], method="ridge_analysis", focus={"A": 0.3, "B": -0.4}, multipliers=[0.8, 0.5, -0.5]
    )["ridge_analysis"]
    for entry in ridge["path"]:
        x = focus + entry["radius"] * np.column_stack([np.cos(angle), np.sin(angle)])
        y = b0 + x @ b + np.einsum("ij,jk,ik->i", x, big_b, x)
        at = np.array([entry["coded"]["A"], entry["coded"]["B"]])
        nearest = int(np.argmin(np.linalg.norm(x - at, axis=1)))
        before, after = y[nearest - 1], y[(nearest + 1) % len(y)]
        top = y[nearest] >= max(before, after)
        extreme = np.isclose(y[nearest], y.max() if top else y.min(), atol=1e-9)
        assert entry["kind"] == ("" if extreme else "local ") + ("maximum" if top else "minimum"), entry


def test_the_start_of_a_pair_of_paths_is_reported_as_the_path_is() -> None:
    """In actual units, and flagged when it falls outside the search box."""
    ranges = {"A": {"low": 100.0, "high": 200.0}, "B": {"low": 1.0, "high": 3.0}}
    ridge = optimize_responses(
        [model("y", HOERL)], method="ridge_analysis", factor_ranges=ranges, search_bounds=(-0.1, 0.1)
    )["ridge_analysis"]
    [start] = ridge["path_starts"]
    assert start["actual"] == pytest.approx({"A": 150 + 50 * start["coded"]["A"], "B": 2 + start["coded"]["B"]})
    assert start["inside_search_bounds"] is False, "A at -0.196 is outside (-0.1, 0.1)"


def test_eigenvalues_a_few_spacings_apart_still_give_their_start_without_a_warning() -> None:
    """B = diag(1, 1 + 1e-8): the gap is narrower than the usual margin, which once rounded onto the poles."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ridge = optimize_responses([model("y", (0.0, 1.0, 1.0, 1.0, 1.0 + 1e-8, 0.0))], method="ridge_analysis")
    [start] = ridge["ridge_analysis"]["path_starts"]
    low, high = start["between"]
    assert low < start["mu"] < high


def test_a_point_at_the_centre_between_the_eigenvalues_is_degenerate() -> None:
    """With b = 0 every multiplier between the eigenvalues gives the centre, which has no directions on a sphere."""
    ridge = optimize_responses(
        [model("y", (5.0, 0.0, 0.0, -1.0, 2.0, 0.0))], method="ridge_analysis", multipliers=[0.5]
    )
    [entry] = ridge["ridge_analysis"]["path"]
    assert (entry["radius"], entry["kind"]) == (0.0, "degenerate")


def test_with_every_eigenvalue_equal_the_ridge_s_direction_names_the_point() -> None:
    """B = I and b = 0: every point of a sphere ties, and a ridge of minima calls its points minima."""
    sphere = (5.0, 0.0, 0.0, 1.0, 1.0, 0.0)
    for direction, kind in (("maximize", "maximum"), ("minimize", "minimum")):
        ridge = optimize_responses(
            [model("y", sphere)], method="ridge_analysis", ridge_direction=direction, radii=[0.5]
        )
        assert ridge["ridge_analysis"]["path"][0]["kind"] == kind


def test_an_infinite_multiplier_is_the_centre() -> None:
    path = optimize_responses([model("y", HOERL)], method="ridge_analysis", multipliers=[float("inf")])
    entry = path["ridge_analysis"]["path"][0]
    assert entry["radius"] == 0.0
    assert entry["predicted_response"] == pytest.approx(80.0)


def test_chosen_radii_do_not_warn_about_uneven_bounds() -> None:
    """The bounds no longer set how far the ridge goes, so the warning about them does not apply."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        optimize_responses([model("y", HOERL)], method="ridge_analysis", radii=[0.5], search_bounds=(-1.0, 2.0))


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"method": "ridge_analysis", "radii": [0.5], "multipliers": [0.8]}, "not both"),
        ({"method": "ridge_analysis", "multipliers": [-0.3524937810560445]}, "not an eigenvalue"),
        ({"method": "ridge_analysis", "radii": [-0.5]}, "0 or more"),
        ({"method": "stationary_point", "radii": [0.5]}, "go with method='ridge_analysis'"),
    ],
)
def test_bad_radii_and_multipliers_are_refused(options: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        optimize_responses([model("y", HOERL)], **options)


# ---------------------------------------------------------------------------
# Pareto front
# ---------------------------------------------------------------------------

# Found by sweeping random quadratic pairs for a front that a weighted sum cannot
# trace: only its two extreme points maximize any weighted sum of the responses.
NON_CONVEX_R1 = (1.75, -3.87, 3.19, 1.33, 0.77, -2.84)
NON_CONVEX_R2 = (-0.85, 3.79, -3.72, -2.87, 1.43, -3.71)

YIELD = (70.0, 10.0, 4.0, -6.0, -3.0, 2.0)
COST = (20.0, 8.0, -1.0, 3.0, 0.0, 0.0)
MAX_MIN_GOALS = [
    {"response": "yield", "goal": "maximize"},
    {"response": "cost", "goal": "minimize"},
]


def grid_responses(*coefs: tuple[float, ...], n: int = 601) -> tuple[np.ndarray, ...]:
    """Evaluate each coefficient set over an n-by-n grid of the coded cube."""
    axis = np.linspace(-1, 1, n)
    a, b = (grid.ravel() for grid in np.meshgrid(axis, axis))
    design = np.column_stack([np.ones_like(a), a, b, a**2, b**2, a * b])
    return tuple(design @ np.array(c) for c in coefs)


def test_front_points_are_not_dominated_by_the_whole_design_region() -> None:
    """No point in a 601x601 sweep beats a front point on one response for free."""
    front = _pareto_front([model("yield", YIELD), model("cost", COST)], MAX_MIN_GOALS, ["A", "B"])["front"]
    y_grid, c_grid = grid_responses(YIELD, COST)

    for point in front:
        y, c = point["responses"]["yield"], point["responses"]["cost"]
        beats = (y_grid >= y - 1e-9) & (c_grid <= c + 1e-9) & ((y_grid > y + 1e-4) | (c_grid < c - 1e-4))
        assert not beats.any(), f"({y:.4f}, {c:.4f}) is dominated"


def test_front_spans_the_ideal_point_and_trades_monotonically() -> None:
    """The front runs between the two single-objective optima, giving up cost for yield."""
    result = _pareto_front([model("yield", YIELD), model("cost", COST)], MAX_MIN_GOALS, ["A", "B"])
    front = result["front"]

    assert len(front) > 5
    assert result["ideal"]["yield"] == pytest.approx(max(p["responses"]["yield"] for p in front))
    assert result["ideal"]["cost"] == pytest.approx(min(p["responses"]["cost"] for p in front))

    yields = [p["responses"]["yield"] for p in front]
    costs = [p["responses"]["cost"] for p in front]
    assert yields == sorted(yields), "the front is reported in order of the first response"
    assert costs == sorted(costs), "and buying yield always costs more, which is what makes it a front"


def test_chebyshev_reaches_a_front_no_weighted_sum_can() -> None:
    """The reason for Chebyshev rather than a weighted sum, on a case that shows it.

    A weighted sum can only ever return points on the convex hull of the front.
    Here the hull touches the front at exactly two points, so weighting the two
    responses against each other, however finely, returns one of two answers and
    hides every compromise in between.
    """
    front = _pareto_front(
        [model("r1", NON_CONVEX_R1), model("r2", NON_CONVEX_R2)],
        [{"response": "r1", "goal": "maximize"}, {"response": "r2", "goal": "maximize"}],
        ["A", "B"],
    )["front"]
    r1_grid, r2_grid = grid_responses(NON_CONVEX_R1, NON_CONVEX_R2)

    reachable = {
        (round(float(r1_grid[i]), 6), round(float(r2_grid[i]), 6))
        for i in (int(np.argmax(w * r1_grid + (1 - w) * r2_grid)) for w in np.linspace(0, 1, 2001))
    }
    assert len(reachable) == 2, "the weighted-sum sweep must be the degenerate case this test is about"

    hull = np.array(sorted(reachable))
    found = np.array([[p["responses"]["r1"], p["responses"]["r2"]] for p in front])
    unsupported = sum(not bool((np.abs(hull - row).max(axis=1) < 1e-2).any()) for row in found)

    assert len(front) > 10
    assert unsupported >= len(front) - 2, "all but the two extremes are out of any weighted sum's reach"


def test_front_handles_a_target_goal() -> None:
    """A target goal joins the trade-off on the squared deviation from its target."""
    result = _pareto_front(
        [model("yield", YIELD), model("cost", COST)],
        [
            {"response": "yield", "goal": "maximize"},
            {"response": "cost", "goal": "target", "target": 25.0},
        ],
        ["A", "B"],
        n_points=15,
    )
    assert result["objectives"][1] == {"response": "cost", "goal": "target"}
    assert result["ideal"]["cost"] == pytest.approx(25.0, abs=1e-3), "the target is attainable, so it is the ideal"
    assert min(abs(p["responses"]["cost"] - 25.0) for p in result["front"]) < 0.01


def test_front_is_reproducible() -> None:
    """The random multi-starts are seeded, so two calls give the same front."""
    args = ([model("yield", YIELD), model("cost", COST)], MAX_MIN_GOALS, ["A", "B"])
    first = _pareto_front(*args)["front"]
    second = _pareto_front(*args)["front"]
    assert [p["responses"] for p in first] == [p["responses"] for p in second]


# ---------------------------------------------------------------------------
# No setting of the region beats a point of the front (EX7A-03)
# ---------------------------------------------------------------------------


def _polynomial(terms: dict[str, float], x: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """Evaluate a second-order model at the rows of *x*; a square is written "AA", a product "AB"."""
    columns = {name: x[:, j] for j, name in enumerate(names)}
    return sum(
        value * np.prod([columns[letter] for letter in term], axis=0) if term else np.full(len(x), value)
        for term, value in terms.items()
    )


def _named(name: str, terms: dict[str, float], names: tuple[str, ...]) -> dict[str, object]:
    def written(term: str) -> str:
        if not term:
            return "Intercept"
        return f"I({term[0]} ** 2)" if len(term) == 2 and term[0] == term[1] else ":".join(term)

    coefs = [{"term": written(term), "coefficient": value} for term, value in terms.items()]
    return {"response_name": name, "factor_names": list(names), "coefficients": coefs}


def _best_first(values: np.ndarray, goal: dict[str, object]) -> np.ndarray:
    """Return a response as a quantity of which more is better."""
    if goal["goal"] == "target":
        return -np.abs(values - goal["target"])
    return values if goal["goal"] == "maximize" else -values


#: Each case is its factors, the terms of each response, and its goals ("max", "min" or a target).
FRONTS = {
    "one response lacks a factor": ("AB", [{"": 50, "A": 5}, {"": 80, "A": -4, "B": 3, "BB": -3}], ["max", "max"]),
    "each response lacks a factor": (
        "AB",
        [{"": 9, "A": 2, "AA": -1.5}, {"": 5, "A": 1, "B": 1, "BB": -2}],
        ["max", "min"],
    ),
    "a target on a response that lacks a factor": (
        "AB",
        [{"": 50, "A": 5}, {"": 80, "A": -4, "B": 3, "AB": 2}],
        [52, "max"],
    ),
    "a factor in no response": (
        "ABC",
        [{"": 1, "A": 2, "AB": 1}, {"": 1, "A": -1, "B": 0.5, "BB": -1}],
        ["max", "max"],
    ),
    "identical responses": ("AB", [{"": 1, "A": 2, "BB": -1}, {"": 1, "A": 2, "BB": -1}], ["max", "max"]),
    "one response is constant": ("AB", [{"": 7}, {"": 1, "A": 2, "BB": -1}], ["max", "max"]),
    "three factors, three responses, each lacking one": (
        "ABC",
        [{"": 5, "A": 2, "B": -1, "BB": 1.5}, {"": 9, "B": 2, "C": 1, "BC": -2}, {"": 3, "A": 1, "C": 1.5, "CC": -1}],
        ["max", "min", "max"],
    ),
    "a front in two valleys": (
        "ABC",
        [
            {"": 5, "A": 0.941, "C": 0.337, "AC": 0.516, "AA": 0.118, "CC": 0.578},
            {
                "": 5, "A": 0.158, "B": 0.015, "C": -0.601, "AB": 0.344, "AC": -2.111, "BC": -0.975,
                "AA": -0.101, "BB": 0.753, "CC": 0.927,
            },
        ],
        ["max", "max"],
    ),
}  # fmt: skip


@pytest.mark.parametrize("scale", [1.0, 1e-9, 1e9])
@pytest.mark.parametrize("case", sorted(FRONTS))
def test_no_setting_of_the_region_dominates_a_front_point(case: str, scale: float) -> None:
    """Against a grid of the cube worked in this test, to one part in ten thousand of each response's range.

    The scale is a change of units of every response, which leaves the settings of the front where they are.
    """
    letters, responses, wanted = FRONTS[case]
    names = tuple(letters)
    responses = [{term: value * scale for term, value in terms.items()} for terms in responses]
    goals = [
        {"response": f"y{i}", "goal": f"{kind}imize"}
        if isinstance(kind, str)
        else {"response": f"y{i}", "goal": "target", "target": kind * scale}
        for i, kind in enumerate(wanted)
    ]
    models = [_named(f"y{i}", terms, names) for i, terms in enumerate(responses)]
    result = _pareto_front(models, goals, list(names), n_points=11)

    axis = np.linspace(-1, 1, 201 if len(names) == 2 else 41)
    grid = np.array(np.meshgrid(*[axis] * len(names))).reshape(len(names), -1).T
    on_grid = np.column_stack(
        [_best_first(_polynomial(t, grid, names), g) for t, g in zip(responses, goals, strict=True)]
    )
    size = np.where(np.ptp(on_grid, axis=0) > 0, np.ptp(on_grid, axis=0), scale)
    assert result["front"]
    for entry in result["front"]:
        x = np.array([[entry["coded"][name] for name in names]])
        own = np.array([_best_first(_polynomial(t, x, names), g)[0] for t, g in zip(responses, goals, strict=True)])
        gain = (on_grid - own) / size
        assert not ((gain >= -1e-9).all(axis=1) & (gain > 1e-4).any(axis=1)).any(), entry


def test_the_nadir_is_the_worst_of_each_response_on_the_front() -> None:
    """Yield 50 + 5A and purity 80 - 4A + 3B - 3B^2: on the front B is 0.5, so the worst purity is 76.75, at A = 1.

    It was 70, the purity at (1, -1), where the yield is no better.
    """
    letters, responses, _ = FRONTS["one response lacks a factor"]
    models = [_named(name, terms, tuple(letters)) for name, terms in zip(("yield", "purity"), responses, strict=True)]
    goals = [{"response": name, "goal": "maximize"} for name in ("yield", "purity")]
    result = _pareto_front(models, goals, list(letters))
    assert result["ideal"] == pytest.approx({"yield": 55.0, "purity": 84.75})
    assert result["nadir"] == pytest.approx({"yield": 45.0, "purity": 76.75})
    assert [entry["coded"]["B"] for entry in result["front"]] == pytest.approx([0.5] * len(result["front"]), abs=1e-3)


def test_a_factor_that_no_response_uses_stays_at_its_middle() -> None:
    letters, responses, _ = FRONTS["a factor in no response"]
    models = [_named(f"y{i}", terms, tuple(letters)) for i, terms in enumerate(responses)]
    front = _pareto_front(models, [{"response": f"y{i}", "goal": "maximize"} for i in range(2)], list(letters))["front"]
    assert len(front) > 5
    assert {round(entry["coded"]["C"], 9) for entry in front} == {0.0}


def test_front_needs_a_trade_off() -> None:
    """One response is not a multi-objective problem, and the message says so."""
    with pytest.raises(ValueError, match="at least two responses"):
        _pareto_front([model("yield", YIELD)], MAX_MIN_GOALS[:1], ["A", "B"])


def test_front_rejects_a_target_goal_with_no_target() -> None:
    with pytest.raises(ValueError, match="must supply 'target'"):
        _pareto_front(
            [model("yield", YIELD), model("cost", COST)],
            [{"response": "yield", "goal": "maximize"}, {"response": "cost", "goal": "target"}],
            ["A", "B"],
        )


def test_front_through_optimize_responses_reports_actual_units() -> None:
    result = optimize_responses(
        fitted_models=[model("yield", YIELD), model("cost", COST)],
        goals=MAX_MIN_GOALS,
        method="pareto_front",
        n_pareto_points=9,
        factor_ranges={"A": {"low": 150.0, "high": 200.0}, "B": {"low": 2.0, "high": 4.0}},
    )["pareto_front"]

    assert result["n_weights"] == 9
    for point in result["front"]:
        assert point["actual"]["A"] == pytest.approx(175.0 + point["coded"]["A"] * 25.0)
        assert point["actual"]["B"] == pytest.approx(3.0 + point["coded"]["B"] * 1.0)


# ---------------------------------------------------------------------------
# The pieces the two methods are built from
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("n_objectives", "n_points"), [(2, 5), (3, 10), (4, 20), (5, 30)])
def test_simplex_weights_are_a_partition_of_unity(n_objectives: int, n_points: int) -> None:
    """Das-Dennis: every weight vector is non-negative and sums to one."""
    weights = _simplex_weights(n_objectives, n_points)
    assert weights.shape[1] == n_objectives
    assert len(weights) >= n_points
    assert (weights >= 0).all()
    assert weights.sum(axis=1) == pytest.approx(1.0)
    assert len({tuple(np.round(w, 12)) for w in weights}) == len(weights), "no duplicate weight vectors"


def test_simplex_weights_include_the_single_objective_corners() -> None:
    """The corners anchor the ends of the front, so they must be in the lattice."""
    weights = _simplex_weights(3, 10)
    for corner in np.eye(3):
        assert any(np.allclose(w, corner) for w in weights)


def test_non_dominated_keeps_the_frontier_and_drops_the_rest() -> None:
    """More is better in every column, so (2, 2) dominates (1, 1) but not (1, 3)."""
    utilities = np.array([[2.0, 2.0], [1.0, 1.0], [1.0, 3.0], [3.0, 0.5], [2.0, 2.0]])
    keep = _non_dominated(utilities)
    assert keep.tolist() == [True, False, True, True, True]


def test_simplex_weights_for_one_objective_is_the_single_corner() -> None:
    """One objective has one weight vector; without the special case the lattice search would never end."""
    assert _simplex_weights(1, 7).tolist() == [[1.0]]


def test_front_rejects_an_unknown_goal() -> None:
    """A misspelt goal is named, with the three accepted spellings."""
    goals = [{"response": "yield", "goal": "maximise"}, {"response": "cost", "goal": "minimize"}]
    with pytest.raises(ValueError, match=r"^Unknown goal 'maximise'; expected 'maximize', 'minimize' or 'target'\.$"):
        optimize_responses([model("yield", YIELD), model("cost", COST)], goals=goals, method="pareto_front")


def test_front_needs_goals() -> None:
    with pytest.raises(ValueError, match=r"^Goals are required for Pareto front optimization\.$"):
        optimize_responses([model("yield", YIELD), model("cost", COST)], method="pareto_front")


def test_front_without_a_single_objective_optimum_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """The front is anchored at each response's own optimum; when no start reaches one, there is no front."""
    from process_improve.experiments import optimization

    monkeypatch.setattr(optimization, "_multistart_slsqp", lambda *_args, **_kwargs: None)
    with pytest.raises(RuntimeError, match=r"^Pareto front: no start converged inside the region for a single"):
        _pareto_front([model("yield", YIELD), model("cost", COST)], MAX_MIN_GOALS, ["A", "B"])


def test_a_focus_gives_box_and_drapers_table_about_it() -> None:
    """Section 12.4, the ridge from f = (0.5, 0.5): (0.932, 0.911) at mu = 1.6, and (3.324, 3.088), R = 3.830 at 0.8."""
    path = optimize_responses(
        [model("y", HOERL)], method="ridge_analysis", focus={"A": 0.5, "B": 0.5}, multipliers=[1.6, 0.8]
    )["ridge_analysis"]
    near, far = path["path"]
    assert [near["coded"]["A"], near["coded"]["B"], near["predicted_response"]] == pytest.approx(
        [0.932, 0.911, 81.382], abs=5e-4
    )
    assert [far["coded"]["A"], far["coded"]["B"], far["radius"], far["predicted_response"]] == pytest.approx(
        [3.324, 3.088, 3.830, 94.377], abs=5e-4
    )
    assert path["focus"] == {"A": 0.5, "B": 0.5}


def test_the_ridge_about_a_focus_is_the_best_point_on_each_circle_about_it() -> None:
    """At each radius from the focus, no point on that circle about the focus predicts more."""
    focus = np.array([0.3, -0.4])
    path = optimize_responses(
        [model("y", HOERL)], method="ridge_analysis", focus={"A": 0.3, "B": -0.4}, radii=[0.25, 0.8]
    )["ridge_analysis"]["path"]
    b0, b, big_b = _extract_b_and_B(coefficients(HOERL), ["A", "B"])
    angles = np.linspace(0.0, 2 * np.pi, 20_001)
    for entry in path:
        point = np.array([entry["coded"]["A"], entry["coded"]["B"]])
        assert np.linalg.norm(point - focus) == pytest.approx(entry["radius"])
        circle = focus + entry["radius"] * np.column_stack([np.cos(angles), np.sin(angles)])
        best = np.max(b0 + circle @ b + np.einsum("ij,jk,ik->i", circle, big_b, circle))
        assert entry["predicted_response"] == pytest.approx(best, abs=1e-6)


def test_a_focus_at_the_centre_changes_nothing() -> None:
    plain = optimize_responses([model("y", HOERL)], method="ridge_analysis", n_steps=3)["ridge_analysis"]
    centred = optimize_responses([model("y", HOERL)], method="ridge_analysis", n_steps=3, focus={})["ridge_analysis"]
    for a, b in zip(plain["path"], centred["path"], strict=True):
        assert b["coded"] == pytest.approx(a["coded"])
        assert b["predicted_response"] == pytest.approx(a["predicted_response"])
    assert centred["stationary_point_radius"] == pytest.approx(plain["stationary_point_radius"])


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"method": "ridge_analysis", "focus": {"C": 0.5}}, "focus must give finite coded values"),
        ({"method": "ridge_analysis", "focus": {"A": float("nan")}}, "focus must give finite coded values"),
        ({"method": "canonical_analysis", "focus": {"A": 0.5}}, "go with method='ridge_analysis'"),
    ],
)
def test_a_bad_focus_is_refused(options: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        optimize_responses([model("y", HOERL)], **options)


# ---------------------------------------------------------------------------
# Ridge analysis under linear restrictions (#970), Box and Draper (2007) Chapter 19
# ---------------------------------------------------------------------------

#: The Anik-Sukumar solubility mixture, Eq. (19.2.4): a Scheffe quadratic in four components that add up to 0.9.
SOLUBILITY = {
    "x1": 49.716,
    "x2": 8.414,
    "x3": 29.95,
    "x4": 4.3365,
    "x1:x2": -58.671,
    "x1:x3": -27.83,
    "x1:x4": -74.902,
    "x2:x3": 10.20,
    "x3:x4": 33.81,
}
COMPONENTS = ["x1", "x2", "x3", "x4"]


def solubility_ridge(restrictions: list[str], focus: dict[str, float], multipliers: list[float]) -> dict:
    """Trace the solubility ridge under the restrictions, at Box and Draper's multipliers."""
    fit = {
        "response_name": "solubility",
        "factor_names": COMPONENTS,
        "coefficients": [{"term": term, "coefficient": value} for term, value in SOLUBILITY.items()],
    }
    return optimize_responses(
        [fit], method="ridge_analysis", restrictions=restrictions, focus=focus, multipliers=multipliers
    )["ridge_analysis"]


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([[1, 1, 1]], [[-0.707107, 0, 0.707107], [0.408248, -0.816497, 0.408248]]),
        (
            [[1, 1, 1, 1]],
            [
                [-0.670820, -0.223607, 0.223607, 0.670820],
                [0.5, -0.5, -0.5, 0.5],
                [-0.223607, 0.670820, -0.670820, 0.223607],
            ],
        ),
        (
            [[1, 1, 1, 1, 1]],
            [
                [-0.632456, -0.316228, 0, 0.316228, 0.632456],
                [0.534522, -0.267261, -0.534522, -0.267261, 0.534522],
                [-0.316228, 0.632456, 0, -0.632456, 0.316228],
                [0.119523, -0.478091, 0.717137, -0.478091, 0.119523],
            ],
        ),
    ],
)
def test_the_basis_for_the_mixture_restriction_is_appendix_19a(rows: list, expected: list) -> None:
    """Under x1 + ... + xq = constant, the basis is Appendix 19A's orthogonal polynomials, sign for sign."""
    np.testing.assert_allclose(restriction_basis(rows), expected, atol=1e-6)


@pytest.mark.parametrize(
    "rows",
    [
        [[1, 1, 1, 1], [0, 0, 1, 0]],
        [[1, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[2, -1, 0.5, 3]],
        [[1, 1, 0, 0]] * 2,
        [[1, 1.000000266, 1.000000532, 1.000000798]],  # all but in the span of the first polynomial
        [[1, 0, 0, 0], [0, 1e-20, 0, 0]],  # a row's size says nothing about its direction
    ],
)
def test_the_basis_keeps_the_restrictions_and_is_orthonormal(rows: list) -> None:
    """T A' = 0 and T T' = I, with one row for each direction the independent restrictions leave free."""
    restrictions = np.array(rows, dtype=float)
    restrictions /= np.linalg.norm(restrictions, axis=1, keepdims=True)
    basis = restriction_basis(rows)
    assert basis.shape == (4 - np.linalg.matrix_rank(restrictions), 4)
    np.testing.assert_allclose(basis @ restrictions.T, 0.0, atol=1e-12)
    np.testing.assert_allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-12)


def test_restrictions_that_fix_every_factor_leave_no_direction() -> None:
    assert restriction_basis(np.eye(3)).shape == (0, 3)


@pytest.mark.parametrize("rows", [[1, 1, 1], [[]], [[1, float("nan")]]])
def test_a_bad_restriction_matrix_is_refused(rows: list) -> None:
    with pytest.raises(ValueError, match="finite two-dimensional array"):
        restriction_basis(rows)


def test_the_restricted_ridge_gives_table_19_2() -> None:
    """x1 + x2 + x3 + x4 = 0.9 about f = (0.21, 0.21, 0.04, 0.44): Table 19.2 and the eigenvalues of T B T'."""
    ridge = solubility_ridge(
        ["x1 + x2 + x3 + x4 == 0.9"], {"x1": 0.21, "x2": 0.21, "x3": 0.04, "x4": 0.44}, [2000, 400, 48, -436]
    )
    assert ridge["eigenvalues"] == pytest.approx([-20.043, 2.524, 46.867], abs=5e-4)
    printed = [
        ([0.209, 0.207, 0.048, 0.436], 0.010, 6.64),
        ([0.205, 0.196, 0.080, 0.419], 0.048, 8.10),
        ([0.920, -0.131, 0.168, -0.057], 0.940, 55.58),
        ([0.216, 0.223, 0.000, 0.462], 0.048, 4.32),
    ]
    for entry, (x, radius, y) in zip(ridge["path"], printed, strict=True):
        assert list(entry["coded"].values()) == pytest.approx(x, abs=5e-4)
        assert sum(entry["coded"].values()) == pytest.approx(0.9)
        assert entry["radius"] == pytest.approx(radius, abs=5e-4)
        assert entry["predicted_response"] == pytest.approx(y, abs=5e-3)


def test_three_restrictions_leave_one_direction_and_give_table_19_4() -> None:
    """With x3 = 0.08 and x4 = 0.30 too, the ridge runs along x1 - x2 only: Table 19.4's two paths."""
    ridge = solubility_ridge(
        ["x1 + x2 + x3 + x4 = 0.9", "x3 = 0.08", "x4 = 0.30"],
        {"x1": 0.26, "x2": 0.26, "x3": 0.08, "x4": 0.30},
        [1000, 100, 57.5, 1.15, 0, -10, -750],
    )
    assert ridge["eigenvalues"] == pytest.approx([29.335], abs=5e-4)
    (direction,) = ridge["basis"]
    assert list(direction.values()) == pytest.approx([-0.707107, 0.707107, 0, 0], abs=1e-6)
    responses = [entry["predicted_response"] for entry in ridge["path"]]
    assert responses == pytest.approx([9.51, 10.51, 12.81, 8.39, 8.38, 8.45, 9.37], abs=5e-3)
    for entry in ridge["path"]:
        assert [entry["coded"]["x3"], entry["coded"]["x4"]] == pytest.approx([0.08, 0.30])


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_the_restricted_ridge_is_the_best_point_on_each_circle_in_the_restricted_plane(direction: str) -> None:
    """At each radius from the focus, no point that keeps the restrictions predicts more (or less)."""
    focus = np.array([0.203, 0.203, 0.08, 0.414])
    rows = np.array([[1.0, 1, 1, 1], [0, 0, 1, 0]])
    fit = {
        "response_name": "solubility",
        "factor_names": COMPONENTS,
        "coefficients": [{"term": term, "coefficient": value} for term, value in SOLUBILITY.items()],
    }
    ridge = optimize_responses(
        [fit],
        method="ridge_analysis",
        restrictions=["x1 + x2 + x3 + x4 == 0.9", "x3 == 0.08"],
        focus=dict(zip(COMPONENTS, focus, strict=True)),
        radii=[0.05, 0.2],
        ridge_direction=direction,
    )["ridge_analysis"]
    b0, b, big_b = _extract_b_and_B(fit["coefficients"], COMPONENTS)
    plane = scipy.linalg.null_space(rows).T  # built here, not from the result's basis
    angles = np.linspace(0.0, 2 * np.pi, 20_001)
    for entry in ridge["path"]:
        point = np.array(list(entry["coded"].values()))
        assert rows @ point == pytest.approx([0.9, 0.08])
        assert np.linalg.norm(point - focus) == pytest.approx(entry["radius"])
        circle = focus + entry["radius"] * np.column_stack([np.cos(angles), np.sin(angles)]) @ plane
        values = b0 + circle @ b + np.einsum("ij,jk,ik->i", circle, big_b, circle)
        best = values.max() if direction == "maximize" else values.min()
        assert entry["predicted_response"] == pytest.approx(best, abs=1e-6)


def test_the_default_path_goes_to_the_farthest_blend_that_keeps_the_restrictions() -> None:
    """A Scheffe model's components are held to 0 or more: the path runs out to the farthest vertex of the simplex."""
    fit = {
        "response_name": "solubility",
        "factor_names": COMPONENTS,
        "coefficients": [{"term": term, "coefficient": value} for term, value in SOLUBILITY.items()],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ridge = optimize_responses([fit], method="ridge_analysis", restrictions=["x1 + x2 + x3 + x4 == 0.9"])[
            "ridge_analysis"
        ]
    # From the centroid 0.225 to a vertex such as (0.9, 0, 0, 0).
    assert ridge["max_radius"] == pytest.approx(np.sqrt(0.675**2 + 3 * 0.225**2))
    for entry in ridge["path"]:
        settings = np.array(list(entry["coded"].values()))
        assert settings.sum() == pytest.approx(0.9)
        assert entry["inside_search_bounds"] == bool(np.all(settings >= -1e-9))
    assert not ridge["path"][-1]["inside_search_bounds"] or ridge["path"][-1]["radius"] == ridge["max_radius"]


def test_the_default_path_of_a_process_model_stays_in_the_box_that_keeps_the_restrictions() -> None:
    """A + B = 1.8 in the cube from -1 to 1 is the segment from (0.8, 1) to (1, 0.8): 0.141 each side of its middle."""
    ridge = optimize_responses([model("y", HOERL)], method="ridge_analysis", restrictions=["A + B == 1.8"])
    path = ridge["ridge_analysis"]
    assert path["focus"] == pytest.approx({"A": 0.9, "B": 0.9})
    assert path["max_radius"] == pytest.approx(0.1 * np.sqrt(2))
    assert all(entry["inside_search_bounds"] for entry in path["path"])


def test_a_focus_off_the_restrictions_is_moved_onto_them_with_a_warning() -> None:
    with pytest.warns(UserWarning, match="does not meet the restrictions"):
        ridge = solubility_ridge(["x1 + x2 + x3 + x4 == 0.9"], {"x1": 0.25, "x2": 0.25}, [400])
    assert sum(ridge["focus"].values()) == pytest.approx(0.9)
    assert ridge["focus"] == pytest.approx({"x1": 0.35, "x2": 0.35, "x3": 0.1, "x4": 0.1})


def test_without_a_focus_the_ridge_starts_at_the_restrictions_point_nearest_the_centre() -> None:
    fit = {
        "response_name": "solubility",
        "factor_names": COMPONENTS,
        "coefficients": [{"term": term, "coefficient": value} for term, value in SOLUBILITY.items()],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ridge = optimize_responses(
            [fit], method="ridge_analysis", restrictions=["x1 + x2 + x3 + x4 == 0.9"], multipliers=[float("inf")]
        )["ridge_analysis"]
    assert ridge["focus"] == pytest.approx(dict.fromkeys(COMPONENTS, 0.225))


@pytest.mark.parametrize(
    ("restrictions", "match"),
    [
        ("x1 + x2 + x3 + x4 == 0.9", "list of equalities"),
        ([], "list of equalities"),
        ([3], "an equality of at most"),
        (["x1 + x2 + x3 + x4 <= 0.9"], "must be one equality"),
        (["x1 + x2 == x3 == 0.5"], "must be one equality"),
        (["x1 + x5 == 0.9"], "x5"),
        (["x1 * x2 == 0.1"], "must be linear"),
        (["x1 == 1e308 * 10"], "must be linear"),
        (["x1 == 1" + "0" * 400], "must be linear"),
        (["x1 - x1 == 0.1"], "no factor left"),
        (["0 == 1"], "no factor left"),
        (["x1 == 0.2", "x2 == 0.3", "x3 == 0.1", "x4 == 0.3"], "fix every factor"),
        (["1e-12 * (x1 + x2 + x3 + x4) == 0", "x1 + x2 + x3 + x4 == 1"], "cannot all hold at once"),
        (["x1 + == 0.9"], "not a valid expression"),
        (["x1 + x2 + x3 + x4 == 0.9", "x1 + x2 + x3 + x4 == 1"], "cannot all hold at once"),
    ],
)
def test_a_bad_restriction_is_refused(restrictions: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        solubility_ridge(restrictions, {}, [400])  # type: ignore[arg-type]


def test_a_mixture_model_needs_restrictions_that_keep_the_total() -> None:
    """A Scheffe model has no intercept: its ridge means something only along directions that keep the total."""
    fit = {
        "response_name": "solubility",
        "factor_names": COMPONENTS,
        "coefficients": [{"term": term, "coefficient": value} for term, value in SOLUBILITY.items()],
    }
    with pytest.raises(ValueError, match="give the ridge restrictions that hold the components' total"):
        optimize_responses([fit], method="ridge_analysis")
    with pytest.raises(ValueError, match="the restrictions do not hold the components' total"):
        optimize_responses([fit], method="ridge_analysis", restrictions=["x3 == 0.08"])


def test_the_farthest_point_on_a_restriction_is_a_vertex_unless_there_are_too_many() -> None:
    """A + B + C + D = 0 in [-1, 1]^4 reaches (1, 1, -1, -1), 2 from the centre; twenty factors have 20 * 2**19."""
    assert _farthest_on_restrictions(np.ones((1, 4)), np.zeros(4), [(-1.0, 1.0)] * 4) == pytest.approx(2.0)
    assert _farthest_on_restrictions(np.ones((1, 20)), np.zeros(20), [(-1.0, 1.0)] * 20) is None


def test_restrictions_go_with_ridge_analysis_only() -> None:
    with pytest.raises(ValueError, match="go with method='ridge_analysis'"):
        optimize_responses([model("y", HOERL)], method="stationary_point", restrictions=["A + B == 0"])


def test_a_restriction_on_a_process_model_traces_the_ridge_along_it() -> None:
    """Hoerl's surface held to A = B: the ridge runs along the diagonal, and the multiplier is still Eq. (19.4)'s."""
    ridge = optimize_responses(
        [model("y", HOERL)], method="ridge_analysis", restrictions=["A - B == 0"], radii=[0.5, 1.0]
    )["ridge_analysis"]
    for entry in ridge["path"]:
        assert entry["coded"]["A"] == pytest.approx(entry["coded"]["B"])
        assert np.hypot(entry["coded"]["A"], entry["coded"]["B"]) == pytest.approx(entry["radius"])
        # Along (1, 1) / sqrt(2) the surface is 80 + 0.3 t / sqrt(2) + 0.75 t^2: the larger end is t > 0.
        assert entry["coded"]["A"] > 0


SOLUBILITY_START = {"x1": 0.21, "x2": 0.21, "x3": 0.04, "x4": 0.44}
#: The components' bounds that path A meets in Box and Draper's Section 19.5: x3 at most 0.08, then x4 at least 0.30.
SOLUBILITY_BOUNDS = {"x1": (0.0, 0.9), "x2": (0.0, 0.9), "x3": (0.0, 0.08), "x4": (0.30, 0.9)}


def solubility_stage(restrictions: list[str], focus: dict[str, float]) -> dict:
    """Trace the solubility ridge of maxima inside SOLUBILITY_BOUNDS, from the focus, under the restrictions."""
    fit = {
        "response_name": "solubility",
        "factor_names": COMPONENTS,
        "coefficients": [{"term": term, "coefficient": value} for term, value in SOLUBILITY.items()],
    }
    return optimize_responses(
        [fit], method="ridge_analysis", restrictions=restrictions, focus=focus, search_bounds=SOLUBILITY_BOUNDS
    )["ridge_analysis"]


def test_path_a_meets_x3_at_the_point_table_19_2_prints() -> None:
    """Path A meets x3 = 0.08 at y-hat 8.101, Table 19.2's row at lambda = 400 (Section 19.5)."""
    met = solubility_stage(["x1 + x2 + x3 + x4 == 0.9"], SOLUBILITY_START)["first_bound"]
    assert (met["factor"], met["bound"], met["restriction"]) == ("x3", 0.08, "x3 == 0.08")
    assert list(met["coded"].values()) == pytest.approx([0.205, 0.196, 0.080, 0.419], abs=5e-4)
    assert met["predicted_response"] == pytest.approx(8.101, abs=5e-4)
    assert met["mu"] == pytest.approx(400, rel=0.01)
    assert met["kind"] == "maximum"


def test_the_bound_met_is_the_next_stage_s_restriction() -> None:
    """The next stage keeps x3 = 0.08 and runs along that face until it meets x4 = 0.30, as Table 19.3 does."""
    first = solubility_stage(["x1 + x2 + x3 + x4 == 0.9"], SOLUBILITY_START)["first_bound"]
    second = solubility_stage(["x1 + x2 + x3 + x4 == 0.9", first["restriction"]], first["coded"])
    for entry in [*second["path"], second["first_bound"]]:
        assert entry["coded"]["x3"] == pytest.approx(0.08)
    met = second["first_bound"]
    assert (met["factor"], met["bound"], met["restriction"]) == ("x4", 0.3, "x4 == 0.3")
    assert met["coded"]["x4"] == pytest.approx(0.30)
    assert met["predicted_response"] > first["predicted_response"]


def test_the_first_bound_is_sought_past_the_largest_bound() -> None:
    """The path stops at radius 1, which the cube from -1 to 1 holds; the ridge meets A = 1 further out."""
    ridge = optimize_responses([model("y", HOERL)], method="ridge_analysis")["ridge_analysis"]
    assert max(entry["radius"] for entry in ridge["path"]) == pytest.approx(1.0)
    met = ridge["first_bound"]
    assert (met["factor"], met["restriction"], met["inside_search_bounds"]) == ("A", "A == 1.0", True)
    assert 1 < met["radius"] < np.sqrt(2)


def test_a_ridge_that_starts_outside_its_box_meets_no_bound() -> None:
    """Without a focus, the solubility ridge starts at x3 = 0.225, past the bound of 0.08."""
    assert solubility_stage(["x1 + x2 + x3 + x4 == 0.9"], None)["first_bound"] is None


def test_the_point_is_on_the_bound_so_the_next_stage_keeps_its_restriction() -> None:
    """A restriction that ties x1 to ten times x3 would turn a point 1e-9 past x3's bound into one off x1's."""
    names = ["x1", "x2", "x3"]
    terms = {"Intercept": 0.0, "x1": 1.0, "x2": 0.5, "x3": 2.0, "I(x1 ** 2)": -0.3, "I(x2 ** 2)": -0.2}
    terms |= {"I(x3 ** 2)": 0.1, "x1:x2": 0.4, "x1:x3": 0.2, "x2:x3": -0.3}
    fit = {
        "response_name": "y",
        "factor_names": names,
        "coefficients": [{"term": t, "coefficient": v} for t, v in terms.items()],
    }
    bounds = {"x1": (-10, 10), "x2": (-5, 5), "x3": (-0.5, 0.1)}
    stage = {"method": "ridge_analysis", "search_bounds": bounds}
    met = optimize_responses([fit], restrictions=["x1 == 10 * x3"], **stage)["ridge_analysis"]["first_bound"]
    assert met["restriction"] == "x3 == 0.1"
    assert met["coded"]["x3"] == pytest.approx(0.1, abs=1e-14)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        optimize_responses([fit], restrictions=["x1 == 10 * x3", met["restriction"]], focus=met["coded"], **stage)


def test_the_first_bound_is_where_the_ridge_leaves_the_box() -> None:
    """Just before the radius found, every point of the ridge is inside the box; just after, it is outside."""
    ranges = {"A": {"low": 150.0, "high": 200.0}, "B": {"low": 2.0, "high": 4.0}}
    bounds = {"A": (-1.0, 0.4), "B": (-1.0, 1.0)}
    with pytest.warns(UserWarning, match="cannot follow search_bounds"):
        ridge = optimize_responses(
            [model("y", HOERL)], method="ridge_analysis", search_bounds=bounds, factor_ranges=ranges
        )["ridge_analysis"]
    met = ridge["first_bound"]
    assert (met["factor"], met["bound"], met["restriction"]) == ("A", 0.4, "A == 0.4")
    assert met["coded"]["A"] == pytest.approx(0.4)
    assert met["actual"]["A"] == pytest.approx(185.0)
    near = optimize_responses(
        [model("y", HOERL)], method="ridge_analysis", radii=[met["radius"] - 1e-6, met["radius"] + 1e-6]
    )["ridge_analysis"]["path"]
    assert [entry["coded"]["A"] <= 0.4 for entry in near] == [True, False]


def test_the_agent_tool_takes_the_focus_of_the_next_stage() -> None:
    """Through the tool, the solubility ridge from Table 19.2's start meets x3 = 0.08 as the function finds."""
    from process_improve.experiments._tools.optimize_responses import (
        OptimizeResponsesInput,
        optimize_responses_tool,
    )

    fit = {
        "response_name": "solubility",
        "factor_names": COMPONENTS,
        "coefficients": [{"term": term, "coefficient": value} for term, value in SOLUBILITY.items()],
    }
    spec = OptimizeResponsesInput(
        fitted_models=[fit],
        method="ridge_analysis",
        restrictions=["x1 + x2 + x3 + x4 == 0.9"],
        focus=SOLUBILITY_START,
        search_bounds={name: list(bounds) for name, bounds in SOLUBILITY_BOUNDS.items()},
    )
    met = optimize_responses_tool(spec)["ridge_analysis"]["first_bound"]
    assert met["restriction"] == "x3 == 0.08"
    assert met["predicted_response"] == pytest.approx(8.101, abs=5e-4)


# ---------------------------------------------------------------------------
# The units of the response say nothing about the settings (EX7A-01)
# ---------------------------------------------------------------------------

#: The factor on every coefficient: a response in other units.
SCALES = (1e-6, 1.0, 1e6, 1e9)


def composite_fit(scale: float, noise: np.ndarray) -> dict[str, object]:
    """Fit a surface centered on a rotatable composite design to its runs, by least squares outside the package."""
    a = np.sqrt(2)
    x = np.array([(-1, -1), (1, -1), (-1, 1), (1, 1), (-a, 0), (a, 0), (0, -a), (0, a), (0, 0), (0, 0), (0, 0)])
    y = scale * (7.3 - 1.1 * x[:, 0] ** 2 + 0.45 * x[:, 1] ** 2 + 0.3 * x[:, 0] * x[:, 1] + noise)
    matrix = np.column_stack([np.ones(len(x)), x, x**2, x[:, 0] * x[:, 1]])
    return model("y", tuple(np.linalg.lstsq(matrix, y, rcond=None)[0]))


@pytest.mark.parametrize("case", sorted(RIDGE_CASES))
@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_the_ridge_does_not_move_with_the_units_of_the_response(case: str, direction: str) -> None:
    coefs, names = RIDGE_CASES[case]

    def path(scale: float) -> np.ndarray:
        scaled = [{**entry, "coefficient": entry["coefficient"] * scale} for entry in coefs]
        ridge = _ridge_analysis(scaled, names, direction=direction, n_radii=6, max_radius=1.5)
        return np.array([[entry["coded"][name] for name in names] for entry in ridge["path"]])

    for scale in SCALES:
        np.testing.assert_allclose(path(scale), path(1.0), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("scale", SCALES)
def test_a_surface_centred_to_rounding_keeps_its_ridge_on_the_spheres(scale: float) -> None:
    """The fitted slopes are rounding in the response's units. The best on the unit circle is the closed form's."""
    ridge = optimize_responses([composite_fit(scale, np.zeros(11))], method="ridge_analysis", n_steps=4)
    path = ridge["ridge_analysis"]["path"]
    assert [np.hypot(*entry["coded"].values()) for entry in path] == pytest.approx([0, 0.25, 0.5, 0.75, 1.0])
    largest_eigenvalue = (-1.1 + 0.45) / 2 + np.hypot((1.1 + 0.45) / 2, 0.15)
    assert path[-1]["predicted_response"] == pytest.approx(scale * (7.3 + largest_eigenvalue))


@pytest.mark.parametrize("scale", SCALES)
def test_a_focus_at_the_stationary_point_of_noisy_runs_keeps_the_ridge_on_the_spheres(scale: float) -> None:
    """The slopes at the focus are rounding. The search is run aside: at 1e9 it once did not return."""
    found: list[tuple[float, float, float]] = []

    def trace() -> None:
        for seed in range(8):
            fitted = composite_fit(scale, np.random.default_rng(seed).normal(0.0, 0.05, 11))
            b0, b, B = _extract_b_and_B(fitted["coefficients"], ["A", "B"])
            focus = np.linalg.solve(-2.0 * B, b)
            ridge = optimize_responses(
                [fitted], method="ridge_analysis", radii=[1.0], focus=dict(zip("AB", focus, strict=True))
            )["ridge_analysis"]
            (entry,) = ridge["path"]
            x = np.array(list(entry["coded"].values()))
            best = b0 + focus @ b / 2 + np.linalg.eigvalsh(B)[-1]  # at the stationary point, and one unit along
            found.append((float(np.linalg.norm(x - focus)), entry["predicted_response"] / scale, best / scale))

    worker = threading.Thread(target=trace, daemon=True)
    worker.start()
    worker.join(timeout=60)
    assert not worker.is_alive(), "the ridge about the stationary point did not return"
    assert len(found) == 8
    for radius, predicted, best in found:
        assert radius == pytest.approx(1.0)
        assert predicted == pytest.approx(best)


def test_a_slope_that_vanishes_along_the_ridge_is_solved_on_either_side_of_the_hard_case() -> None:
    """With no slope along B at all, the ridge follows A until the radius the curvature allows, 0.5, then turns."""
    path = _ridge_analysis(
        coefficients((0.0, 3e6, 0.0, -4e6, -1e6, 0.0)), ["A", "B"], direction="maximize", at=_RidgeAt([0.25, 0.5, 1.0])
    )["path"]
    assert [abs(entry["coded"]["B"]) for entry in path] == pytest.approx([0.0, 0.0, np.sqrt(0.75)], abs=1e-7)
    assert [entry["coded"]["A"] for entry in path] == pytest.approx([0.25, 0.5, 0.5])
