"""What the optimizer reports is right, does not move with the units, and says what it stands on (issue #1980).

Each answer is compared with something the package did not compute: a closed form, a grid over the search
region, or the same call with every coefficient and limit multiplied by a constant.
"""

from __future__ import annotations

import doctest
import inspect
import math
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from process_improve.experiments import _exact_optimum, designs_omars_ilp
from process_improve.experiments._desirability import composite_desirability
from process_improve.experiments.analysis import analyze_experiment
from process_improve.experiments.factor import Factor
from process_improve.experiments.optimization import (
    _pareto_front,
    _ridge_analysis,
    evaluate_model,
    feasible_region,
    optimize_responses,
)
from process_improve.experiments.region import DesignRegion
from process_improve.experiments.trade_off import trade_off_table

SCALES = (1e-15, 1e-9, 1e-6, 1e6)
SECOND_ORDER = ("Intercept", "A", "B", "I(A ** 2)", "I(B ** 2)", "A:B")
#: 40 + 5.25 A - 2 B - 3 A^2 - 1.5 B^2 + 1.5 A B: a maximum inside the cube.
PEAK = (40.0, 5.25, -2.0, -3.0, -1.5, 1.5)


def second_order(coefficients: tuple[float, ...], scale: float = 1.0, name: str = "y") -> dict[str, Any]:
    """Return a model in A and B with its coefficients in other units of the response."""
    terms = zip(SECOND_ORDER, coefficients, strict=True)
    return {
        "response_name": name,
        "factor_names": ["A", "B"],
        "coefficients": [{"term": term, "coefficient": value * scale} for term, value in terms],
    }


def surface(coefficients: tuple[float, ...], a: Any, b: Any) -> Any:  # noqa: ANN401 - floats or arrays
    """Evaluate the model of :func:`second_order` by hand."""
    b0, b1, b2, b11, b22, b12 = coefficients
    return b0 + b1 * a + b2 * b + b11 * a**2 + b22 * b**2 + b12 * a * b


# --- The units of the response (EX7A-02) ---


@pytest.mark.parametrize("scale", SCALES)
def test_the_stationary_point_does_not_move_with_the_units_of_the_response(scale: float) -> None:
    """2 B x = -b has the same solution whatever both sides are multiplied by."""
    found = optimize_responses([second_order(PEAK, scale)], method="canonical_analysis")
    by_hand = np.linalg.solve([[-6.0, 1.5], [1.5, -3.0]], [-5.25, 2.0])
    point = found["stationary_point"]
    assert point["classification"] == "maximum"
    np.testing.assert_allclose(list(point["stationary_point_coded"].values()), by_hand, rtol=1e-9)
    assert math.isclose(point["predicted_response"], scale * surface(PEAK, *by_hand), rel_tol=1e-9)
    canonical = found["canonical_analysis"]
    eigenvalues = np.linalg.eigvalsh([[-3.0, 0.75], [0.75, -1.5]])
    np.testing.assert_allclose(canonical["eigenvalues"], scale * eigenvalues, rtol=1e-9)
    assert "eigenvalue=-0.0000" not in " ".join(canonical["canonical_form_description"])


@pytest.mark.parametrize("scale", SCALES)
def test_the_ridge_does_not_move_with_the_units_of_the_response(scale: float) -> None:
    """The ridge's point on a circle is the best of a fine grid of the circle."""
    ridge = optimize_responses([second_order(PEAK, scale)], method="ridge_analysis", radii=[0.5, 1.0])
    angle = np.linspace(0.0, 2.0 * np.pi, 200_001)
    for entry in ridge["ridge_analysis"]["path"]:
        a, b = entry["radius"] * np.cos(angle), entry["radius"] * np.sin(angle)
        best = int(np.argmax(surface(PEAK, a, b)))
        np.testing.assert_allclose(list(entry["coded"].values()), [a[best], b[best]], atol=1e-4)


@pytest.mark.parametrize("scale", SCALES)
def test_the_points_between_the_eigenvalues_do_not_change_kind_with_the_units(scale: float) -> None:
    """A multiplier between the eigenvalues gives the same point and kind, and the paths start at the same place."""
    # The eigenvalues are -3.3107 and -1.1893.
    named, unscaled = (
        optimize_responses([second_order(PEAK, f)], method="ridge_analysis", multipliers=[-2.0 * f, -1.5 * f])[
            "ridge_analysis"
        ]
        for f in (scale, 1.0)
    )
    # On a circle a stationary point is a maximum or a minimum along it, never a saddle: judge it on the circle.
    for entry in named["path"]:
        a, b = entry["coded"].values()
        turn = np.arctan2(b, a) + np.array([-1e-3, 0.0, 1e-3])
        near = surface(PEAK, entry["radius"] * np.cos(turn), entry["radius"] * np.sin(turn))
        assert entry["kind"] == ("local maximum" if near[1] > max(near[0], near[2]) else "local minimum")
    starts = [[*start["coded"].values()] for start in named["path_starts"]]
    np.testing.assert_allclose(starts, [[*start["coded"].values()] for start in unscaled["path_starts"]], rtol=1e-6)
    assert len(starts) == 1


@pytest.mark.parametrize("scale", SCALES)
def test_a_rising_ridge_rises_in_any_units(scale: float) -> None:
    """10 + A + B - A^2 rises along B for good, so it has no stationary point."""
    rising = second_order((10.0, 1.0, 1.0, -1.0, 0.0, 0.0), scale)
    point = optimize_responses([rising], method="stationary_point")["stationary_point"]
    assert point["classification"] == "rising_ridge"
    assert "stationary_point_coded" not in point


@pytest.mark.parametrize("size", [1.0, 1e5])
def test_curvature_that_is_rounding_is_still_no_curvature(size: float) -> None:
    """The squares of a fit to responses on a plane come out as rounding, which is no surface to analyze."""
    noise = 1e-15 * size
    flat = second_order((size, size, 2.0 * size, noise, -noise, noise))
    for method in ("stationary_point", "ridge_analysis", "canonical_analysis"):
        assert "no quadratic or interaction terms" in optimize_responses([flat], method=method)[method]["error"]


def test_two_ranges_of_a_factor_in_small_units_are_told_apart() -> None:
    """1 to 2 nmol and 3 to 5 nmol, written in mol, are different ranges."""
    model = second_order(PEAK) | {"coding": "coded", "factor_coding": {"A": {"low": 1e-9, "high": 2e-9}}}
    with pytest.raises(ValueError, match="factor_ranges gives A from 3e-09"):
        optimize_responses([model], method="stationary_point", factor_ranges={"A": {"low": 3e-9, "high": 5e-9}})


@pytest.mark.parametrize("scale", [1e-6, 1e6])
@pytest.mark.parametrize("goal", [{"goal": "maximize"}, {"goal": "minimize"}, {"goal": "maximize", "shape": "smooth"}])
def test_the_best_setting_does_not_move_with_the_units_and_no_grid_point_beats_it(
    goal: dict[str, Any], scale: float
) -> None:
    """The setting is the same with every coefficient and limit scaled, and the best of a grid to 1e-4."""
    limits = {"low": 20.0 * scale, "high": 60.0 * scale}
    found = optimize_responses([second_order(PEAK, scale)], goals=[goal | limits])["desirability"]
    axis = np.linspace(-1.0, 1.0, 201)
    a, b = np.meshgrid(axis, axis)
    grid = surface(PEAK, a, b)
    best = np.unravel_index(np.argmax(grid) if goal["goal"] == "maximize" else np.argmin(grid), grid.shape)
    np.testing.assert_allclose(list(found["optimal_coded"].values()), [a[best], b[best]], atol=0.01)
    predicted, sign = found["predicted_responses"]["y"] / scale, 1.0 if goal["goal"] == "maximize" else -1.0
    assert sign * predicted >= sign * grid[best] - 1e-4


# --- A response without a say (EX7A-14) ---


@pytest.mark.parametrize("silent", [0.0, 1e-300, 0.5, 1.0])
def test_a_response_of_importance_0_does_not_change_the_composite(silent: float) -> None:
    """An exponent of 0 gives 1, also where d is 0, so the composite is that of the other responses."""
    alone = composite_desirability([0.8, 0.5], [2.0, 1.0])
    assert math.isclose(composite_desirability([silent, 0.8, 0.5], [0.0, 2.0, 1.0]), alone, rel_tol=1e-12)
    assert math.isclose(alone, (0.8**2 * 0.5) ** (1 / 3), rel_tol=1e-12)
    assert composite_desirability([0.0, 0.8], [1e-6, 1.0]) == 0.0


@pytest.mark.parametrize("squares", [(0.0, 0.0), (-3.0, -1.5)])
def test_a_response_of_importance_0_does_not_hold_the_search_within_its_limits(squares: tuple[float, float]) -> None:
    """The best of the other response is found where the silent one misses its limits; no grid point beats it."""
    wanted = (40.0, 5.0, -2.0, squares[0], squares[1], 0.0)
    silent = (0.0, 5.0, -2.0, 0.0, 0.0, 0.0)  # at most 0 wanted, and 7 at the other's best corner
    goals = [
        {"response": "y", "goal": "maximize", "low": 30.0, "high": 60.0},
        {"response": "z", "goal": "minimize", "low": -8.0, "high": 0.0, "importance": 0.0},
    ]
    found = optimize_responses([second_order(wanted), second_order(silent, name="z")], goals=goals)["desirability"]
    axis = np.linspace(-1.0, 1.0, 201)
    best = float(surface(wanted, *np.meshgrid(axis, axis)).max())
    assert found["predicted_responses"]["y"] >= best - 1e-6
    assert math.isclose(found["composite_desirability"], (best - 30.0) / 30.0, abs_tol=1e-4)
    assert found["individual_desirability"]["z"] == 0.0


def test_an_in_range_goal_holds_its_response_whatever_its_importance() -> None:
    """A limit is not a score: the best setting keeps z within it, and one scored response must have a say."""
    models = [second_order((40.0, 5.0, 0.0, 0.0, 0.0, 0.0)), second_order((0.0, 1.0, 0.0, 0.0, 0.0, 0.0), name="z")]
    goals = [
        {"response": "y", "goal": "maximize", "low": 30.0, "high": 60.0},
        {"response": "z", "goal": "in_range", "low": -1.0, "high": 0.5, "importance": 0.0},
    ]
    found = optimize_responses(models, goals=goals)["desirability"]
    assert math.isclose(found["predicted_responses"]["y"], 42.5, abs_tol=1e-4)
    with pytest.raises(ValueError, match="at least one positive"):
        optimize_responses(models, goals=[goals[0] | {"importance": 0.0}, goals[1] | {"importance": 1.0}])


# --- Numbers that are no numbers (EX7A-18) ---


@pytest.mark.parametrize("value", [math.nan, math.inf, None])
@pytest.mark.parametrize("method", ["desirability", "pareto_front", "stationary_point", "ridge_analysis"])
def test_a_missing_coefficient_is_refused_by_its_response_and_term(method: str, value: float | None) -> None:
    """A gap in the coefficients gives no setting, but an error that names it."""
    gap = second_order(PEAK)
    gap["coefficients"][1]["coefficient"] = value
    goals = [{"goal": "maximize", "low": 9.0, "high": 12.0}]
    with pytest.raises(ValueError, match=r"coefficients of 'y' must be finite numbers; got \{'A':"):
        optimize_responses([gap], goals=goals, method=method)
    with pytest.raises(ValueError, match="coefficients of 'y' must be finite"):
        feasible_region([gap], {"y": (0.0, None)}, pd.DataFrame({"A": [0.0], "B": [0.0]}))
    with pytest.raises(ValueError, match="coefficients of the model must be finite"):
        evaluate_model(gap["coefficients"], ["A", "B"], {"A": 0.0, "B": 0.0})


@pytest.mark.parametrize("d", [1.5, -0.1, math.nan, 1.0 + 1e-6])
def test_a_desirability_outside_0_to_1_is_refused(d: float) -> None:
    """Such a value is no desirability, and gave a composite above 1."""
    with pytest.raises(ValueError, match="each a number from 0 to 1; got"):
        composite_desirability([d, 0.8])


def test_a_desirability_past_1_by_rounding_is_1() -> None:
    """0.1 + 0.2 + 0.7 and its like come out a digit past 1."""
    assert composite_desirability([1.0 + 4e-16, 1.0]) == 1.0


# --- A smooth goal nearly fully met (EX7A-12) ---


def straight(slopes: Sequence[float], intercept: float, name: str = "y") -> dict[str, Any]:
    """Return a straight-line model in as many factors as there are slopes."""
    factors = list("ABCDEF"[: len(slopes)])
    terms = [{"term": "Intercept", "coefficient": intercept}]
    terms += [{"term": f, "coefficient": s} for f, s in zip(factors, slopes, strict=True)]
    return {"response_name": name, "factor_names": factors, "coefficients": terms}


@pytest.mark.parametrize("low", [7.2, 7.9, 8.5, 9.5, 10.5, 11.1])
def test_a_smooth_goal_of_a_straight_model_is_best_at_a_corner_however_well_it_is_met(low: float) -> None:
    """The curve only rises as y falls, so the best setting is the corner with the lowest y, D = 0.9966 to 1."""
    goal = {"goal": "minimize", "low": low, "high": 11.2, "shape": "smooth"}
    found = optimize_responses([straight([1.571, -1.073, 0.419, 0.246], 9.576)], goals=[goal])["desirability"]
    np.testing.assert_allclose(list(found["optimal_coded"].values()), [-1.0, 1.0, -1.0, -1.0], atol=1e-6)
    assert math.isclose(found["predicted_responses"]["y"], 9.576 - 1.571 - 1.073 - 0.419 - 0.246, abs_tol=1e-6)
    assert found["proven_optimal"] is True


@pytest.mark.parametrize("seed", [1, 42])
def test_a_smooth_goal_of_a_curved_model_is_best_at_its_peak_however_well_it_is_met(seed: int) -> None:
    """With D above 0.99999 over an area, the setting is still the one of the highest y: 2 B x = -b."""
    goal = {"goal": "maximize", "low": 20.0, "high": 30.0, "shape": "smooth"}
    found = optimize_responses([second_order(PEAK)], goals=[goal], random_state=seed)["desirability"]
    by_hand = np.linalg.solve([[-6.0, 1.5], [1.5, -3.0]], [-5.25, 2.0])
    np.testing.assert_allclose(list(found["optimal_coded"].values()), by_hand, atol=1e-4)


def test_two_smooth_goals_nearly_met_are_balanced_as_a_grid_balances_them() -> None:
    """The setting's shortfall from 1, the weighted sum of exp(-u), is not beaten by a grid of 201 by 201."""
    second = (30.0, 2.0, 4.0, 1.0, 2.0, 0.0)
    models = [second_order(PEAK), second_order(second, name="z")]
    goals = [
        {"response": "y", "goal": "maximize", "low": 20.0, "high": 32.0, "shape": "smooth", "importance": 2.0},
        {"response": "z", "goal": "minimize", "low": 40.0, "high": 50.0, "shape": "smooth"},
    ]
    found = optimize_responses(models, goals=goals)["desirability"]

    def shortfall(a: Any, b: Any) -> Any:  # noqa: ANN401 - floats or arrays
        at_limit, acceptable = 0.0, -math.log(-math.log(0.99))  # u where d is exp(-1), and where it is 0.99
        up = at_limit + (acceptable - at_limit) * (surface(PEAK, a, b) - 20.0) / 12.0
        down = acceptable + (at_limit - acceptable) * (surface(second, a, b) - 40.0) / 10.0
        return (2.0 * np.exp(-up) + np.exp(-down)) / 3.0

    axis = np.linspace(-1.0, 1.0, 201)
    assert shortfall(*found["optimal_coded"].values()) <= shortfall(*np.meshgrid(axis, axis)).min() * (1.0 + 1e-6)
    assert found["composite_desirability"] > 0.999


# --- The clock (EX7A-17) ---

LEFT_OUT = DesignRegion([Factor(name="A", low=0, high=1, min_when_used=0.3), Factor(name="B", low=0, high=1)])


def _clocked(monkeypatch: pytest.MonkeyPatch, stopped: Callable[[int], bool], *, keep: bool) -> None:
    """Make the solver report its time limit (status 1) on the calls ``stopped`` names, with a setting or without."""
    run, calls = designs_omars_ilp._run_milp, []

    def limited(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - stands in for the solver
        calls.append(1)
        solved = run(*args, **kwargs)
        if stopped(len(calls)):
            solved.status = 1
            solved.x = solved.x if keep else None
        return solved

    monkeypatch.setattr(designs_omars_ilp, "_run_milp", limited)


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("curvature", [0.0, -0.5])
def test_the_result_says_when_the_clock_ended_the_search(
    monkeypatch: pytest.MonkeyPatch,
    curvature: float,
    keep: bool,
) -> None:
    """With every program stopped by its limit nothing is proven, and the setting still beats every grid point."""
    model = straight([1.0, 0.5], 10.0)
    model["coefficients"].append({"term": "I(A ** 2)", "coefficient": curvature})
    model["coefficients"] = [entry for entry in model["coefficients"] if entry["coefficient"]]
    goals = [{"goal": "maximize", "low": 8.0, "high": 14.0}]
    free = optimize_responses([model], goals=goals, region=LEFT_OUT)["desirability"]
    assert (free["proven_optimal"], free["stopped_by_time_limit"]) == (curvature == 0.0, False)
    _clocked(monkeypatch, lambda _call: True, keep=keep)
    found = optimize_responses([model], goals=goals, region=LEFT_OUT)["desirability"]
    assert (found["proven_optimal"], found["stopped_by_time_limit"]) == (False, True)
    axis = np.linspace(-1.0, 1.0, 201)
    grid = 10.0 + axis + curvature * axis**2
    used = (axis >= 2 * 0.3 - 1.0) | (axis == -1.0)
    assert found["predicted_responses"]["y"] >= grid[used].max() + 0.5 - 1e-4


def test_a_search_that_the_clock_ends_between_two_programs_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    """A compromise takes several rounds of tangents; with no seconds allowed the first is the last."""
    monkeypatch.setattr(_exact_optimum, "_SECONDS", 0.0)
    monkeypatch.setattr(_exact_optimum, "_AGREEMENT", 0.0)
    models = [straight([1.0], 0.0, "up"), straight([-1.0], 0.0, "down")]
    goals = [
        {"response": "up", "goal": "maximize", "low": -1.0, "high": 1.0},
        {"response": "down", "goal": "maximize", "low": -1.0, "high": 1.0, "weight": 3.0},
    ]
    found = optimize_responses(models, goals=goals)["desirability"]
    assert (found["proven_optimal"], found["stopped_by_time_limit"]) == (False, True)
    # log D = (log(1 + a) + 3 log(1 - a)) / 2 + const has its top where 1 / (1 + a) = 3 / (1 - a).
    assert math.isclose(found["optimal_coded"]["A"], -0.5, abs_tol=1e-3)


# --- A goal met in full over an area (EX7A-11) ---


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_a_goal_met_in_full_over_an_area_is_said_to_be(seed: int) -> None:
    """The model passes 41 over a disc about its peak at (0.810, -0.262), so the setting found is one of many."""
    goals = [{"goal": "maximize", "low": 30.0, "high": 41.0}]
    found = optimize_responses([second_order(PEAK)], goals=goals, random_state=seed)["desirability"]
    axis = np.linspace(-1.0, 1.0, 201)
    grid = surface(PEAK, *np.meshgrid(axis, axis))
    assert (grid >= 41.0).mean() > 0.1
    assert found["composite_desirability"] == 1.0
    assert found["proven_optimal"] is True  # no composite is above 1
    assert found["other_settings_as_good"] is True
    assert "at other settings too" in found["note"]
    assert "its goal to maximize is met from high = 41 on" in found["note"]


def test_a_limit_the_model_does_not_reach_gives_its_peak_as_the_note_says() -> None:
    """With high above the peak only one setting is best: 2 B x = -b."""
    goals = [{"goal": "maximize", "low": 30.0, "high": 45.0}]
    found = optimize_responses([second_order(PEAK)], goals=goals)["desirability"]
    by_hand = np.linalg.solve([[-6.0, 1.5], [1.5, -3.0]], [-5.25, 2.0])
    np.testing.assert_allclose(list(found["optimal_coded"].values()), by_hand, atol=1e-3)
    assert found["other_settings_as_good"] is False
    assert "note" not in found


@pytest.mark.parametrize(
    ("goal", "slopes", "many"),
    [
        ({"goal": "target", "low": 0.0, "target": 10.5, "high": 20.0}, [1.0, 0.5], True),  # met along a line
        ({"goal": "target", "low": 0.0, "target": 10.5, "high": 20.0}, [1.0], False),  # met at A = 0.5 alone
        ({"goal": "minimize", "low": 9.0, "high": 20.0}, [1.0, 0.5], True),
        ({"goal": "minimize", "low": 8.5, "high": 20.0}, [1.0, 0.5], False),  # 8.5 is at the corner alone
        ({"goal": "maximize", "low": 5.0, "high": 20.0}, [1.0, 0.5], False),
        ({"goal": "maximize", "low": 5.0, "high": 20.0}, [1.0, 0.0], True),  # B has no effect
        ({"goal": "maximize", "low": 5.0, "high": 11.0, "shape": "smooth"}, [1.0, 0.5], False),
        ({"goal": "target", "low": 0.0, "target": 10.5, "high": 20.0, "shape": "smooth"}, [1.0, 0.5], True),
    ],
)
@pytest.mark.parametrize("region", [None, LEFT_OUT])
def test_other_settings_that_do_as_well_are_found(
    goal: dict[str, Any], slopes: list[float], many: bool, region: DesignRegion | None
) -> None:
    """Whether the best score is met at one setting or at more follows from the straight line by hand."""
    region = region if len(slopes) == 2 else None  # the region is over two factors
    found = optimize_responses([straight(slopes, 10.0)], goals=[goal], region=region)["desirability"]
    assert found["other_settings_as_good"] is many
    assert ("note" in found) is many


def test_a_response_held_in_range_limits_the_settings_that_do_as_well() -> None:
    """A is held within 0.001 of 0.5 by its own range, and the goal is met there from B = 0 up."""
    models = [straight([1.0, 0.5], 10.0), straight([1.0, 0.0], 0.0, "a")]
    goals = [
        {"response": "y", "goal": "maximize", "low": 5.0, "high": 10.5},
        {"response": "a", "goal": "in_range", "low": 0.499, "high": 0.501},
    ]
    found = optimize_responses(models, goals=goals)["desirability"]
    assert found["other_settings_as_good"] is True
    goals[0]["high"] = 11.0  # reached within 0.002 of B = 1 alone
    assert optimize_responses(models, goals=goals)["desirability"]["other_settings_as_good"] is False


@pytest.mark.slow
@pytest.mark.parametrize("half", [0.001, 0.01])
def test_a_tie_beside_the_edge_of_a_range_is_found_wherever_the_search_begins(half: float) -> None:
    """A is held within *half* of 0.5, and the goal is met there from B = 0 up, from each of 40 starts.

    A search stops on the edge of the range, outside it by a rounding error. While such a setting scored 0,
    1 to 7 of the 40 starts missed the tie, and which of them depended on the processor.
    """
    models = [straight([1.0, 0.5], 10.0), straight([1.0, 0.0], 0.0, "a")]
    goals = [
        {"response": "y", "goal": "maximize", "low": 5.0, "high": 10.5},
        {"response": "a", "goal": "in_range", "low": 0.5 - half, "high": 0.5 + half},
    ]

    def found() -> tuple[float, set[bool]]:
        """Return the lowest score reported over the 40 starts, and what they said of other settings."""
        best = [optimize_responses(models, goals=goals, random_state=seed)["desirability"] for seed in range(40)]
        return min(b["composite_desirability"] for b in best), {b["other_settings_as_good"] for b in best}

    lowest, said = found()
    assert lowest >= 1.0 - 1e-6
    assert said == {True}
    goals[0]["high"] = 11.0  # reached within 2 * half of B = 1 alone: no other setting, 0.05 apart or more
    assert found()[1] == {False}


@pytest.mark.parametrize(
    "goal",
    [{"goal": "maximize", "low": 9.0, "high": 12.0}, {"goal": "target", "low": 9.0, "target": 10.0, "high": 12.0}],
)
def test_the_other_level_of_a_factor_that_does_as_well_is_found(goal: dict[str, Any]) -> None:
    """A supplier without an effect does as well at both levels; a target is met at A = 0.5 or -0.5."""
    effect = 0.5 if goal["goal"] == "target" else 0.0
    model = straight([1.0, effect], 10.0) | {"factor_coding": {"B": {"low": "one", "high": "two"}}}
    found = optimize_responses([model], goals=[goal])["desirability"]
    assert found["proven_optimal"] is True
    assert found["other_settings_as_good"] is True


def test_settings_that_all_score_0_get_the_warning_and_no_note() -> None:
    """The warning says that no setting qualifies, which is what matters there."""
    with pytest.warns(UserWarning, match="No setting in the search region"):
        found = optimize_responses([straight([1.0], 10.0)], goals=[{"goal": "maximize", "low": 20.0, "high": 30.0}])
    assert "note" not in found["desirability"]


# --- A transformed response (EX7A-10) ---

ALPHA = math.sqrt(2.0)
COMPOSITE_RUNS = pd.DataFrame(
    [(-1, -1), (1, -1), (-1, 1), (1, 1), (-ALPHA, 0), (ALPHA, 0), (0, -ALPHA), (0, ALPHA), *[(0, 0)] * 5],
    columns=["A", "B"],
    dtype=float,
)


def fitted(transform: Any, analysis: str = "coefficients") -> tuple[pd.Series, dict[str, Any]]:  # noqa: ANN401
    """Return responses between about 12 and 67, and their quadratic fit after ``transform``."""
    a, b = COMPOSITE_RUNS["A"], COMPOSITE_RUNS["B"]
    noise = np.random.default_rng(0).normal(0.0, 0.02, len(a))
    y = np.exp(4.0 + 0.5 * a - 0.3 * b - 0.4 * a**2 - 0.2 * b**2 + noise).rename("y")
    return y, analyze_experiment(COMPOSITE_RUNS, y, model="quadratic", analysis_type=analysis, transform=transform)


def test_limits_in_the_responses_own_units_are_refused_with_their_values_on_the_models_scale() -> None:
    """40 to 70 beside logarithms of 2.5 to 4.2 can only be the response; log(40) = 3.689 and log(70) = 4.248."""
    _, model = fitted("log")
    goals = [{"response": "y", "goal": "maximize", "low": 40.0, "high": 70.0}]
    with pytest.raises(ValueError, match=r"Give it on the model's scale, low=3\.68888, high=4\.2485\.$"):
        optimize_responses([model], goals=goals)
    with pytest.warns(UserWarning, match=r"target=3\.91202\.$"):  # a front may aim past what any run reached
        optimize_responses(
            [model, model | {"response_name": "z"}],
            method="pareto_front",
            goals=[{"response": "y", "goal": "target", "target": 50.0}, {"response": "z", "goal": "maximize"}],
        )


@pytest.mark.parametrize(
    ("transform", "there", "back"),
    [
        ("log", math.log, math.exp),
        ("sqrt", math.sqrt, lambda v: v**2),
        (("box_cox", 0.5), lambda y: 2.0 * (math.sqrt(y) - 1.0), lambda v: (v / 2.0 + 1.0) ** 2),
    ],
)
def test_the_result_names_its_scale_and_gives_the_prediction_in_the_responses_units(
    transform: str | tuple[str, float],
    there: Callable[[float], float],
    back: Callable[[float], float],
) -> None:
    """Limits on the model's scale work, and what is predicted is put back by the transform's inverse."""
    y, model = fitted(transform)
    goals = [{"response": "y", "goal": "maximize", "low": there(40.0), "high": there(90.0)}]
    result = optimize_responses([model], goals=goals, n_alternatives=1)
    found = result["desirability"]
    name = transform if isinstance(transform, str) else transform[0]
    assert result["prediction_scale"]["y"].startswith(name)
    predicted = found["predicted_in_response_units"]["y"]
    assert math.isclose(predicted, back(found["predicted_responses"]["y"]), rel_tol=1e-9)
    assert 0.9 * y.max() < predicted < 1.2 * y.max()
    assert found["composite_desirability"] > 0.0
    peak = optimize_responses([model], method="stationary_point")["stationary_point"]
    assert math.isclose(peak["predicted_in_response_units"], back(peak["predicted_response"]), rel_tol=1e-9)
    ridge = optimize_responses([model], method="ridge_analysis")["ridge_analysis"]["path"]
    assert all(
        math.isclose(entry["predicted_in_response_units"], back(entry["predicted_response"]), rel_tol=1e-9)
        for entry in ridge
    )


def test_a_front_gives_each_response_in_its_own_units() -> None:
    """Only the response that was transformed is put back; the other is as it was."""
    (_, log_model), (_, plain) = fitted("log"), fitted(None)
    models = [log_model, plain | {"response_name": "z"}]
    goals = [{"response": "y", "goal": "maximize"}, {"response": "z", "goal": "minimize"}]
    result = optimize_responses(models, method="pareto_front", goals=goals, n_pareto_points=3)
    assert result["prediction_scale"] == {"y": "log of the response", "z": "response"}
    for entry in result["pareto_front"]["front"]:
        back = entry["predicted_in_response_units"]
        assert math.isclose(back["y"], math.exp(entry["responses"]["y"]), rel_tol=1e-9)
        assert back["z"] == entry["responses"]["z"]


def test_a_front_of_models_without_a_name_gives_each_response_in_its_own_units() -> None:
    """A front names such a model by its place, ``response_1``: its logarithm of 2.2 is a response of 9.03."""
    by_hand = [
        {"factor_names": ["A", "B"], "coefficients": [{"term": t, "coefficient": c} for t, c in terms.items()]}
        for terms in ({"Intercept": 3.0, "A": 1.0, "B": 0.2}, {"Intercept": 5.0, "A": 1.0, "B": -1.0})
    ]
    models = [by_hand[0] | {"model_summary": {"transform": "log"}}, by_hand[1]]
    goals = [{"goal": "maximize"}, {"goal": "minimize"}]
    with pytest.warns(UserWarning, match="Matching goals to fitted models by position"):
        result = optimize_responses(models, method="pareto_front", goals=goals, n_pareto_points=3)
    assert result["prediction_scale"] == {"response_1": "log of the response", "response_2": "response"}
    for entry in result["pareto_front"]["front"]:
        back = entry["predicted_in_response_units"]
        assert math.isclose(back["response_1"], math.exp(entry["responses"]["response_1"]), rel_tol=1e-9)
        assert back["response_2"] == entry["responses"]["response_2"]


@pytest.mark.parametrize("held", [{"transform": "none"}, {"transform": "cube root"}, {"transform": "box_cox"}])
def test_a_model_written_by_hand_with_a_transform_that_cannot_be_undone_is_optimized_as_before(held: dict) -> None:
    """No transform of that name, or one without its parameter: the optimum is given, with no label."""
    plain = straight([1.0, 0.5], 3.0)
    goals = [{"goal": "maximize", "low": 2.0, "high": 4.5}]
    expected = optimize_responses([plain], goals=goals)["desirability"]
    for model in (plain | held, plain | {"model_summary": held}):
        result = optimize_responses([model], goals=goals)
        assert "prediction_scale" not in result
        assert result["desirability"]["optimal_coded"] == pytest.approx(expected["optimal_coded"])
        assert result["desirability"]["predicted_responses"] == pytest.approx(expected["predicted_responses"])


def test_a_response_fitted_as_it_is_gets_no_label() -> None:
    """Without a transform the predictions are in the response's units already."""
    _, model = fitted(None)
    result = optimize_responses([model], goals=[{"goal": "maximize"}])
    assert "prediction_scale" not in result
    assert "predicted_in_response_units" not in result["desirability"]


def test_to_maximize_an_inverse_is_said_to_minimize_the_response() -> None:
    """1 / y is largest where y is smallest."""
    _, model = fitted("inverse")
    with pytest.warns(UserWarning, match="to maximize there is to minimize the response itself"):
        found = optimize_responses([model], goals=[{"response": "y", "goal": "maximize"}])["desirability"]
    assert found["predicted_in_response_units"]["y"] < 15.0
    with (
        pytest.warns(UserWarning, match="to maximize there is"),
        pytest.raises(ValueError, match=r"low=0\.0142857, high=0\.025, with a goal to minimize"),
    ):
        optimize_responses([model], goals=[{"response": "y", "goal": "maximize", "low": 40.0, "high": 70.0}])


@pytest.mark.parametrize(
    ("goal", "said"),
    [
        ({"goal": "target", "low": 5.0, "high": 50.0}, True),  # 50 is far beyond them
        ({"goal": "target", "low": 4.0, "high": 8.0}, False),
        ({"goal": "maximize", "low": 7.0, "high": 12.0}, False),  # a goal somewhat beyond the runs
        ({"goal": "maximize", "low": -1.0, "high": 9.0}, False),  # no response is below 0
    ],
)
def test_limits_that_may_be_on_either_scale_get_a_warning(goal: dict[str, Any], said: bool) -> None:
    """The square roots run from 3.5 to 8.2: a limit of 50 beside them is most likely the response's own."""
    _, model = fitted("sqrt")
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        optimize_responses([model], goals=[goal])
    assert any("If it is in the response's own units" in str(w.message) for w in heard) is said


# --- A categorical factor of three levels (EX7A-13) ---


@pytest.mark.parametrize("model", ["main_effects", "interactions", "y ~ T * C(supplier)"])
@pytest.mark.parametrize("method", ["desirability", "steepest_ascent", "stationary_point"])
def test_a_categorical_factor_of_three_levels_is_refused_with_the_reason_and_a_way_on(model: str, method: str) -> None:
    """The way on that the message gives, a fit for each level, finds the best level and setting of the runs."""
    runs = pd.DataFrame([(t, c) for t in (-1.0, 0.0, 1.0) for c in "abc"] * 2, columns=["T", "supplier"])
    slope, level = runs["supplier"].map({"a": 4.0, "b": -9.0, "c": 1.0}), runs["supplier"].map({"a": 0, "b": 5, "c": 1})
    runs["y"] = 50.0 + slope * runs["T"] + level + np.random.default_rng(0).normal(0.0, 0.1, len(runs))
    goals = [{"goal": "maximize", "low": 40.0, "high": 80.0}]
    fit = analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients")
    with pytest.raises(ValueError, match=r"contrasts between the levels of \['supplier'\].*fit the runs of each level"):
        optimize_responses([fit], goals=goals, method=method)
    best = {}
    for name, own in runs.groupby("supplier"):
        fit = analyze_experiment(
            own[["T", "y"]], response_column="y", model="main_effects", analysis_type="coefficients"
        )
        best[name] = optimize_responses([fit], goals=goals)["desirability"]
    winner = max(best, key=lambda name: best[name]["composite_desirability"])
    assert winner == "b"  # 50 + 5 + 9 at T = -1
    assert math.isclose(best[winner]["optimal_coded"]["T"], -1.0, abs_tol=1e-6)


# --- A best setting beyond the runs (EX7A-08) ---


def leverage(a: float, b: float) -> float:
    """Work the leverage of a quadratic at a setting from the runs of the composite design, by the normal equations."""
    terms = lambda x, z: np.column_stack([np.ones_like(x), x, z, x**2, z**2, x * z])  # noqa: E731
    rows, row = terms(*COMPOSITE_RUNS.to_numpy().T), terms(np.array([a]), np.array([b]))[0]
    return float(row @ np.linalg.solve(rows.T @ rows, row))


def climbing(noise: float = 0.05) -> pd.DataFrame:
    """Return the composite design's runs of a surface that rises towards the corner (1.41, 1.41)."""
    a, b = COMPOSITE_RUNS["A"], COMPOSITE_RUNS["B"]
    error = np.random.default_rng(3).normal(0.0, noise, len(a))
    return COMPOSITE_RUNS.assign(y=surface((80.0, 2.0, 1.5, -1.0, -0.5, 2.5), a, b) + error)


GOAL = {"response": "y", "goal": "maximize", "low": 70.0, "high": 100.0}


@pytest.mark.parametrize("bounds", [None, (-1.41, 1.41)])
@pytest.mark.parametrize("what", ["model alone", "model and fit", "coefficients alone", "coefficients and fit"])
def test_a_best_setting_in_a_corner_of_the_wider_box_is_said_to_be_beyond_the_runs(
    bounds: tuple[float, float] | None, what: str
) -> None:
    """A rotatable design has its runs within 1.414 of the center; the corner is at 1.99, the cube's at 1.414."""
    runs = climbing()
    model = analyze_experiment(runs, response_column="y", model="quadratic", analysis_type="coefficients")
    if what.startswith("coefficients"):
        model = {key: model[key] for key in ("response_name", "factor_names", "coefficients")}
    formula = model["coefficients"][1:]
    fits = [smf.ols("y ~ " + " + ".join(c["term"] for c in formula), runs).fit()] if what.endswith("fit") else None
    found = optimize_responses([model], goals=[GOAL], search_bounds=bounds, fitted_results=fits)["desirability"]
    end = 1.0 if bounds is None else 1.41
    np.testing.assert_allclose(list(found["optimal_coded"].values()), [end, end], atol=1e-6)
    assert math.isclose(found["distance_from_center"], end * ALPHA, rel_tol=1e-9)
    assert found["beyond_runs"] is (True if bounds else False if fits else None)
    assert ("beyond_runs_because" in found) is (bounds is not None)
    if what != "coefficients alone":
        most = max(leverage(*run) for run in COMPOSITE_RUNS.to_numpy()) if fits else 1.0
        assert found["leverage"]["response"] == "y"
        assert math.isclose(found["leverage"]["at_setting"], leverage(end, end), rel_tol=1e-6)
        assert math.isclose(found["leverage"]["of_runs"], most, rel_tol=1e-9)


def test_a_stationary_point_and_a_front_say_where_they_leave_the_runs() -> None:
    """The point at (1.28, 1.35) is inside the search box and 1.86 from the center, where the leverage is above 1."""
    peak = (80.0, 7.4, 6.5, -3.0, -2.5, 0.2)
    point = optimize_responses([second_order(peak)], method="stationary_point", search_bounds=(-1.41, 1.41))
    point = point["stationary_point"]
    assert (point["inside_design_space"], point["beyond_runs"]) == (True, True)
    assert leverage(*point["stationary_point_coded"].values()) > 1.0
    models = [second_order((80.0, 2.0, 1.5, 0.0, 0.0, 0.0)), second_order((0.0, 1.0, 0.0, 1.0, 1.0, 0.0), name="z")]
    goals = [{"response": "y", "goal": "maximize"}, {"response": "z", "goal": "minimize"}]
    front = optimize_responses(models, goals=goals, method="pareto_front", search_bounds=(-1.41, 1.41))["pareto_front"]
    beyond = [entry["beyond_runs"] is True for entry in front["front"]]
    assert beyond == [np.hypot(*entry["coded"].values()) > ALPHA * 1.001 for entry in front["front"]]
    assert any(beyond)
    assert not all(beyond)


def test_the_leverage_of_a_blend_says_when_it_lies_beyond_the_blends_run() -> None:
    """Runs with at most 0.4 of x1 say little of pure x1, the best of a model that rises with it."""
    parts = pd.DataFrame(
        [(p, q, 1.0 - p - q) for p in (0.1, 0.25, 0.4) for q in (0.2, 0.4, 0.5)], columns=["x1", "x2", "x3"]
    )
    y = 10.0 + 20.0 * parts["x1"] + parts["x2"]
    fit = analyze_experiment(parts, y.rename("y"), model="scheffe_linear", analysis_type="coefficients")
    found = optimize_responses([fit], goals=[{"response": "y", "goal": "maximize", "low": 10.0, "high": 40.0}])
    found = found["desirability"]
    assert math.isclose(found["optimal_coded"]["x1"], 1.0, abs_tol=1e-6)
    rows = parts.to_numpy()
    at_x1 = float(np.linalg.inv(rows.T @ rows)[0, 0])  # test code: the leverage at (1, 0, 0), by hand
    assert math.isclose(found["leverage"]["at_setting"], at_x1, rel_tol=1e-6)
    assert found["beyond_runs"] is (True if at_x1 > 1.0 else None)
    assert at_x1 > 1.0
    assert "distance_from_center" not in found  # proportions have no design center


def test_a_covariance_that_does_not_fit_the_coefficients_or_is_of_a_weighted_fit_is_not_judged() -> None:
    """A run of small weight can have a leverage above 1, so 1 says nothing of a weighted fit's runs."""
    model = analyze_experiment(climbing(), response_column="y", model="quadratic", analysis_type="coefficients")
    weighted = model | {"model_summary": model["model_summary"] | {"weights": "w"}}
    fewer = model | {"coefficients": model["coefficients"][:3]}
    for odd in (weighted, fewer):
        found = optimize_responses([odd], goals=[GOAL], fitted_results=None)["desirability"]
        assert found["beyond_runs"] is None
        assert "leverage" not in found


# --- What the docstrings say (EX7A-09, EX7A-16) ---


def test_the_ridge_goes_on_past_the_stationary_point_and_the_response_falls() -> None:
    """The radius of the peak is that of 2 B x = -b; the ridge is there at that radius, and moves on past it."""
    by_hand = np.linalg.solve([[-6.0, 1.5], [1.5, -3.0]], [-5.25, 2.0])
    radius = float(np.linalg.norm(by_hand))
    ridge = optimize_responses([second_order(PEAK)], method="ridge_analysis", radii=[radius, 1.0, 2.0, 3.0])
    ridge = ridge["ridge_analysis"]
    assert math.isclose(ridge["stationary_point_radius"], radius, rel_tol=1e-9)
    points = np.array([list(entry["coded"].values()) for entry in ridge["path"]])
    np.testing.assert_allclose(points[0], by_hand, atol=1e-6)
    assert (np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.1).all()
    assert (np.diff([entry["predicted_response"] for entry in ridge["path"]]) < -0.05).all()
    said = " ".join((_ridge_analysis.__doc__ or "").split())
    assert "stops moving" not in said
    assert "goes on outward, the response falling" in said


@pytest.mark.parametrize(("curvature", "radius"), [(0.0, None), (-1e-9, 1.0 / 2e-9)])
def test_the_radius_of_the_stationary_point_of_a_nearly_flat_surface(curvature: float, radius: float | None) -> None:
    """10 + A + B - A^2 + c B^2 is stationary at B = -1 / (2 c), far out for a small c and nowhere for 0."""
    model = second_order((10.0, 1.0, 1.0, -1.0, curvature, 0.0))
    found = optimize_responses([model], method="ridge_analysis")["ridge_analysis"]["stationary_point_radius"]
    assert found is None if radius is None else math.isclose(found, radius, rel_tol=1e-6)


def test_the_equalities_of_a_canonical_analysis_are_described_under_restrictions() -> None:
    """The paragraph stood under ``base``, a point that a path starts from."""
    parameters = (inspect.getdoc(optimize_responses) or "").split("\nrestrictions :")[1]
    restrictions, base = parameters.split("\nReturns\n")[0].split("\nbase :")
    assert "canonical_analysis" in restrictions
    assert "canonical_analysis" not in base


def test_the_front_is_not_said_to_need_no_seed() -> None:
    """Some of its starts are drawn from ``random_state``."""
    assert "no random seed" not in " ".join((_pareto_front.__doc__ or "").split())


def test_the_example_of_the_trade_off_table_shows_what_it_prints() -> None:
    """The example is run as written; it printed the whole table, which it does not show."""
    examples = doctest.DocTestFinder(recurse=False).find(trade_off_table, globs={"trade_off_table": trade_off_table})
    results = [doctest.DocTestRunner(verbose=False).run(example) for example in examples]
    assert sum(result.attempted for result in results) == 3
    assert sum(result.failed for result in results) == 0


# --- Limits far beyond the responses, where the desirability is nearly level (EX7A-12) ---


@pytest.mark.parametrize("far", [5.0, 300.0, 30_000.0])
@pytest.mark.parametrize("seed", [1, 42])
def test_a_goal_far_beyond_the_responses_is_still_best_at_a_corner(far: float, seed: int) -> None:
    """The ramp rises with y, so the best setting is the corner with the highest y, whatever the limits."""
    goals = [{"goal": "maximize", "low": 10.0 - 3.187 * far, "high": 10.0 + 3.2 * far}]
    model = straight([-1.251, 0.589, -0.841, -0.506], 10.0)
    found = optimize_responses([model], goals=goals, random_state=seed)["desirability"]
    np.testing.assert_allclose(list(found["optimal_coded"].values()), [-1.0, 1.0, -1.0, -1.0], atol=1e-3)
    assert found["proven_optimal"] is True


@pytest.mark.parametrize("high", [45.0, 1e3, 1e5])
def test_a_high_far_past_the_peak_gives_the_peak(high: float) -> None:
    """What the note on a goal met in full advises holds for any limit past what the model reaches."""
    goals = [{"goal": "maximize", "low": 30.0, "high": high}]
    found = optimize_responses([second_order(PEAK)], goals=goals)["desirability"]
    by_hand = np.linalg.solve([[-6.0, 1.5], [1.5, -3.0]], [-5.25, 2.0])
    np.testing.assert_allclose(list(found["optimal_coded"].values()), by_hand, atol=0.05)
    assert found["predicted_responses"]["y"] >= surface(PEAK, *by_hand) - 0.005
