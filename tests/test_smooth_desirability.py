"""A goal of smooth shape scores a response on Harrington's curve: no corner, and never 0."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from process_improve.experiments import optimize_responses
from process_improve.experiments._desirability import (
    AT_ACCEPTABLE_LIMIT,
    AT_SPECIFICATION_LIMIT,
    check_goal,
    desirability_smooth,
    desirability_smooth_target,
    individual_desirability,
)
from process_improve.experiments._exact_optimum import StraightRegion, exact_optimum
from process_improve.experiments.visualization import visualize_doe
from process_improve.experiments.visualization.plots.registry import create_plot
from process_improve.tool_spec import execute_tool_call


def _goal(kind: str, **more: float | str) -> dict:
    return {"response": "y", "goal": kind, "low": 70.0, "high": 95.0, "shape": "smooth", **more}


def _straight(name: str, **gains: float) -> dict:
    """Return a model that is a straight line in the factors ``A`` and ``B``."""
    return {
        "response_name": name,
        "factor_names": ["A", "B"],
        "coefficients": [{"term": term, "coefficient": value} for term, value in gains.items()],
    }


class TestOneSided:
    """``d = exp(-exp(-(b0 + b1 y)))``, through the desirability at ``low`` and the one at ``high``."""

    def test_the_curve_passes_through_the_two_points_given(self) -> None:
        assert desirability_smooth(-2.0, -2.0, 2.0, 0.1, 0.9) == pytest.approx(0.1)
        assert desirability_smooth(2.0, -2.0, 2.0, 0.1, 0.9) == pytest.approx(0.9)

    @pytest.mark.parametrize("y", [-3.0, -1.0, 0.0, 0.7, 4.0])
    def test_between_and_beyond_them_it_is_harringtons_form(self, y: float) -> None:
        # The two constants solve b0 + b1 * y_i = -log(-log(d_i)) at the two points.
        slope = (math.log(-math.log(0.1)) - math.log(-math.log(0.9))) / 4.0
        intercept = -math.log(-math.log(0.1)) + 2.0 * slope
        expected = math.exp(-math.exp(-(intercept + slope * y)))
        assert desirability_smooth(y, -2.0, 2.0, 0.1, 0.9) == pytest.approx(expected, rel=1e-12)

    def test_a_goal_to_maximize_is_at_the_edge_of_acceptable_at_low_and_fully_acceptable_at_high(self) -> None:
        goal = _goal("maximize")
        assert individual_desirability(70.0, goal) == pytest.approx(math.exp(-1.0))
        assert individual_desirability(95.0, goal) == pytest.approx(0.99)
        assert math.isclose(AT_SPECIFICATION_LIMIT, math.exp(-1.0), rel_tol=1e-15)
        assert AT_ACCEPTABLE_LIMIT == 0.99

    def test_a_goal_to_minimize_is_its_mirror_image(self) -> None:
        up, down = _goal("maximize"), _goal("minimize")
        assert individual_desirability(70.0, down) == pytest.approx(0.99)
        assert individual_desirability(95.0, down) == pytest.approx(math.exp(-1.0))
        for y in (40.0, 75.0, 82.5, 101.0):
            assert individual_desirability(y, down) == pytest.approx(individual_desirability(165.0 - y, up))

    @pytest.mark.parametrize("kind", ["maximize", "minimize"])
    def test_it_only_rises_or_only_falls_and_stays_inside_0_and_1(self, kind: str) -> None:
        values = [individual_desirability(y, _goal(kind)) for y in np.linspace(55.0, 110.0, 200)]
        steps = np.diff(values)
        assert np.all(steps > 0) if kind == "maximize" else np.all(steps < 0)
        assert 0.0 < min(values) < max(values) < 1.0

    def test_the_desirabilities_at_the_limits_can_be_given(self) -> None:
        goal = _goal("maximize", desirability_at_low=0.01, desirability_at_high=0.8)
        assert individual_desirability(70.0, goal) == pytest.approx(0.01)
        assert individual_desirability(95.0, goal) == pytest.approx(0.8)
        only_one = _goal("minimize", desirability_at_high=0.05)
        assert individual_desirability(95.0, only_one) == pytest.approx(0.05)
        assert individual_desirability(70.0, only_one) == pytest.approx(0.99)

    @pytest.mark.parametrize("far", [1e300, np.float64(1e300)])
    def test_a_response_far_outside_the_limits_scores_0_or_1_without_a_warning(self, far: float) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert individual_desirability(-far, _goal("maximize")) == 0.0
            assert individual_desirability(far, _goal("maximize")) == 1.0
            assert individual_desirability(far, _goal("minimize")) == 0.0


class TestTarget:
    """``d = exp(-|z| ** exponent)``: 1 at the target and ``exp(-1)`` at each limit."""

    @pytest.mark.parametrize("exponent", [0.5, 1.0, 2.0, 6.0])
    def test_with_the_target_midway_it_is_harringtons_function(self, exponent: float) -> None:
        low, high = 10.0, 20.0
        for y in (4.0, 10.0, 12.5, 15.0, 16.0, 20.0, 23.0):
            scaled = (2.0 * y - (high + low)) / (high - low)
            expected = math.exp(-(abs(scaled) ** exponent))
            assert desirability_smooth_target(y, low, 15.0, high, exponent) == pytest.approx(expected, rel=1e-12)

    def test_it_is_1_at_the_target_and_the_same_at_both_limits(self) -> None:
        goal = _goal("target", target=80.0)
        assert individual_desirability(80.0, goal) == 1.0
        assert individual_desirability(70.0, goal) == pytest.approx(math.exp(-1.0))
        assert individual_desirability(95.0, goal) == pytest.approx(math.exp(-1.0))

    def test_off_center_each_side_is_scaled_by_its_own_distance_to_the_limit(self) -> None:
        goal = _goal("target", target=80.0)  # 10 below the target to a limit, 15 above
        assert individual_desirability(75.0, goal) == pytest.approx(math.exp(-0.25))
        assert individual_desirability(87.5, goal) == pytest.approx(math.exp(-0.25))
        assert individual_desirability(60.0, goal) == pytest.approx(math.exp(-4.0))

    def test_a_larger_exponent_is_flatter_at_the_target_and_steeper_at_the_limits(self) -> None:
        bell, flat = _goal("target", target=80.0), _goal("target", target=80.0, exponent=6.0)
        assert individual_desirability(75.0, flat) > individual_desirability(75.0, bell)
        assert individual_desirability(70.0, flat) == pytest.approx(individual_desirability(70.0, bell))
        assert individual_desirability(65.0, flat) < individual_desirability(65.0, bell)

    def test_a_response_far_outside_the_limits_scores_0_without_a_warning(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for far in (-1e300, 1e300, np.float64(1e300)):
                assert individual_desirability(far, _goal("target", target=80.0, exponent=6.0)) == 0.0


class TestGoalsRefused:
    @pytest.mark.parametrize(
        ("goal", "message"),
        [
            (_goal("maximize", shape="curved"), "Unknown shape for response 'y': 'curved'"),
            (_goal("in_range"), "takes no 'shape'"),
            (_goal("in_range", shape="linear"), "takes no 'shape'"),
            ({"goal": "in_range", "low": 1.0, "high": 2.0, "exponent": 2.0}, "takes no 'shape'"),
            (_goal("target", target=80.0, shape="linear", exponent=2.0), "give shape='smooth' with them"),
            ({"goal": "maximize", "low": 1.0, "high": 2.0, "desirability_at_low": 0.1}, "give shape='smooth'"),
            (_goal("maximize", weight=2.0), "takes no ['weight']"),
            (_goal("target", target=80.0, weight_high=2.0), "takes no ['weight_high']"),
            (_goal("target", target=80.0, desirability_at_low=0.1), "takes no ['desirability_at_low']"),
            (_goal("target", target=80.0, exponent=0.0), "positive, finite 'exponent'; got 0.0"),
            (_goal("target", target=80.0, exponent=-2.0), "positive, finite 'exponent'"),
            (_goal("target", target=80.0, exponent=math.inf), "positive, finite 'exponent'"),
            (_goal("minimize", exponent=2.0), "'exponent' shapes a smooth target"),
            (_goal("maximize", desirability_at_low=0.0), "strictly between 0 and 1"),
            (_goal("maximize", desirability_at_high=1.0), "strictly between 0 and 1"),
            (_goal("minimize", desirability_at_high=-0.2), "strictly between 0 and 1"),
            (_goal("minimize", desirability_at_low=math.nan), "strictly between 0 and 1"),
            (_goal("maximize", desirability_at_low=0.9, desirability_at_high=0.2), "larger desirability at 'high'"),
            (_goal("minimize", desirability_at_low=0.2, desirability_at_high=0.9), "larger desirability at 'low'"),
            (_goal("maximize", desirability_at_low=0.5, desirability_at_high=0.5), "larger desirability at 'high'"),
        ],
    )
    def test_a_key_that_cannot_give_the_curve_is_refused(self, goal: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
            check_goal(goal)

    def test_a_linear_goal_may_say_so(self) -> None:
        goal = {"goal": "maximize", "low": 70.0, "high": 95.0, "shape": "linear", "weight": 2.0}
        assert individual_desirability(82.5, goal) == pytest.approx(0.25)

    def test_the_limits_and_the_target_are_checked_as_for_a_ramp(self) -> None:
        with pytest.raises(ValueError, match="must lie strictly between"):
            check_goal(_goal("target", target=99.0))


class TestOptimum:
    """The search over smooth goals, against answers known in closed form."""

    #: The slope of the default curve over a response that runs from ``low`` to ``high`` across one coded unit.
    SLOPE = -math.log(-math.log(AT_ACCEPTABLE_LIMIT))

    @pytest.mark.parametrize(("first", "second"), [(1.0, 1.0), (3.0, 1.0), (1.0, 2.0)])
    def test_two_responses_that_pull_apart(self, first: float, second: float) -> None:
        # With y1 = (1 + A) / 2 and y2 = (1 - A) / 2 scored from 0 to 1, log D is
        # -(a exp(-s y1) + b exp(-s y2)) / (a + b), which is largest where a exp(-s y1) = b exp(-s y2).
        models = [_straight("up", Intercept=0.5, A=0.5), _straight("down", Intercept=0.5, A=-0.5)]
        goals = [
            {"response": name, "goal": "maximize", "low": 0.0, "high": 1.0, "shape": "smooth"}
            for name in ("up", "down")
        ]
        best = optimize_responses(models, goals=goals, response_importance=[first, second])["desirability"]
        up = 0.5 + math.log(first / second) / (2.0 * self.SLOPE)
        assert best["predicted_responses"]["up"] == pytest.approx(up, abs=1e-4)
        log_composite = -(first * math.exp(-self.SLOPE * up) + second * math.exp(-self.SLOPE * (1.0 - up)))
        assert best["composite_desirability"] == pytest.approx(math.exp(log_composite / (first + second)), rel=1e-6)

    def test_a_target_is_reached_where_the_region_holds_it(self) -> None:
        goal = {"response": "y", "goal": "target", "low": 0.0, "target": 0.3, "high": 1.0, "shape": "smooth"}
        best = optimize_responses([_straight("y", Intercept=0.5, A=0.5)], goals=[goal])["desirability"]
        assert best["predicted_responses"]["y"] == pytest.approx(0.3, abs=1e-4)
        assert best["composite_desirability"] == pytest.approx(1.0, abs=1e-6)
        assert best["proven_optimal"]  # nothing scores above 1

    def test_the_setting_is_searched_for_and_not_proven(self) -> None:
        model, goal = _straight("y", Intercept=5.0, A=2.0, B=-1.0), {"goal": "maximize", "low": 0.0, "high": 20.0}
        linear = optimize_responses([model], goals=[{"response": "y", **goal}])["desirability"]
        smooth = optimize_responses([model], goals=[{"response": "y", **goal, "shape": "smooth"}])["desirability"]
        assert linear["proven_optimal"]
        assert not smooth["proven_optimal"]
        assert smooth["optimal_coded"] == pytest.approx({"A": 1.0, "B": -1.0}, abs=1e-6)

    def test_the_exact_search_leaves_a_smooth_goal_to_the_search_from_starting_points(self) -> None:
        goal = {"response": "y", "goal": "maximize", "low": 0.0, "high": 1.0}
        region, models = StraightRegion([(0.0, 1.0)]), [(np.array([1.0]), 0.0)]

        def judge(x: np.ndarray) -> float:
            return individual_desirability(float(x[0]), goal)

        assert exact_optimum(region, models, [goal], None, judge) is not None
        assert exact_optimum(region, models, [{**goal, "shape": "smooth"}], None, judge) is None

    def test_where_no_setting_meets_every_limit_a_smooth_goal_still_ranks_the_settings(self) -> None:
        # The two responses cannot both be above 0.6: the sum of the two is 1 at every setting.
        models = [_straight("up", Intercept=0.5, A=0.5), _straight("down", Intercept=0.5, A=-0.5)]
        goals = [{"response": name, "goal": "maximize", "low": 0.6, "high": 1.0} for name in ("up", "down")]
        with pytest.warns(UserWarning, match="composite desirability is 0"):
            linear = optimize_responses(models, goals=goals)["desirability"]
        assert linear["composite_desirability"] == 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            smooth = optimize_responses(models, goals=[{**g, "shape": "smooth"} for g in goals])["desirability"]
        assert smooth["predicted_responses"]["up"] == pytest.approx(0.5, abs=1e-4)  # each misses by the same
        each = math.exp(-math.exp(self.SLOPE * 0.1 / 0.4))  # 0.1 below a limit, on a range of 0.4
        assert smooth["composite_desirability"] == pytest.approx(each, rel=1e-6)
        assert 0.0 < each < AT_SPECIFICATION_LIMIT

    def test_the_result_carries_the_shape_and_the_plots_score_with_it(self) -> None:
        models = [_straight("up", Intercept=0.5, A=0.5, B=0.1), _straight("down", Intercept=0.5, A=-0.5)]
        goals = [
            {"response": "up", "goal": "maximize", "low": 0.0, "high": 1.0, "shape": "smooth"},
            {"response": "down", "goal": "target", "low": 0.0, "target": 0.4, "high": 1.0} | {"shape": "smooth"},
        ]
        goals[0] |= {"desirability_at_low": 0.2, "desirability_at_high": 0.9}
        goals[1] |= {"exponent": 4.0}
        found = optimize_responses(models, goals=goals)
        up, down = found["desirability"]["responses"]
        assert (up["shape"], up["desirability_at_low"], up["desirability_at_high"]) == ("smooth", 0.2, 0.9)
        assert (down["shape"], down["exponent"]) == ("smooth", 4.0)
        chart = visualize_doe(plot_type="desirability_contour", analysis_results=found)
        drawn = chart["data"]["metadata"]["best_settings"]["desirability"]
        assert drawn == pytest.approx(found["desirability"]["composite_desirability"], rel=1e-9)
        assert 0.0 < drawn < 1.0
        panels = create_plot("profiler", analysis_results=found).to_spec().panels
        (profiled,) = {panel.y_title.split(" = ")[1] for panel in panels if (panel.y_title or "").startswith("Desir")}
        assert float(profiled) == pytest.approx(drawn, abs=1e-4)

    def test_the_tool_takes_a_smooth_goal(self) -> None:
        model = _straight("y", Intercept=0.5, A=0.5)
        goal = {"response": "y", "goal": "minimize", "low": 0.0, "high": 1.0, "shape": "smooth"}
        best = execute_tool_call("optimize_responses", {"fitted_models": [model], "goals": [goal]})["desirability"]
        assert best["optimal_coded"]["A"] == pytest.approx(-1.0, abs=1e-6)
        assert best["composite_desirability"] == pytest.approx(0.99)
        refused = execute_tool_call("optimize_responses", {"fitted_models": [model], "goals": [goal | {"weight": 2}]})
        assert "takes no ['weight']" in refused["error"]
