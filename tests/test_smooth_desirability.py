"""A goal of smooth shape scores a response on Harrington's curve: no corner, and never 0."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from process_improve.experiments import DesignRegion, Factor, optimize_responses
from process_improve.experiments._desirability import (
    AT_ACCEPTABLE_LIMIT,
    AT_SPECIFICATION_LIMIT,
    check_goal,
    desirability_smooth,
    desirability_smooth_target,
    individual_desirability,
    overall_desirability,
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

    def test_the_setting_is_proven_as_a_linear_goals_is(self) -> None:
        model, goal = _straight("y", Intercept=5.0, A=2.0, B=-1.0), {"goal": "maximize", "low": 0.0, "high": 20.0}
        linear = optimize_responses([model], goals=[{"response": "y", **goal}])["desirability"]
        smooth = optimize_responses([model], goals=[{"response": "y", **goal, "shape": "smooth"}])["desirability"]
        assert linear["proven_optimal"]
        assert smooth["proven_optimal"]
        assert smooth["optimal_coded"] == pytest.approx({"A": 1.0, "B": -1.0}, abs=1e-6)

    def test_a_compromise_between_two_smooth_goals_is_proven(self) -> None:
        models = [_straight("up", Intercept=0.5, A=0.5), _straight("down", Intercept=0.5, A=-0.5)]
        goals = [{"response": name, "goal": "maximize", "low": 0.6, "high": 1.0, "shape": "smooth"} for name in "ud"]
        goals[0]["response"], goals[1]["response"] = "up", "down"
        best = optimize_responses(models, goals=goals)["desirability"]
        assert best["composite_desirability"] < AT_SPECIFICATION_LIMIT  # both limits are missed
        assert best["proven_optimal"]

    def test_a_curved_model_is_still_searched_for(self) -> None:
        curved = _straight("y", Intercept=5.0, A=2.0, **{"A:B": 1.0})
        goal = {"response": "y", "goal": "maximize", "low": 0.0, "high": 20.0, "shape": "smooth"}
        assert not optimize_responses([curved], goals=[goal])["desirability"]["proven_optimal"]

    def test_a_target_with_an_exponent_below_1_is_still_searched_for(self) -> None:
        models = [_straight("y", Intercept=0.5, A=0.5), _straight("z", Intercept=0.5, A=-0.5)]
        target = {"response": "y", "goal": "target", "low": 0.0, "target": 0.3, "high": 1.0, "shape": "smooth"}
        other = {"response": "z", "goal": "maximize", "low": 0.0, "high": 1.0, "shape": "smooth"}
        proven = optimize_responses(models, goals=[target, other])["desirability"]
        searched = optimize_responses(models, goals=[{**target, "exponent": 0.5}, other])["desirability"]
        assert proven["proven_optimal"]
        assert not searched["proven_optimal"]


def _judge(models: list, goals: list, importances: list[float] | None = None):
    """Return the composite desirability of a setting, as the library scores it."""

    def desirability(x: np.ndarray) -> float:
        d_values = [individual_desirability(float(a @ x + c), g) for (a, c), g in zip(models, goals, strict=True)]
        return overall_desirability(d_values, goals, importances)

    return desirability


def _exact(region: StraightRegion, models: list, goals: list, importances: list[float] | None = None):
    return exact_optimum(region, models, goals, importances, _judge(models, goals, importances))


class TestProof:
    """The exact search proves a smooth goal's setting, from tangents to the logarithm of its curve."""

    UP = (np.array([1.0]), 0.0)  # y = x
    DOWN = (np.array([-1.0]), 1.0)  # y = 1 - x
    UNIT = StraightRegion([(0.0, 1.0)])
    SLOPE = TestOptimum.SLOPE

    @staticmethod
    def _smooth(kind: str = "maximize", **more: float) -> dict:
        return {"goal": kind, "low": 0.0, "high": 1.0, "shape": "smooth", **more}

    @pytest.mark.parametrize(("first", "second"), [(1.0, 1.0), (3.0, 1.0), (1.0, 2.0)])
    def test_two_responses_that_pull_apart(self, first: float, second: float) -> None:
        # log D = -(a exp(-s x) + b exp(-s (1 - x))) / (a + b), largest where a exp(-s x) = b exp(-s (1 - x)).
        found = _exact(self.UNIT, [self.UP, self.DOWN], [self._smooth(), self._smooth()], [first, second])
        assert found is not None
        x = 0.5 + math.log(first / second) / (2.0 * self.SLOPE)
        best = math.exp(
            -(first * math.exp(-self.SLOPE * x) + second * math.exp(-self.SLOPE * (1.0 - x))) / (first + second)
        )
        assert found.proven
        assert found.x[0] == pytest.approx(x, abs=1e-3)
        assert found.bound == pytest.approx(best, rel=1e-6)
        assert found.score <= found.bound * (1.0 + 1e-9)

    @pytest.mark.parametrize("exponent", [1.0, 1.5, 2.0, 4.0])
    def test_a_target_beside_a_goal_to_maximize(self, exponent: float) -> None:
        """Against a fine grid: no setting of it scores above the bound, and the setting found reaches it."""
        models = [self.UP, self.UP]
        goals = [self._smooth("target", target=0.3, exponent=exponent), self._smooth()]
        found = _exact(self.UNIT, models, goals)
        assert found is not None
        assert found.proven
        judge = _judge(models, goals)
        on_grid = max(judge(np.array([x])) for x in np.linspace(0.0, 1.0, 10001))
        assert on_grid <= found.bound * (1.0 + 1e-9)
        assert found.score == pytest.approx(on_grid, rel=1e-6)

    @pytest.mark.parametrize(("target", "exponent"), [(0.26, 2.0), (0.32, 1.5), (0.74, 3.0)])
    def test_a_target_near_a_limit_is_proven_on_its_narrow_side(self, target: float, exponent: float) -> None:
        """The best setting is below the target, where the curve is narrow and the tangents must lie close together."""
        models = [self.UP, self.UP]
        goals = [
            {"goal": "target", "low": 0.2, "target": target, "high": 0.8, "shape": "smooth", "exponent": exponent},
            {"goal": "minimize", "low": 0.0, "high": 0.4, "shape": "smooth"},
        ]
        found = _exact(self.UNIT, models, goals)
        assert found is not None
        assert found.proven
        judge = _judge(models, goals)
        on_grid = max(judge(np.array([x])) for x in np.linspace(0.0, 1.0, 100001))
        assert on_grid <= found.bound * (1.0 + 1e-9)
        assert found.score == pytest.approx(on_grid, rel=1e-6)

    def test_a_target_with_an_exponent_of_1_has_a_corner_and_is_proven_on_it(self) -> None:
        """The curve falls on both sides of the target, so the target is the best setting; its two tangents say so."""
        found = _exact(self.UNIT, [self.UP], [self._smooth("target", target=0.3, exponent=1.0)])
        assert found is not None
        assert found.proven
        assert found.x[0] == pytest.approx(0.3, abs=1e-6)
        assert found.bound == pytest.approx(1.0, abs=1e-9)

    def test_a_target_the_region_does_not_hold_is_proven_at_the_nearest_setting(self) -> None:
        goal = {"goal": "target", "low": 2.0, "target": 3.0, "high": 5.0, "shape": "smooth"}
        found = _exact(self.UNIT, [self.UP], [goal])
        assert found is not None
        assert found.proven
        assert found.x[0] == pytest.approx(1.0)
        assert found.score == pytest.approx(math.exp(-4.0))  # two widths below the target, squared

    def test_a_target_with_an_exponent_below_1_is_left_to_the_search_from_starting_points(self) -> None:
        goal = self._smooth("target", target=0.3, exponent=0.5)
        assert _exact(self.UNIT, [self.UP], [goal]) is None

    def test_a_smooth_goal_beside_a_linear_one_under_a_constraint(self) -> None:
        models = [(np.array([1.0, 2.0]), 0.0), (np.array([1.0, -1.0]), 1.0)]
        goals = [{"goal": "maximize", "low": 0.0, "high": 3.0}, {**self._smooth("minimize"), "high": 2.0}]
        region = StraightRegion([(0.0, 1.0), (0.0, 1.0)], rows=[(np.array([1.0, 1.0]), 1.5)])
        found = _exact(region, models, goals)
        assert found is not None
        assert found.proven
        judge = _judge(models, goals)
        grid = np.linspace(0.0, 1.0, 201)
        on_grid = max(judge(np.array([a, b])) for a in grid for b in grid if a + b <= 1.5)
        assert on_grid <= found.bound * (1.0 + 1e-9)
        assert found.score == pytest.approx(on_grid, rel=1e-6)

    def test_a_factor_that_can_be_left_out(self) -> None:
        """A factor at 0 or at 0.4 and above: the best setting uses it, and the bound is over both cases."""
        region = StraightRegion([(0.0, 1.0)], gaps=[(0, 0.0, 0.4)])
        goals = [self._smooth("target", target=0.2), self._smooth()]
        found = _exact(region, [self.UP, self.UP], goals)
        assert found is not None
        assert found.proven
        judge = _judge([self.UP, self.UP], goals)
        allowed = [0.0, *np.linspace(0.4, 1.0, 6001)]
        on_grid = max(judge(np.array([x])) for x in allowed)
        assert found.score == pytest.approx(on_grid, rel=1e-6)
        assert found.x[0] == 0.0 or found.x[0] >= 0.4

    @pytest.mark.parametrize(
        ("second", "importances", "best"),
        [
            ({"goal": "minimize", "low": 0.0, "high": 2e-3}, [1.0, 3.0], 0.120514),
            ({"goal": "minimize", "low": 0.0, "high": 5e-4, "shape": "smooth"}, None, 0.0165371),
        ],
    )
    def test_a_best_setting_where_a_ramp_is_nearly_0_is_found_and_not_called_proven(
        self, second: dict, importances: list[float] | None, best: float
    ) -> None:
        """The exact program leaves out a ramp below 0.001, so its bound says nothing of the best setting here.

        Both responses are 0.5 + 0.5 A. The one to maximize has a ramp of y, which the best setting holds at
        0.0005 or below to keep the other acceptable. B can be left out, so the exact setting is searched from.
        """
        region = DesignRegion([Factor(name="A", low=0, high=10), Factor(name="B", low=0, high=10, min_when_used=2.0)])
        rows = [("Intercept", 0.5), ("A", 0.5), ("B", 0.0)]
        fitted = [
            {
                "response_name": name,
                "factor_names": ["A", "B"],
                "coefficients": [{"term": term, "coefficient": value} for term, value in rows],
            }
            for name in ("y1", "y2")
        ]
        goals = [{"response": "y1", "goal": "maximize", "low": 0.0, "high": 1.0}, {"response": "y2", **second}]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = optimize_responses(fitted, goals=goals, response_importance=importances, region=region)
        assert found["desirability"]["composite_desirability"] == pytest.approx(best, rel=1e-4)
        assert not found["desirability"]["proven_optimal"]

    def test_a_response_too_far_from_its_limits_for_a_float_is_not_proven(self) -> None:
        """The desirability is 0.0 at every setting: there is nothing to tell the settings apart by."""
        goal = {"goal": "maximize", "low": 50.0, "high": 51.0, "shape": "smooth"}
        assert _exact(self.UNIT, [self.UP], [goal]) is None

    def test_the_bound_holds_where_a_desirability_is_below_the_lowest_tangent(self) -> None:
        """Every setting scores below 1e-30: the tangents still lie above the curve, so the bound is one."""
        goal = {"goal": "maximize", "low": 2.0, "high": 3.0, "shape": "smooth"}
        found = _exact(self.UNIT, [self.UP], [goal])
        assert found is not None
        assert found.x[0] == pytest.approx(1.0)
        assert 0.0 < found.score < 1e-30
        assert found.score <= found.bound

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
