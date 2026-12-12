# (c) Kevin Dunn, 2010-2026. MIT License.
"""A desirability goal that leaves a limit or its target out takes it from the observed responses."""

from __future__ import annotations

import pandas as pd
import pytest

from process_improve.experiments import analyze_experiment, optimize_responses


def _model(name: str, observed: tuple[float, float] | None = None, **coefficients: float) -> dict:
    """Return a fitted model by its coefficients, with the range of the responses it was fitted to."""
    return {
        "response_name": name,
        "factor_names": ["A", "B"],
        "coefficients": [{"term": term, "coefficient": value} for term, value in coefficients.items()],
        **({"model_summary": {"response_min": observed[0], "response_max": observed[1]}} if observed else {}),
    }


def _limits(model: dict, **goal: object) -> dict:
    """Return what the result reports of the one goal: the limits and the target used."""
    found = optimize_responses([model], goals=[{"response": model["response_name"], **goal}])["desirability"]
    return {key: found["responses"][0].get(key) for key in ("low", "high", "target")}


YIELD = _model("y", (40.0, 90.0), Intercept=60.0, A=10.0, B=5.0)


class TestTheAnalysisResult:
    """The result of an analysis holds the least and the greatest response it was fitted to."""

    DATA = pd.DataFrame({"A": [-1, 1, -1, 1, 0], "B": [-1, -1, 1, 1, 0], "y": [50.0, 61.0, 55.0, 72.0, 60.0]})

    def test_the_summary_holds_the_range_of_the_responses(self) -> None:
        fitted = analyze_experiment(self.DATA, response_column="y", analysis_type=["coefficients"])
        summary = fitted["model_summary"]
        assert (summary["response_min"], summary["response_max"]) == (50.0, 72.0)
        assert summary == pytest.approx(summary), "every value of the summary is a number, or compares as one"

    def test_a_goal_with_no_limits_is_scored_over_that_range(self) -> None:
        fitted = analyze_experiment(
            self.DATA, response_column="y", model="main_effects", analysis_type=["coefficients"]
        )
        found = optimize_responses([fitted], goals=[{"response": "y", "goal": "maximize"}])["desirability"]
        assert (found["responses"][0]["low"], found["responses"][0]["high"]) == (50.0, 72.0)
        assert found["optimal_coded"] == pytest.approx({"A": 1.0, "B": 1.0}, abs=1e-6)

    def test_the_range_is_on_the_scale_the_model_was_fitted_on(self) -> None:
        fitted = analyze_experiment(
            self.DATA, response_column="y", model="main_effects", transform="log", analysis_type=["coefficients"]
        )
        summary = fitted["model_summary"]
        assert summary["response_min"] < summary["response_max"] < 5.0  # the logarithm of 72 is 4.28


class TestDefaultLimits:
    def test_to_maximize_the_limits_are_the_least_and_the_greatest_result(self) -> None:
        assert _limits(YIELD, goal="maximize") == {"low": 40.0, "high": 90.0, "target": None}

    def test_to_minimize_they_are_the_same(self) -> None:
        assert _limits(YIELD, goal="minimize") == {"low": 40.0, "high": 90.0, "target": None}

    def test_one_limit_given_is_kept(self) -> None:
        assert _limits(YIELD, goal="maximize", low=55.0) == {"low": 55.0, "high": 90.0, "target": None}
        assert _limits(YIELD, goal="maximize", high=70.0) == {"low": 40.0, "high": 70.0, "target": None}

    def test_a_smooth_goal_takes_them_too(self) -> None:
        found = _limits(YIELD, goal="maximize", shape="smooth")
        assert (found["low"], found["high"]) == (40.0, 90.0)

    def test_a_range_on_the_model_itself_is_read(self) -> None:
        model = {**_model("y", None, Intercept=60.0, A=10.0), "response_min": 45.0, "response_max": 75.0}
        assert _limits(model, goal="minimize") == {"low": 45.0, "high": 75.0, "target": None}

    def test_the_goal_given_is_not_changed(self) -> None:
        goal = {"response": "y", "goal": "maximize"}
        optimize_responses([YIELD], goals=[goal])
        assert goal == {"response": "y", "goal": "maximize"}


class TestDefaultTarget:
    def test_with_a_target_the_range_is_centered_on_it_and_holds_every_result(self) -> None:
        """Results from 40 to 90 and a target of 80: the farthest result is 40 below, so the range is 40 to 120."""
        assert _limits(YIELD, goal="target", target=80.0) == {"low": 40.0, "high": 120.0, "target": 80.0}

    def test_a_target_outside_the_results_is_still_inside_its_range(self) -> None:
        assert _limits(YIELD, goal="target", target=100.0) == {"low": 40.0, "high": 160.0, "target": 100.0}

    def test_a_target_left_out_is_the_midpoint_of_the_limits(self) -> None:
        assert _limits(YIELD, goal="target", low=50.0, high=70.0) == {"low": 50.0, "high": 70.0, "target": 60.0}

    def test_with_nothing_given_the_target_is_the_midpoint_of_the_results(self) -> None:
        assert _limits(YIELD, goal="target") == {"low": 40.0, "high": 90.0, "target": 65.0}

    def test_the_midpoint_needs_no_observed_range(self) -> None:
        model = _model("y", None, Intercept=60.0, A=10.0)
        assert _limits(model, goal="target", low=50.0, high=70.0)["target"] == 60.0

    def test_the_search_reaches_the_default_target(self) -> None:
        found = optimize_responses([YIELD], goals=[{"response": "y", "goal": "target"}])["desirability"]
        assert found["predicted_responses"]["y"] == pytest.approx(65.0, abs=1e-4)
        assert found["composite_desirability"] == pytest.approx(1.0, abs=1e-6)


class TestWhatIsRefused:
    def test_a_model_with_no_range_says_where_the_limit_would_come_from(self) -> None:
        model = _model("y", None, Intercept=60.0, A=10.0)
        with pytest.raises(ValueError, match=r"gives no 'low' or 'high'.*holds no 'response_min' and 'response_max'"):
            _limits(model, goal="maximize")
        with pytest.raises(ValueError, match=r"gives no 'high', and its model"):
            _limits(model, goal="maximize", low=1.0)

    def test_results_that_are_all_alike_give_no_range(self) -> None:
        with pytest.raises(ValueError, match=r"run from 7\.0 to 7\.0, which is no range"):
            _limits(_model("y", (7.0, 7.0), Intercept=7.0), goal="maximize")

    @pytest.mark.parametrize("seen", [(9.0, 7.0), (float("nan"), 7.0), ("low", "high"), ([1.0], 7.0)])
    def test_a_range_that_is_not_one_is_refused_in_the_same_words(self, seen: tuple) -> None:
        with pytest.raises(ValueError, match="which is no range: give the goal both 'low' and 'high'"):
            _limits(_model("y", seen, Intercept=7.0), goal="maximize")

    def test_an_in_range_goal_still_needs_both_limits(self) -> None:
        goals = [{"response": "y", "goal": "maximize"}, {"response": "z", "goal": "in_range", "low": 1.0}]
        with pytest.raises(ValueError, match="needs both 'low' and 'high'"):
            optimize_responses([YIELD, _model("z", (0.0, 5.0), Intercept=2.0, A=1.0)], goals=goals)

    def test_a_limit_given_beyond_the_results_says_where_the_other_limit_came_from(self) -> None:
        with pytest.raises(ValueError, match=r"gives no 'high', and its 'low', 95, leaves no range.*run from 40 to 90"):
            _limits(YIELD, goal="maximize", low=95.0)
        with pytest.raises(ValueError, match=r"gives no 'low', and its 'high', 40, leaves no range"):
            _limits(YIELD, goal="minimize", high=40.0)

    def test_one_limit_given_with_a_target_keeps_it_and_takes_the_other_from_the_results(self) -> None:
        filled = _limits(YIELD, goal="target", target=62.0, low=58.0)
        assert (filled["low"], filled["high"]) == (58.0, 90.0), "the result farthest from 62 is 90: 28 away"
