"""The agent tools of life tests: ``accelerated_life_test_plan`` and ``analyze_life_test`` (#1554)."""

from __future__ import annotations

import pandas as pd
import pytest

from process_improve.experiments import accelerated_life_test_plan, analyze_life_test, evaluate_life_test_plan
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import discover_tools, execute_tool_call, get_tool_specs

STRESSES = {"temperature": {"relationship": "arrhenius", "use": 50, "low": 60, "high": 120}}
PLANNING = {"life_at_use": 200_000, "sigma": 0.5, "temperature": 0.7}
UNITS = pd.DataFrame(
    {
        "temperature": [100] * 6 + [130] * 6,
        "time": [310, 520, 690, 800, 1000, 1000, 95, 150, 210, 260, 330, 450],
        "failed": [1, 1, 1, 1, 0, 0] + [1] * 6,
    }
)
AT_USE = {"temperature": {"relationship": "arrhenius", "use": 50}}


@pytest.fixture(scope="module", autouse=True)
def _tools() -> None:
    discover_tools()


def test_both_tools_are_registered_and_refuse_unknown_keys() -> None:
    specs = {spec["name"]: spec for spec in get_tool_specs(["accelerated_life_test_plan", "analyze_life_test"])}
    assert all(spec["input_schema"]["additionalProperties"] is False for spec in specs.values())


@pytest.mark.slow
def test_the_plan_tool_gives_the_functions_plan() -> None:
    tool_input = {"stresses": STRESSES, "planning_values": PLANNING, "n_units": 100, "censoring_time": 5000}
    result = execute_tool_call("accelerated_life_test_plan", tool_input)
    expected = accelerated_life_test_plan(STRESSES, PLANNING, n_units=100, censoring_time=5000)
    assert result["plan"] == expected["plan"].to_dict("records")
    assert result["efficiency_lower_bound"] == pytest.approx(expected["efficiency_lower_bound"])


def test_the_plan_tool_takes_three_stresses() -> None:
    stresses = {
        "temperature": {"relationship": "arrhenius", "use": 40, "low": 60, "high": 110},
        "voltage": {"relationship": "inverse_power", "use": 10, "low": 10, "high": 20},
        "humidity": {"relationship": "linear", "use": 40, "low": 40, "high": 85},
    }
    planning = {"life_at_use": 500_000, "sigma": 0.6, "temperature": 0.65, "voltage": 2.0, "humidity": 0.03}
    tool_input = {"stresses": stresses, "planning_values": planning, "n_units": 300, "censoring_time": 3000}
    result = execute_tool_call("accelerated_life_test_plan", {**tool_input, "criterion": "d_optimal"})
    expected = accelerated_life_test_plan(stresses, planning, 300, 3000, criterion="d_optimal")
    assert result["plan"] == expected["plan"].to_dict("records")
    assert result["efficiency_lower_bound"] > 0.999


def test_a_plan_of_ones_own_is_evaluated() -> None:
    plan = [
        {"temperature": 80, "n_units": 40},
        {"temperature": 100, "n_units": 30},
        {"temperature": 120, "n_units": 30},
    ]
    tool_input = {"stresses": STRESSES, "planning_values": PLANNING, "censoring_time": 5000, "plan": plan}
    result = execute_tool_call("accelerated_life_test_plan", tool_input)
    expected = evaluate_life_test_plan(pd.DataFrame(plan), STRESSES, PLANNING, 5000)
    assert result["precision_factor"] == pytest.approx(expected["precision_factor"])
    assert [row["expected_failures"] for row in result["plan"]] == pytest.approx(
        expected["plan"]["expected_failures"].tolist()
    )


def test_the_plan_tool_needs_units_or_a_plan_and_at_most_four_stresses() -> None:
    tool_input = {"stresses": STRESSES, "planning_values": PLANNING, "censoring_time": 5000}
    assert "Give n_units" in execute_tool_call("accelerated_life_test_plan", tool_input)["error"]
    stresses = {f"s{i}": {"relationship": "linear", "use": 0, "low": 1, "high": 2} for i in range(5)}
    with pytest.raises(ToolInputInvalidError, match="at most 4"):
        execute_tool_call("accelerated_life_test_plan", {**tool_input, "n_units": 50, "stresses": stresses})
    wrong = {**tool_input, "n_units": 50, "planning_values": {"sigma": 0.5}}
    assert "error" in execute_tool_call("accelerated_life_test_plan", wrong)


def test_the_plan_tool_takes_four_stresses() -> None:
    stresses = {
        **STRESSES,
        "voltage": {"relationship": "inverse_power", "use": 10, "low": 10, "high": 20},
        "humidity": {"relationship": "linear", "use": 40, "low": 40, "high": 85},
        "vibration": {"relationship": "linear", "use": 1, "low": 1, "high": 5},
    }
    planning = {**PLANNING, "voltage": 2.0, "humidity": 0.03, "vibration": 0.2}
    tool_input = {"stresses": stresses, "planning_values": planning, "censoring_time": 3000, "n_units": 300}
    result = execute_tool_call("accelerated_life_test_plan", tool_input)
    assert sum(row["n_units"] for row in result["plan"]) == 300
    assert {"temperature", "voltage", "humidity", "vibration"} <= set(result["plan"][0])
    assert result["efficiency_lower_bound"] > 0.99


def test_the_fit_tool_gives_the_functions_fit() -> None:
    result = execute_tool_call("analyze_life_test", {"data": UNITS.to_dict("records"), "stresses": AT_USE})
    expected = analyze_life_test(UNITS, AT_USE)
    assert [row["coefficient"] for row in result["coefficients"]] == ["life_at_use", "temperature", "sigma"]
    assert [row["estimate"] for row in result["coefficients"]] == pytest.approx(
        expected["coefficients"]["estimate"].tolist()
    )
    assert result["quantile_at_use"]["estimate"] == pytest.approx(expected["quantile_at_use"]["estimate"])
    assert result["covariance"]["sigma"]["sigma"] == pytest.approx(expected["covariance"].loc["sigma", "sigma"])
    assert (result["n_units"], result["n_failures"]) == (12, 10)


def test_the_fit_tool_refuses_too_many_units_and_says_what_is_wrong() -> None:
    from process_improve.experiments._tools.life_test import MAX_TOOL_UNITS

    rows = UNITS.to_dict("records")
    too_many = rows * (MAX_TOOL_UNITS // len(rows) + 1)
    assert "at most" in execute_tool_call("analyze_life_test", {"data": too_many, "stresses": AT_USE})["error"]
    renamed = {"data": UNITS.rename(columns={"time": "hours"}).to_dict("records"), "stresses": AT_USE}
    assert "error" in execute_tool_call("analyze_life_test", renamed)
    assert "error" not in execute_tool_call("analyze_life_test", {**renamed, "time": "hours"})


def test_the_plan_tool_refuses_a_plan_too_large_or_too_imprecise_to_report() -> None:
    tool_input = {"stresses": STRESSES, "planning_values": PLANNING, "censoring_time": 5000}
    huge = [{"temperature": 90, "n_units": 1e19}, {"temperature": 120, "n_units": 1e19}]
    assert (
        "more than 100000 units"
        in execute_tool_call("accelerated_life_test_plan", {**tool_input, "plan": huge})["error"]
    )
    # Two levels a tenth of a volt apart, far from use: the interval's factor is beyond the largest float.
    close = {
        "stresses": {"voltage": {"relationship": "linear", "use": 0}},
        "planning_values": {"life_at_use": 1e6, "sigma": 1.0, "voltage": 0.01},
        "censoring_time": 1000,
        "plan": [{"voltage": 500, "n_units": 50}, {"voltage": 500.1, "n_units": 50}],
    }
    assert "largest number a float holds" in execute_tool_call("accelerated_life_test_plan", close)["error"]


def test_the_fit_tool_refuses_an_integer_too_large_for_a_float() -> None:
    rows = UNITS.to_dict("records")
    rows[0] = {**rows[0], "time": 10**400}
    result = execute_tool_call("analyze_life_test", {"data": rows, "stresses": AT_USE})
    assert "must be a positive number" in result["error"]


#: The activation energy known only to lie between 0.5 and 0.9 eV, and sigma between 0.4 and 0.7.
PRIOR = {
    "life_at_use": 200_000,
    "sigma": {"distribution": "uniform", "low": 0.4, "high": 0.7},
    "temperature": {"distribution": "uniform", "low": 0.5, "high": 0.9},
}


def test_the_plan_tool_takes_a_prior() -> None:
    tool_input = {"stresses": STRESSES, "planning_values": PRIOR, "n_units": 100, "censoring_time": 5000}
    result = execute_tool_call("accelerated_life_test_plan", tool_input)
    expected = accelerated_life_test_plan(STRESSES, PRIOR, n_units=100, censoring_time=5000)
    assert result["plan"] == expected["plan"].to_dict("records")
    assert result["quantile_standard_error"] == pytest.approx(expected["quantile_standard_error"])
    plan = [{"temperature": 80, "n_units": 50}, {"temperature": 120, "n_units": 50}]
    evaluated = execute_tool_call("accelerated_life_test_plan", {**tool_input, "plan": plan})
    by_points = execute_tool_call(
        "accelerated_life_test_plan", {**tool_input, "plan": plan, "planning_values": PLANNING}
    )
    expected = evaluate_life_test_plan(pd.DataFrame(plan), STRESSES, PRIOR, 5000)
    assert evaluated["precision_factor"] == pytest.approx(expected["precision_factor"])
    assert evaluated["precision_factor"] != pytest.approx(by_points["precision_factor"])


def test_the_plan_tool_chooses_with_a_prior_for_one_stress_only_and_checks_it() -> None:
    stresses = {**STRESSES, "voltage": {"relationship": "inverse_power", "use": 10, "low": 12, "high": 30}}
    planning = {**PRIOR, "voltage": 2.0}
    tool_input = {"stresses": stresses, "planning_values": planning, "censoring_time": 3000, "n_units": 300}
    assert "1 stress only" in execute_tool_call("accelerated_life_test_plan", tool_input)["error"]
    as_numbers = {**tool_input, "planning_values": {**PLANNING, "voltage": 2.0}}
    assert "error" not in execute_tool_call("accelerated_life_test_plan", as_numbers)
    plan = [{"temperature": t, "voltage": v, "n_units": 50} for t in (90, 120) for v in (12, 30)]
    assert "error" not in execute_tool_call("accelerated_life_test_plan", {**tool_input, "plan": plan})
    wrong = {**tool_input, "stresses": STRESSES, "planning_values": {**PRIOR, "sigma": {"distribution": "uniform"}}}
    assert "sigma" in execute_tool_call("accelerated_life_test_plan", wrong)["error"]
    negative = {**PRIOR, "sigma": {"distribution": "uniform", "low": -0.1, "high": 0.7}}
    refused = execute_tool_call("accelerated_life_test_plan", {**wrong, "planning_values": negative})
    assert "sigma goes down to -0.098" in refused["error"]
    assert "its low is not above 0" in refused["error"]
    too_wide = {**PRIOR, "temperature": {"distribution": "uniform", "low": -1e308, "high": 1e308}}
    refused = execute_tool_call("accelerated_life_test_plan", {**wrong, "planning_values": too_wide})
    assert "The prior of temperature gives values too large" in refused["error"]
