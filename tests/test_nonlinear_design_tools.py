"""The agent tools of nonlinear models: ``nonlinear_design`` and ``fit_nonlinear`` (#1555)."""

from __future__ import annotations

import pandas as pd
import pytest

from process_improve.experiments import Factor, fit_nonlinear, nonlinear_design
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import discover_tools, execute_tool_call, get_tool_specs

MODEL = "v_max * substrate / (k_m + substrate)"
FACTORS = [{"name": "substrate", "low": 0, "high": 10}]
RUNS = pd.DataFrame({"substrate": [1.0, 1.0, 10.0, 10.0, 2.5], "rate": [0.65, 0.62, 1.78, 1.82, 1.11]})
FIT = {"model": MODEL, "factors": FACTORS, "runs": RUNS.to_dict("records"), "response_column": "rate"}
START = {"v_max": 2.0, "k_m": 1.5}


@pytest.fixture(scope="module", autouse=True)
def _tools() -> None:
    discover_tools()


def test_both_tools_are_registered_and_refuse_unknown_keys() -> None:
    specs = {spec["name"]: spec for spec in get_tool_specs(["nonlinear_design", "fit_nonlinear"])}
    assert set(specs) == {"nonlinear_design", "fit_nonlinear"}
    assert all(spec["input_schema"]["additionalProperties"] is False for spec in specs.values())


def test_the_design_tool_gives_the_functions_design() -> None:
    """Locally D-optimal Michaelis-Menten runs: at the top concentration and at k_m * high / (2 k_m + high)."""
    result = execute_tool_call(
        "nonlinear_design", {"model": MODEL, "factors": FACTORS, "parameter_priors": START, "n_runs": 4}
    )
    expected = nonlinear_design(MODEL, [Factor(**FACTORS[0])], START, n_runs=4, random_state=42)
    assert result["support_points"] == expected["support_points"].to_dict("records")
    assert [row["substrate"] for row in result["support_points"]] == pytest.approx([1.5 * 10 / 13, 10.0], abs=1e-3)
    assert result["design"] == expected["design"].to_dict("records")
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0)


def test_the_fit_and_then_the_runs_to_add() -> None:
    fit = execute_tool_call("fit_nonlinear", {**FIT, "start": START})
    expected = fit_nonlinear(MODEL, [Factor(**FACTORS[0])], RUNS, "rate", START)
    assert fit["estimates"] == pytest.approx(expected["estimates"].to_dict())
    assert fit["estimates"] == pytest.approx({"v_max": 2.263, "k_m": 2.577}, abs=1e-3)
    assert fit["standard_errors"] == pytest.approx(expected["standard_errors"].to_dict())
    assert fit["covariance"]["k_m"]["v_max"] == pytest.approx(expected["covariance"].loc["v_max", "k_m"])
    assert fit["fitted"] == pytest.approx(expected["fitted"].tolist())
    assert len(fit["parameter_values"]) == 256

    tool_input = {"model": MODEL, "factors": FACTORS, "parameter_values": fit["parameter_values"], "n_runs": 3}
    added = execute_tool_call("nonlinear_design", {**tool_input, "fixed_runs": FIT["runs"]})
    values = pd.DataFrame(fit["parameter_values"])
    direct = nonlinear_design(MODEL, [Factor(**FACTORS[0])], values, 3, fixed_runs=RUNS, random_state=42)
    assert added["support_points"] == direct["support_points"].to_dict("records")
    assert added["expected_log_determinant"] == pytest.approx(direct["expected_log_determinant"])


def test_the_design_tool_keeps_to_the_constraints() -> None:
    tool_input = {"model": MODEL, "factors": FACTORS, "parameter_priors": START, "n_runs": 4}
    result = execute_tool_call("nonlinear_design", tool_input | {"constraints": ["substrate <= 5"]})
    expected = nonlinear_design(
        MODEL, [Factor(**FACTORS[0])], START, 4, random_state=42, constraints=["substrate <= 5"]
    )
    assert result["support_points"] == expected["support_points"].to_dict("records")
    assert max(row["substrate"] for row in result["design"]) == pytest.approx(5.0)


def test_the_design_tool_takes_a_categorical_factor() -> None:
    model = "exp(-(rate_a * (catalyst == 'A') + rate_b * (catalyst == 'B')) * time)"
    factors = [
        {"name": "time", "low": 0, "high": 40},
        {"name": "catalyst", "type": "categorical", "levels": ["A", "B"]},
    ]
    rates = {"rate_a": 0.25, "rate_b": 0.1}
    made = [{"time": 4.0, "catalyst": "A"}]
    tool_input = {"model": model, "factors": factors, "parameter_priors": rates, "n_runs": 3, "fixed_runs": made}

    result = execute_tool_call("nonlinear_design", tool_input)

    expected = nonlinear_design(
        model, [Factor(**f) for f in factors], rates, 3, fixed_runs=pd.DataFrame(made), random_state=42
    )
    assert result["support_points"] == expected["support_points"].to_dict("records")
    assert {row["catalyst"] for row in result["design"]} == {"A", "B"}


def test_the_design_tool_adds_the_prior_information() -> None:
    prior = {
        "v_max": {"distribution": "normal", "mean": 2.0, "sd": 0.2},
        "k_m": {"distribution": "normal", "mean": 1.5, "sd": 0.3},
    }
    tool_input = {"model": MODEL, "factors": FACTORS, "parameter_priors": prior, "n_runs": 1}
    result = execute_tool_call("nonlinear_design", tool_input | {"prior_information": True, "sigma": 0.5})
    expected = nonlinear_design(
        MODEL, [Factor(**FACTORS[0])], prior, 1, random_state=42, prior_information=True, sigma=0.5
    )
    assert result["support_points"] == expected["support_points"].to_dict("records")
    assert "needs sigma" in execute_tool_call("nonlinear_design", tool_input | {"prior_information": True})["error"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sigma": 0}, "greater than 0"),
        ({"sigma": float("inf")}, "finite number"),
        ({"parameter_values": [START]}, "not both"),
        ({"constraints": [f"substrate <= {i}" for i in range(11)]}, "at most 10 items"),
        ({"constraints": [""]}, "at least 1 character"),
        ({"parameter_priors": None}, "not neither"),
        ({"factors": [{"name": f"x{i}", "low": 0, "high": 1} for i in range(4)]}, "at most 3"),
        ({"n_runs": 31}, "less than or equal to 30"),
        ({"n_runs": 30, "factors": [*FACTORS, {"name": "pH", "low": 6, "high": 8}]}, r"30 x 2\^2 x 2 = 240"),
        ({"parameter_priors": {"v_max": 2.0, "k_m": {"distribution": "gamma", "mean": 1.0}}}, "distribution"),
        ({"parameter_priors": None, "parameter_values": [{f"p{i}": 1.0 for i in range(9)}]}, "at most 8 parameters"),
        ({"random_state": -1}, "greater than or equal to 0"),
        (
            {"factors": [*FACTORS, {"name": "line", "type": "categorical", "levels": list(range(21))}]},
            "Factor 'line' has 21 levels; a tool call takes at most 20",
        ),
    ],
)
def test_the_design_tool_refuses_an_input_outside_its_contract(change, message) -> None:
    tool_input = {"model": MODEL, "factors": FACTORS, "parameter_priors": START, "n_runs": 4} | change
    with pytest.raises(ToolInputInvalidError, match=message):
        execute_tool_call("nonlinear_design", tool_input)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"model": "v_max * substrate / (k_m + temperature)"}, "temperature"),
        ({"parameter_priors": {"v_max": 2.0, "k_m": {"distribution": "normal", "mean": 1.5}}}, "prior of 'k_m'"),
        ({"fixed_runs": [{"rate": 1.0}]}, "no column for 'substrate'"),
        ({"factors": [{"name": "substrate", "low": 0, "high": 10, "min_when_used": 5}]}, "min_when_used"),
        ({"constraints": ["substrate <= -1"]}, "too few to place runs in"),
        ({"constraints": ["__import__('os') <= 1"]}, "Unsupported syntax"),
    ],
)
def test_the_design_tool_says_what_the_function_refuses(change, message) -> None:
    tool_input = {"model": MODEL, "factors": FACTORS, "parameter_priors": START, "n_runs": 4} | change
    assert message in execute_tool_call("nonlinear_design", tool_input)["error"]


def test_the_fit_tool_says_what_is_wrong_with_the_runs() -> None:
    assert (
        "no column 'yield'"
        in execute_tool_call("fit_nonlinear", {**FIT, "start": START, "response_column": "yield"})["error"]
    )
    huge = [{**FIT["runs"][0], "substrate": 10**400}, *FIT["runs"][1:]]
    assert "too large" in execute_tool_call("fit_nonlinear", {**FIT, "runs": huge, "start": START})["error"]
