"""What a fit says where a run, or every run, is fitted exactly: nothing made of rounding (EX5-08 and INF-03).

A residual that is zero by the design or by the results comes out as a rounding error, 1e-15 say. A ratio of
two of them, and a standard error or a likelihood made from them, is a number that changes with the machine.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest
from statsmodels.formula import api as smf

from process_improve.experiments.analysis import analyze_experiment
from process_improve.tool_spec import execute_tool_call

SQUARE = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=2)), columns=["A", "B"])
CUBE = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
#: A 2^3 with three center runs, whose results are 60 + 4 A - 3 B.
PLANE = pd.concat([CUBE, pd.DataFrame(0.0, index=range(3), columns=list("ABC"))], ignore_index=True)
PLANE["y"] = 60 + 4 * PLANE["A"] - 3 * PLANE["B"]
CRITERIA = ("log_likelihood", "aic", "aicc", "bic", "aic_step")
JUDGED = ("std_error", "t_value", "p_value", "ci_low", "ci_high")


@pytest.fixture(scope="module")
def one_center() -> pd.DataFrame:
    """Return a duplicated 2^2 with one center run, which alone estimates a square."""
    runs = pd.concat([SQUARE, SQUARE, pd.DataFrame({"A": [0.0], "B": [0.0]})], ignore_index=True)
    return runs.assign(y=np.random.default_rng(3).normal(10, 1, 9)).set_axis([*range(20, 28), 40])


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_a_run_that_alone_estimates_a_term_has_no_studentized_residual_and_a_note(one_center, unit):
    """Its Cook's distance was 3.6 on one machine: one rounding error over another."""
    runs = one_center.assign(y=one_center["y"] * unit)
    model = "y ~ A + B + I(A**2)"
    found = analyze_experiment(runs, response_column="y", model=model, analysis_type="residual_diagnostics")
    checks = found["residual_diagnostics"]
    for key in ("cooks_distance", "studentized_residuals", "externally_studentized_residuals"):
        assert np.isnan(checks[key]).tolist() == [False] * 8 + [True]
    assert checks["leverage"][-1] == pytest.approx(1.0)
    assert "The model fits the runs labelled [40] exactly whatever their response" in checks["note"]
    # The other runs are judged as the fit without that run and its square judges them.
    own = smf.ols("y ~ A + B", runs.iloc[:8]).fit().get_influence()
    assert checks["studentized_residuals"][:8] == pytest.approx(own.resid_studentized_internal, rel=1e-6)


def test_no_note_of_leverage_where_no_run_has_it(one_center):
    found = analyze_experiment(
        one_center, response_column="y", model="y ~ A + B", analysis_type="residual_diagnostics"
    )["residual_diagnostics"]
    assert "whatever their response" not in found.get("note", "")


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_a_saturated_model_has_no_likelihood_to_compare_models_by(unit):
    """The likelihood has no bound at a residual variance of zero: the AIC was -2747, from a residual of 0."""
    runs = SQUARE.assign(y=unit * np.array([28.0, 18.0, 36.0, 31.0]))
    summary = analyze_experiment(runs, response_column="y", model="interactions")["model_summary"]
    assert [summary[key] for key in CRITERIA] == [None] * 5
    smaller = analyze_experiment(runs, response_column="y", model="main_effects")["model_summary"]
    own = smf.ols("y ~ A + B", runs).fit()
    assert smaller["log_likelihood"] == pytest.approx(own.llf)
    assert smaller["aic_step"] == pytest.approx(4 * np.log(own.ssr / 4) + 2 * 3)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("results", ["a formula", "all alike"])
def test_results_that_a_model_fits_exactly_have_no_test_made_of_rounding(results, unit):
    """C and A:B, which are not in the formula, had p-values of 0.69 and 0.88."""
    runs = PLANE.assign(y=unit * (PLANE["y"] if results == "a formula" else 50.0))
    analyses = ["coefficients", "anova", "significance", "effects", "confidence_intervals"]
    found = analyze_experiment(runs, response_column="y", model="interactions", analysis_type=analyses)
    assert found["model_summary"]["df_residual"] == 4
    assert [found["model_summary"][key] for key in CRITERIA] == [None] * 5
    assert all(np.isnan(row[key]) for row in found["coefficients"] for key in JUDGED)
    assert all(np.isnan(row["ci_low"]) for row in found["confidence_intervals"])
    assert {row[key] for row in found["anova_table"] for key in ("F", "p_value")} == {None}
    assert (found["significant_terms"], found["not_significant_terms"]) == ([], [])
    assert "effect_std_errors" not in found
    for note in (found["model_summary"]["model_note"], found["anova_note"], found["significance_note"]):
        assert "The model fits every run exactly" in note
    if results == "a formula":
        assert [row["coefficient"] / unit for row in found["coefficients"][:3]] == pytest.approx([60, 4, -3])


def test_confirmation_runs_of_a_model_without_an_error_get_no_verdict():
    """The interval was 1e-13 wide, and no run was in it."""
    found = analyze_experiment(
        PLANE, response_column="y", model="main_effects", analysis_type=["confirmation_test", "prediction"],
        new_points=pd.DataFrame({"A": [1.0], "B": [1.0], "C": [0.0]}), observed_at_new=[61.2],
    )  # fmt: skip
    assert found["confirmation_test"]["confirmed"] is None
    assert found["predictions"][0]["predicted"] == pytest.approx(61.0)


def test_an_error_given_from_elsewhere_still_judges_an_exact_fit():
    """With sigma known the tests stand: sigma over the root of the runs' sum of squares, 8."""
    found = analyze_experiment(
        PLANE, response_column="y", model="main_effects", analysis_type="coefficients", sigma=2.0
    )
    assert [row["std_error"] for row in found["coefficients"]] == pytest.approx(
        [2 / np.sqrt(11), *[2 / np.sqrt(8)] * 3]
    )
    assert "fits every run exactly" not in found["model_summary"].get("model_note", "")


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_a_small_error_is_still_an_error(unit):
    """A millionth of the range of the results is no rounding: statsmodels' own numbers."""
    y = unit * (PLANE["y"] + np.random.default_rng(1).normal(0, 1.4e-5, 11))
    found = analyze_experiment(
        PLANE.assign(y=y), response_column="y", model="main_effects", analysis_type="coefficients"
    )
    own = smf.ols("y ~ A + B + C", PLANE.assign(y=y)).fit()
    assert [row["std_error"] for row in found["coefficients"]] == pytest.approx(own.bse.tolist(), rel=1e-6)
    assert found["model_summary"]["aic"] == pytest.approx(-2 * own.llf + 2 * 5)


def test_a_mixture_worked_out_from_its_model_is_not_tested_either():
    blends = pd.DataFrame(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], [1 / 3] * 3], columns=list("PQR")
    )
    runs = blends.assign(y=10 * blends["P"] + 20 * blends["Q"] + 5 * blends["R"])
    found = analyze_experiment(
        runs, response_column="y", model="scheffe_linear", analysis_type=["anova", "coefficients"]
    )
    assert {row["p_value"] for row in found["anova_table"]} == {None}
    assert all(np.isnan(row["p_value"]) for row in found["coefficients"])


def test_the_tool_passes_an_exact_fit_on_as_json():
    found = execute_tool_call(
        "analyze_experiment",
        {"design_matrix": PLANE.to_dict("records"), "response_column": "y", "model": "interactions",
         "analysis_type": ["coefficients", "anova", "residual_diagnostics"]},
    )  # fmt: skip
    assert found["coefficients"][1]["p_value"] is None
    json.dumps(found, allow_nan=False)
