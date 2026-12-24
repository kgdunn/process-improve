"""Results the model fits exactly: worked out from a formula, or every one the same (WEB1-11, #1975).

The residuals are then rounding, and so is any standard error, interval or test made from them: the page gives none,
and says why. A real error, however small, is still judged, whatever the units of the results.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from statsmodels.formula import api as smf

from tests.web._support import FACTORS, coded, factors_named, held_of, run_sheet

#: What a coefficient has once there is noise to judge it by.
JUDGED = ("std_error", "t_value", "p_value", "ci_low", "ci_high")


@pytest.fixture(scope="module")
def cube(api) -> dict:
    """Return a 2^3 with 3 center runs, a yield to make as large as it can be."""
    asked = {"design_type": "full_factorial", "factors": FACTORS, "n_center_points": 3, "response": "y"}
    return held_of(api.ok("api_make_design", {**asked, "response_info": {"goal": "maximize"}}))


def plane(study: dict) -> np.ndarray:
    """Return y = 60 + 4 T - 3 P at a study's runs, in coded units."""
    x = coded(run_sheet(study), study["spec"]["factors"])
    return (60 + 4 * x["T"] - 3 * x["P"]).to_numpy()


def results_of(study: dict, kind: str) -> list[float]:
    """Return the results of one kind of study with no noise."""
    return plane(study).tolist() if kind == "a formula" else [50.0] * len(study["rows"])


@pytest.mark.parametrize("size", [1e-6, 1, 1e6])
@pytest.mark.parametrize("kind", ["a formula", "all alike"])
def test_an_exact_fit_gives_nothing_made_of_rounding_and_says_why(api, cube, kind, size):
    sent = {**cube, "responses": [size * y for y in results_of(cube, kind)]}
    fit = api.ok("api_analyze_runs", sent)
    assert all(c[key] is None for c in fit["coefficients"] for key in JUDGED)
    assert all(row["F"] is None and row["p_value"] is None for row in fit["anova"])
    assert fit["summary"]["mse_residual"] is fit["summary"]["std_dev_residual"] is None
    assert fit["summary"]["df_residual"] == 4
    assert fit["lack_of_fit"]["p_value"] is None
    assert "The pure error is zero" in fit["lack_of_fit"]["note"]
    assert {(d["residual"], d["studentized"], d["cooks"], d["unusual"]) for d in fit["diagnostics"]} == {
        (0, None, None, False)
    }
    why = "the model fits every result exactly" if kind == "a formula" else "every result is the same"
    assert fit["notes"][-1].startswith(f"The noise is zero: {why}, so no standard error, interval or test")
    kinds = [finding["kind"] for finding in fit["findings"]]
    assert kinds == ["exact", "fit"], "no effect is called real, or none of them, and no run unusual"
    explained = fit["findings"][1]["explained"]
    assert explained == (pytest.approx(1) if kind == "a formula" else None), "0 of nothing is no fraction"


def test_the_coefficients_and_the_prediction_are_those_of_the_formula(api, cube):
    sent = {**cube, "responses": results_of(cube, "a formula")}
    found = {c["term"]: c["coefficient"] for c in api.ok("api_analyze_runs", sent)["coefficients"]}
    assert [found[t] for t in ("Intercept", "T", "P", "F", "T:P")] == pytest.approx([60, 4, -3, 0, 0], abs=1e-9)
    best = api.ok("api_best_settings", sent)
    assert best["predicted"] == pytest.approx(67)
    assert best["confidence"] is best["prediction"] is None
    fits = api.ok("api_predictors", sent)["responses"][0]
    assert fits["mse"] is fits["t"] is fits["run_quantiles"] is None
    window = api.ok("api_specification", {**sent, "windows": {"y": [62, None]}, "at": {"T": 175, "P": 2, "F": 15}})
    assert window["likely"] is None, "no chance is given of a new run"
    drawn = set(api.ok("api_plots", sent)["figures"])
    assert not drawn & {"residuals", "normal_probability", "residuals_order"}, "no chart of rounding"
    assert "contour" in drawn


@pytest.mark.parametrize("size", [1e-6, 1, 1e6])
@pytest.mark.parametrize("error", [1e-6, 0.01], ids=["a millionth of the range", "a hundredth of it"])
def test_a_small_real_error_is_judged_in_any_units(api, cube, size, error):
    """The results range over 14: an error of a millionth of it is no rounding, and statsmodels says how large it is."""
    noise = np.random.default_rng(2).normal(0, error * 14, len(cube["rows"]))
    y = size * (plane(cube) + noise)
    fit = api.ok("api_analyze_runs", {**cube, "responses": y.tolist()})
    x = coded(run_sheet(cube), FACTORS).assign(y=y)
    own = smf.ols("y ~ (T + P + F) ** 2", x).fit()
    for c in fit["coefficients"]:
        assert c["std_error"] == pytest.approx(own.bse[c["term"]], rel=1e-5)
        assert c["p_value"] == pytest.approx(own.pvalues[c["term"]], rel=1e-3, abs=1e-12)
    assert 0.3 < fit["summary"]["std_dev_residual"] / (size * error * 14) < 3
    assert not any("The noise is zero" in note for note in fit["notes"])
    assert "exact" not in [finding["kind"] for finding in fit["findings"]]


def test_a_mixture_worked_out_from_its_model_has_no_noise_either(api):
    asked = {
        "design_type": "simplex_lattice",
        "lattice_degree": 2,
        "n_replicates": 2,
        "mixture_model": "scheffe_linear",
    }
    study = held_of(api.ok("api_make_design", {**asked, "factors": [{"name": n} for n in "ABC"], "response": "y"}))
    sheet = run_sheet(study)
    sent = {
        **study,
        "responses": (10 * sheet["A"] + 20 * sheet["B"] + 5 * sheet["C"]).tolist(),
        "model": "scheffe_linear",
    }
    fit = api.ok("api_analyze_runs", sent)
    assert all(c[key] is None for c in fit["coefficients"] for key in JUDGED)
    assert fit["notes"][-1].startswith("The noise is zero")
    assert "residuals" not in api.ok("api_plots", sent)["figures"]


def test_a_mixture_with_a_process_variable_too(api):
    factors: list[dict[str, Any]] = [{"name": n} for n in "ABC"]
    factors.append({"name": "Temp", "low": 60, "high": 80, "process": True})
    study = held_of(api.ok("api_make_design", {"design_type": "mixture_process", "factors": factors, "budget": 20}))
    sheet = run_sheet(study)
    y = (10 * sheet["A"] + 20 * sheet["B"] + 5 * sheet["C"]).tolist()
    fit = api.ok("api_analyze_runs", {**study, "responses": y})
    assert all(c[key] is None for c in fit["coefficients"] for key in JUDGED)
    assert fit["notes"][-1].startswith("The noise is zero")


@pytest.mark.parametrize(
    ("factor", "levels", "results"),
    [
        (FACTORS[0], [150, 200], [5.0, 9.0]),
        (FACTORS[0], [150, 200], [5.0, 5.0]),
        ({"name": "S", "type": "categorical", "levels": ["a", "b", "c"]}, ["a", "b", "c"], [1.0, 2.0, 3.0]),
        ({"name": "S", "type": "categorical", "levels": ["a", "b", "c"]}, ["a", "b", "c"], [4.0, 4.0, 4.0]),
    ],
    ids=["two levels", "two levels alike", "three levels", "three levels alike"],
)
def test_levels_whose_runs_agree_exactly_are_not_tested(api, factor, levels, results):
    """Alike at two levels, the t-test divided by zero; at three, the levels "differed" with a p-value of 0."""
    asked = {"design_type": "given", "factors": [factor], "response": "y", "runs": [[v] for v in levels for _ in "123"]}
    study = held_of(api.ok("api_make_design", asked))
    compared = api.ok("api_analyze_runs", {**study, "responses": np.repeat(results, 3).tolist()})["comparison"]
    assert compared["difference"] is compared["several"] is None
    assert [level["mean"] for level in compared["levels"]] == results
    assert all(level["ci_low"] is level["ci_high"] is None for level in compared["levels"])


def test_pairs_that_all_differ_alike_are_not_tested(api):
    asked = {"design_type": "given", "factors": [FACTORS[0]], "response": "y", "blocks": [1, 1, 2, 2, 3, 3]}
    study = held_of(api.ok("api_make_design", {**asked, "runs": [[150], [200]] * 3}))
    fit = api.ok("api_analyze_runs", {**study, "responses": [5.0, 7.0, 6.0, 8.0, 9.0, 11.0]})
    assert fit["comparison"]["difference"] is None
    assert fit["lone_blocks"] is None
    assert fit["notes"][-1].startswith("The noise is zero")


def test_a_count_fitted_exactly_is_not_said_to_have_no_noise(api):
    """A Poisson model's spread is known from its mean, so its tests stand whatever the residuals of a straight line."""
    asked = {"design_type": "full_factorial", "factors": factors_named("A", "B"), "n_center_points": 3, "response": "y"}
    study = held_of(api.ok("api_make_design", {**asked, "response_info": {"kind": "count"}}))
    x = coded(run_sheet(study), study["spec"]["factors"])
    fit = api.ok("api_analyze_runs", {**study, "responses": (20 + 4 * x["A"]).tolist()})
    assert not any("The noise is zero" in note for note in fit["notes"])


def test_whole_plots_are_not_judged_by_rounding(api):
    asked = {"design_type": "full_factorial", "factors": factors_named("A", "B", "C"), "n_center_points": 0}
    asked |= {"hard_to_change": ["A"], "n_replicates": 2, "response": "y"}
    study = held_of(api.ok("api_make_design", asked))
    x = coded(run_sheet(study), study["spec"]["factors"])
    fit = api.ok("api_analyze_runs", {**study, "responses": (20 + 4 * x["A"] - x["B"]).tolist()})
    assert all(c[key] is None for c in fit["coefficients"] for key in JUDGED)
    assert "split_plot" not in fit
