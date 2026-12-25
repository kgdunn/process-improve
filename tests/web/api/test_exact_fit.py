"""Results the model fits exactly: worked out from a formula, or every one the same (WEB1-11, #1975).

The residuals are then rounding, and so is any standard error, interval or test made from them: the page gives none,
and says why. A real error, however small, is still judged, whatever the units of the results.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import stats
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
    assert fit["notes"][-1].startswith(f"The noise is zero: {why}, so no standard error, interval or p-value")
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


THREE = {"name": "S", "type": "categorical", "levels": ["a", "b", "c"]}


def levels_of(api, factor: dict, levels: list, n: int) -> dict:
    """Return a study of one factor, each level run ``n`` times."""
    runs = [[level] for level in levels for _ in range(n)]
    return held_of(
        api.ok("api_make_design", {"design_type": "given", "factors": [factor], "response": "y", "runs": runs})
    )


def test_two_levels_whose_runs_agree_keep_the_tests_that_need_no_noise(api):
    """Four results of 5 and four of 9: 2 of the 70 ways to split them are as far apart, as scipy counts them too."""
    study = levels_of(api, FACTORS[0], [150, 200], 4)
    y = np.repeat([5.0, 9.0], 4)
    fit = api.ok("api_analyze_runs", {**study, "responses": y.tolist()})
    tests = {test["test"]: test["p_value"] for test in fit["comparison"]["difference"]["tests"]}
    far = lambda a, b: abs(np.mean(a) - np.mean(b))  # noqa: E731
    counted = stats.permutation_test((y[:4], y[4:]), far, alternative="greater", n_resamples=np.inf).pvalue
    assert tests == {"randomization": pytest.approx(2 / 70), "rank_sum": pytest.approx(2 / 70)}
    assert counted == pytest.approx(2 / 70)
    assert fit["findings"][0] == {"kind": "exact", "alike": False, "tested": True, "terms": [], "picture": None}
    assert all(level["ci_low"] is level["ci_high"] is None for level in fit["comparison"]["levels"])


def test_three_levels_whose_runs_agree_keep_the_test_of_their_ranks(api):
    fit = api.ok(
        "api_analyze_runs", {**levels_of(api, THREE, ["a", "b", "c"], 3), "responses": [1, 1, 1, 2, 2, 2, 3, 3, 3]}
    )
    several = fit["comparison"]["several"]
    assert (several["test"], several["pairs"], several["versus"]) == (None, [], [])
    (ranks,) = several["checks"]
    assert ranks["p_value"] == pytest.approx(stats.kruskal([1] * 3, [2] * 3, [3] * 3).pvalue)
    assert fit["findings"][0]["tested"] is True
    assert all(row["F"] is None and row["p_value"] is None for row in fit["anova"]), (
        "the levels' row is worked out apart"
    )
    assert {row["source"]: row["sum_sq"] for row in fit["anova"]} == {"S": pytest.approx(6), "Residual": 0}


@pytest.mark.parametrize(
    ("factor", "levels"), [(FACTORS[0], [150, 200]), (THREE, ["a", "b", "c"])], ids=["two", "three"]
)
def test_levels_that_are_all_alike_have_no_difference_to_test(api, factor, levels):
    """Alike at two levels, the t-test divided by zero; at three, the levels "differed" with a p-value of 0."""
    study = levels_of(api, factor, levels, 3)
    fit = api.ok("api_analyze_runs", {**study, "responses": [5.0] * len(study["rows"])})
    assert fit["comparison"]["difference"] is fit["comparison"]["several"] is None
    assert fit["findings"][0]["tested"] is False


@pytest.mark.parametrize(("moved", "p"), [(2.0, 2 / 64), (0.0, None)], ids=["alike", "none"])
def test_pairs_that_all_differ_alike_keep_the_tests_of_their_signs(api, moved, p):
    """Six pairs, each 2 higher at the high level: both patterns of all one sign, of 64."""
    asked = {
        "design_type": "given",
        "factors": [FACTORS[0]],
        "response": "y",
        "blocks": [i // 2 + 1 for i in range(12)],
    }
    study = held_of(api.ok("api_make_design", {**asked, "runs": [[150], [200]] * 6}))
    y = [v for low in (5.0, 6.0, 9.0, 4.0, 7.0, 3.0) for v in (low, low + moved)]
    fit = api.ok("api_analyze_runs", {**study, "responses": y})
    difference = fit["comparison"]["difference"]
    if p is None:
        assert difference is None
    else:
        assert {t["test"]: t["p_value"] for t in difference["tests"]} == {
            "sign_flip": pytest.approx(p),
            "signed_rank": pytest.approx(p),
        }
    assert fit["notes"][-1].startswith("The noise is zero")


def test_the_sums_of_squares_are_not_made_of_rounding(api, cube):
    fit = api.ok("api_analyze_runs", {**cube, "responses": results_of(cube, "a formula")})
    sums = {row["source"]: row["sum_sq"] for row in fit["anova"]}
    assert sums == {
        "T": pytest.approx(128),
        "P": pytest.approx(72),
        **dict.fromkeys(("F", "T·P", "T·F", "P·F", "Residual"), 0),
    }
    assert fit["lack_of_fit"]["ss_lack_of_fit"] == 0


def test_lenth_s_margins_are_not_made_of_rounding(api):
    """Seven factors in eight runs: five effects are zero, and the margins are worked out from their half."""
    asked = {"design_type": "fractional_factorial", "factors": factors_named(*"ABCDEFG"), "resolution": 3}
    study = held_of(api.ok("api_make_design", {**asked, "n_center_points": 0, "response": "y"}))
    x = coded(run_sheet(study), study["spec"]["factors"])
    fit = api.ok("api_analyze_runs", {**study, "responses": (60.1 + 4.3 * x["A"] - 3.7 * x["B"]).tolist()})
    assert fit["lenth"] is None
    assert "Lenth's method finds no noise to judge the others by" in fit["notes"][-1]
    assert [finding["kind"] for finding in fit["findings"]] == ["saturated"]


# --------------------------------------------------------------------------- what to run next
@pytest.mark.parametrize("kind", ["a formula", "all alike"])
def test_the_next_step_is_not_judged_by_rounding(api, cube, kind):
    """It quoted a noise of 1.023e-13, and called for every run again where no effect "stands out" from it."""
    reply = api.reply("api_next_runs", {**cube, "responses": results_of(cube, kind)})
    assert reply["warnings"] == [], "numpy's All-NaN slice"
    found = reply["result"]
    assert found["recommendation"] is None
    why = {
        "a formula": "A model of these runs fits every result exactly, with the terms T, P, F, T·P, T·F and P·F",
        "all alike": "Every result is the same",
    }
    assert found["waiting"].startswith(f"{why[kind]}, so these runs leave no noise to judge by, ")
    assert "Make some of the runs again" in found["waiting"]


def in_two(api, **more: object) -> dict:
    """Return a 2^3 with the options given, a yield to make as large as it can be."""
    asked = {"design_type": "full_factorial", "factors": FACTORS, "response": "y", **more}
    return held_of(api.ok("api_make_design", {**asked, "response_info": {"goal": "maximize"}}))


@pytest.mark.parametrize("effects", [(4, -3, 2), (4, 0, 2)], ids=["T, P and T P", "T and T P"])
@pytest.mark.parametrize(
    "more",
    [{"n_center_points": 0}, {"n_center_points": 2, "n_blocks": 2}, {"n_center_points": 0, "n_blocks": 2}],
    ids=["one block", "two blocks", "two blocks, saturated"],
)
def test_the_next_step_asks_each_model_whose_noise_it_speaks_of(api, more, effects):
    """It judged the terms by a main effects model, whose residual is large, and took an interval from an exact fit.

    "The mean of 3 runs there should fall between 65 and 65", it said, where Learn said that there is no noise.
    """
    study = in_two(api, **more)
    x = coded(run_sheet(study), FACTORS)
    y = 60 + effects[0] * x["T"] + effects[1] * x["P"] + effects[2] * x["T"] * x["P"]
    sent = {**study, "responses": y.tolist()}
    found = api.ok("api_next_runs", sent)
    assert found["recommendation"] is None
    assert "so these runs leave no noise to judge by" in found["waiting"]
    learn = api.ok("api_analyze_runs", sent)
    assert all(c["p_value"] is None for c in learn["coefficients"]), "and Learn says so too"


def test_the_next_step_asks_the_model_it_kept_where_learn_shows_a_smaller_one(api):
    """Main effects chosen in Learn leave a residual, the interaction; the model Next keeps fits every result."""
    study = in_two(api, n_center_points=0)
    x = coded(run_sheet(study), FACTORS)
    y = (60 + 4 * x["T"] - 3 * x["P"] + 2 * x["T"] * x["P"]).tolist()
    found = api.ok("api_next_runs", {**study, "responses": y, "model": "main_effects"})
    assert found["recommendation"] is None
    said = "A model of these runs fits every result exactly, with the terms T, P and T·P, so these runs leave no noise"
    assert found["waiting"].startswith(said), "not the main effects, whose residual Learn shows beside it"


def test_a_noise_of_zero_that_no_model_shown_leaves_names_no_model(api, bootstrap):
    """The noise a step speaks of can be of repeated runs that agree, or of effects that are zero."""
    study = in_two(api, n_center_points=0)
    noise = np.random.default_rng(3).normal(0, 0.3, 8)
    design = run_sheet(study).assign(y=plane(study) + noise)
    found = {"model": {"terms": ["T", "P"]}, "evidence": {"noise_sd": 1e-15}}
    said = bootstrap._noise_asked(found, design, study["spec"], "main_effects")
    assert said.startswith("The noise these results are judged by comes out as zero, so these runs leave no noise")
    assert bootstrap._noise_asked({**found, "evidence": {"noise_sd": 0.3}}, design, study["spec"], "main_effects")


def test_the_next_step_is_judged_by_a_small_real_noise(api, cube):
    noise = np.random.default_rng(2).normal(0, 14e-6, len(cube["rows"]))
    found = api.ok("api_next_runs", {**cube, "responses": (plane(cube) + noise).tolist()})
    assert found["waiting"] is None
    assert "the noise's standard deviation is" in " ".join(found["recommendation"]["reasons"])


def test_repeated_readings_that_agree_have_no_spread(api):
    """Three readings of 0.1 have a standard deviation of 1.7e-17 as numpy sums them."""
    asked = {"design_type": "full_factorial", "factors": FACTORS[:2], "n_replicates": 3, "n_center_points": 0}
    study = held_of(api.ok("api_make_design", {**asked, "response": "y"}))
    fit = api.ok("api_analyze_runs", {**study, "responses": [0.1] * 12})
    assert {(s["std_dev"], s["ln_std_dev"]) for s in fit["spread"]["settings"]} == {(0.0, None)}


def test_a_count_fitted_exactly_is_not_said_to_have_no_noise(api):
    """A Poisson model's spread is known from its mean, so its tests stand whatever the residuals of a straight line."""
    asked = {"design_type": "full_factorial", "factors": factors_named("A", "B"), "n_center_points": 3, "response": "y"}
    study = held_of(api.ok("api_make_design", {**asked, "response_info": {"kind": "count"}}))
    x = coded(run_sheet(study), study["spec"]["factors"])
    fit = api.ok("api_analyze_runs", {**study, "responses": (20 + 4 * x["A"]).tolist()})
    assert not any("The noise is zero" in note for note in fit["notes"])


def whole_plots(api) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return a study whose first factor is set once a whole plot, its runs coded, and each run's plot."""
    asked = {"design_type": "d_optimal", "factors": factors_named("A", "B", "C"), "hard_to_change": ["A"]}
    study = held_of(api.ok("api_make_design", {**asked, "model_type": "main_effects", "budget": 16, "response": "y"}))
    sheet = run_sheet(study)
    return study, coded(sheet, study["spec"]["factors"]).to_numpy(), sheet["Whole plot"].astype(int).to_numpy()


def test_whole_plots_are_not_judged_by_rounding(api):
    study, x, _ = whole_plots(api)
    fit = api.ok("api_analyze_runs", {**study, "responses": (20 + 4 * x[:, 0] - x[:, 1]).tolist()})
    assert all(c[key] is None for c in fit["coefficients"] for key in JUDGED)
    assert "split_plot" not in fit


def test_runs_that_agree_inside_each_whole_plot_leave_no_noise_for_the_terms_judged_by_them(api):
    """The plots differ, so A has a standard error; inside one the model is exact, where REML gave a spread of 5e-05."""
    study, x, plot = whole_plots(api)
    y = 20 + 4 * x[:, 0] - x[:, 1] + np.random.default_rng(1).normal(0, 1, 99)[plot]
    fit = api.ok("api_analyze_runs", {**study, "responses": y.tolist()})
    by = {c["term"]: c for c in fit["coefficients"]}
    assert by["A"]["std_error"] > 0.1
    assert all(by[term][key] is None for term in "BC" for key in JUDGED)
    tests = {test["source"]: test["p_value"] for test in fit["split_plot"]["tests"]}
    assert tests == {"A": pytest.approx(by["A"]["p_value"], rel=1e-3), "B": None, "C": None}
    assert fit["split_plot"]["sd_run"] == 0
