"""Sentences of the page, each read against runs for which its wording could be false.

Python finds and the page's JavaScript writes, so each test here takes the reply for some runs, has the page's own
code write the sentence, and holds it to a fit or a calculation made here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from tests.web._support import FACTORS, coded, held_of, javascript, run_sheet, source
from tests.web.api.test_best_settings import confirmed


def written(node: str, module: str, calls: list[tuple[str, list]], *, level: float = 0.05) -> list:
    """Return what the page's functions write, in a study judged at the significance ``level``."""
    at_level = f'\nimport {{ setSignificance }} from "./numbers.js";\nsetSignificance({level});\n'
    text = source(module)
    if "setSignificance" in text:  # imported there already
        at_level = f"\nsetSignificance({level});\n"
    return javascript(node, text + at_level, calls)


# ------------------------------------------------------------------------------------------------ the findings
def test_a_term_that_fails_the_test_at_a_strict_level_is_not_said_to_show_no_effect(api, node):
    """F is real at the 5% level and fails the test at the 1% level, which is all the page says of it there."""
    design = api.ok("api_make_design", {"design_type": "full_factorial", "factors": FACTORS, "n_center_points": 3})
    x = coded(run_sheet(design), FACTORS)
    noise = np.random.default_rng(1).normal(0, 1, len(x))
    y = (60 + 4 * x["T"] - 3 * x["P"] + 0.5 * x["F"] + noise).round(2)
    p = sm.OLS(y, sm.add_constant(x)).fit().pvalues["F"]
    assert 0.01 < p < 0.05
    said = {}
    for level in (0.05, 0.01):
        request = {**held_of(design), "responses": y.tolist(), "model": "main_effects", "significance_level": level}
        findings = api.ok("api_analyze_runs", request)["findings"]
        words = {"label": "y", "units": ""}
        said[level] = written(node, "logic.js", [("findingWords", [findings, words])], level=level)[0]
    assert "Also real: P (lowers it), F (raises it)." in said[0.05]
    (sentence,) = [words for words in said[0.01] if "F" in words]
    assert sentence == (
        "At the 1% level, these runs do not tell from the noise: F. That does not show that it does nothing."
    )


# ------------------------------------------------------------------------------- the best settings and their runs
def logged_study(api) -> tuple[dict, list[float]]:
    """Return a replicated 2^3 to maximize, analyzed as its log, and its results: skewed, and a multiple per factor."""
    plan = {"design_type": "full_factorial", "factors": FACTORS, "n_replicates": 2, "n_center_points": 3}
    design = api.ok("api_make_design", {**plan, "response": "y", "response_info": {"goal": "maximize"}})
    x = coded(run_sheet(design), FACTORS)
    noise = np.random.default_rng(3).normal(0, 0.4, len(x))
    held = held_of(design)
    held["spec"] = {**held["spec"], "analysis_transforms": {"y": "log"}}
    return held, np.exp(3 + 0.5 * x["T"] - 0.3 * x["P"] + noise).round(3).tolist()


def test_an_interval_put_back_from_a_log_is_said_to_be_for_the_median(api, node):
    """The prediction is exp of the mean of ln y, which is the median: the mean is larger by exp(s^2 / 2)."""
    held, y = logged_study(api)
    request = {**held, "responses": y, "model": "main_effects"}
    analysis, best = api.ok("api_analyze_runs", request), api.ok("api_best_settings", request)
    x = coded(run_sheet(held), FACTORS)
    fit = sm.OLS(np.log(y), sm.add_constant(x)).fit()
    at = np.array([[1.0, *(best["coded"][f["name"]] for f in FACTORS)]])
    median, mean = float(np.exp(fit.predict(at)[0])), float(np.exp(fit.predict(at)[0] + fit.mse_resid / 2))
    assert best["predicted"] == pytest.approx(median, rel=1e-6)
    assert mean > 1.1 * median, "so the two words name different numbers here"
    words = {"label": "y", "units": ""}
    (of,) = written(node, "best.js", [("intervalsOf", [analysis])])
    answer, rows = written(
        node, "best.js", [("answerWords", [best, words, {"of": of}]), ("intervalRows", [best, words, of])]
    )
    assert "(95% confidence interval for the median: " in answer["expect"]
    assert rows[0]["label"] == "95% confidence interval for the median"


def test_the_average_of_logged_confirmation_runs_is_said_to_be_taken_on_the_log_scale(api, node):
    """The page judges, and prints, the geometric mean of the results: their plain average is another number."""
    held, y = logged_study(api)
    request = {**held, "responses": y, "model": "main_effects"}
    analysis, best = api.ok("api_analyze_runs", request), api.ok("api_best_settings", request)
    results = [20.0, 45.0, 130.0]
    sheet, responses = confirmed(held, y, best["confirm_at"], results)
    judged = api.ok("api_best_settings", {**request, **sheet, "spec": held["spec"], "responses": responses})
    (group,) = judged["confirmation"]
    assert group["mean"] == pytest.approx(stats.gmean(results), rel=1e-6)
    assert np.mean(results) > 1.2 * group["mean"]
    (of,) = written(node, "best.js", [("intervalsOf", [analysis])])
    arguments = [group, FACTORS, {"label": "y", "units": ""}, "these settings", of]
    said = written(node, "best.js", [("confirmationSentences", arguments)])[0][1]
    assert said.startswith("The average of their 3 runs, taken on the log scale and put back, 48.91, is inside the 95%")
    assert "prediction interval for such an average of 3 runs" in said


def test_a_prediction_in_a_blocked_study_is_said_to_be_for_the_average_block(api, node):
    """The blocks differ by 10 and the interval is 6 wide: a run of either block there lies outside it."""
    plan = {"design_type": "full_factorial", "factors": FACTORS, "n_replicates": 2, "n_blocks": 2}
    design = api.ok("api_make_design", {**plan, "response": "y", "response_info": {"goal": "maximize"}})
    x, held = coded(run_sheet(design), FACTORS), held_of(design)
    block = run_sheet(design)["Block"].map({1: 5.0, 2: -5.0})
    y = 60 + 4 * x["T"] - 3 * x["P"] + block + np.random.default_rng(5).normal(0, 1, len(x))
    request = {**held, "responses": y.round(3).tolist(), "model": "main_effects"}
    analysis, best = api.ok("api_analyze_runs", request), api.ok("api_best_settings", request)
    low, high = best["prediction"]
    true = 60 + 4 * best["coded"]["T"] - 3 * best["coded"]["P"]
    assert low < true < high, "the average block"
    assert true + 5 > high
    assert true - 5 < low
    (of,) = written(node, "best.js", [("intervalsOf", [analysis])])
    words = {"label": "y", "units": ""}
    sheet, responses = confirmed(held, request["responses"], best["confirm_at"], [true + 5.2, true + 4.6, true + 5.1])
    (group,) = api.ok("api_best_settings", {**request, **sheet, "responses": responses})["confirmation"]
    assert group["inside"] is False, "the model is right, and the runs are one of its own blocks"
    rows, note, judged = written(
        node,
        "best.js",
        [
            ("intervalRows", [best, words, of]),
            ("blocksLeftOut", [of]),
            ("confirmationSentences", [group, FACTORS, words, "these settings", of]),
        ],
    )
    assert rows[1]["label"] == "95% prediction interval for one new run in the average block"
    assert "also differs by its own block, which the interval leaves out." in note
    assert "runs made on another day also differ by their own block, which alone can put their average" in judged[1]


def test_a_split_plot_study_says_its_predictions_are_of_another_fit_than_its_equation(api, node):
    """T is set for groups of runs that differ: the equation and the prediction part, and the page says so."""
    plan = {"design_type": "d_optimal", "factors": FACTORS, "model_type": "interactions", "budget": 16}
    info = {"response": "y", "response_info": {"goal": "maximize"}}
    design = api.ok("api_make_design", {**plan, **info, "hard_to_change": ["T"]})
    sheet = run_sheet(design)
    x, plot = coded(sheet, FACTORS), sheet["Whole plot"]
    rng = np.random.default_rng(2)
    shift = dict(zip(sorted(plot.unique()), rng.normal(0, 3, plot.nunique()), strict=True))
    y = 60 + 4 * x["T"] - 3 * x["P"] + 1.5 * x["T"] * x["P"] + plot.map(shift) + rng.normal(0, 1, len(x))
    request = {**held_of(design), "responses": y.round(3).tolist()}
    analysis, best = api.ok("api_analyze_runs", request), api.ok("api_best_settings", request)
    at = best["coded"]
    shown = {c["term"]: c["coefficient"] for c in analysis["coefficients"]}
    equation = sum(b * np.prod([at[n] for n in t.split(":")] if t != "Intercept" else [1.0]) for t, b in shown.items())
    assert abs(equation - best["predicted"]) > 0.1, (
        "the reader who puts the settings in the equation gets another number"
    )
    (of,) = written(node, "best.js", [("intervalsOf", [analysis, design["spec"]])])
    words = {"label": "y", "units": ""}
    rows, note = written(node, "best.js", [("intervalRows", [best, words, of]), ("groupsLeftOut", [of])])
    assert [row["label"] for row in rows[:2]] == [
        "95% confidence interval for the mean, as if each run were set up afresh",
        "95% prediction interval for one new run, as if each run were set up afresh",
    ]
    assert note.startswith("T is set once for a group of runs. The equation allows for that. The predictions do not: ")


def test_a_range_moved_by_what_may_be_noise_is_said_to_be(api, node):
    """F does nothing in this process, and the steepest ascent of the whole fit moves it: the page says so."""
    held, y = logged_study(api)
    request = {**held, "responses": y, "model": "main_effects"}
    best = api.ok("api_best_settings", request)
    p = sm.OLS(np.log(y), sm.add_constant(coded(run_sheet(held), FACTORS))).fit().pvalues
    assert p["F"] > 0.05 > max(p["T"], p["P"])
    assert best["ascent_unclear"] == ["F"]
    said = written(node, "best.js", [("ascentSentence", [best, FACTORS])])[0]
    assert ", F down " in said
    assert said.endswith(
        "these runs do not tell what F does from the noise, so its range may as well stay where it is."
    )


def judged_and_moved(api, node, request: dict, factors: list[dict]) -> tuple[list[str], list[str], str]:
    """Return the terms the findings do not tell from the noise, those the ascent says so of, and its sentence."""
    findings = api.ok("api_analyze_runs", request)["findings"]
    best = api.ok("api_best_settings", request)
    quiet = [name for f in findings if f["kind"] == "no_sign" for name in f["names"]]
    return quiet, best["ascent_unclear"], written(node, "best.js", [("ascentSentence", [best, factors])])[0]


def test_a_factor_the_split_plot_test_finds_is_not_said_to_be_noise_beside_the_ascent(api, node):
    """F is judged by the runs of one group, which differ little: the ordinary fit's one error would hide it."""
    plan = {"design_type": "d_optimal", "factors": FACTORS, "model_type": "main_effects", "budget": 16}
    info = {"response": "y", "response_info": {"goal": "maximize"}}
    design = api.ok("api_make_design", {**plan, **info, "hard_to_change": ["T"]})
    sheet = run_sheet(design)
    x, plot = coded(sheet, FACTORS), sheet["Whole plot"]
    # Four units of the group's own, up and down in turn, against 0.7 for F and noise of 0.3.
    shift = plot.map({p: 4.0 * (-1) ** (i // 2 + i) for i, p in enumerate(sorted(plot.unique()))})
    noise = np.random.default_rng(3).normal(0, 0.3, len(x))
    y = 60 + 4 * x["T"] + 4 * x["P"] + 0.7 * x["F"] + shift + noise
    ordinary = sm.OLS(y, sm.add_constant(x)).fit().pvalues
    assert ordinary["F"] > 0.05, "the ordinary fit does not find F"
    request = {**held_of(design), "responses": y.round(3).tolist(), "model": "main_effects"}
    quiet, moved, _ = judged_and_moved(api, node, request, FACTORS)
    assert "F" not in quiet
    assert sorted(moved) == sorted(quiet)


def test_a_split_plot_study_is_not_said_to_show_nothing_where_its_own_test_finds_a_factor(api):
    """Every p-value of the ordinary fit is 0.05 or above; the split-plot fit, whose tests the page shows, finds F."""
    plan = {"design_type": "d_optimal", "factors": FACTORS, "model_type": "main_effects", "budget": 16}
    info = {"response": "y", "response_info": {"goal": "maximize"}}
    design = api.ok("api_make_design", {**plan, **info, "hard_to_change": ["T"]})
    sheet = run_sheet(design)
    x, plot = coded(sheet, FACTORS), sheet["Whole plot"]
    # The groups differ by up to 4 units, evenly about 0 at each setting of T, so that T itself does nothing.
    shift = pd.Series(0.0, index=sheet.index)
    for _, rows in plot.groupby(x["T"]):
        groups = sorted(rows.unique())
        shift[rows.index] = rows.map(dict(zip(groups, np.linspace(-4, 4, len(groups)), strict=True)))
    y = 60 + 0.7 * x["F"] + shift + np.random.default_rng(3).normal(0, 0.3, len(x))
    assert sm.OLS(y, sm.add_constant(x)).fit().pvalues.drop("const").min() >= 0.05
    request = {**held_of(design), "responses": y.round(3).tolist(), "model": "main_effects"}
    analysis, best = api.ok("api_analyze_runs", request), api.ok("api_best_settings", request)
    shown = {c["term"]: c["p_value"] for c in analysis["coefficients"]}
    assert shown["F"] < 0.05
    assert best["unclear"] is False, "a term the page shows as real is larger than the noise"


def test_a_saturated_design_s_ascent_says_what_lenth_s_margin_says(api, node):
    """Eight runs of seven factors leave none for the noise: the findings and the ascent both go by Lenth's margin."""
    factors = [{"name": n, "low": -1, "high": 1, "units": ""} for n in "ABCDEFG"]
    plan = {"design_type": "fractional_factorial", "factors": factors, "resolution": 3, "n_center_points": 0}
    design = api.ok("api_make_design", {**plan, "response": "y", "response_info": {"goal": "maximize"}})
    x = coded(run_sheet(design), factors)
    y = 50 + 9 * x["A"] - 5 * x["B"] + np.random.default_rng(4).normal(0, 0.4, len(x))
    request = {**held_of(design), "responses": y.round(3).tolist(), "model": "main_effects"}
    quiet, moved, said = judged_and_moved(api, node, request, factors)
    assert sorted(quiet) == list("CDEFG")
    assert set(moved) <= set(quiet)
    assert moved
    assert "from the noise, so their ranges may as well stay where they are." in said


# ----------------------------------------------------------------------------------------- the notes of a design
def notes_of(api, **plan: object) -> tuple[dict, str]:
    """Return a design and its note on what is aliased."""
    design = api.ok("api_make_design", {"response": "y", **plan})
    (note,) = [n for n in design["facts"]["notes"] if "two-factor interaction" in n]
    return design, note


def largest_partial(design: dict, names: list[str]) -> float:
    """Return the largest correlation between a main effect and a two-factor interaction over a design's runs."""
    x = coded(run_sheet(design), design["spec"]["factors"]).to_numpy()
    products = [x[:, i] * x[:, j] for i in range(len(names)) for j in range(i + 1, len(names))]
    return max(abs(np.corrcoef(x[:, m], p)[0, 1]) for m in range(len(names)) for p in products if np.std(p) > 0)


def test_main_effects_are_clear_of_interactions_only_where_none_moves_with_one(api):
    """A 10-run D-optimal design of 6 factors carries two thirds of an interaction into a main effect."""
    names = [f"X{i}" for i in range(1, 7)]
    factors = [{"name": n, "low": -1, "high": 1, "units": ""} for n in names]
    plan = {"design_type": "d_optimal", "factors": factors, "model_type": "main_effects", "budget": 10}
    design, note = notes_of(api, **plan)
    assert largest_partial(design, names) == pytest.approx(2 / 3)
    assert "Main effects are clear" not in note
    assert note.startswith("No main effect is fully aliased with a two-factor interaction, but X")
    assert "(correlation 0.67), so an effect of" in note

    renamed = [{**f, "name": f["name"].replace("X", "Z")} for f in factors]
    facts = {key: design[key] for key in ("spec", "columns", "rows", "facts", "outside_range")}
    after = api.ok("api_relabel", {"design": facts, "factors": renamed})["facts"]["notes"]
    assert note.replace("X", "Z") in after, "and a design renamed says it of its new names"

    regular, clear = notes_of(api, design_type="fractional_factorial", factors=factors[:4], resolution=4)
    assert largest_partial(regular, names[:4]) == pytest.approx(0, abs=1e-12)
    assert clear.startswith("Main effects are clear of two-factor interactions, which are aliased with each other: ")


def test_a_factor_of_four_levels_one_with_an_interaction_is_not_said_to_be_clear_of_it(api):
    """In the page's own 16-run array, X1·X4 is the same in every run of a level of C: C takes its effect."""
    catalyst = {"name": "C", "type": "categorical", "levels": ["a", "b", "c", "d"], "units": ""}
    factors = [catalyst, *({"name": f"X{i}", "low": -1, "high": 1, "units": ""} for i in range(1, 6))]
    design, note = notes_of(api, design_type="taguchi", factors=factors)
    runs = run_sheet(design)
    same = [
        f"X{i}·X{j}"
        for i in range(1, 6)
        for j in range(i + 1, 6)
        if (runs[f"X{i}"] * runs[f"X{j}"]).groupby(runs["C"]).nunique().max() == 1
    ]
    assert len(same) == 2
    assert note == f"Main effects are aliased with two-factor interactions: C = {' = '.join(same)}."


# ------------------------------------------------------------------------------------------- a table of records
def notes_of_records(api, a: np.ndarray, b: np.ndarray, y: np.ndarray) -> list[str]:
    """Import a table of records of A and B, and return the study's notes on what they cannot show."""
    lines = [f"{i:.4f},{j:.4f},{k:.4f}" for i, j, k in zip(a, b, y, strict=True)]
    table = api.ok("api_read_table", {"text": "\n".join(["A,B,y", *lines])})
    made = api.ok("api_import_study", {"columns": table["columns"], "rows": table["rows"]})
    return [note for note in made["notes"] if "moved together" in note]


def test_two_factors_that_nearly_moved_together_are_not_said_to_be_inseparable(api, bootstrap):
    """At a correlation of 0.96, 60 runs with little noise tell A from B: only one column to the runs cannot be."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=60)
    b = 0.96 * a + np.sqrt(1 - 0.96**2) * rng.normal(size=60)
    y = 10 + 2 * a - 2 * b + 0.2 * rng.normal(size=60)
    assert np.corrcoef(a, b)[0, 1] > bootstrap.NOT_SEPARABLE
    assert max(sm.OLS(y, sm.add_constant(np.column_stack([a, b]))).fit().pvalues[1:]) < 1e-20
    (nearly,) = notes_of_records(api, a, b, y)
    assert nearly == (
        "A and B moved together in these runs (correlation 0.96): their effects can hardly be told apart, "
        "each known much less precisely than alone."
    )
    (same,) = notes_of_records(api, a, 3 * a + 1, y)
    assert same.endswith("their effects cannot be told apart.")
    assert f"const ONE_COLUMN = {bootstrap.ONE_COLUMN};" in source("logic.js"), "as the correlation map words it"


def test_a_main_effect_that_hardly_moves_with_an_interaction_is_not_said_to_be_clear_of_it(api):
    """One setting of E read as 0.98 for 1: E then moves with the interactions the other four alias, and hardly."""
    names = ["A", "B", "C", "D", "E"]
    cube = [[a, b, c, a * b * c, e] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1) for e in (-1, 1)]
    factors = [{"name": n, "low": -1, "high": 1, "units": ""} for n in names]
    _, clear = notes_of(api, design_type="given", factors=factors, runs=cube)
    assert clear.startswith("Main effects are clear of two-factor interactions")
    cube[-1][-1] = 0.98
    design, note = notes_of(api, design_type="given", factors=factors, runs=cube)
    assert 0 < largest_partial(design, names) < 0.005
    assert "is partly aliased with" in note
    assert "(correlation below 0.01), so an effect of" in note
