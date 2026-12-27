"""Sentences of the page, each read against runs for which its wording could be false.

Python finds and the page's JavaScript writes, so each test here takes the reply for some runs, has the page's own
code write the sentence, and holds it to a fit or a calculation made here.
"""

from __future__ import annotations

import numpy as np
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
