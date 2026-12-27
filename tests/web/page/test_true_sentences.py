"""Sentences of the page, each read against runs for which its wording could be false.

Python finds and the page's JavaScript writes, so each test here takes the reply for some runs, has the page's own
code write the sentence, and holds it to a fit or a calculation made here.
"""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm

from tests.web._support import FACTORS, coded, held_of, javascript, run_sheet, source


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
