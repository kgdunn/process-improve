"""A result that is pass and fail, or a count: chosen in the brief, typed on the run sheet, fitted in Learn.

The brief says what kind of result a response is. A pass and fail result asks how many units each run tests in
place of units; the run sheet takes "18 of 20", "pass" or a number, and marks a result that cannot be one. Learn
fits the result by a generalized linear model, and practice results, which are measured amounts, are not offered.
"""

from __future__ import annotations

import json
from typing import Any

from tests.web._support import FACTORS
from tests.web.e2e._page import (
    candidates_done,
    enter_results,
    generate,
    headers,
    last_reply,
    name_response,
    reveal,
    run_sheet,
    set_factors,
    settled,
    status,
)
from tests.web.e2e.test_responses import add_response, pick


def pass_fail(page: Any, trials: int) -> None:  # noqa: ANN401
    """Describe a pass and fail response of ``trials`` units a run, type the factors and make a full factorial."""
    name_response(page, "Passed", goal="maximize")
    page.select_option("#response-kind", "pass_fail")
    page.fill("#response-trials", str(trials))
    page.press("#response-trials", "Tab")
    set_factors(page, FACTORS)
    candidates_done(page)
    generate(page, design_type="full_factorial")


def passing(page: Any) -> dict[int, str]:  # noqa: ANN401
    """Return a result for each run, as "n of 20": more pass at the high temperature, and none at 0 or 20."""
    at = headers(page).index("T")
    sheet = run_sheet(page)
    return {i: f"{(14 if float(row[at]) > 175 else 8) + i % 3} of 20" for i, row in enumerate(sheet)}


def test_a_pass_and_fail_result_asks_how_many_units_each_run_tests_in_place_of_units(fresh_page):
    page = fresh_page
    name_response(page, "Passed")
    assert page.is_hidden("#response-trials")
    page.select_option("#response-kind", "pass_fail")
    assert page.is_hidden("#response-units"), "a pass or a fail has no units"
    assert page.is_visible("#response-trials")
    page.fill("#response-trials", "2.5")
    page.press("#response-trials", "Tab")
    assert page.get_attribute("#response-trials", "aria-invalid") is not None
    assert "a whole number from 1 to 100,000" in page.text_content("#response-problems")
    page.fill("#response-trials", "20")
    page.press("#response-trials", "Tab")
    assert page.is_hidden("#response-problems")


def test_the_run_sheet_takes_how_many_of_the_units_passed_and_marks_one_it_cannot_be(fresh_page):
    page = fresh_page
    pass_fail(page, 20)
    reveal(page, "#design-table")
    box = '#design-table input[data-index="0"]'
    page.fill(box, "21")
    page.press(box, "Tab")
    assert page.get_attribute(box, "aria-invalid") is not None
    assert status(page) == ("Passed, run 1, takes how many of the 20 units tested passed, from 0 to 20.", "todo")
    page.fill(box, "18 of 20")
    page.press(box, "Tab")
    assert page.get_attribute(box, "aria-invalid") is None


def test_learn_fits_a_pass_and_fail_result_by_a_generalized_linear_model(fresh_page):
    page = fresh_page
    pass_fail(page, 20)
    enter_results(page, passing(page))
    settled(page)
    reply = last_reply(page, "api_analyze_runs")["result"]
    assert reply["family"] == "binomial"
    assert reply["trials"] == 20
    assert page.text_content("#analysis .equation").startswith("logit(p) =")
    assert "Odds ratio" in page.locator("#analysis table").first.text_content()
    assert "T matters most: raising T from 150 to 200 degC raises the chance that a unit passes" in (
        page.text_content("#analysis")
    )
    assert page.is_hidden("#charts"), "the charts draw a measured amount's model"
    assert page.is_hidden("#terms-clear"), "its search scores a measured amount's fit"
    assert "Learn does not yet offer best settings" in page.text_content("#analysis")
    shown = page.evaluate("['#next-empty', '#next-kinds'].map((id) => !document.querySelector(id).hidden)")
    assert shown == [False, True], "Next says it does not yet plan from such a result, not that Learn has not run"


def test_practice_results_are_not_offered_for_a_pass_and_fail_result(fresh_page):
    page = fresh_page
    pass_fail(page, 20)
    reveal(page, "#panel-simulate")
    page.click("#tab-simulate")
    assert page.is_disabled("#simulate")
    assert page.is_visible("#simulate-kinds")


def test_a_notebook_of_a_count_holds_no_figure_of_the_measured_amount_shown_before(fresh_page, tmp_path):
    page = fresh_page
    name_response(page, "Yield", "%", goal="maximize")
    add_response(page, "Defects")
    page.locator("#responses tbody tr").last.locator("[name=kind]").select_option("count")
    set_factors(page, FACTORS)
    candidates_done(page)
    generate(page, design_type="full_factorial")
    reveal(page, "#design-table")
    for i in range(len(run_sheet(page))):
        page.fill(f'#design-table input[data-response="Defects"][data-index="{i}"]', str(2 + (5 * i) % 7))
    enter_results(page, {i: 60 + (3 * i) % 8 for i in range(len(run_sheet(page)))})
    settled(page)
    page.wait_for_function("document.querySelectorAll('#charts .js-plotly-plot').length >= 1")  # Yield's figures
    pick(page, "Defects")
    assert last_reply(page, "api_analyze_runs")["result"]["family"] == "poisson"
    reveal(page, "#notebook")
    with page.expect_download() as download:
        page.click("#notebook")
    download.value.save_as(tmp_path / "book.ipynb")
    book = json.loads((tmp_path / "book.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code")
    assert 'family="poisson"' in code
    assert "figure.show()" not in code, "the figures drawn were Yield's, fitted by least squares"
