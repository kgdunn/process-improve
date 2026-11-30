"""A mixture with process variables, in the page: the form, the run sheet, and Learn's fit.

The design "Mixture with process variables (optimal)" takes components of a blend together with process
variables, such as a thickness. Each factor row then has a switch, Component or Process, in place of the one for a
category. The run sheet lists each component as a proportion and each process variable in its own units, and Learn
shows the fit of the blending model with the process variables in it. What such a study does not have yet (the
best settings, What if) the page leaves out, and asks Python for none of it.
"""

from __future__ import annotations

import pytest

from tests.web.e2e._page import calls, candidates_done, name_response, run_sheet, set_factors, settled, status
from tests.web.e2e.test_persistence import come_back, saved

DESIGN = "mixture_process"
FACTORS = [
    {"name": "Zinc", "low": "0.2", "high": "0.6", "units": ""},
    {"name": "Binder", "low": "0.2", "high": "0.6", "units": ""},
    {"name": "Filler", "low": "0.1", "high": "0.4", "units": ""},
    {"name": "Thickness", "low": "40", "high": "80", "units": "um"},
]

#: Each factor row's switch for a mixture with process variables: its words, and whether it is shown and on.
KINDS = """() => [...document.querySelectorAll('#factors tbody tr')].map((tr) => {
  const kind = tr.querySelector('.switch--process');
  return [kind.querySelector('.switch__text').textContent, !kind.hidden, kind.querySelector('input').checked,
          !tr.querySelector('.switch:not(.switch--process)').hidden];
})"""


@pytest.fixture
def blend(fresh_page):
    """Return a first visit with three components and a thickness typed in, and the design chosen."""
    page = fresh_page
    page.click("#welcome-start")
    set_factors(page, FACTORS)
    name_response(page, "Gloss", "GU")
    candidates_done(page)
    page.select_option("#design-type", DESIGN)
    return page


def process_switch(page, row: int):
    """Return the Component or Process switch of a factor row, by its place."""
    return page.locator("#factors tbody tr").nth(row).locator(".switch--process")


def test_on_the_way_in_a_range_that_is_no_proportion_is_taken_as_a_process_variable(blend):
    page = blend
    assert page.evaluate(KINDS) == [
        ["Component", True, False, False],
        ["Component", True, False, False],
        ["Component", True, False, False],
        ["Process", True, True, False],
    ], "each row's switch says which it is, in place of the switch for a category"
    assert page.is_hidden("#factor-problems")
    assert [page.text_content(h) for h in ("#h-low", "#h-high")] == ["Lower or low", "Upper or high"]
    assert page.text_content("#study-about") == "· 3 components and 1 process variable"
    row = page.locator("#factors tbody tr")
    assert row.nth(0).locator("[name=low]").get_attribute("aria-label") == "Lower proportion"
    assert row.nth(3).locator("[name=low]").get_attribute("aria-label") == "Low"


def test_any_other_design_has_the_switch_for_a_category_back(blend):
    page = blend
    page.select_option("#design-type", "d_optimal")
    assert all(shown == [False, True] for _, *shown in ([k[0], k[1], k[3]] for k in page.evaluate(KINDS)))
    assert [page.text_content(h) for h in ("#h-low", "#h-high")] == ["Low", "High"]


def test_a_component_with_a_range_that_is_no_proportion_is_told_to_be_marked(blend):
    page = blend
    process_switch(page, 3).click()
    assert page.evaluate(KINDS)[3][:3] == ["Component", True, False]
    said = page.text_content("#factor-problems")
    assert said == (
        "Thickness runs from 40 to 80, which is no proportion: each component of a mixture lies between 0 and 1. "
        "If Thickness is no part of the blend, mark it as a process variable."
    )
    assert page.is_disabled("#generate")
    process_switch(page, 3).click()
    assert page.is_hidden("#factor-problems")
    assert page.is_enabled("#generate")


def test_a_mixture_alone_given_such_a_range_names_this_design(blend):
    page = blend
    page.select_option("#design-type", "extreme_vertices")
    assert page.text_content("#factor-problems").endswith(
        "For a process variable, such as a temperature, choose the design 'Mixture with process variables (optimal)' "
        "and mark Thickness as one."
    )


def test_the_runs_start_at_the_model_s_coefficients_and_four_more(blend):
    page = blend
    assert page.locator("[data-option]:visible").evaluate_all("(all) => all.map((e) => e.dataset.option)") == [
        "budget",
        "mixture_model",
        "process_model",
    ]
    assert (page.input_value("#budget"), page.text_content("#budget-hint")) == ("16", "The model has 12 coefficients.")
    page.select_option("#process_model", "added")
    assert (page.input_value("#budget"), page.text_content("#budget-hint")) == ("11", "The model has 7 coefficients.")
    page.select_option("#mixture_model", "scheffe_linear")
    assert (page.input_value("#budget"), page.text_content("#budget-hint")) == ("8", "The model has 4 coefficients.")
    page.select_option("#process_model", "crossed")
    assert (page.input_value("#budget"), page.text_content("#budget-hint")) == ("10", "The model has 6 coefficients.")


def test_the_run_sheet_lists_proportions_and_the_process_variable_in_its_own_units(blend):
    page = blend
    page.click("#generate")
    settled(page)
    sent = calls(page, "api_make_design")[-1]["payload"]
    assert sent["design_type"] == DESIGN
    assert [f.get("process", False) for f in sent["factors"]] == [False, False, False, True]
    assert (sent["mixture_model"], sent["process_model"], sent["budget"]) == ("scheffe_quadratic", "crossed", 16)
    assert page.get_attribute("#workspace", "data-phase") == "run"
    rows = run_sheet(page)
    assert len(rows) == 16
    for _std, _order, zinc, binder, filler, thickness, _gloss in rows:
        assert float(zinc) + float(binder) + float(filler) == pytest.approx(1.0, abs=1e-5)
        assert thickness in ("40", "80")
    assert page.text_content("#study-about") == "· Mixture with process variables (optimal), 16 runs"


def test_learn_shows_the_fit_and_asks_python_for_nothing_this_design_lacks(blend):
    page = blend
    page.click("#generate")
    settled(page)
    page.click("#tab-simulate")
    assert page.text_content("#scenario-hint").endswith("Each process variable changes how two of the components act.")
    page.click("#simulate")
    settled(page)
    page.wait_for_function("document.querySelectorAll('#charts .js-plotly-plot').length === 2")
    assert status(page)[1] == "ok", status(page)
    asked = {call["fn"] for call in calls(page)}
    assert {"api_simulate", "api_analyze_runs", "api_plots"} <= asked
    assert not asked & {"api_best_settings", "api_predictors", "api_balance", "api_target_settings"}
    page.click("#go-learn")
    assert page.locator("#charts figure h3").all_text_contents() == ["Coefficients", "Residuals against fitted values"]
    assert page.is_hidden("#where"), "no best settings, target or window for it yet"
    assert page.is_hidden("#best")
    page.click("#statistician > summary")
    equation = page.text_content("#analysis .equation")
    assert equation.startswith("Gloss = ")
    assert "·Zinc·Thickness" in equation
    assert page.text_content("#analysis .equation + .hint").startswith(
        "Each component in proportions, its share of the blend, and each process variable coded"
    )
    table = page.locator("#analysis table").first
    assert table.locator("tbody tr").count() == 12, "the blending model, each term with and without the thickness"
    assert "True value" in table.locator("thead").text_content(), "after practice results"
    assert page.locator("#model option:not([hidden]):not([disabled])").all_text_contents() == ["As designed"]
    notes = page.locator("#analysis .facts li").all_text_contents()
    assert any(note.startswith("The best settings, What if, the settings for a target") for note in notes)


def test_the_python_the_page_shows_makes_the_design_as_the_library_does(blend):
    page = blend
    page.click("#generate")
    settled(page)
    code = page.evaluate("document.querySelector('#py-design code').textContent")
    assert code.count('type="mixture"') == 3, "the three components"
    assert 'Factor(name="Thickness", low=40, high=80, units="um")' in code
    assert (
        'generate_design(factors, design_type="d_optimal", model_type="scheffe_quadratic * main_effects", budget=16'
        in code
    )


def test_a_study_kept_in_the_browser_comes_back_with_its_process_variable(context, blend):
    page = blend
    page.select_option("#process_model", "added")
    page.click("#generate")
    settled(page)
    saved(page, 1)
    again = come_back(context)
    again.click("#go-plan")
    assert again.input_value("#design-type") == DESIGN
    assert [kind[2] for kind in again.evaluate(KINDS)] == [False, False, False, True]
    assert again.evaluate(KINDS)[3][:2] == ["Process", True]
    assert again.input_value("#process_model") == "added"
    assert again.input_value("#mixture_model") == "scheffe_quadratic"
    assert again.is_hidden("#factor-problems")
