"""A mixture with process variables, in the page: the form, the run sheet, and Learn's fit.

The design "Mixture with process variables (optimal)" takes components of a blend together with process
variables, such as a thickness. Each factor row then has a switch, Component or Process, in place of the one for a
category. The run sheet lists each component as a proportion and each process variable in its own units. Learn
shows the fit of the blending model with the process variables in it, the best blend with the setting of each
process variable, and the response over the blends at a setting of the process the reader chooses. What such a
study does not have yet (What if, a target) the page leaves out, and asks Python for none of it.
"""

from __future__ import annotations

import re

import pytest

from tests.web.e2e._page import calls, candidates_done, name_response, reveal, run_sheet, set_factors, settled, status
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
  const kind = tr.querySelector('.kind');
  return [kind.querySelector('.kind__text').textContent, !kind.hidden, kind.querySelector('input').checked,
          !tr.querySelector('.switch').hidden];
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
    return page.locator("#factors tbody tr").nth(row).locator(".kind")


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
        "Thickness runs from 40 to 80, which is no proportion: each component of a mixture lies between 0 and 1, so "
        "20% is entered as 0.2. "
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


def practised(page):
    """Make the design, simulate practice results, and return the page at Learn, its charts drawn."""
    page.click("#generate")
    settled(page)
    page.click("#tab-simulate")
    page.click("#simulate")
    settled(page)
    page.wait_for_function("document.querySelectorAll('#charts .js-plotly-plot').length >= 4")
    assert status(page)[1] == "ok", status(page)
    page.click("#go-learn")
    return page


@pytest.fixture
def learned(blend):
    """Return the page at Learn with practice results, the response to be made as high as it can be."""
    reveal(blend, "#response-goal")
    blend.select_option("#response-goal", "maximize")
    return practised(blend)


#: A chart of Learn's as Plotly drew it: its traces' kinds, the ends of the first one's color scale, and its note.
DRAWN = """(key) => {
  const { data, layout } = document.querySelector(`#charts [data-chart="${key}"] .js-plotly-plot`);
  const scale = [data[0].marker.cmin, data[0].marker.cmax];
  return { kinds: data.map((trace) => trace.name), scale, at: layout.annotations?.[0]?.text ?? null };
}"""


def test_learn_shows_the_fit_the_best_settings_and_the_blends(learned):
    page = learned
    assert page.text_content("#scenario-hint").endswith("Each process variable changes how two of the components act.")
    asked = {call["fn"] for call in calls(page)}
    assert {"api_simulate", "api_analyze_runs", "api_best_settings", "api_plots"} <= asked
    assert not asked & {"api_predictors", "api_balance", "api_target_settings"}, "not offered for this design yet"
    assert page.locator("#charts figure h3").all_text_contents() == [
        "Coefficients",
        "Fitted response over the blends",
        "True response over the blends",
        "Residuals against fitted values",
    ]
    # Where to run: the blend, a component a line, then the thickness in its own units.
    assert page.text_content("#answer-run") == "Use this blend, at this process setting"
    lines = page.locator("#answer-settings > div").evaluate_all(
        "(rows) => rows.map((row) => [...row.children].map((cell) => cell.textContent).join(' = '))"
    )
    assert re.fullmatch(r"Zinc = [\d.]+; Binder = [\d.]+; Filler = [\d.]+; Thickness = \d+ um", "; ".join(lines))
    assert page.text_content("#answer-expect").startswith("The model predicts the highest Gloss there: ")
    assert page.text_content("#h-best") == "The best blend and process settings for your goal"
    best = page.locator("#best-out table").first
    assert best.locator("thead th").all_text_contents() == ["Factor", "Best setting", "Where it lies"]
    rows = [row.locator("td, th").all_text_contents() for row in best.locator("tbody tr").all()]
    assert [row[0] for row in rows] == ["Zinc", "Binder", "Filler", "Thickness"]
    assert sum(float(row[1]) for row in rows[:3]) == pytest.approx(1.0, abs=1e-3)
    assert rows[3][1].endswith(" um")
    assert "of its range" in rows[3][2] or "end; a higher Gloss may lie" in rows[3][2]
    assert page.text_content("#best-chart .term") == "How tightly to hold each factor"
    assert page.text_content("#best-chart figcaption").endswith("Each process variable is moved alone.")
    # The fitted model, as before.
    page.click("#statistician > summary")
    equation = page.text_content("#analysis .equation")
    assert equation.startswith("Gloss = ")
    assert "·Zinc·Thickness" in equation
    table = page.locator("#analysis table").first
    assert table.locator("tbody tr").count() == 12, "the blending model, each term with and without the thickness"
    assert "True value" in table.locator("thead").text_content(), "after practice results"
    assert page.locator("#model option:not([hidden]):not([disabled])").all_text_contents() == ["As designed"]
    notes = page.locator("#analysis .facts li").all_text_contents()
    assert any(note.startswith("The settings for a target and the balance of several") for note in notes)


def test_the_blends_are_drawn_at_the_setting_of_the_process_the_reader_chooses(learned):
    page = learned
    picker = "#ternary-process-Thickness"
    words = page.locator(f"{picker} option").all_text_contents()
    assert re.fullmatch(r"Best: \d+ um", words[0])
    assert words[1:] == ["Low: 40 um", "Middle: 60 um", "High: 80 um"]
    assert page.input_value(picker) == "best"
    assert page.locator(f"label[for='{picker[1:]}']").text_content() == "Thickness at"
    caption = page.text_content("#charts [data-chart=ternary] figcaption")
    assert caption.endswith(
        "the white dots are the runs made at the process settings it names, and the star the best blend. "
        "The colors keep their meaning when you change a setting."
    )
    at_best = page.evaluate(DRAWN, "ternary")
    assert re.fullmatch(r"Thickness = (40|80) um", at_best["at"]), "named on the picture, for a report and a saved one"
    assert at_best["kinds"] == ["Fitted response", "Runs", "Best blend"]
    plots = len(calls(page, "api_plots"))
    # The other end of the thickness than the best one: the blend starred is not the best one there.
    best_is_high = page.locator(f"{picker} option").first.text_content() == "Best: 80 um"
    other = "low" if best_is_high else "high"
    page.select_option(picker, other)
    page.wait_for_function(f"window.__pi.count('api_plots') === {plots + 1} && window.__pi.idle()")
    page.wait_for_function("document.querySelectorAll('#charts .js-plotly-plot').length >= 4")
    sent = calls(page, "api_plots")[-1]["payload"]
    assert sent["process_at"] == {"Thickness": other}
    assert page.input_value(picker) == other, "the picker, drawn again with the charts, holds the choice"
    assert page.evaluate("document.activeElement.id") == picker[1:], "and the keyboard stays on it"
    elsewhere = page.evaluate(DRAWN, "ternary")
    assert elsewhere["at"] == f"Thickness = {40 if other == 'low' else 80} um"
    assert page.evaluate(DRAWN, "true_ternary")["at"] == elsewhere["at"]
    assert elsewhere["kinds"] == ["Fitted response", "Runs"], "no star"
    assert elsewhere["scale"] == at_best["scale"], "one color scale at every setting"
    assert page.evaluate(DRAWN, "true_ternary")["scale"] == at_best["scale"]
    assert "and the star the best blend" not in page.text_content("#charts [data-chart=ternary] figcaption")
    # Back at the best setting, the page asks for no setting of its own.
    page.select_option(picker, "best")
    page.wait_for_function(f"window.__pi.count('api_plots') === {plots + 2} && window.__pi.idle()")
    assert "process_at" not in calls(page, "api_plots")[-1]["payload"]
    page.wait_for_function("document.querySelectorAll('#charts .js-plotly-plot').length >= 4")
    assert page.evaluate(DRAWN, "ternary")["kinds"] == ["Fitted response", "Runs", "Best blend"]


def test_with_no_goal_the_blends_are_drawn_at_the_middle_of_the_process(blend):
    page = practised(blend)
    assert page.text_content("#best-out") == (
        "Set a goal for Gloss in the brief, to maximize, minimize or hit a target, and the page finds the best blend "
        "here."
    )
    picker = "#ternary-process-Thickness"
    assert page.locator(f"{picker} option").all_text_contents() == ["Low: 40 um", "Middle: 60 um", "High: 80 um"]
    assert page.input_value(picker) == "middle"
    assert page.evaluate(DRAWN, "ternary")["kinds"] == ["Fitted response", "Runs"]
    assert "process_at" not in calls(page, "api_plots")[-1]["payload"]
    plots = len(calls(page, "api_plots"))
    page.select_option(picker, "high")
    page.wait_for_function(f"window.__pi.count('api_plots') === {plots + 1} && window.__pi.idle()")
    assert calls(page, "api_plots")[-1]["payload"]["process_at"] == {"Thickness": "high"}


def test_the_confirmation_runs_are_at_the_blend_and_the_setting_of_the_process(learned):
    page = learned
    add = page.locator("#add-confirmation")
    assert add.text_content() == "Add 3 confirmation runs at this blend and these process settings"
    add.click()
    settled(page)
    page.click("#go-run")
    rows = run_sheet(page)
    assert len(rows) == 19
    thickness = {row[5] for row in rows[-3:]}
    assert len(thickness) == 1, "one setting of the thickness, in its own units"
    assert thickness <= {"40", "80"}
    for row in rows[-3:]:
        assert sum(float(v) for v in row[2:5]) == pytest.approx(1.0, abs=1e-9)
    page.click("#go-learn")
    said = page.text_content("#confirm-out")
    assert "3 confirmation runs at Zinc = " in said
    assert re.search(r"and Thickness = (40|80) um\.", said), "the thickness keeps its units, a proportion has none"


def test_the_python_shown_searches_the_blends_and_the_process_together(learned):
    page = learned
    code = page.evaluate("document.querySelector('#py-best code').textContent")
    assert "region=DesignRegion(factors),  # the blends, and each process variable over its range" in code
    assert 'print(best["optimal_coded"])  # the best blend, and each process variable coded' in code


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
