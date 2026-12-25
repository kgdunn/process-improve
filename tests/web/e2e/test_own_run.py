"""A run made at settings of the reader's own, and the way from the model to the runs it was fitted on.

A chemist's first runs are often exploratory, made before the design at settings no design holds. Under the run
sheet a fold takes such a run's settings: it joins the end of the sheet, and the model is fitted on it with the
design's runs. Under the model's equation, a link goes to the run sheet in standard order, to check a number by hand.
"""

from __future__ import annotations

from tests.web.e2e._page import generate, open_statistician, practise, reveal, run_sheet, set_factors, settled, status

SETTINGS = "#own-run-settings"


def own_run(page, **settings: object) -> None:
    """Open the fold under the run sheet, type a run's settings and add it."""
    reveal(page, "#own-run")
    page.click("#own-run > summary")
    for name, value in settings.items():
        box = page.locator(f'{SETTINGS} [data-factor="{name}"]')
        if box.evaluate("(one) => one.tagName") == "SELECT":
            box.select_option(str(value))
        else:
            box.fill(str(value))
    page.click("#own-run-add")
    settled(page)


def test_a_run_made_at_other_settings_joins_the_run_sheet_and_the_keyboard_is_at_its_result(blank_page):
    page = blank_page
    generate(page)
    before = run_sheet(page)
    assert page.locator(f"{SETTINGS} label").all_text_contents() == ["TdegC", "Pbar", "FL/min"], "each with its unit"
    assert page.get_attribute(f'{SETTINGS} [data-factor="T"]', "placeholder") == "150 to 200"
    own_run(page, T=163, P=1.4, F=12.5)
    sheet = run_sheet(page)
    assert len(sheet) == len(before) + 1
    assert sheet[-1][:5] == [str(len(sheet)), str(len(sheet)), "163", "1.4", "12.5"]
    assert status(page) == ("1 run added at the end of the run sheet: enter its result in Run.", "ok")
    assert page.evaluate("document.activeElement.dataset.index") == str(len(before)), "its result is next to type"
    assert not page.evaluate("document.querySelector('#own-run').open"), "closed again, over the grown sheet"


def test_the_model_is_fitted_on_the_run_with_the_rest(blank_page):
    page = blank_page
    generate(page)
    practise(page)
    own_run(page, T=163, P=1.4, F=12.5)
    assert status(page) == ("1 run added at the end of the run sheet, its result simulated.", "ok")
    page.click("#go-learn")
    settled(page)
    open_statistician(page)
    runs = page.locator("#diagnostics tbody tr")
    assert runs.count() == len(run_sheet(page)), "a run of the fit like any other"


def test_in_a_study_run_in_blocks_the_page_says_what_the_run_does_where_it_is_added_and_with_the_predictions(
    blank_page,
):
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=2, n_blocks=2)
    practise(page)
    reveal(page, "#response-goal")
    page.select_option("#response-goal", "maximize")
    settled(page)
    reveal(page, "#own-run")
    page.click("#own-run > summary")
    hint = page.text_content("#own-run-hint")
    assert "it changes no effect and does not help to judge the noise, but it moves every prediction" in hint
    assert "with the rest" not in hint
    page.click("#own-run > summary")
    said = "Block 3 has one result."
    assert said not in page.text_content("#what-if-said")
    own_run(page, T=163, P=1.4, F=12.5)
    page.wait_for_function("(said) => document.querySelector('#what-if-said').textContent.includes(said)", arg=said)
    settled(page)
    assert "by its result minus the prediction there without it, divided by 3." in page.text_content("#best-out")


def test_an_interaction_left_to_the_center_runs_is_named_beside_the_predictions(blank_page):
    """Learn's best corner predicted 62.8 where the truth was 58.5, and nothing there said what the model left out."""
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=4, n_blocks=4)
    practise(page)
    reveal(page, "#response-goal")
    page.select_option("#response-goal", "maximize")
    settled(page)
    said = "The model leaves out T·P, T·F and P·F, which only the center runs tell from the differences between blocks."
    for panel in ("#what-if-said", "#best-out"):
        page.wait_for_function(
            "([panel, said]) => document.querySelector(panel).textContent.includes(said)", arg=[panel, said]
        )
    assert "T·P, T·F and P·F are confounded with the blocks but for the center runs" in page.text_content("#analysis")


def test_a_setting_left_blank_is_asked_for_and_nothing_is_added(blank_page):
    page = blank_page
    generate(page)
    before = len(run_sheet(page))
    own_run(page, T=163, P=1.4)
    assert status(page) == ("Type the setting of F the run was made at, as a number.", "todo")
    assert page.evaluate("document.activeElement.dataset.factor") == "F"
    assert len(run_sheet(page)) == before


def test_a_categorical_factor_s_level_is_chosen(blank_page):
    page = blank_page
    set_factors(page, [{"name": "T", "low": 150, "high": 200}, {"name": "S", "low": "old", "high": "new"}])
    generate(page, design_type="full_factorial")
    own_run(page, T=170, S="new")
    assert run_sheet(page)[-1][2:4] == ["170", "new"]


def test_a_mixture_is_offered_no_run_of_the_reader_s_own(blank_page):
    page = blank_page
    set_factors(page, [{"name": "Water"}, {"name": "Oil"}, {"name": "Wax"}])
    generate(page, design_type="simplex_lattice")
    assert page.is_hidden("#own-run"), "a mixture's runs are blends"


def test_the_model_leads_to_the_runs_and_their_results_in_standard_order(blank_page):
    page = blank_page
    generate(page)
    practise(page)
    page.click("#go-learn")
    settled(page)
    open_statistician(page)
    assert page.text_content("#statistician p:has(#standard-order)") == (
        "To check a number by hand:The runs and their results, in standard order"
    )
    page.click("#standard-order")
    assert page.get_attribute("#workspace", "data-phase") == "run"
    sheet = run_sheet(page)
    assert [row[0] for row in sheet] == [str(i + 1) for i in range(len(sheet))], "Yates's order"
    head = page.locator("#design-table th[aria-sort=ascending]")
    assert head.locator("button.sort").text_content().strip() == "Std order"
    assert page.evaluate("document.activeElement.textContent.trim()") == "Std order"
    top = page.locator("#design-table tr[data-run]").first.bounding_box()
    assert 0 <= top["y"] <= page.viewport_size["height"], "and the first run is on the screen"
