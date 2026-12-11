"""The run sheet in Run: the runs in the order to make them, sortable by any column, each heading with its units.

A sort never loses a result: the results column is read from what the reader typed, and a
run still to do sorts last either way.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.web.e2e._page import generate, open_question, practise, reveal, run_sheet, sort_by, type_results


def sorted_on(page) -> dict[str, str]:
    """Return each column heading's aria-sort."""
    return dict(
        zip(
            page.locator("#design-table th button").all_text_contents(),
            [th.get_attribute("aria-sort") for th in page.locator("#design-table th[aria-sort]").all()],
            strict=True,
        )
    )


def test_the_runs_are_listed_in_the_order_to_make_them(page):
    assert [int(row[1]) for row in run_sheet(page)] == list(range(1, 16))
    assert sorted_on(page)["Run order"] == "ascending"


def test_a_column_heading_sorts_the_sheet_up_then_down(page):
    sort_by(page, "Temperature")
    settings = [float(row[2]) for row in run_sheet(page)]
    assert settings == sorted(settings)
    assert sorted_on(page)["Temperature"] == "ascending"
    assert sorted_on(page)["Run order"] == "none"
    sort_by(page, "Temperature")
    assert [float(row[2]) for row in run_sheet(page)] == sorted(settings, reverse=True)
    assert sorted_on(page)["Temperature"] == "descending"


#: A phone: a screen read by a finger, with no pointer to rest on a heading.
TOUCH_SCREEN = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}

#: The headings whose arrow is drawn: the mark after each heading's words, which says that it sorts.
ARROWS = """() => [...document.querySelectorAll('#design-table th[aria-sort] button.sort')]
  .filter((b) => getComputedStyle(b, '::after').opacity === '1').map((b) => b.textContent.trim())"""


def test_an_arrow_marks_the_sorted_column_and_the_heading_a_reader_is_on(page):
    """An arrow on every heading was a row of marks that said one thing."""
    reveal(page, "#design-table")
    page.mouse.move(0, 0)
    assert page.evaluate(ARROWS) == ["Run order"], "the column the sheet is sorted by, alone"
    heading = page.locator("#design-table th button.sort", has_text="Temperature")
    before = heading.bounding_box()
    heading.hover()
    assert page.evaluate(ARROWS) == ["Run order", "Temperature"], "and the one under the pointer"
    assert heading.bounding_box() == before, "the arrow keeps its room, so no column moves"
    page.mouse.move(0, 0)
    page.locator("#design-table th button.sort", has_text="Run order").focus()
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.textContent.trim()") == "Temperature"
    assert page.evaluate(ARROWS) == ["Run order", "Temperature"], "or the one the keyboard is on"


@pytest.mark.parametrize("context_options", [TOUCH_SCREEN])
def test_on_a_touch_screen_every_heading_keeps_its_arrow(page):
    """No pointer rests on a heading there, so nothing else would say that it sorts."""
    reveal(page, "#design-table")
    assert page.evaluate("matchMedia('(hover: none)').matches")
    assert page.evaluate(ARROWS) == page.locator("#design-table th button.sort").all_text_contents()


def test_runs_still_to_do_sort_last_either_way(page):
    type_results(page, {0: "", 1: ""})
    for _ in range(2):
        sort_by(page, "Yield")
        results = [row[-1] for row in run_sheet(page)]
        assert results[-2:] == ["", ""]
        assert all(results[:-2])


def test_each_heading_carries_its_units_and_the_response_is_named_as_the_reader_names_it(page):
    units = page.locator("#design-table thead th[aria-sort]").evaluate_all(
        "ths => ths.map((th) => th.querySelector('.col-unit')?.textContent ?? '')"
    )
    assert units == ["", "", "degC", "bar", "L/min", "%"]
    open_question(page)
    page.fill("#response", "Yield of the reactor")
    assert page.locator("#design-table thead th button.sort").last.text_content() == "Yield of the reactor"
    assert page.get_attribute('#design-table input[data-index="0"]', "aria-label") == "Yield of the reactor, run 1"


#: The run sheet's head under and over its names: the column groups, and each factor's range and response's goal.
HEAD = """(t) => [...t.tHead.rows].filter((tr) => !tr.querySelector('th[aria-sort]'))
  .map((tr) => [...tr.cells].map((cell) => [cell.textContent, cell.colSpan]))"""

#: Each run's place on the sheet by its run order, whether its row is picked out as the best so far, and the results
#: marked as missing their goal, by their run order.
MARKS = """(t) => ({
  best: [...t.querySelectorAll('tr.run-best')].map((tr) => tr.dataset.run),
  misses: [...t.querySelectorAll('td.misses input')].map((box) => Number(box.value)),
  legend: !document.querySelector('#sheet-legend').hidden,
})"""


def test_the_head_groups_the_columns_and_writes_each_range_and_goal_in_words(page):
    groups, goals = page.eval_on_selector("#design-table", HEAD)
    assert groups == [["", 2], ["Factors: what we set", 3], ["Responses", 1]], "the orders stand apart, under no group"
    assert goals == [
        ["Range or goal", 1],
        ["", 1],
        ["150 to 200", 1],
        ["1 to 3", 1],
        ["10 to 20", 1],
        ["highest", 1],
    ], "the units are under the names; Yield is maximized, with no window typed"


def test_a_result_outside_its_window_is_marked_and_the_best_run_is_picked_out(page):
    yields = [float(row[-1]) for row in run_sheet(page)]
    marks = page.eval_on_selector("#design-table", MARKS)
    assert marks["misses"] == [], "with no window, nothing misses"
    assert not marks["legend"]
    [best] = marks["best"]
    assert float(run_sheet(page)[int(best) - 1][-1]) == max(yields), "the run with the highest Yield, its goal"
    assert page.text_content("#design-table tr.run-best .best-so-far").strip() == "best so far"

    reveal(page, "#window")
    page.fill('#window-limits tr[data-response="Yield"] [name="low"]', "60")
    page.wait_for_function(
        "document.querySelector('#design-table .sheet-goals td[data-response]').textContent === 'at least 60'"
    )
    marks = page.eval_on_selector("#design-table", MARKS)
    assert sorted(marks["misses"]) == sorted(y for y in yields if y < 60), "each result under the window, and no other"
    assert marks["legend"]
    reveal(page, "#design-table")
    missed = page.locator("#design-table td.misses").first
    assert missed.locator(".visually-hidden").text_content() == " misses its goal", "said to a screen reader too"


#: Where the What-if rows sit in the run sheet: whether they come before the runs, and the left edge of each cell of
#: the What-if row and of each heading over the runs, by the column's name.
PLACED = """(t) => {
  const body = t.querySelector('#what-if-settings');
  const left = (cell) => Math.round(cell.getBoundingClientRect().left);
  const heads = [...t.querySelectorAll('thead th[aria-sort]')];
  const row = t.querySelector('#what-if-settings tr.what-if-row');
  return {
    first: body.compareDocumentPosition(t.querySelector('tr[data-run]')) === Node.DOCUMENT_POSITION_FOLLOWING,
    heads: Object.fromEntries(heads.map((th) => [th.querySelector('button.sort').textContent, left(th)])),
    cells: Object.fromEntries([...row.querySelectorAll('[data-factor], [data-response]')]
      .map((cell) => [cell.dataset.factor ?? cell.dataset.response, left(cell)])),
    predicted: row.querySelector('[data-response]').textContent,
  };
}"""


def test_what_if_sits_over_the_runs_in_their_columns_whatever_the_sort(page):
    reveal(page, "#design-table")
    page.wait_for_selector("#what-if-settings .goal-bar")
    placed = page.eval_on_selector("#design-table", PLACED)
    assert placed["first"], "the What-if rows come before the runs"
    assert placed["cells"] == {name: placed["heads"][name] for name in ("Temperature", "Pressure", "Flow", "Yield")}
    assert placed["predicted"] == page.text_content("#what-if-settings .what-if-value strong").rstrip("%")
    sort_by(page, "Yield")
    assert page.eval_on_selector("#design-table", PLACED)["first"], "and stay on top when a heading sorts the runs"


def test_learn_points_to_the_what_if_row_over_the_runs(page):
    reveal(page, "#where")
    assert page.is_visible("#what-if-link"), "Where to run has the way to it"
    page.click("#to-what-if")
    assert page.get_attribute("#workspace", "data-phase") == "run"
    page.wait_for_function(
        "(() => { const box = document.querySelector('#what-if-settings').getBoundingClientRect();"
        " return box.top < innerHeight && box.bottom > 0; })()"
    )


FOLD = "#run-how"


def test_a_study_that_opens_with_every_result_in_folds_how_results_come_in(page):
    """The worked example has nothing to enter: its run sheet comes sooner, and the fold is a press away."""
    page.click("#go-run")
    assert page.get_attribute(FOLD, "open") is None
    assert page.text_content(f"{FOLD} > summary") == "Enter or simulate results"
    assert page.is_hidden("#tab-simulate")
    assert page.is_visible("#run-source"), "where the results came from is still said, under the fold"
    page.click(f"{FOLD} > summary")
    assert page.is_visible("#tab-simulate")
    assert page.is_visible("#simulate")


def test_a_new_run_sheet_has_how_results_come_in_open_and_simulating_leaves_it_open(blank_page):
    page = blank_page
    generate(page)
    assert page.get_attribute(FOLD, "open") is not None, "runs wait for their results"
    practise(page)
    page.click("#go-run")
    assert page.get_attribute(FOLD, "open") is not None, "it does not shut under a hand that is simulating"
    assert page.is_visible("#simulate")


def test_a_typed_result_survives_a_sort(page):
    type_results(page, {3: "123.5"})
    sort_by(page, "Yield")
    assert run_sheet(page)[-1][-1] == "123.5", "the largest result, sorted last"


def test_the_run_sheet_downloads_as_csv_with_its_results(page):
    """Made in the page, without Python: the columns as listed, a line a run, each result in its response's column."""
    reveal(page, "#csv")
    asked = page.evaluate("window.__pi.calls.length")
    with page.expect_download() as caught:
        page.click("#csv")
    saved = caught.value
    assert saved.suggested_filename == "box_behnken-15-runs.csv"
    lines = Path(saved.path()).read_bytes().decode().split("\r\n")
    assert lines[0] == "Std order,Run order,Temperature,Pressure,Flow,Yield"
    assert len(lines) == 17, "the headings, fifteen runs, and the last line's end"
    assert all(line.split(",")[-1] for line in lines[1:16]), "every run has its result"
    assert page.evaluate("window.__pi.calls.length") == asked, "Python is not asked"


def test_the_run_sheet_is_left_for_second_opinion_as_its_link_is_followed(page):
    """The link opens the review page in a new tab; the runs cross in the browser's storage, and Python is not asked."""
    reveal(page, "#second-opinion")
    link = page.locator("#second-opinion")
    assert link.inner_text() == "Get a second opinion"
    opens = [link.get_attribute(name) for name in ("href", "target", "rel")]
    assert opens == ["second-opinion/#runs", "_blank", "noopener"], "a link, so no pop-up has to be allowed"
    asked = page.evaluate("window.__pi.calls.length")
    page.evaluate("document.querySelector('#second-opinion').addEventListener('click', (e) => e.preventDefault())")
    link.click()
    handed = json.loads(page.evaluate("localStorage.getItem('second-opinion-runs')"))
    lines = handed["text"].split("\r\n")
    assert lines[0] == "Std order,Run order,Temperature,Pressure,Flow,Yield"
    assert len(lines) == 17, "the headings, fifteen runs, and the last line's end"
    assert handed["title"], "the study's title is the review's"
    assert page.evaluate("window.__pi.calls.length") == asked, "Python is not asked"


#: Each result's button on the run sheet: its run's place, whether it is pressed, and whether its result is struck.
ASIDE = """() => [...document.querySelectorAll('#design-table button.aside-toggle')].map((b) => [
  Number(b.dataset.index), b.getAttribute('aria-pressed'),
  b.previousElementSibling.classList.contains('aside'), b.hidden])"""


def test_a_result_left_out_of_the_fit_from_the_run_sheet_is_kept_there_and_struck_through(page):
    """The model is fitted without it; the result stays on the sheet, and Learn says it was left out."""
    reveal(page, "#design-table")
    before = run_sheet(page)
    button = page.locator('#design-table button.aside-toggle[data-index="2"]').first
    assert button.get_attribute("aria-label") == "Leave Yield, run 3 out of the fit"
    page.locator('#design-table input[data-response][data-index="2"]').first.hover()
    button.click()
    page.wait_for_selector("#aside-runs", state="attached")
    assert page.text_content("#aside-runs").startswith("Run 3 is set aside: the model is fitted without it.")
    marked = [row for row in page.evaluate(ASIDE) if row[0] == 2]
    assert marked == [[2, "true", True, False]], "pressed, and its result struck through"
    assert button.get_attribute("aria-label") == "Put Yield, run 3 back in the fit"
    assert run_sheet(page) == before, "the result is kept on the sheet"
    button.click()
    page.wait_for_selector("#aside-runs", state="detached")
    assert [row for row in page.evaluate(ASIDE) if row[0] == 2] == [[2, "false", False, False]]


def test_a_result_set_aside_in_learn_is_marked_on_the_run_sheet_and_a_blank_one_has_no_button(page):
    reveal(page, "#design-table")
    type_results(page, {0: ""})
    assert page.evaluate(ASIDE)[0][3] is True, "nothing to leave out yet"
    page.click("#go-learn")
    page.locator("#analysis details.diagnostics > summary").click()
    page.locator("#analysis details.diagnostics button", has_text="Set aside").nth(1).click()
    page.wait_for_selector("#aside-runs", state="attached")
    reveal(page, "#design-table")
    assert sum(row[1] == "true" and row[2] for row in page.evaluate(ASIDE)) == 1, "the one Learn set aside"
