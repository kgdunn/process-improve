"""Runs from a model of every run, in Next (#1374).

The worked example's goal is the largest yield. A press fits a Gaussian process of every run with a result and lists
the runs where it expects the most to gain, each with why; another adds them to the run sheet, as runs of the study.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.web.e2e._page import calls, generate, last_reply, practise, reveal, settled, status
from tests.web.e2e.test_responses import three_responses
from tests.web.e2e.test_specification import window

PART = "#next-out .next__suggested"


def test_the_runs_suggested_are_listed_with_why_and_added_to_the_run_sheet(page):
    reveal(page, "#next")
    assert page.text_content(f"{PART} h4") == "Runs from a model of every run"
    page.select_option("#suggested-count", "2")
    page.click("#suggest-runs")
    page.wait_for_selector(f"{PART} tbody tr")
    heads = [head.strip() for head in page.locator(f"{PART} thead th").all_text_contents()]
    assert heads == ["Run", "Temperature", "Pressure", "Flow", "The model predicts", "Why here"]
    rows = page.locator(f"{PART} tbody tr").evaluate_all(
        "(rows) => rows.map((row) => [...row.cells].map((cell) => cell.textContent.trim()))"
    )
    assert [row[0] for row in rows] == ["1", "2"]
    assert all(row[5] in ("it looks better than the best so far", "little is known there") for row in rows)
    before = page.locator("#design-table tr[data-run]").count()
    page.click("#add-suggested")
    settled(page)
    assert page.locator("#design-table tr[data-run]").count() == before + 2
    assert calls(page, "api_add_runs")[-1]["payload"]["kind"] == "suggested"


def test_runs_that_round_to_one_run_are_shown_once_and_the_page_says_so(page):
    """The worked example's batch gathers at a corner of the region: 8 runs asked for are 2 on the run sheet (#1374)."""
    reveal(page, "#next")
    page.select_option("#suggested-count", "8")
    page.click("#suggest-runs")
    page.wait_for_selector(f"{PART} tbody tr")
    rows = page.locator(f"{PART} tbody tr")
    shown = [rows.nth(i).inner_text() for i in range(rows.count())]
    assert len(set(shown)) == len(shown), "each run shown once"
    repeated = last_reply(page, "api_suggest_runs")["result"]["repeated"]
    assert repeated > 0
    said = page.text_content(PART)
    assert "of the 8 asked for would" in said
    assert "the same as a run above once rounded as a plant sets" in said
    assert page.text_content("#add-suggested") == f"Add these {len(shown)} runs"


def test_in_a_study_run_in_blocks_the_page_says_their_shifts_are_taken_out(blank_page):
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=2, n_blocks=2)
    practise(page)
    set_goal(page, "maximize")
    page.select_option("#suggested-count", "1")
    page.click("#suggest-runs")
    page.wait_for_selector(f"{PART} tbody tr")
    assert "The shifts between the blocks are taken out of the results first" in page.text_content(PART)
    assert "one run added is a block of its own" in page.text_content(PART)


def test_what_the_reader_does_next_is_said_in_ochre(blank_page):
    """An interaction one with the blocks is said with what settles it, and a refusal can be a step to take."""
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=0, n_blocks=4)
    practise(page)
    set_goal(page, "maximize")
    page.click("#suggest-runs")
    page.wait_for_selector(f"{PART} tbody tr")
    said = page.locator(f"{PART} p.todo").text_content()
    assert "act together cannot be told from the shift between the blocks in these runs" in said
    assert "Make the 8 runs again" in said
    for todo, state in ((True, "todo"), (False, "error")):
        reply = {"ok": False, "error": "A model of every run needs more results.", "warnings": [], "todo": todo}
        page.evaluate("(reply) => window.__pi.fake('api_suggest_runs', reply)", reply)
        page.click("#suggest-runs")
        page.wait_for_function("(state) => document.querySelector('#status').dataset.state === state", arg=state)
        assert status(page) == ("A model of every run needs more results.", state)


def set_goal(page, goal: str, target: object = None) -> None:
    """Choose the response's goal in the brief, and wait for the analysis it asks for to be on the page."""
    before = page.evaluate("window.__pi.count('api_best_settings')")
    reveal(page, "#response-goal")
    page.select_option("#response-goal", goal)
    if target is not None:
        page.fill("#response-target", str(target))
    page.wait_for_function(f"window.__pi.count('api_best_settings') > {before}")
    settled(page)
    reveal(page, "#next")


def test_a_target_is_a_goal_runs_are_suggested_for_once_it_is_typed(page):
    set_goal(page, "target")
    assert not page.is_visible("#suggest-runs"), "a target not yet typed is no goal to suggest runs for"
    set_goal(page, "target", 60)
    page.click("#suggest-runs")
    page.wait_for_selector(f"{PART} tbody tr")
    sent = calls(page, "api_suggest_runs")[-1]["payload"]["spec"]["response_info"]
    assert (sent["goal"], sent["target"]) == ("target", 60)


@pytest.fixture
def studied(fresh_page: Any) -> Any:  # noqa: ANN401 - a Playwright Page
    """Return a study of three responses, its results simulated, in Learn at the section of the windows."""
    three_responses(fresh_page)
    practise(fresh_page)
    reveal(fresh_page, "#window")
    settled(fresh_page)
    return fresh_page


def suggest(page: Any) -> None:  # noqa: ANN401 - a Playwright Page
    """Ask Next for runs from a model of every run, and wait for them to be listed."""
    reveal(page, "#next")
    page.click("#suggest-runs")
    page.wait_for_selector(f"{PART} tbody tr")


def test_a_window_typed_in_learn_holds_its_response_and_each_run_says_how_surely(studied):
    page = studied
    window(page, "Cost", "high", "62")
    suggest(page)
    assert calls(page, "api_suggest_runs")[-1]["payload"]["windows"] == {"Cost": [None, 62]}
    assert last_reply(page, "api_suggest_runs")["result"]["held"] == ["Cost"]
    heads = [head.strip() for head in page.locator(f"{PART} thead th").all_text_contents()]
    assert heads[-2:] == ["Inside the windows, by the models", "Why here"]
    chances = page.locator(f"{PART} tbody tr td:nth-last-child(2)").all_text_contents()
    assert chances, "a chance for each run"
    assert all(chance.endswith("%") for chance in chances)
    said = page.text_content(PART)
    assert "the models put Cost inside the windows typed in Learn" in said
    assert "a single run scatters around them" in said
    page.click("#add-suggested")
    settled(page)
    assert calls(page, "api_add_runs")[-1]["payload"]["windows"] == {"Cost": [None, 62]}


def test_a_window_typed_after_the_runs_are_suggested_takes_them_away(studied):
    page = studied
    window(page, "Cost", "high", "62")
    suggest(page)
    reveal(page, "#window")
    window(page, "Cost", "high", "64")
    page.wait_for_selector(f"{PART} tbody tr", state="detached")
    assert page.locator("#add-suggested").count() == 0, "runs found for the old window are not added"


def test_with_no_run_inside_the_windows_the_page_says_where_the_first_run_goes(studied):
    page = studied
    window(page, "Cost", "high", "1")
    suggest(page)
    assert last_reply(page, "api_suggest_runs")["result"]["best"] is None
    assert "By the models, no run so far is inside the windows, so the first run goes where" in page.text_content(PART)
