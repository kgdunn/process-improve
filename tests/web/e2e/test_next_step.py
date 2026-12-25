"""The next step, in Learn: what the results call for, a new study further along, and runs added to this one.

Once every run has its result, Learn says what the results call for next, with one button that does it:
runs added to the study, confirmation runs at the optimum, or a new study with its ranges moved or
widened. When the best settings sit at the ends of the ranges and the model predicts better past them,
the new study's ranges move along the steepest ascent, and it starts in Design. Learn also offers the
ways of adding runs that suit the design: a fold-over for a fraction whose main effects are aliased with
two-factor interactions, center runs for a two-level design with none, and others. The runs added go at
the end of the run sheet; the runs before keep their results.
"""

from __future__ import annotations

import re

import pytest

from tests.web._support import FACTORS
from tests.web.e2e._page import (
    calls,
    choose,
    enter_results,
    factor_table,
    generate,
    headers,
    last_reply,
    name_response,
    open_library,
    practise,
    reveal,
    run_sheet,
    saved_studies,
    set_factors,
    settled,
    status,
    study_menu,
    type_results,
)


def num(x: float) -> str:
    """Write a number as the page's tables do: four significant figures, no trailing zeros."""
    return f"{float(f'{x:.4g}'):g}"


def next_rows(page) -> list[list[str]]:
    """Read the table of the next study's ranges as the reader sees it."""
    return page.evaluate(
        "() => [...document.querySelectorAll('#next-out .next__called table tbody tr')]"
        ".map((tr) => [...tr.cells].map((c) => c.textContent))"
    )


def price(page, part: str = ".next__called") -> str | None:
    """Return the price a part of the next step states, in runs, or None when it states none."""
    return page.evaluate("(part) => document.querySelector(`#next-out ${part} .price`)?.textContent ?? null", part)


def offered(page) -> list[str]:
    """Return the kinds of the ways of adding runs Learn offers, in its order."""
    return page.evaluate("() => [...document.querySelectorAll('#next-out .offer')].map((o) => o.dataset.kind)")


def add(page, kind: str) -> None:
    """Press the button of one way of adding runs, as a reader would, and wait for the page to settle."""
    reveal(page, "#next")
    page.click(f'#next-out .offer[data-kind="{kind}"] button.button')
    settled(page)


# --------------------------------------------------------------------------- a new study further along
def called_for(page) -> str | None:
    """Return the step the results call for, as the next step's first part marks it, or None."""
    reveal(page, "#next")
    return page.evaluate("() => document.querySelector('#next-out .next__called')?.dataset.action ?? null")


def practise_on(page, scenario: str) -> None:
    """Simulate the run sheet's results from one of the page's processes, as a reader practicing would."""
    reveal(page, "#panel-simulate")
    page.click("#tab-simulate")
    page.select_option("#scenario", scenario)
    page.click("#simulate")
    settled(page)


def do_what_is_called_for(page) -> None:
    """Press the button of what the results call for, as a reader would, and wait for the page to settle."""
    reveal(page, "#next")
    page.click("#next-out .next__called button.button")
    settled(page)


def test_the_worked_example_s_results_call_for_a_new_study_further_along(page, first_paint):
    assert called_for(page) == "move_region"
    assert page.text_content("#h-next") == "The next step"
    assert page.text_content("#next-out .next__called h4") == "What the results call for"
    assert headers(page, "#next-out .next__called table") == ["Factor", "Range now", "Next study"]
    moved = {r["name"]: r for r in first_paint["next"]["recommendation"]["ranges"]}
    assert next_rows(page) == [
        ["Temperature", "150 to 200 degC", "175 to 225 degC"],
        ["Pressure", "1 to 3 bar", f"{num(moved['Pressure']['low'])} to {num(moved['Pressure']['high'])} bar"],
        ["Flow", "10 to 20 L/min", "10 to 20 L/min"],
    ]
    assert page.is_hidden("#next-out .next__why p"), "why, and what then, are folded until opened"
    assert offered(page) == [], "its Box-Behnken design fits the full quadratic with runs to spare"


def test_the_next_step_lies_inside_its_card(page):
    reveal(page, "#next")
    card = page.locator("#next").bounding_box()
    parts = page.locator("#next-out > div").all()
    assert parts, "the new study further along"
    for part in parts:
        assert part.bounding_box()["width"] > card["width"] / 2, "each part spans the card, not a numbered badge"
    for inside in (page.locator("#next-out .next__called table"), page.locator("#next-study")):
        box = inside.bounding_box()
        assert card["x"] <= box["x"]
        assert box["x"] + box["width"] <= card["x"] + card["width"]
        assert card["y"] <= box["y"]
        assert box["y"] + box["height"] <= card["y"] + card["height"], "below the card, as on a tablet before"


def test_the_new_study_opens_in_design_with_the_moved_ranges(page):
    reveal(page, "#next")
    page.click("#next-study")
    settled(page)
    assert page.get_attribute("#workspace", "data-phase") == "plan"
    table = factor_table(page)
    assert [f["name"] for f in table] == ["Temperature", "Pressure", "Flow"]
    assert (table[0]["low"], table[0]["high"]) == ("175", "225")
    assert (table[2]["low"], table[2]["high"]) == ("10", "20")
    assert page.input_value("#response") == "Yield", "the brief is this study's"
    assert page.input_value("#design-type") == "box_behnken"
    assert page.evaluate("document.querySelector('#run-out').hidden"), "its runs are not made yet"
    assert status(page) == ("A new study, its ranges moved: check they are safe to run, then make its run sheet.", "ok")


# --------------------------------------------------------------------------- runs added to this study
def test_a_fraction_is_folded_over_with_its_results_kept(blank_page):
    page = blank_page
    generate(page, design_type="fractional_factorial", resolution=3, n_center_points=3)
    practise(page)
    before = [row[-1] for row in run_sheet(page)]
    assert len(before) == 7
    reveal(page, "#next")
    assert offered(page)[0] == "foldover"
    add(page, "foldover")
    sheet = run_sheet(page)
    assert len(sheet) == 11
    assert headers(page)[:3] == ["Std order", "Run order", "Block"]
    assert [row[-1] for row in sheet[:7]] == before, "the results before stay with their runs"
    assert all(row[-1] != "" for row in sheet[7:]), "a practice study's runs added are simulated"
    assert [row[2] for row in sheet] == ["1"] * 7 + ["2"] * 4
    assert status(page) == ("4 runs added at the end of the run sheet, their results simulated.", "ok")
    reveal(page, "#design-summary")
    summary = page.text_content("#design-summary")
    assert "Runs 8 to 11 fold the design over" in summary
    assert "11 runs, 3 of them at the center of the ranges, in random run order." in summary
    assert "No main effect or two-factor interaction is fully aliased with another." in summary  # the full 2^3 now
    assert page.is_hidden("#design-stale"), "the plan is the grown study's runs, so the run sheet is up to date"
    assert page.input_value("#design-type") == "given"
    fit = calls(page, "api_analyze_runs")[-1]["payload"]
    assert len(fit["responses"]) == 11
    assert "foldover" not in offered(page), "its main effects are clear now"


def test_runs_added_to_a_real_study_wait_in_run_for_their_results(blank_page):
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=0)
    type_results(page, {i: 50 + i for i in range(8)})
    reveal(page, "#next")
    assert "center" in offered(page)
    add(page, "center")
    assert page.get_attribute("#workspace", "data-phase") == "run"
    sheet = run_sheet(page)
    assert len(sheet) == 11
    assert [row[-1] for row in sheet[8:]] == ["", "", ""]
    assert [row[2:5] for row in sheet[8:]] == [["175", "2", "15"]] * 3
    assert "Block" not in headers(page), "center runs are no block of their own"
    assert status(page) == ("3 runs added at the end of the run sheet: enter their results in Run.", "ok")
    saved = saved_studies(page, lambda s: bool(s) and len(s[0]["design"]["rows"]) == 11)
    assert len(saved[0]["design"]["rows"]) == 11, "the grown study is saved"
    assert saved[0]["responses"][:8] == [50 + i for i in range(8)]


def test_a_refusal_to_add_runs_says_why(blank_page):
    """The refusal stays on the status line when the charts of the analysis before it are drawn after it.

    The analysis says it is complete before its charts are drawn, and the next step is on the page by
    then, so a reader can ask for runs while the charts are on their way; the race is staged here.
    """
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=0)
    plotted = page.evaluate("window.__pi.count('api_plots')")
    page.evaluate("window.__pi.hold('api_plots')")
    enter_results(page, {i: 50 + i for i in range(8)})
    page.wait_for_function(f"window.__pi.count('api_plots') > {plotted}")  # the charts are asked for, and held
    refused = {"ok": False, "error": "Center runs would fall outside your limits on the settings.", "warnings": []}
    page.evaluate("(reply) => window.__pi.fake('api_add_runs', reply)", refused)
    reveal(page, "#next")
    page.click('#next-out .offer[data-kind="center"] button.button')
    page.wait_for_function("document.querySelector('#status').dataset.state === 'error'")
    page.evaluate("window.__pi.release('api_plots')")
    page.wait_for_function("document.querySelectorAll('#charts .js-plotly-plot').length > 1")  # the charts are drawn
    settled(page)
    assert status(page) == ("Center runs would fall outside your limits on the settings.", "error")
    assert len(run_sheet(page)) == 8, "the run sheet is as it was"


def test_runs_added_to_a_study_left_meanwhile_stay_out_of_the_study_opened(blank_page):
    """A study opened from Your studies while another's runs are added keeps its own run sheet: the reply is dropped."""
    page = blank_page
    generate(page, design_type="ccd", n_center_points=2)
    opened = len(run_sheet(page))
    study_menu(page, "#new-study")
    set_factors(page, FACTORS)
    generate(page, design_type="full_factorial", n_center_points=0)
    type_results(page, {i: 50 + i for i in range(8)})
    page.evaluate("window.__pi.hold('api_add_runs')")
    reveal(page, "#next")
    page.click('#next-out .offer[data-kind="center"] button.button')
    assert status(page) == ("Adding the runs...", "busy")
    open_library(page)
    page.click("#library-list >> text=Central composite (CCD) in T, P and F")
    page.evaluate("window.__pi.release('api_add_runs')")
    settled(page)
    assert len(run_sheet(page)) == opened, "the runs added to the other study are not this one's"
    assert page.is_hidden("#status"), "nothing is being added any more"
    saved = saved_studies(page, lambda studies: len(studies) == 2)
    assert sorted(len(s["design"]["rows"]) for s in saved) == [8, opened], "each study is kept as it was"


def test_runs_chosen_for_main_effects_and_squares_are_analyzed_with_them_here_and_when_reopened(blank_page):
    page = blank_page
    set_factors(page, [{"name": name, "low": 0, "high": 10} for name in ("V", "W", "X", "Y", "Z")])
    page.check('input[name="aim"][value="main_quadratic"]')
    generate(page, design_type="plackett_burman", n_center_points=0)
    practise(page)
    add(page, "optimal")

    def analyzed() -> tuple[list[str], int]:
        found = last_reply(page, "api_analyze_runs")["result"]
        return [c["term"] for c in found["coefficients"]], found["summary"]["df_residual"]

    terms, spare = analyzed()
    assert {"V", "I(V ** 2)", "I(Z ** 2)"} <= set(terms)
    assert "V:W" not in terms
    assert spare >= 4
    saved_studies(page, lambda kept: bool(kept) and len(kept[0]["design"]["rows"]) == len(run_sheet(page)))
    page.reload()
    page.wait_for_function("window.__pi?.count('api_analyze_runs') >= 1 && window.__pi.idle()")
    assert analyzed() == (terms, spare)


@pytest.mark.parametrize(
    ("more", "effects"),
    [({}, (4, -3, 2)), ({"n_blocks": 2, "n_center_points": 2}, (4, -3, 2)), ({}, (4, 0, 2))],
    ids=["one block", "two blocks", "no effect of P alone"],
)
def test_next_gives_no_interval_made_of_rounding(blank_page, more, effects):
    """It said that the mean of 3 runs "should fall between 65 and 65"."""
    page = blank_page
    generate(page, **{"design_type": "full_factorial", "n_center_points": 0, **more})
    reveal(page, "#response-goal")
    page.select_option("#response-goal", "maximize")
    at = headers(page, "#design-table")
    t_at, p_at = (next(i for i, head in enumerate(at) if head.strip().startswith(name)) for name in "TP")
    results = {}
    for i, row in enumerate(run_sheet(page)):
        t, p = (float(row[t_at]) - 175) / 25, float(row[p_at]) - 2
        results[i] = 60 + effects[0] * t + effects[1] * p + effects[2] * t * p
    type_results(page, results)
    assert called_for(page) is None
    said = page.text_content("#next-out")
    assert "so these runs leave no noise to judge by" in said
    assert "should fall between" not in said
    assert "stands out from the noise" not in said


@pytest.mark.parametrize("alike", [False, True], ids=["a formula", "all alike"])
def test_no_panel_quotes_a_noise_or_a_test_made_of_rounding(blank_page, alike):
    """Next quoted a standard deviation of 1.023e-13 where Learn said that these runs leave no noise to judge by."""
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=3)
    reveal(page, "#response-goal")
    page.select_option("#response-goal", "maximize")
    at = [[float(v) for v in row[2:4]] for row in run_sheet(page)]
    type_results(page, {i: 50 if alike else 60 + 4 * (t - 175) / 25 - 3 * (p - 2) for i, (t, p) in enumerate(at)})
    assert called_for(page) is None
    said = page.text_content("#next-out")
    assert "so these runs leave no noise to judge by" in said
    assert "Make some of the runs again" in said
    for phase in ("#next", "#analysis", "#what-if", "#best"):
        text = page.text_content(phase)
        assert not re.search(r"\de-\d", text.split("Show Python code")[0]), f"rounding in {phase}"
        assert "stands out from the noise" not in text


def test_runs_simulated_for_a_study_left_meanwhile_stay_out_of_the_new_one(blank_page):
    """A new study, started while the runs added are simulated, drops the simulation: it has no run sheet."""
    page = blank_page
    generate(page, design_type="fractional_factorial", resolution=3, n_center_points=3)
    practise(page)
    page.evaluate("window.__pi.hold('api_simulate')")
    simulated = page.evaluate("window.__pi.count('api_simulate')")
    reveal(page, "#next")
    page.click('#next-out .offer[data-kind="foldover"] button.button')
    page.wait_for_function(f"window.__pi.count('api_simulate') > {simulated}")  # the runs are added, and simulated
    study_menu(page, "#new-study")
    page.evaluate("window.__pi.release('api_simulate')")
    settled(page)
    assert page.get_attribute("#workspace", "data-phase") == "plan"
    assert page.is_hidden("#run-out")
    assert page.is_hidden("#status")


def test_a_mixture_shows_no_next_step(fresh_page):
    """A mixture's blends take none of the ways of adding runs, and its best settings are not searched."""
    page = fresh_page
    set_factors(page, [{"name": "Water"}, {"name": "Oil"}, {"name": "Wax"}])
    choose(page, design_type="simplex_lattice")
    generate(page)
    practise(page)
    reveal(page, "#analysis")
    assert page.is_hidden("#next")
    assert calls(page, "api_next_runs") == []


# --------------------------------------------------------------------------- following the results
def test_a_practice_study_follows_its_results_to_a_confirmed_optimum(blank_page):
    """Curvature at the center calls for axial runs; the response surface, for confirmation runs; they agree."""
    page = blank_page
    name_response(page, "Yield", "%", goal="maximize")
    generate(page, design_type="full_factorial", n_center_points=3)
    practise_on(page, "optimum")
    assert called_for(page) == "augment_to_rsm"
    assert price(page) == "8 more runs: 19 in this study."
    do_what_is_called_for(page)
    assert len(run_sheet(page)) == 19
    assert status(page) == ("8 runs added at the end of the run sheet, their results simulated.", "ok")
    assert calls(page, "api_add_runs")[-1]["payload"]["kind"] == "recommended"
    assert called_for(page) == "confirm"
    assert price(page) == "3 more runs: 22 in this study."
    assert headers(page, "#next-out .next__called table") == ["Factor", "Setting"]
    do_what_is_called_for(page)
    assert len(run_sheet(page)) == 22
    assert status(page) == (
        "3 confirmation runs added at the settings the results call for, their results simulated.",
        "ok",
    )
    assert called_for(page) == "stop"
    assert page.locator("#next-out .next__called .actions button").count() == 0, (
        "a study that stops has no step to press"
    )
    assert price(page) is None, "and no runs to pay for"


def test_each_move_states_its_price_in_runs_beside_the_runs_the_study_has(blank_page):
    """A way of adding runs says how many it adds and what the study then holds; no budget is set against it."""
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=0)
    enter_results(page, {i: 50 + i for i in range(8)})
    settled(page)
    reveal(page, "#next")
    assert "center" in offered(page)
    assert price(page, '.offer[data-kind="center"]') == "3 more runs: 11 in this study."
    words = page.locator('#next-out .offer[data-kind="center"] p').all_text_contents()
    assert words[-1] == "3 more runs: 11 in this study.", "the price is under what the runs are for"
    add(page, "center")
    assert len(run_sheet(page)) == 11
    again = [price(page, f'.offer[data-kind="{kind}"]') for kind in offered(page)]
    assert all(said.endswith(" in this study.") and " more run" in said for said in again)
    assert all(int(said.split(": ")[1].split(" ")[0]) > 11 for said in again), "counted from the 11 runs it has now"


def test_a_move_shows_its_runs_before_they_are_made_each_with_what_it_is_for(blank_page):
    """Under a move's price: its runs in a table, and a picture of where they sit among the runs made."""
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=0)
    enter_results(page, {i: 50 + i for i in range(8)})
    settled(page)
    reveal(page, "#next")
    fold = page.locator('#next-out .offer[data-kind="center"] details.next__runs')
    assert fold.locator("summary").text_content() == "See these 3 runs before they are made"
    fold.locator("summary").click()
    assert headers(page, '#next-out .offer[data-kind="center"] .next__runs table') == ["T", "P", "F", "What it is for"]
    rows = fold.locator("tbody tr")
    assert rows.count() == 3
    assert rows.first.locator("td").all_text_contents() == [
        "175 degC",
        "2 bar",
        "15 L/min",
        "At the center of the ranges: it shows curvature, and how much runs differ.",
    ]
    picture = fold.locator("svg.space")
    assert picture.locator(".space__edge").count() == 12, "a cube for three factors"
    assert picture.locator(".space__run").count() == 8, "the corners the runs took"
    assert picture.locator(".space__new").count() == 1, "three runs at one setting are one point"
    middle = picture.evaluate(
        """(svg) => {
          const box = (one) => one.getBoundingClientRect();
          const corners = [...svg.querySelectorAll('.space__run')].map(box);
          const added = box(svg.querySelector('.space__new'));
          const middle = (one, side, size) => one[side] + one[size] / 2;
          const mean = (side, size) => corners.reduce((sum, one) => sum + middle(one, side, size), 0) / corners.length;
          const off = (side, size) => Math.abs(middle(added, side, size) - mean(side, size));
          return [off('left', 'width'), off('top', 'height')];
        }"""
    )
    assert max(middle) < 1.5, "the center run is drawn at the middle of the cube"
    assert picture.get_attribute("aria-label").startswith("Where these runs sit among the runs made, over T, P and F")
    assert len(run_sheet(page)) == 8, "nothing is added by looking"


def test_two_factors_are_drawn_as_a_square_and_a_factor_with_levels_has_no_picture(blank_page):
    page = blank_page
    set_factors(page, FACTORS[:2])
    generate(page, design_type="full_factorial", n_center_points=0)
    enter_results(page, {i: 50 + i for i in range(4)})
    settled(page)
    reveal(page, "#next")
    fold = page.locator('#next-out .offer[data-kind="center"] details.next__runs')
    fold.locator("summary").click()
    assert fold.locator("svg.space .space__edge").count() == 4, "a square for two factors"
    assert fold.locator("svg.space .space__run").count() == 4

    supplier = {"name": "Supplier", "low": "A", "high": "B", "units": "", "type": "categorical"}
    set_factors(page, [*FACTORS[:2], supplier])
    generate(page, design_type="full_factorial", n_center_points=0)
    enter_results(page, {i: 50 + i for i in range(8)})
    settled(page)
    reveal(page, "#next")
    folds = page.locator("#next-out details.next__runs")
    assert folds.count() >= 1
    assert page.locator("#next-out svg.space").count() == 0, "a factor with levels has no place on an axis"
    assert folds.first.locator("table").count() == 1, "the runs are still listed"


@pytest.mark.parametrize("context_options", [{"viewport": {"width": 390, "height": 844}, "is_mobile": True}])
def test_on_a_phone_a_move_s_runs_fit_the_screen(blank_page):
    page = blank_page
    generate(page, design_type="full_factorial", n_center_points=0)
    enter_results(page, {i: 50 + i for i in range(8)})
    settled(page)
    reveal(page, "#next")
    page.locator('#next-out .offer[data-kind="center"] details.next__runs summary').click()
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def test_a_new_study_s_runs_are_counted_apart(page):
    """The worked example's results call for a new study: its price is that study's own runs."""
    reveal(page, "#next")
    assert called_for(page) == "move_region"
    assert price(page) == "A new study: 15 runs with this study's design."


def test_a_run_without_its_result_holds_the_next_step_back(blank_page):
    page = blank_page
    name_response(page, "Yield", "%", goal="maximize")
    generate(page, design_type="full_factorial", n_center_points=0)
    type_results(page, {i: 50 + i for i in range(7)})
    reveal(page, "#next")
    assert called_for(page) is None
    assert page.text_content("#next-out > p.hint") == "Once every run has its result, the results say what to run next."


def test_a_study_in_which_nothing_stands_out_widens_its_ranges_once(blank_page):
    """Its next study starts with wider ranges; the run sheet made for it says so, and the next step reads it."""
    page = blank_page
    set_factors(page, [*FACTORS, {"name": "S", "low": -1, "high": 1}])
    name_response(page, "Yield", "%", goal="maximize")
    generate(page, design_type="full_factorial", n_center_points=3)
    practise_on(page, "nothing")
    assert called_for(page) == "widen_ranges"
    do_what_is_called_for(page)
    assert status(page) == (
        "A new study, its ranges widened: check they are safe to run, then make its run sheet.",
        "ok",
    )
    assert next((f["low"], f["high"]) for f in factor_table(page)) == ("137.5", "212.5")
    generate(page)
    practise_on(page, "nothing")
    assert calls(page, "api_next_runs")[-1]["payload"]["spec"]["options"]["widened"] is True


def test_the_factors_of_the_worked_example_are_the_brief_s(first_paint):
    """The worked example's factors are the ones the tests above move, over the ranges tests/web/_support.py has."""
    factors = first_paint["inputs"]["design"]["factors"]
    assert [f["name"] for f in factors] == ["Temperature", "Pressure", "Flow"]
    assert [(f["low"], f["high"], f["units"]) for f in factors] == [(f["low"], f["high"], f["units"]) for f in FACTORS]
