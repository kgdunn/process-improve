"""Learn opens with the answer: the settings to run and what the model expects there, before the evidence.

The answer is worded from the best settings the page already finds, so its numbers are the panel's own. Each
setting has a line of its own: its factor, its value with its units, and where the value sits in the factor's
range. With no goal to reach there are no settings to state, and the answer is what matters most among the factors.
Under the answer, when it is asked for, is how the answer was found.
"""

from __future__ import annotations

import pytest

from tests.web.e2e._page import (
    WIDE_FONT,
    candidates_done,
    generate,
    name_response,
    open_question,
    open_statistician,
    practise,
    reveal,
    set_factors,
    settled,
)

RUN = "Run at these settings"
EXPECT = "The model predicts the highest Yield there: "
SETTINGS = "#answer-settings > div"


def settings(page) -> list[list[str]]:
    """Return the answer's settings, a line each: the factor, and its value with its units."""
    return page.locator(SETTINGS).evaluate_all(
        "(rows) => rows.map((row) => [row.querySelector('dt').textContent,"
        " row.querySelector('.answer__value').textContent])"
    )


def test_learn_opens_with_where_to_run_and_what_to_expect_in_the_panel_s_own_numbers(page):
    assert page.get_attribute("#workspace", "data-phase") == "learn"
    run, expect = page.text_content("#answer-run"), page.text_content("#answer-expect")
    assert run == RUN
    assert expect.startswith(EXPECT)

    # Each number is the panel's, to the digit: every setting of its table, its prediction, and its interval.
    listed = settings(page)
    assert [name for name, _ in listed] == ["Temperature", "Pressure", "Flow"], "a line a factor, in the form's order"
    assert listed[:2] == [["Temperature", "200 degC"], ["Pressure", "1 bar"]]
    assert listed == page.locator("#best-out table").first.locator("tbody tr").evaluate_all(
        "(rows) => rows.map((row) => [row.cells[0].textContent, row.cells[1].textContent])"
    )
    predicted = page.text_content("#best-out .lead").rsplit(": ", 1)[1].rstrip(".")
    assert f"{EXPECT}{predicted} (" in expect
    label, interval = page.locator("#best-out .known-table tbody tr").first.evaluate(
        "(row) => [row.cells[0].textContent, row.cells[1].textContent]"
    )
    assert label == "95% confidence interval for the mean"
    assert expect.endswith(f"({label}: {interval}).")


@pytest.mark.parametrize(
    ("context_options", "within"),
    [
        ({"viewport": {"width": 1440, "height": 900}}, 340),
        ({"viewport": {"width": 390, "height": 844}, "is_mobile": True}, 844),
    ],
    ids=["a laptop", "a phone"],
)
def test_the_answer_is_at_the_top_of_learn(page, within):
    """Under 340 px from the top on a laptop; on a phone, its words and each setting's line within the first screen.

    Over it are the bar, the study's name, the worked example's banner and the question's line.

    The picture of the runs follows them on a phone, where there is no room beside the words.
    """
    box = page.locator("#answer").bounding_box()
    last = page.locator("#answer-settings").bounding_box()
    edge = box["y"] if within == 340 else last["y"] + last["height"]
    assert edge < within
    assert box["y"] < page.locator("#analysis").bounding_box()["y"], "before the evidence"
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def test_the_answer_leads_to_the_panel_of_the_best_settings(page):
    page.click("#answer-more")
    assert page.evaluate("document.activeElement.id") == "best"
    top = page.locator("#best").bounding_box()["y"]
    assert 0 <= top < 400, "the best settings, under the bar"


def test_the_answer_leads_to_the_what_if_row_to_try_other_settings(page):
    assert page.text_content("#answer-what-if") == "Try other settings"
    page.click("#answer-what-if")
    assert page.get_attribute("#workspace", "data-phase") == "run", "the What-if row is over the runs, in Run"
    page.wait_for_function(
        "(() => { const row = document.querySelector('#what-if-settings tr.what-if-row').getBoundingClientRect();"
        " return row.top >= 0 && row.bottom <= innerHeight; })()"
    )


@pytest.mark.parametrize(
    "context_options", [{"viewport": {"width": 360, "height": 640}, "is_mobile": True, "has_touch": True}]
)
def test_on_a_phone_the_worked_example_s_banner_is_one_line_and_nothing_lies_on_the_answer(page):
    """On a small phone, in a font as wide as a device's own may be: the test's machine and a phone differ in theirs."""
    page.add_style_tag(content=WIDE_FONT)
    banner = page.locator("#demo-banner").bounding_box()
    assert banner["height"] <= 56, "its name and its two buttons, on one line"
    assert page.locator("#demo-banner .banner__more").first.is_hidden(), "what it was computed with is left out here"
    named = {
        "#tour-start": ("Guide me", "Walk me through it, a stage at a time"),
        "#example-new": ("Start my own", "Start my own study"),
    }
    for button, (shown, name) in named.items():
        assert page.inner_text(button) == shown, "a shorter name on a phone"
        assert page.get_attribute(button, "aria-label") == name, "the button's whole name is still its own"
        box = page.locator(button).bounding_box()
        assert banner["x"] <= box["x"]
        assert box["x"] + box["width"] <= banner["x"] + banner["width"], "inside the banner"
    assert page.is_hidden("#run-example"), (
        "a phone has room for two: the walkthrough is offered before running it again"
    )
    answer = page.locator("#answer-expect").bounding_box()
    assert answer["y"] + answer["height"] <= 640, "the answer's two sentences are on the first screen"
    page.wait_for_timeout(2_500)  # longer than the tip about dotted words once waited
    assert page.is_hidden("#toast"), "and the tip waits for a scroll: it lies on no part of them"


def test_with_no_goal_to_reach_the_answer_is_what_matters_most(page):
    open_question(page)
    page.select_option("#response-goal", "learn")
    settled(page)
    page.wait_for_function("document.querySelector('#answer-expect').hidden")
    said = page.text_content("#answer-run")
    assert " matters most: " in said
    assert said == page.locator("#findings li").first.text_content(), "the first thing the results say"
    assert page.is_hidden("#answer-more"), "there are no best settings to lead to"


def test_no_answer_before_there_are_results_and_one_once_they_are_in(blank_page):
    page = blank_page
    generate(page)
    page.click("#go-learn")
    assert page.is_hidden("#answer")
    reveal(page, "#panel-simulate")
    page.click("#tab-simulate")
    page.click("#simulate")
    settled(page)
    page.click("#go-learn")
    page.wait_for_selector("#answer:not([hidden])")
    assert page.text_content("#answer-run"), "what matters most: the response has no goal yet"


def test_the_report_opens_learn_with_the_same_answer(page):
    run, expect = page.text_content("#answer-run"), page.text_content("#answer-expect")
    listed = settings(page)
    page.click("#answer-found-open")  # open on the page: paper still has no use for it
    with page.expect_popup() as popup:
        page.click("#learn-report-view")
    report = popup.value
    report.wait_for_url("blob:**")
    text = report.text_content("body")
    assert run in text
    assert expect in text
    assert text.index(run) < text.index("Coefficients"), "before the tables"
    assert (
        report.locator(".answer__settings > div").evaluate_all(
            "(rows) => rows.map((row) => [...row.children].map((cell) => cell.textContent))"
        )
        == listed
    ), "each setting on its line, without the drawing of its range"
    assert "How sure this is" not in text, "the way to the panel is a button, which paper has no use for"
    assert "How this answer was found" not in text, "nor for what holds of every study"


def test_the_answer_is_drawn_where_it_sits_among_the_runs_and_in_each_factor_s_range(page):
    """Three numeric factors: a cube with the runs as rings and the answer as the one filled point, and a line each."""
    where = page.locator("#answer-where")
    cube = where.locator("svg.space")
    assert cube.locator(".space__run").count() >= 8, "the runs made"
    assert cube.locator(".space__new").count() == 1, "the answer"
    assert "Temperature, Pressure and Flow" in cube.get_attribute("aria-label")
    assert where.locator("svg").count() == 1, "the cube alone: each factor's range is on its setting's line"

    # A line a setting: the point is where the setting sits between the ends of its range.
    rows = page.locator(SETTINGS)
    assert rows.count() == 3
    for row in rows.all():
        low, high = (float(end) for end in row.locator(".answer__end").all_text_contents())
        name = row.locator("dt").text_content()
        value = float(row.locator(".answer__value").text_content().split(" ")[0])
        fraction = (float(row.locator("circle").get_attribute("cx").rstrip("%")) - 5) / 90
        assert fraction == pytest.approx((value - low) / (high - low), abs=0.01), name
        assert f"{name} = " in row.locator("svg").get_attribute("aria-label"), "said to a reader who cannot see it"
    # The lines align: every name starts at one edge, every value at another, and every range at a third.
    for cell in ("dt", ".answer__value", ".answer__range"):
        left = "(all) => all.map((one) => Math.round(one.getBoundingClientRect().left))"
        lefts = rows.locator(cell).evaluate_all(left)
        assert len(set(lefts)) == 1, cell


@pytest.mark.parametrize("context_options", [{"viewport": {"width": 390, "height": 844}, "is_mobile": True}])
def test_on_a_phone_a_setting_keeps_to_one_line_with_its_range_as_wide_as_the_room_left(page):
    """The ends of the range are not written there: the line's own words say them, and the question's line has them."""
    row = page.locator(SETTINGS).first
    name, value, line = (row.locator(cell).bounding_box() for cell in ("dt", ".answer__value", ".track"))
    assert name["x"] < value["x"] < line["x"], "the factor, its value, then where the value sits"
    assert line["y"] < value["y"] + value["height"], "on one line"
    assert line["y"] + line["height"] > value["y"]
    assert line["width"] >= 30, "a line long enough to show an end from the middle"
    assert row.locator(".answer__end").first.is_hidden()
    assert "in a range from 150 to 200" in row.locator(".track").get_attribute("aria-label")
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def test_how_the_answer_was_found_opens_under_it_and_leads_to_the_evidence(page):
    """Closed until it is asked for: four points, the page on validation, and the Python code of the best settings."""
    button, found = page.locator("#answer-found-open"), page.locator("#answer-found")
    assert button.text_content() == "How this answer was found"
    assert button.get_attribute("aria-expanded") == "false"
    assert found.is_hidden()
    button.focus()
    page.keyboard.press("Enter")
    assert button.get_attribute("aria-expanded") == "true"
    assert found.locator("li b").all_text_contents() == [
        "From the whole model",
        "Interpreted from your numbers",
        "Checked against the books",
        "Yours to check",
    ]
    assert "No language model writes these sentences. The same results give the same words." in found.inner_text()
    answer, box, checks = (page.locator(part).bounding_box() for part in ("#answer", "#answer-found", "#checks"))
    assert answer["y"] + answer["height"] <= box["y"] + 1, "under the answer"
    assert box["y"] + box["height"] <= checks["y"], "over the checks"
    assert found.locator("a").get_attribute("href") == "validation.html"
    found.get_by_role("button", name="Show the Python code").click()
    page.wait_for_selector("#py-best.shown-part")
    assert page.locator("#py-best").evaluate("(box) => box.open")
    button.click()
    assert found.is_hidden(), "and it closes"
    assert button.get_attribute("aria-expanded") == "false"


def test_with_no_settings_found_there_is_nothing_to_say_of_how_they_were_found(page):
    page.click("#answer-found-open")
    open_question(page)
    page.select_option("#response-goal", "learn")
    settled(page)
    page.wait_for_function("document.querySelector('#answer-expect').hidden")
    assert page.is_hidden("#answer-found-open")
    assert page.is_hidden("#answer-found"), "open before, and gone with the settings"
    assert page.is_hidden("#answer-settings")


def test_the_answer_has_no_picture_with_no_settings_to_state(page):
    open_question(page)
    page.select_option("#response-goal", "learn")
    settled(page)
    page.wait_for_function("document.querySelector('#answer-expect').hidden")
    assert page.locator("#answer-where").evaluate("(one) => one.childElementCount") == 0
    assert not page.locator("#answer-where").is_visible()


#: Factors named as a plant names them: a name with no space to wrap at, and a level that is a sentence.
LONG_NAMES = [
    {"name": "Reactor_jacket_temperature_setpoint", "low": 150, "high": 200, "units": "degC"},
    {"name": "Supplier", "levels": ["The supplier we have used since 2019", "A new supplier from the east"]},
    {"name": "Feed_flow_rate_of_the_monomer", "low": 10, "high": 20, "units": "L/min"},
]


@pytest.mark.parametrize("context_options", [{"viewport": {"width": w, "height": 900}} for w in (1280, 768, 390)])
def test_a_long_name_and_a_long_label_wrap_inside_the_answer(fresh_page, context_options):
    """No setting runs past the answer, at a desk, in a small window or on a phone, and each range keeps a line."""
    page = fresh_page
    page.click("#welcome-start")
    name_response(page, "Yield", "%", goal="maximize")
    set_factors(page, LONG_NAMES)
    candidates_done(page)
    generate(page, design_type="full_factorial", n_center_points=0)
    practise(page)
    page.click("#go-learn")
    page.wait_for_selector("#answer-settings:not([hidden])")
    edge = page.locator("#answer-settings").bounding_box()
    for row in page.locator(SETTINGS).all():
        for cell in row.locator("dt, dd").all():
            box = cell.bounding_box()
            assert box["x"] + box["width"] <= edge["x"] + edge["width"] + 1, cell.text_content()
    lines = page.locator(f"{SETTINGS} .track")
    assert lines.count() == 2, "a range for each numeric factor, and none for the supplier"
    assert all(line.bounding_box()["width"] >= 30 for line in lines.all())


@pytest.mark.parametrize("goal", ["maximize", "learn"])
@pytest.mark.parametrize("context_options", [{"viewport": {"width": w, "height": 844}} for w in (390, 320)])
def test_learn_does_not_scroll_sideways_on_a_phone_when_names_are_long(fresh_page, context_options, goal):
    """A factor's name has no place to wrap, so the answer must break it (#1932).

    With a goal there are best settings; with none, the headline is the first finding, which names a factor.
    """
    page = fresh_page
    page.click("#welcome-start")
    name_response(page, "Yield", "%", goal=goal)
    set_factors(page, LONG_NAMES)
    candidates_done(page)
    generate(page, design_type="full_factorial", n_center_points=0)
    practise(page)
    page.click("#go-learn")
    page.wait_for_selector("#answer-run:not(:empty)")
    open_statistician(page)
    page.wait_for_selector(".terms label")
    width = context_options["viewport"]["width"]
    past = page.evaluate(
        """(width) => [...document.querySelectorAll('main *')]
            .filter((el) => el.getClientRects().length && el.getBoundingClientRect().right > width + 1)
            .filter((el) => !el.closest('.js-plotly-plot, .table-wrap, table, svg'))
            .map((el) => `${el.tagName.toLowerCase()}.${el.className} ${Math.round(el.getBoundingClientRect().right)}`)
            .slice(0, 12)""",
        width,
    )
    assert page.evaluate("document.documentElement.scrollWidth") <= width, past
