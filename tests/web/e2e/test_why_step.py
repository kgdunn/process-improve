"""The fold "Why this step?", over each stage of a study of the reader's own.

The worked example has a walkthrough for a reader new to designed experiments. A study of the reader's own has the
same help, said of any study: one line over the stage, "Why this step?", opens a note that says why the stage is
there and what to do in it. The note is headed by its stage as the bar shows it, and follows the stage on show.
"""

from __future__ import annotations

import pytest

from tests.web.e2e._page import WIDE_FONT
from tests.web.e2e.test_walkthrough import LOOK, STAGES


def note(page) -> dict:
    """Read the note: whether it is open, its stage, and what it says."""
    return page.evaluate(
        """() => ({
          open: document.querySelector('#why').open,
          stage: document.querySelector('#why-stage').textContent,
          why: document.querySelector('#why-why').textContent,
          how: document.querySelector('#why-how').textContent,
        })"""
    )


def test_a_study_of_the_reader_s_own_offers_it_closed_over_the_stage(blank_page):
    page = blank_page
    assert page.is_visible("#why > summary")
    assert page.inner_text("#why > summary") == "Why this step?"
    assert not note(page)["open"], "closed until it is asked for"
    assert page.is_hidden("#why-note")
    line, pane = (page.locator(part).bounding_box() for part in ("#why", "#step-plan"))
    assert line["y"] + line["height"] <= pane["y"], "over the stage it is about"


def test_opened_it_says_why_the_stage_is_there_and_what_to_do(blank_page):
    page = blank_page
    page.click("#why > summary")
    shown = note(page)
    assert shown["open"]
    assert shown["stage"] == "Design"
    assert "Changing one factor at a time takes more runs" in shown["why"]
    assert shown["how"].startswith("Name what you measure")
    assert page.is_visible("#why-note")


def test_the_note_follows_the_stage_on_show_and_stays_as_the_reader_left_it(blank_page):
    page = blank_page
    page.click("#why > summary")
    said = []
    for stage, name in STAGES:
        page.click(f"#go-{stage}")
        shown = note(page)
        assert (shown["open"], shown["stage"]) == (True, name), "open from one stage to the next"
        said.append(shown["why"])
    assert len(set(said)) == len(STAGES), "each stage has a note of its own"
    page.click("#why > summary")
    page.click("#go-plan")
    assert not note(page)["open"], "and closed, it stays closed"


def test_the_note_s_heading_is_the_stage_as_the_bar_shows_it(blank_page):
    page = blank_page
    page.click("#why > summary")
    for stage, name in STAGES:
        page.click(f"#go-{stage}")
        tab = page.evaluate(LOOK, [f"#go-{stage} .step", f"#go-{stage}"])
        heading = page.evaluate(LOOK, ["#why .tour__point", "#why-stage"])
        assert heading == tab, f"{name}: the heading reads as its tab does"
        edge = page.evaluate("getComputedStyle(document.querySelector('#why-note')).borderLeftColor")
        assert edge == tab["color"], "and the note's edge is in the stage's color"


def test_the_keyboard_opens_it(blank_page):
    page = blank_page
    page.focus("#why > summary")
    page.keyboard.press("Enter")
    assert note(page)["open"]


def test_the_worked_example_has_its_walkthrough_instead(page):
    assert page.is_visible("#tour-start")
    assert page.is_hidden("#why"), "one way to be guided, not two"
    page.click("#tour-start")
    assert page.is_hidden("#why")
    page.click("#example-new")
    assert page.is_hidden("#demo-banner")
    assert page.is_visible("#why > summary"), "a study of the reader's own has it"
    assert note(page)["stage"] == "Design"


def test_a_first_visit_has_its_welcome_instead(fresh_page):
    page = fresh_page
    # The welcome is shown once the page has found no study kept in this browser, which can be after Python answers.
    page.wait_for_selector("#welcome:not([hidden])")
    assert page.is_hidden("#why"), "the welcome says the four steps"
    page.click("#welcome-start")
    assert page.is_visible("#why > summary")


@pytest.mark.parametrize(
    "context_options", [{"viewport": {"width": 360, "height": 640}, "is_mobile": True, "has_touch": True}]
)
def test_on_a_phone_the_note_fits_the_screen_s_width(blank_page):
    page = blank_page
    page.add_style_tag(content=WIDE_FONT)
    page.tap("#why > summary")
    card = page.locator("#why-note").bounding_box()
    assert card["x"] >= 0
    assert card["x"] + card["width"] <= 360
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
