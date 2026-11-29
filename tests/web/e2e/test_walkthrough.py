"""The walkthrough of the worked example, for a reader new to designed experiments.

The worked example opens on its answer, which a reader who knows designed experiments wants first. A reader who does
not is in the middle of a story: the banner says what the example is about and offers to walk them through it. From
Design to Next, a note over each stage says why the stage is there and what to look at, with the way back, the way on
and the way out.
"""

from __future__ import annotations

import pytest

from tests.web.e2e._page import WIDE_FONT, study_menu

STAGES = [("plan", "Design"), ("run", "Run"), ("learn", "Learn"), ("next", "Next")]
ON = ["Next: Run", "Next: Learn", "Next: what comes next", "Start my own study"]


def phase(page) -> str:
    return page.get_attribute("#workspace", "data-phase")


def note(page) -> dict:
    """Read the note on show: its step, what it says, and its buttons that are offered."""
    return page.evaluate(
        """() => ({
          step: document.querySelector('#tour-step').textContent,
          why: document.querySelector('#tour-why').textContent,
          look: document.querySelector('#tour-look').textContent,
          buttons: [...document.querySelectorAll('#tour .actions button:not([hidden])')].map((b) => b.textContent),
        })"""
    )


def test_the_worked_example_opens_on_its_answer_and_offers_the_walkthrough(page):
    assert phase(page) == "learn", "the answer first, as before"
    assert page.is_hidden("#tour"), "no note until it is asked for"
    assert page.inner_text("#tour-start") == "Walk me through it"
    assert page.get_attribute("#tour-start", "aria-label") == "Walk me through it, a stage at a time"
    said = " ".join(page.text_content("#demo-banner > p:first-child").split())
    assert said.startswith(
        "The worked example: which of temperature, pressure and flow raise a reactor's yield, and where to run it."
    ), "what the example is about, before what it was computed with"
    assert "Computed with process-improve" in said


def test_the_walkthrough_goes_from_design_to_next_a_note_over_each_stage(page):
    page.click("#tour-start")
    assert page.is_hidden("#tour-start"), "its button goes while it is on"
    for at, (stage, name) in enumerate(STAGES):
        assert phase(page) == stage
        shown = note(page)
        assert shown["step"] == f"Step {at + 1} of 4: {name}"
        assert shown["look"].startswith("Look at "), "what to look at, under why the stage is there"
        back = [] if at == 0 else ["Back"]
        assert shown["buttons"] == [*back, ON[at], "End the walkthrough"]
        assert page.evaluate("document.activeElement.id") == "tour", "the keyboard is at the note"
        box = page.locator("#tour").bounding_box()
        assert 0 <= box["y"] < page.viewport_size["height"], "and the note is on the screen"
        if at < len(STAGES) - 1:
            page.click("#tour-next")


def test_the_first_note_says_what_the_example_is_about_and_why_the_runs_are_planned(page):
    page.click("#tour-start")
    first = note(page)
    assert first["why"].startswith("A reactor makes a product, and the aim is the highest yield.")
    assert "Changing one at a time takes more runs" in first["why"]
    assert first["look"].endswith("the design: 15 runs.")
    pane, card = (page.locator(part).bounding_box() for part in ("#step-plan", "#tour"))
    assert card["y"] + card["height"] <= pane["y"], "over the stage it is about"


def test_back_goes_to_the_stage_before_and_the_note_follows_a_stage_chosen_by_its_tab(page):
    page.click("#tour-start")
    page.click("#tour-next")
    assert note(page)["step"] == "Step 2 of 4: Run"
    page.click("#tour-back")
    assert (phase(page), note(page)["step"]) == ("plan", "Step 1 of 4: Design")
    page.click("#go-learn")
    assert note(page)["step"] == "Step 3 of 4: Learn", "the note of the stage on show"
    page.click("#go-next")
    assert note(page)["buttons"] == ["Back", "Start my own study", "End the walkthrough"]


def test_ending_the_walkthrough_leaves_the_stage_on_show_and_offers_it_again(page):
    page.click("#tour-start")
    page.click("#tour-next")
    page.click("#tour-end")
    assert page.is_hidden("#tour")
    assert phase(page) == "run", "the reader stays where they are"
    assert page.is_visible("#tour-start")
    assert page.evaluate("document.activeElement.id") == "tour-start", "the keyboard is at the way back in"
    page.click("#go-learn")
    assert page.is_hidden("#tour"), "and no note comes back with a stage"


def test_the_last_note_leads_to_a_study_of_the_reader_s_own(page):
    page.click("#tour-start")
    page.click("#go-next")
    page.click("#tour-next")
    assert phase(page) == "plan"
    assert page.is_hidden("#demo-banner"), "the example has gone"
    assert page.is_hidden("#tour"), "and its walkthrough with it"
    assert page.input_value("#response") == ""
    assert page.evaluate("document.activeElement.id") == "response", "at the first thing to say"


def test_the_walkthrough_ends_when_another_study_takes_the_page(page):
    page.click("#tour-start")
    assert page.is_visible("#tour")
    study_menu(page, "#new-study")
    assert page.is_hidden("#tour"), "a study of the reader's own has no note over it"
    assert page.is_hidden("#demo-banner")


def test_a_study_of_the_reader_s_own_is_offered_no_walkthrough(blank_page):
    page = blank_page
    assert page.is_hidden("#demo-banner")
    assert page.is_hidden("#tour")
    assert page.is_hidden("#tour-start")


@pytest.mark.parametrize(
    "context_options", [{"viewport": {"width": 360, "height": 640}, "is_mobile": True, "has_touch": True}]
)
def test_on_a_phone_the_note_fits_the_screen_s_width(page):
    page.add_style_tag(content=WIDE_FONT)
    page.click("#tour-start")
    assert page.text_content("#tour-step") == "Step 1 of 4: Design"
    card = page.locator("#tour").bounding_box()
    assert card["x"] >= 0
    assert card["x"] + card["width"] <= 360
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    for button in page.locator("#tour .actions button:not([hidden])").all():
        box = button.bounding_box()
        assert box["x"] + box["width"] <= card["x"] + card["width"], "each button inside the note"
