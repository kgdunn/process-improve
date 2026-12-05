"""Learn asks for feedback under the answer of a study of the reader's own, until the reader answers.

The bar's Feedback button is an icon on a phone, and easy to miss. Under the answer, once the app has been of use, a
short note asks what helped, what got in the way and what is missing. Either answer ends the ask in this browser and
moves the focus to the bar's button, where feedback is always given. The worked example never asks.
"""

from __future__ import annotations

import pytest

from tests.web.e2e._page import reveal, settled

ASK = "#ask-feedback"
KEY = "factorial-feedback-asked"


@pytest.fixture
def unasked(blank_page):
    """Return a study of the reader's own in a browser that has not answered the ask (the harness answers it)."""
    blank_page.evaluate(f"localStorage.removeItem('{KEY}')")
    return blank_page


def practise(page) -> None:
    """Make the run sheet, simulate its results and open Learn, in the one press of a practice round."""
    reveal(page, "#practice-round")
    page.click("#practice-round")
    page.wait_for_selector("#answer:not([hidden])")
    settled(page)


def refit(page) -> None:
    """Analyze the results again, with another model."""
    page.select_option("#model", "main_effects")
    settled(page)


def test_learn_asks_for_feedback_under_the_answer_of_a_study_of_the_reader_s_own(unasked):
    practise(unasked)
    ask = unasked.locator(ASK)
    assert ask.is_visible()
    assert ask.text_content().split("?")[0].strip() == "Did Factorial help"
    assert ask.bounding_box()["y"] > unasked.locator("#answer").bounding_box()["y"], "under the answer"


def test_tell_me_opens_feedback_ends_the_ask_and_the_dialog_closed_leaves_the_focus_on_the_bar_s_button(unasked):
    practise(unasked)
    unasked.click("#ask-feedback-yes")
    unasked.wait_for_selector("#feedback-dialog[open]")
    assert unasked.is_hidden(ASK)
    assert unasked.evaluate(f"localStorage.getItem('{KEY}')") == "answered"
    unasked.keyboard.press("Escape")
    assert unasked.evaluate("document.activeElement.id") == "feedback"
    refit(unasked)
    assert unasked.is_hidden(ASK), "not asked again"


def test_no_thanks_ends_the_ask_for_good_in_this_browser(unasked):
    practise(unasked)
    unasked.click("#ask-feedback-no")
    assert unasked.is_hidden(ASK)
    assert unasked.is_hidden("#feedback-dialog")
    assert unasked.evaluate("document.activeElement.id") == "feedback"
    refit(unasked)
    assert unasked.is_hidden(ASK)
    unasked.reload()
    unasked.wait_for_function("window.__pi.count('api_catalogue') === 1 && window.__pi.idle()")
    assert unasked.evaluate(f"localStorage.getItem('{KEY}')") == "answered"


def test_the_worked_example_does_not_ask(page):
    page.evaluate(f"localStorage.removeItem('{KEY}')")
    page.click("#go-learn")
    refit(page)
    assert page.is_visible("#answer")
    assert page.is_hidden(ASK)
