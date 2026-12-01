"""How each run is made: an optional box in Run, kept with the study and printed over the run sheet in its report.

The procedure is the reader's own words. A study needs none, so the box is folded and says so; a study that has one
opens with the box open, for whoever makes the runs.
"""

from __future__ import annotations

from tests.web.e2e._page import generate, practise, reveal
from tests.web.e2e.test_persistence import come_back, saved
from tests.web.e2e.test_report import report_html

STEPS = "Heat to the set temperature.\nHold for 10 minutes, then take the sample."
OPEN = "(box) => box.open"


def test_the_worked_example_which_is_not_kept_has_no_box_for_a_procedure(page):
    reveal(page, "#design-table")
    assert page.is_hidden("#procedure-box")


def test_a_procedure_is_optional_kept_with_the_study_and_printed_in_its_report(context, page):
    generate(page, design_type="full_factorial", n_center_points=0)
    practise(page)
    saved(page, 1)
    reveal(page, "#design-table")
    box = page.locator("#procedure-box")
    assert box.is_visible()
    assert " ".join(box.locator("summary").text_content().split()) == "How each run is made (optional)"
    assert box.evaluate(OPEN) is False, "folded: a study needs none"
    assert "How each run is made" not in report_html(page), "and its report has no word of one"

    reveal(page, "#design-table")
    box.locator("summary").click()
    page.fill("#procedure", STEPS)
    assert page.get_attribute("#procedure", "maxlength") == "2000"
    printed = report_html(page)
    assert "<p><strong>How each run is made</strong></p>" in printed
    for line in STEPS.split("\n"):
        assert f"<p>{line}</p>" in printed, "a line of the reader's is a line of the report"
    after = printed[printed.index("How each run is made") :]
    assert "<h2" not in after[: after.index("<table")], "over the run sheet, in its part of the report"

    page.wait_for_timeout(600)  # the study is saved a moment after its last change
    again = come_back(context)
    reveal(again, "#design-table")
    assert again.input_value("#procedure") == STEPS, "kept with the study"
    assert again.locator("#procedure-box").evaluate(OPEN) is True, "and open, for whoever makes the runs"

    again.fill("#procedure", "   ")
    assert "How each run is made" not in report_html(again), "an empty box is no procedure"
