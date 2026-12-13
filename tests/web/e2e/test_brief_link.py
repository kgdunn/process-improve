"""A brief opened from a link: what an assistant planned with the reader, put in the form for the reader to check.

The link is the one ``process_improve.experiments.app_link.brief_link`` writes, so these tests hold the package
and the page to one format. The page makes nothing until the reader asks: it shows the brief in Design and says so.
"""

from __future__ import annotations

from typing import Any

import pytest

from process_improve.experiments.app_link import BRIEF_KEY, brief_link, packed
from tests.web.e2e._page import factor_table, generate, limits_done, run_sheet, saved_studies

pytestmark = pytest.mark.e2e

BANNER = "#campaign-banner"
READY = "window.__pi.count('api_catalogue') === 1 && window.__pi.idle()"
FACTORS = [
    {"name": "Temperature", "low": 120, "high": 150, "units": "degC"},
    {"name": "Pressure", "low": 1, "high": 5, "units": "bar"},
    {"name": "Catalyst", "type": "categorical", "levels": ["A", "B", "C"]},
]
RESPONSES = [
    {"name": "Yield of product", "units": "%", "goal": "maximize"},
    {"name": "Cost", "goal": "target", "target": 12.5},
]
LIMIT = "Temperature + 10*Pressure <= 190"


def opened(context: Any, link: str) -> Any:  # noqa: ANN401 - a Playwright BrowserContext and Page
    """Open a link in a new tab, and return the page once Python has answered."""
    page = context.new_page()
    page.goto(link)
    page.wait_for_function(READY)
    return page


def test_a_brief_from_a_link_is_put_in_the_form_for_the_reader_to_check(context, site):
    page = opened(context, brief_link(FACTORS, RESPONSES, [LIMIT], "interactions", site=site))
    assert page.text_content(BANNER) == (
        "Opened from a link: a study with 3 factors, 2 responses and 1 limit on the settings. "
        "Nothing is made yet: check each line, then make the run sheet."
    )
    assert page.get_attribute(BANNER, "class") == "banner", "no failure: the banner is not an error"
    assert page.url == site, "the brief leaves the address, so a reload does not open it over the reader's changes"
    assert page.get_attribute("#workspace", "data-phase") == "plan"
    assert page.is_hidden("#welcome"), "the brief has the first screen"
    assert page.is_hidden("#run-out"), "no run sheet is made"
    assert factor_table(page) == [
        {"name": "Temperature", "low": "120", "high": "150", "units": "degC"},
        {"name": "Pressure", "low": "1", "high": "5", "units": "bar"},
        {"name": "Catalyst", "levels": ["A", "B", "C"]},
    ]
    rows = page.locator("#response-card tbody tr")
    assert [rows.nth(i).locator("[name=label]").input_value() for i in range(2)] == ["Yield of product", "Cost"]
    assert [rows.nth(i).locator("[name=goal]").input_value() for i in range(2)] == ["maximize", "target"]
    assert rows.nth(1).locator("[name=target]").input_value() == "12.5"
    assert page.input_value("#response-units") == "%"
    assert page.is_checked('input[name="aim"][value="interactions"]')
    limits_done(page)
    assert page.locator("#limit-list .limit input").first.input_value() == "Temperature + 10 * Pressure <= 190", (
        "as Python reads it back"
    )
    assert page.text_content("#limits-count") == "1"


def test_the_reader_makes_the_run_sheet_from_the_brief_and_the_library_makes_the_design(context, site):
    """The link carries no run: the design is made by the page's own Python, when the reader asks for it."""
    page = opened(context, brief_link(FACTORS[:2], RESPONSES[:1], site=site))
    generate(page, design_type="full_factorial", n_center_points=0)
    assert page.get_attribute("#workspace", "data-phase") == "run"
    assert len(run_sheet(page)) == 4
    assert page.text_content("#study-title").startswith("Yield of product [%], maximize")


def test_a_brief_from_a_link_is_kept_as_a_draft(context, site):
    """A reload finds the brief again, as it finds a brief typed here: the link itself is gone from the address."""
    page = opened(context, brief_link(FACTORS[:2], ["Purity"], site=site))
    page.reload()
    # The page reads what this browser keeps before it puts the draft back: wait for the draft, not for Python.
    page.wait_for_function("document.querySelector('#factors tbody [name=name]')?.value === 'Temperature'")
    assert [f["name"] for f in factor_table(page)] == ["Temperature", "Pressure"]
    assert page.input_value("#response") == "Purity"
    assert page.is_hidden(BANNER), "it is the reader's own draft now"


@pytest.mark.parametrize(
    ("brief", "said"),
    [
        ({"factors": FACTORS, "responses": RESPONSES}, "the link holds no study"),
        (
            {"brief": 2, "factors": FACTORS, "responses": RESPONSES},
            "it was written in a later format (2) than this page reads (1)",
        ),
        ({"brief": 1, "factors": [], "responses": RESPONSES}, "it names no factor, or no response"),
        (
            {"brief": 1, "factors": [{"name": "T"}], "responses": RESPONSES},
            "factor 1's low level is neither a number nor a label",
        ),
        (
            {"brief": 1, "factors": FACTORS, "responses": [{"name": "y", "goal": "best"}]},
            "response 1's goal is not one this page knows",
        ),
        ({"brief": 1, "factors": FACTORS, "responses": ["y"], "constraints": "T <= 1"}, "response 1 is not a response"),
        ({"brief": 1, "factors": FACTORS, "responses": RESPONSES, "constraints": [7]}, "limit 1 is not text"),
        (
            {"brief": 1, "factors": FACTORS, "responses": RESPONSES, "aim": "everything"},
            "what it aims to learn is not an aim this page knows",
        ),
    ],
)
def test_a_brief_the_page_cannot_read_is_refused_whole(context, site, brief, said):
    """Nothing of it is put in the form, so the reader is never shown a study with a part left out."""
    page = opened(context, f"{site}{BRIEF_KEY}{packed(brief)}")
    assert page.text_content(BANNER) == f"This design could not be opened: {said}."
    assert page.get_attribute(BANNER, "class") == "banner error"
    assert factor_table(page) == [{"name": "", "low": "", "high": "", "units": ""}] * 2
    assert page.input_value("#response") == ""


def test_a_cut_link_is_refused(context, site):
    page = opened(context, brief_link(FACTORS, RESPONSES, site=site)[:-20])
    assert page.text_content(BANNER) == "This design could not be opened: the link has been cut or changed."


def test_a_refused_link_says_why_over_the_study_kept_in_this_browser(context, blank_page, site):
    """The study kept here opens as on any visit, and the banner still says why the link did not."""
    generate(blank_page, design_type="full_factorial")
    saved_studies(blank_page, lambda studies: len(studies) == 1)
    page = opened(context, f"{site}{BRIEF_KEY}{packed({'brief': 1, 'factors': [], 'responses': []})}")
    page.wait_for_function("document.querySelector('#workspace').dataset.phase === 'run'")
    assert page.text_content(BANNER) == "This design could not be opened: it names no factor, or no response."
    assert page.get_attribute(BANNER, "class") == "banner error"
