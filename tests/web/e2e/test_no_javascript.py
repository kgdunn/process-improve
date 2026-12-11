"""With JavaScript off, a page that needs it says so and what to do, rather than wait for ever.

The app, the design catalog, the concept map and the multivariate workbench each start with a script. With
JavaScript turned off, the app and the workbench said "Starting Python..." for ever, the catalog "Loading the
catalog...", and the map was an empty box, each over controls that did nothing. Each now shows a notice: turn
JavaScript on for the site, then reload. The controls are hidden; the page's own words and links still show.
"""

from __future__ import annotations

import pytest

from tests.web._browser import close

#: Each page, its notice, and a control that does nothing without JavaScript and so is hidden.
PAGES = {
    "": ("Factorial needs JavaScript", "#go-plan"),
    "catalog/": ("The catalog needs JavaScript", "#query"),
    "map/": ("The concept map needs JavaScript", "#box"),
    "mva/": ("The workbench needs JavaScript", "#open-example"),
    "second-opinion/": ("The review needs JavaScript", "#examples"),
}


@pytest.fixture
def no_script(chromium):
    """Return a browser context with JavaScript turned off."""
    context = chromium.new_context(java_script_enabled=False)
    yield context
    close(context)


@pytest.mark.parametrize("where", PAGES)
def test_a_page_that_needs_javascript_says_what_to_do_without_it(no_script, site, where):
    """The notice says to turn JavaScript on and reload; no control that needs it, and no endless wait, shows."""
    notice, control = PAGES[where]
    page = no_script.new_page()
    page.goto(f"{site}{where}")
    words = " ".join(page.inner_text("body").split())
    assert notice in words
    assert "Turn JavaScript on for this site in your browser's settings, then reload the page." in words
    assert "Starting Python" not in words
    assert "Loading the catalog" not in words
    assert page.locator(control).is_hidden()


def test_the_review_page_still_says_how_to_run_the_reviewer_yourself(no_script, site):
    """What needs no script stays on show: how a report is sent in, and the commands to run on your own computer."""
    page = no_script.new_page()
    page.goto(f"{site}second-opinion/")
    assert page.locator("#own-title").is_visible()
    page.click("#yourself summary")  # folded away, and opened by the browser itself
    assert page.locator("#yourself pre").first.inner_text() == "pip install process-improve"
    assert page.locator("#shown").is_hidden()


def test_with_javascript_on_the_notice_is_not_shown(page):
    """The notice is for a browser without JavaScript only: the app, started, does not show it."""
    assert "needs JavaScript" not in page.inner_text("body")
    assert page.locator("#go-plan").is_visible()
