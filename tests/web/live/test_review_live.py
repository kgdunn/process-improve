"""The review page of the built app, with Python in its own worker under Pyodide.

``tests/web/e2e/test_review_page.py`` answers the page's Python natively; this is the page as a
reader gets it. A stored example opens from ``review/examples.json`` with no Python started. Asked
to run its calculations again, the page starts Pyodide in ``review/worker.js``, installs the app's
one wheel, which carries the reviewer (``process_improve.review``), and ``review/bootstrap.py``
makes each call and draws the review. It is not a smoke test, so a fault here does not hold back
the designed-experiments page's deploy.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest

from tests.web._browser import BOOT_TIMEOUT, Console
from tests.web.live.conftest import new_context

if TYPE_CHECKING:
    from collections.abc import Iterator

#: What a second run, made in a browser, changes in the drawn review: how long each call took, and the ".0" of a
#: whole number in a call's input, which JSON written by JavaScript does not keep.
CHANGED = re.compile(r"<td>[0-9.e-]+ s</td>|(?<=[0-9])\.0(?![0-9])")


@pytest.fixture
def review(chromium: Any, app_url: str, request: pytest.FixtureRequest) -> Iterator[tuple[Any, Console]]:  # noqa: ANN401
    """Open the built review page and wait until its examples are listed."""
    context = new_context(chromium, request)
    console = Console()
    page = context.new_page()
    console.watch(page)
    page.goto(f"{app_url}review/index.html")
    page.wait_for_selector("#examples li")
    yield page, console
    context.close()


def test_the_built_page_shows_a_stored_review_then_makes_it_again_under_pyodide(review) -> None:
    page, console = review
    assert page.locator("#examples li").count() == 3, "a plan, a set of results and a finished analysis"
    assert int(page.text_content("#tools-count")) >= 64, "every tool of the package"

    page.click("#examples a[href='#seal-strength']")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")
    assert page.text_content("#verdict") == "Do not rely on the conclusions as written"
    assert page.locator("#steps tbody tr[data-state='ok']").count() == 4
    assert page.is_hidden("#status"), "a stored review is shown with no Python started"
    stored = page.evaluate("window.__review.state.report.html")

    page.click("#run")
    page.wait_for_function(
        "/^(Ready: process-improve|Could not)/.test(document.querySelector('#status .status__text').textContent)",
        timeout=BOOT_TIMEOUT,
    )
    assert page.text_content("#status .status__text").startswith("Ready: process-improve")
    page.wait_for_function(
        "document.getElementById('status').textContent.includes('The review is ready')", timeout=120_000
    )

    assert page.locator("#steps tbody tr[data-state='ok']").count() == 4
    took = [int(text) for text in page.locator("#steps tbody .steps__took").all_text_contents()]
    assert all(ms > 0 for ms in took)
    assert page.text_content("#verdict") == "Do not rely on the conclusions as written"
    assert page.get_attribute("#open-study", "href").startswith("https://factori.al/#c=")
    assert "numbers reproduced" in page.evaluate("window.__review.state.report.script")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")
    assert "Seal strength" in page.frame_locator("#report").locator("h1").text_content()
    made = page.evaluate("window.__review.state.report.html")
    assert CHANGED.sub("", made) == CHANGED.sub("", stored), "the browser draws the review that the build stored"
    assert console.unexpected() == []
