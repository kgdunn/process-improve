"""The review page of the built app, with Python in its own worker under Pyodide.

``tests/web/e2e/test_review_page.py`` answers the page's Python natively; this is the page as a
reader gets it: Pyodide started in ``review/worker.js``, the app's one wheel installed, the
reviewer's Python unpacked from ``review/reviewer.zip``, and ``review/bootstrap.py`` making
each call and drawing the report. It is not a smoke test, so a fault here does not hold back
the designed-experiments page's deploy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from tests.web._browser import BOOT_TIMEOUT, Console
from tests.web.live.conftest import new_context

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def review(chromium: Any, app_url: str, request: pytest.FixtureRequest) -> Iterator[tuple[Any, Console]]:  # noqa: ANN401
    """Open the built review page and wait until Python has started in its worker."""
    context = new_context(chromium, request)
    console = Console()
    page = context.new_page()
    console.watch(page)
    page.goto(f"{app_url}review/index.html")
    page.wait_for_function(
        "/^(Ready: process-improve|Could not)/.test(document.querySelector('#status .status__text').textContent)",
        timeout=BOOT_TIMEOUT,
    )
    yield page, console
    context.close()


def test_the_built_page_makes_each_call_and_draws_the_report_under_pyodide(review) -> None:
    page, console = review
    assert page.text_content("#status .status__text").startswith("Ready: process-improve")
    page.wait_for_function("!document.getElementById('run').disabled", timeout=60_000)
    assert page.text_content("#tools-count") == "64"

    page.click("#run")
    page.wait_for_function("window.__review.state.report !== null", timeout=120_000)

    assert page.locator("#steps tbody tr[data-state='ok']").count() == 4
    took = [int(text) for text in page.locator("#steps tbody .steps__took").all_text_contents()]
    assert all(ms > 0 for ms in took)
    assert page.text_content("#verdict") == "Do not rely on the conclusions as written"
    assert page.get_attribute("#open-study", "href").startswith("https://factori.al/#c=")
    assert "numbers reproduced" in page.evaluate("window.__review.state.report.script")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")
    assert "Seal strength" in page.frame_locator("#report").locator("h1").text_content()
    assert console.unexpected() == []
