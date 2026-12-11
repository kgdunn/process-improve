"""The review page of the built app, with Python in its own worker under Pyodide.

``tests/web/e2e/test_review_page.py`` answers the page's Python natively; this is the page as a
reader gets it. A stored example opens from ``second-opinion/examples.json`` with no Python started. Asked
to run its calculations again, the page starts Pyodide in ``second-opinion/worker.js``, installs the app's
one wheel, which carries the reviewer (``process_improve.review``), and ``second-opinion/bootstrap.py``
makes each call and draws the review. It is not a smoke test, so a fault here does not hold back
the designed-experiments page's deploy.

A report of the reader's own goes the whole way too: the worker installs what reads a PDF when one
is chosen and what draws a chart when a tool first does, answers each call the reviewer asks for, and loads the
designed-experiments page's own
Python to make the study the review's link opens. The relay behind the page is the site's own, with
a stand-in for the language model (``tests/deploy/_relay.py``), so the test costs nothing.

A table of runs needs neither: the worker loads the designed-experiments page's own Python to read the
table, installs what reads a workbook when one is chosen, and fixed rules review the runs.
"""

from __future__ import annotations

import io
import re
from typing import TYPE_CHECKING, Any

import pytest

from tests.web._browser import BOOT_TIMEOUT, Console, close
from tests.web.e2e.test_review_page import NOT_SET_UP, RELAY, ROWS, asks, choose, pasted, roles, signed_in, unpacked
from tests.web.live.conftest import new_context
from tests.web.review.test_glue import pdf

if TYPE_CHECKING:
    from collections.abc import Iterator

#: What a second run, made in a browser, changes in the drawn review: how long each call took, and the ".0" of a
#: whole number in a call's input, which JSON written by JavaScript does not keep.
CHANGED = re.compile(r'<span class="hint">[0-9.e-]+ s</span>|(?<=[0-9])\.0(?![0-9])')


@pytest.fixture
def review(chromium: Any, app_url: str, request: pytest.FixtureRequest) -> Iterator[tuple[Any, Console]]:  # noqa: ANN401
    """Open the built review page and wait until its examples are listed. The review relay says it is not set up."""
    context = new_context(chromium, request)
    context.route(RELAY, lambda route: route.fulfill(json=NOT_SET_UP))
    console = Console()
    page = context.new_page()
    console.watch(page)
    page.goto(f"{app_url}second-opinion/index.html")
    page.wait_for_selector("#examples li")
    yield page, console
    close(context)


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


def test_a_worker_that_did_not_load_is_started_again_and_the_calculations_run(review) -> None:
    page, console = review
    refused = []

    def refuses_the_first(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        if refused:
            route.continue_()
        else:
            refused.append(route.request.url)
            route.abort()  # as a network that drops out does: nothing in the worker will answer

    page.context.route(re.compile(r"/second-opinion/worker\.js$"), refuses_the_first)
    console.allow(r"worker\.js|Failed to load resource|ERR_FAILED")  # the browser's own line of the file it did not get
    page.click("#examples a[href='#seal-strength']")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")
    page.click("#run")
    page.wait_for_function(
        "['ok', 'error'].includes(document.getElementById('status').dataset.state)"
        " && /review|calculation/.test(document.getElementById('status').textContent)",
        timeout=BOOT_TIMEOUT + 120_000,
    )
    assert "The review is ready" in page.text_content("#status"), page.text_content("#faults")
    assert len(refused) == 1, "the page's Python was started a second time, and answered"
    assert page.locator("#steps tbody tr[data-state='ok']").count() == 4
    assert console.unexpected() == []


def test_a_report_of_your_own_is_read_reviewed_and_linked_under_pyodide(
    chromium, app_url, request, monkeypatch, tmp_path
) -> None:
    kit = pytest.importorskip("tests.deploy._relay")
    context = new_context(chromium, request)
    console = Console()
    page = context.new_page()
    console.watch(page)
    origin = re.match(r"https?://[^/]+", app_url)[0]
    with kit.desk(origin, tmp_path, monkeypatch) as desk:
        context.route(RELAY, desk.forward)
        page.goto(f"{app_url}second-opinion/index.html")
        page.wait_for_selector("#own fieldset:enabled")
        example = next(
            each for each in page.evaluate("window.__review.state.examples") if each["name"] == "seal-strength"
        )

        # A PDF: Python starts, and what reads one is installed when it is asked for.
        lines = ["Seal strength of a pouch", *[f"Run {n}: 150 degC, 2 bar, strength {20 + n}.4 N" for n in range(1, 9)]]
        page.set_input_files("#file", {"name": "report.pdf", "mimeType": "application/pdf", "buffer": pdf(lines)})
        page.wait_for_function(
            "!document.getElementById('file-said').textContent.startsWith('Reading')", timeout=BOOT_TIMEOUT
        )
        assert "characters were read" in page.text_content("#file-said"), page.text_content("#file-said")
        assert page.inner_text("#shown-kind").startswith("Your report: the text of a PDF")
        assert page.text_content("#document").splitlines()[:3] == ["[page 1]", *lines[:2]]

        # The example's own report, reviewed by a stand-in that asks for the example's calls, and then for a chart:
        # what a tool draws one with is installed when the tool first lacks it, and the call is made again.
        runs = [{"Temperature": low, "Pressure": high} for low in (-1, 1) for high in (-1, 1)]
        chart = desk.use("call", tool="visualize_doe", input={"plot_type": "design_points", "design_data": runs})
        *calls, check = asks(desk, example)
        desk.model.script += [*calls, desk.says(chart), check]
        choose(page, example["document"])
        signed_in(page, desk)
        page.click("#review-it")
        page.wait_for_function(
            "['ok', 'error'].includes(document.getElementById('status').dataset.state)"
            " && /review/.test(document.getElementById('status').textContent)",
            timeout=180_000,
        )
        assert "The review is ready" in page.text_content("#status"), page.text_content("#faults")
        drawn = page.evaluate("window.__review.state.calls[4]?.output")
        states = [(row["id"], row["state"]) for row in page.evaluate(ROWS)]
        assert states == [(f"T{n}", "ok") for n in range(1, 6)], drawn
        assert page.evaluate("window.__review.state.calls[4].output.title").startswith("Design points: 4 runs")
        assert page.text_content("#verdict") == example["stored"]["rating"]
        assert unpacked(page.get_attribute("#open-study", "href")) == unpacked(example["link"])
        assert "numbers reproduced" in page.evaluate("window.__review.state.report.script")
    close(context)
    assert console.unexpected() == []


READ = "16 rows and 6 columns were read"


def test_a_table_of_runs_is_read_and_reviewed_by_fixed_rules_under_pyodide(review) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    page, console = review
    page.evaluate("location.hash = '#runs'")  # as Factorial opens the page: only there is the form for runs on show
    page.reload()
    page.wait_for_selector("#examples li")
    to_relay: list[str] = []
    page.on("request", lambda request: to_relay.append(request.url) if RELAY.search(request.url) else None)
    cover = next(each for each in page.evaluate("window.__review.state.examples") if each["name"] == "moulded-cover")

    # Pasted: Python starts, and the designed-experiments page's own Python is loaded to read the table.
    page.fill("#runs-text", pasted(cover))
    page.click("#read-runs")
    reading = "!document.getElementById('runs-said').textContent.startsWith('Reading')"
    page.wait_for_function(reading, timeout=BOOT_TIMEOUT)
    assert page.text_content("#runs-said").startswith(READ), page.text_content("#runs-said")
    assert roles(page) == ["ignore", "block", "factor", "factor", "factor", "response"]

    page.check("#runs-ordered")
    page.click("#review-runs")
    page.wait_for_function(
        "['ok', 'error'].includes(document.getElementById('status').dataset.state)"
        " && /review/.test(document.getElementById('status').textContent)",
        timeout=180_000,
    )
    assert "The review is ready" in page.text_content("#status"), page.text_content("#faults")
    assert [(row["id"], row["state"]) for row in page.evaluate(ROWS)] == [(f"T{n}", "ok") for n in range(1, 5)]
    assert page.get_attribute("#open-study", "href").startswith("https://factori.al/#c=")
    assert "numbers reproduced" in page.evaluate("window.__review.state.report.script")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")
    assert "Written by fixed rules" in page.frame_locator("#report").locator("body").inner_text()

    # A workbook: what reads one is installed when the table's reader first lacks it, and the table is read again.
    data = cover["review"]["reading"]["datasets"][0]
    book = openpyxl.Workbook()
    for row in [data["columns"], *data["rows"]]:
        book.active.append(row)
    held = io.BytesIO()
    book.save(held)
    kind = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    page.set_input_files("#runs-file", {"name": "Moulded cover.xlsx", "mimeType": kind, "buffer": held.getvalue()})
    page.wait_for_function(reading, timeout=120_000)
    assert page.text_content("#runs-said").startswith(READ), page.text_content("#runs-said")
    assert page.evaluate("window.__review.runs.title") == "Moulded cover"
    assert roles(page) == ["ignore", "block", "factor", "factor", "factor", "response"]
    assert to_relay == [], "nothing was sent to the relay"
    assert console.unexpected() == []
