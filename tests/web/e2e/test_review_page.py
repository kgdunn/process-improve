"""The review page in Chromium, its Python answered natively by ``web/review/bootstrap.py``.

A reader presses one button. The table then shows each tool call while it happens: every row waits in
grey when the calls are known from the start, turns to the page's own ink as its tool runs, and ends
with the time it took and how it ended. The review is on the page the moment the last call ends.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tests.web._support import WEB, load_module

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

SCRIPTS = Path(__file__).parents[3] / "skills" / "doe-reviewer" / "scripts"
HEADS = ["Step", "Tool", "What it does", "Started", "Took, ms", "Status"]

#: Let a test hold one call back: the page's Python is asked only once ``window.__release()`` is called.
GATE = """(held) => {
  const native = window.__reviewNative;
  const wait = new Promise((release) => { window.__release = release; });
  window.__reviewNative = async (fn, payload) => {
    if (fn === "api_call" && JSON.parse(payload).id === held) await wait;
    return native(fn, payload);
  };
}"""

ROWS = """Array.from(document.querySelectorAll('#steps tbody tr'), (row) => ({
  id: row.dataset.id, state: row.dataset.state, color: getComputedStyle(row).color,
  cells: Array.from(row.cells, (cell) => cell.firstChild?.textContent ?? ''),
}))"""


@pytest.fixture(scope="module")
def glue() -> Iterator[ModuleType]:
    """Load the page's Python with the skill's scripts on Python's path, as the worker has them."""
    sys.path.insert(0, str(SCRIPTS))
    yield load_module("review_bootstrap_e2e", WEB / "review" / "bootstrap.py")
    sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def example(build_script: ModuleType) -> dict[str, Any]:
    """Return ``review/example.json`` as the build writes it."""
    return build_script.review_example()


@pytest.fixture
def page(chromium: Any, site: str, glue: ModuleType, example: dict) -> Iterator[Any]:  # noqa: ANN401 - a Playwright Page
    """Open the page with its Python answered here, the build's example served, and nothing else reachable."""
    context = chromium.new_context(accept_downloads=True)
    context.route(
        re.compile(r".*"), lambda route: route.continue_() if route.request.url.startswith(site) else route.abort()
    )
    context.route(
        re.compile(r"/review/example\.json$"),
        lambda route: route.fulfill(body=json.dumps(example), content_type="application/json"),
    )
    opened = context.new_page()
    errors: list[str] = []
    opened.on("pageerror", lambda error: errors.append(str(error)))
    opened.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)

    def answer(fn: str, payload: str) -> str:
        entry = getattr(glue, fn, None) if re.fullmatch(r"api_[a-z_]+", fn) else None
        if not callable(entry):
            return json.dumps({"ok": False, "error": f"{fn} is not an entry point"})
        return entry(payload)

    opened.expose_function("__reviewNative", answer)
    opened.goto(f"{site}review/index.html")
    opened.wait_for_function("document.getElementById('status').dataset.state === 'ok'")
    yield opened
    context.close()
    assert errors == [], errors


def finished(page: Any) -> None:  # noqa: ANN401
    """Wait until the last call has ended and the review is drawn in its frame, at its own height."""
    page.wait_for_function("document.getElementById('status').textContent.includes('The report is ready')")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")


def ink(page: Any, token: str) -> str:  # noqa: ANN401
    """Return one of the page's colors as the browser computes it."""
    return page.evaluate(
        """(token) => { const probe = document.createElement('span'); probe.style.color = `var(${token})`;
                        document.body.append(probe); const color = getComputedStyle(probe).color; probe.remove();
                        return color; }""",
        token,
    )


@pytest.mark.slow
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_every_row_waits_in_grey_and_turns_to_ink_as_its_tool_runs(page, scheme) -> None:
    page.emulate_media(color_scheme=scheme)
    assert page.is_hidden("#steps-section"), "no table before the reader asks"
    page.evaluate(GATE, "T2")
    page.click("#run")
    page.wait_for_selector("#steps tr[data-id=T2][data-state=running]")

    assert page.evaluate("Array.from(document.querySelectorAll('#steps th'), (th) => th.textContent)") == HEADS
    rows = page.evaluate(ROWS)
    assert [row["state"] for row in rows] == ["ok", "running", "waiting", "waiting"], "all four rows from the start"
    assert [row["cells"][0] for row in rows] == ["1", "2", "3", "4"]
    assert [row["cells"][1] for row in rows] == ["evaluate_design", *["analyze_experiment"] * 3]
    assert all(7 <= len(row["cells"][2].split()) <= 10 for row in rows), "what a tool does, in seven to ten words"
    grey, fg = ink(page, "--muted"), ink(page, "--fg")
    assert grey != fg
    assert [row["color"] for row in rows] == [fg, fg, grey, grey], "a row that waits is grey; one that ran is in ink"

    done, running, waits = rows[0], rows[1], rows[2]
    assert re.fullmatch(r"\d\d:\d\d:\d\d", done["cells"][3]), "the time it started, to the second"
    assert re.fullmatch(r"\d+", done["cells"][4]), "how long it took, in milliseconds"
    assert done["cells"][5] == "Done"
    assert re.fullmatch(r"\d\d:\d\d:\d\d", running["cells"][3])
    assert (running["cells"][4], running["cells"][5]) == ("", "Running")
    assert (waits["cells"][3], waits["cells"][4], waits["cells"][5]) == ("", "", "Waiting")
    assert page.text_content("#progress") == "Step 2 of 4: analyze_experiment is running."
    assert page.get_attribute("#steps", "aria-busy") == "true"
    assert page.is_hidden("#report-section")

    page.evaluate("window.__release()")
    finished(page)
    rows = page.evaluate(ROWS)
    assert [row["state"] for row in rows] == ["ok"] * 4
    assert [row["color"] for row in rows] == [fg] * 4
    assert re.match(r"4 steps ran on this device in \d+ ms\. Read the report\.", page.text_content("#progress"))
    assert page.get_attribute("#steps", "aria-busy") == "false"


@pytest.mark.slow
def test_the_review_is_on_the_page_when_the_last_call_ends(page, example) -> None:
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    page.click("#run")
    finished(page)  # nothing more is pressed: the last call's end draws the review
    assert page.text_content("#verdict") == "Do not rely on the conclusions as written"
    assert page.text_content("#open-study") == "Open the 12 runs in Factorial"
    assert page.get_attribute("#open-study", "href") == example["link"]

    frame = page.frame_locator("#report")
    assert frame.locator("h1").inner_text() == example["review"]["title"]
    assert frame.locator("section h2").count() == 8, "the review's eight sections"
    assert "allow-scripts" not in page.get_attribute("#report", "sandbox"), "text from a document runs nothing"
    assert frame.locator("script, #copy").count() == 0, "the page's own button copies; the frame's would do nothing"
    assert frame.locator("#check a.button").get_attribute("target") == "_blank"
    height = page.evaluate("document.getElementById('report').getBoundingClientRect().height")
    inside = page.evaluate("document.getElementById('report').contentDocument.body.offsetHeight")
    assert height >= inside > 1000, "the frame is as tall as the review, so the page scrolls and the frame does not"

    page.click("#copy-script")
    page.wait_for_function("document.getElementById('copied').textContent === 'Copied.'")
    assert "numbers reproduced" in page.evaluate("navigator.clipboard.readText()")
    with page.expect_download() as saved:
        page.click("#save-report")
    assert Path(saved.value.path()).read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert saved.value.suggested_filename == "review.html"
    with page.expect_download() as saved:
        page.click("#save-calls")
    lines = [json.loads(line) for line in Path(saved.value.path()).read_text(encoding="utf-8").splitlines()]
    assert [(line["id"], line["outcome"]) for line in lines] == [(f"T{n}", "ok") for n in (1, 2, 3, 4)]
    assert all({"tool", "seconds", "input", "output"} <= set(line) for line in lines), "the record of what ran"
    assert page.text_content("#run") == "Run the checks again"
    assert page.is_enabled("#run")


@pytest.mark.slow
def test_the_frame_takes_the_color_mode_of_the_page(page) -> None:
    page.click("#run")
    finished(page)
    theme = "document.getElementById('report').contentDocument.documentElement.dataset.theme ?? null"
    assert page.evaluate(theme) is None
    page.click("#mode")  # the site's switch: from the system's mode to the other one
    chosen = page.evaluate("document.documentElement.dataset.theme")
    assert chosen in {"light", "dark"}
    page.wait_for_function(f"({theme}) === {chosen!r}")


@pytest.mark.slow
def test_rows_are_added_as_calls_start_when_they_are_not_known_before(page) -> None:
    page.evaluate(GATE, "T2")
    # Not awaited: the run holds at the gate, and the test looks at the table meanwhile.
    page.evaluate("() => { window.__review.run({ ...window.__review.state.example, known: false }); }")
    page.wait_for_selector("#steps tr[data-id=T2][data-state=running]")
    rows = page.evaluate(ROWS)
    assert [(row["id"], row["state"]) for row in rows] == [("T1", "ok"), ("T2", "running")], "no row waits"
    assert page.text_content("#progress") == "Step 2: analyze_experiment is running."
    page.evaluate("window.__release()")
    finished(page)
    assert [row["state"] for row in page.evaluate(ROWS)] == ["ok"] * 4
    assert page.is_visible("#report")


@pytest.mark.slow
def test_a_review_that_fails_its_checks_draws_no_report_and_says_why(page) -> None:
    page.evaluate(
        """() => { const example = structuredClone(window.__review.state.example);
                   example.review.claims[1].recomputed.value = 123.456;
                   return window.__review.run({ ...example, known: true }); }"""
    )
    assert page.get_attribute("#status", "data-state") == "error"
    assert "No report was drawn" in page.text_content("#status")
    assert "123.456 is not in the output" in page.text_content("#faults")
    assert page.is_hidden("#review"), "no page, no link and no script for a review that failed a check"
    assert [row["state"] for row in page.evaluate(ROWS)] == ["ok"] * 4, "the calls themselves ran"


@pytest.mark.slow
def test_a_call_that_does_not_end_well_says_how_it_ended(page) -> None:
    page.evaluate(
        """() => { const example = structuredClone(window.__review.state.example);
                   example.calls[3] = { id: "T4", tool: "no_such_tool", input: {} };
                   return window.__review.run({ ...example, known: true }); }"""
    )
    last = page.evaluate(ROWS)[3]
    assert (last["state"], last["cells"][5]) == ("invalid", "Not accepted")
    assert "Step 4 was not accepted: the input did not match what the tool takes." in page.text_content("#progress")


@pytest.mark.slow
def test_on_a_narrow_screen_each_row_is_a_card_and_nothing_runs_off_the_side(page) -> None:
    page.set_viewport_size({"width": 360, "height": 780})
    page.click("#run")
    finished(page)
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    assert page.evaluate("getComputedStyle(document.querySelector('#steps tbody tr')).display") == "grid"
    took = page.evaluate("getComputedStyle(document.querySelector('#steps tbody .steps__took'), '::before').content")
    assert "Took, ms" in took, "a cell says what it is when the column heads are out of sight"
    assert page.get_attribute("#steps", "role") == "table", "drawn as cards, and still read out as a table"


def test_the_report_to_check_can_be_read_before_it_is_checked(page, example) -> None:
    assert page.is_enabled("#run")
    page.click("details.review__document summary")
    assert page.inner_text("#document").strip() == example["document"].strip()
    assert page.text_content("#tools-count") == "64"
