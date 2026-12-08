"""The review page in Chromium, its Python answered natively by ``web/review/bootstrap.py``.

The page opens on the way to send in a report of your own, which is not open and says so. At its side, small, are
three stored examples and the way to run the reviewer on a computer of your own. An example opens as it was stored:
its report, the record of its tool calls and its review, with no Python started. A reader can then run the
calculations again. The table shows each tool call while it happens: every row waits in grey when the calls are
known from the start, turns to the page's own ink as its tool runs, and ends with the time it took and how it
ended. The review is on the page the moment the last call ends.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tests.web._support import WEB, load_module

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

HEADS = ["Step", "Tool", "What it does", "Started", "Took, ms", "Status"]
EXAMPLE = "seal-strength"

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

#: The example on show, as the page would ask for it again: each call without what it gave before.
ASKED = """(() => { const example = structuredClone(window.__review.state.example);
  example.calls = example.calls.map(({ id, tool, input }) => ({ id, tool, input }));
  return example; })()"""


@pytest.fixture(scope="module")
def glue() -> ModuleType:
    """Load the page's Python from its file, as the worker does."""
    return load_module("review_bootstrap_e2e", WEB / "review" / "bootstrap.py")


@pytest.fixture(scope="module")
def stored(build_script: ModuleType) -> dict[str, Any]:
    """Return ``review/examples.json`` as the build writes it."""
    return build_script.review_examples()


@pytest.fixture(scope="module")
def example(stored: dict[str, Any]) -> dict[str, Any]:
    """Return the stored example the tests open: the finished analysis."""
    return next(each for each in stored["examples"] if each["name"] == EXAMPLE)


@pytest.fixture
def page(chromium: Any, site: str, glue: ModuleType, stored: dict) -> Iterator[Any]:  # noqa: ANN401 - a Playwright Page
    """Open the page with its Python answered here, the build's examples served, and nothing else reachable.

    ``asked`` on the page given holds every question the page put to its Python, in order.
    """
    context = chromium.new_context(accept_downloads=True)
    context.route(
        re.compile(r".*"), lambda route: route.continue_() if route.request.url.startswith(site) else route.abort()
    )
    context.route(
        re.compile(r"/review/examples\.json$"),
        lambda route: route.fulfill(body=json.dumps(stored), content_type="application/json"),
    )
    opened = context.new_page()
    errors: list[str] = []
    opened.on("pageerror", lambda error: errors.append(str(error)))
    opened.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    opened.asked = []

    def answer(fn: str, payload: str) -> str:
        opened.asked.append(fn)
        entry = getattr(glue, fn, None) if re.fullmatch(r"api_[a-z_]+", fn) else None
        if not callable(entry):
            return json.dumps({"ok": False, "error": f"{fn} is not an entry point"})
        return entry(payload)

    opened.expose_function("__reviewNative", answer)
    opened.goto(f"{site}review/index.html")
    opened.wait_for_selector("#examples li")
    yield opened
    context.close()
    assert errors == [], errors


def shown(page: Any) -> None:  # noqa: ANN401
    """Open the stored example, and wait until its review is drawn in its frame, at its own height."""
    page.click(f"#examples a[href='#{EXAMPLE}']")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")


def finished(page: Any) -> None:  # noqa: ANN401
    """Wait until the last call has ended and the review is drawn again in its frame, at its own height."""
    page.wait_for_function("document.getElementById('status').textContent.includes('The review is ready')")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")


def ink(page: Any, token: str) -> str:  # noqa: ANN401
    """Return one of the page's colors as the browser computes it."""
    return page.evaluate(
        """(token) => { const probe = document.createElement('span'); probe.style.color = `var(${token})`;
                        document.body.append(probe); const color = getComputedStyle(probe).color; probe.remove();
                        return color; }""",
        token,
    )


def test_the_page_opens_on_a_report_of_your_own_with_the_examples_at_its_side(page, stored) -> None:
    assert page.evaluate("Array.from(document.querySelectorAll('h2'), (h) => h.textContent)")[0] == "Your report"
    own, side = page.locator(".review__own").bounding_box(), page.locator(".review__side").bounding_box()
    assert own["x"] + own["width"] <= side["x"], "the examples are at the side"
    assert own["width"] > 1.5 * side["width"], "a report of your own takes the room"
    assert all(kind in page.inner_text(".review__own") for kind in ("Word document", "PDF", "Excel workbook"))
    assert page.get_attribute("#file", "accept") == ".docx,.pdf,.xlsx"
    assert page.get_attribute("#email", "type") == "email"

    # Not open: every control is off, the reason is the controls' description, and nothing is sent.
    assert page.evaluate("document.querySelector('#own fieldset').disabled")
    assert all(page.locator(control).is_disabled() for control in ("#email", "#file", "#own button"))
    described = page.get_attribute("#own fieldset", "aria-describedby")
    assert page.inner_text(f"#{described}").startswith("Not open yet.")

    listed = page.evaluate("Array.from(document.querySelectorAll('#examples li'), (li) => li.innerText.split('\\n'))")
    assert [title for title, _ in listed] == [each["review"]["title"] for each in stored["examples"]]
    assert all(kind for _, kind in listed), "each says what kind of report it is"
    assert page.is_hidden("#shown"), "no example is opened for the reader"
    assert page.is_hidden("#status"), "Python is not started for a reader who has not asked"
    assert page.asked == []


def test_the_way_to_run_it_yourself_is_one_link_away(page) -> None:
    page.click(".review__side a[href='#yourself']")
    assert page.locator("#yourself").is_visible()
    commands = page.locator("#yourself pre").all_inner_texts()
    assert commands[0] == "pip install process-improve"
    assert "python -m process_improve.review instructions" in commands[1]
    assert "/plugin install doe-reviewer@process-improve" in commands[2]
    assert "Only Claude Code has been tested." in page.inner_text("#yourself")


def test_an_example_opens_as_it_was_stored_and_starts_no_python(page, site, example) -> None:
    shown(page)
    assert page.url == f"{site}review/index.html#{EXAMPLE}", "an example has an address"
    assert page.inner_text("#shown-title") == example["review"]["title"]
    assert page.inner_text("#shown-kind").startswith("A finished analysis. It is made up")
    assert page.get_attribute(f"#examples a[href='#{EXAMPLE}']", "aria-current") == "true"
    assert page.evaluate("document.activeElement.id") == "shown-title"

    page.click("details.review__document summary")
    assert page.inner_text("#document").strip() == example["document"].strip()

    rows = page.evaluate(ROWS)
    assert [(row["id"], row["state"]) for row in rows] == [(call["id"], call["outcome"]) for call in example["calls"]]
    assert all(re.fullmatch(r"\d\d:\d\d:\d\d", row["cells"][3]) for row in rows), "when each call was made"
    assert [row["cells"][4] for row in rows] == [str(round(call["seconds"] * 1000)) for call in example["calls"]]
    assert re.fullmatch(
        r"4 steps ran on \d+ [A-Z][a-z]+ \d{4}, when the review was made, in \d+ ms\.", page.text_content("#progress")
    )
    assert page.text_content("#tools-count") == str(len(page.evaluate("Object.keys(window.__review.state.about)")))

    assert page.text_content("#verdict") == example["stored"]["rating"]
    assert page.get_attribute("#open-study", "href") == example["link"]
    assert page.frame_locator("#report").locator("h1").inner_text() == example["review"]["title"]
    assert page.is_hidden("#status")
    assert page.asked == [], "a stored review is shown, not made again"


def test_an_example_opens_from_its_address(page, site, stored) -> None:
    plan = stored["examples"][0]
    page.goto(f"{site}review/index.html#{plan['name']}")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 500")
    assert page.inner_text("#shown-title") == plan["review"]["title"]
    assert page.text_content("#verdict") == plan["stored"]["rating"]
    assert page.text_content("#open-study") == f"Open the {plan['said']} in Factorial"


def test_examples_that_cannot_be_read_say_so_where_they_would_be(chromium, site) -> None:
    context = chromium.new_context()
    context.route(re.compile(r"/review/examples\.json$"), lambda route: route.fulfill(status=503, body="down"))
    opened = context.new_page()
    opened.goto(f"{site}review/index.html")
    opened.wait_for_selector("#examples li")
    assert opened.inner_text("#examples") == "The examples could not be read (HTTP 503)."
    assert opened.locator("#own-title").is_visible(), "the rest of the page is there"
    context.close()


@pytest.mark.slow
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_every_row_waits_in_grey_and_turns_to_ink_as_its_tool_runs(page, scheme) -> None:
    page.emulate_media(color_scheme=scheme)
    shown(page)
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
    assert page.is_hidden("#review"), "the stored review is put away while its numbers are made again"
    assert page.is_disabled("#run")

    page.evaluate("window.__release()")
    finished(page)
    rows = page.evaluate(ROWS)
    assert [row["state"] for row in rows] == ["ok"] * 4
    assert [row["color"] for row in rows] == [fg] * 4
    assert re.match(r"4 steps ran on this device in \d+ ms\. Read the review\.", page.text_content("#progress"))
    assert page.get_attribute("#steps", "aria-busy") == "false"
    assert page.asked == ["api_call"] * 4 + ["api_report"]


@pytest.mark.slow
def test_the_review_is_on_the_page_when_the_last_call_ends(page, example) -> None:
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    shown(page)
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

    assert page.text_content("#copy-script") == "Copy the Python code"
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
    assert all({"tool", "started", "seconds", "input", "output"} <= set(line) for line in lines), "what ran, and when"
    assert lines != example["calls"], "the calls made here, not the stored ones"
    assert page.text_content("#run") == "Run the calculations again"
    assert page.is_enabled("#run")


def test_the_frame_takes_the_color_mode_of_the_page(page) -> None:
    shown(page)
    theme = "document.getElementById('report').contentDocument.documentElement.dataset.theme ?? null"
    assert page.evaluate(theme) is None
    page.click("#mode")  # the site's switch: from the system's mode to the other one
    chosen = page.evaluate("document.documentElement.dataset.theme")
    assert chosen in {"light", "dark"}
    page.wait_for_function(f"({theme}) === {chosen!r}")


@pytest.mark.slow
def test_rows_are_added_as_calls_start_when_they_are_not_known_before(page) -> None:
    shown(page)
    page.evaluate(GATE, "T2")
    # Not awaited: the run holds at the gate, and the test looks at the table meanwhile.
    page.evaluate(f"() => {{ window.__review.run({{ ...{ASKED}, known: false }}); }}")
    page.wait_for_selector("#steps tr[data-id=T2][data-state=running]")
    rows = page.evaluate(ROWS)
    assert [(row["id"], row["state"]) for row in rows] == [("T1", "ok"), ("T2", "running")], "no row waits"
    assert page.text_content("#progress") == "Step 2: analyze_experiment is running."
    page.evaluate("window.__release()")
    finished(page)
    assert [row["state"] for row in page.evaluate(ROWS)] == ["ok"] * 4
    assert page.is_visible("#report")


@pytest.mark.slow
def test_a_review_that_fails_its_checks_draws_no_review_and_says_why(page) -> None:
    shown(page)
    page.evaluate(
        f"""() => {{ const example = {ASKED};
                   example.review.claims[1].recomputed.value = 123.456;
                   return window.__review.run({{ ...example, known: true }}); }}"""
    )
    assert page.get_attribute("#status", "data-state") == "error"
    assert "No review was drawn" in page.text_content("#status")
    assert "123.456 is not in the output" in page.text_content("#faults")
    assert page.is_hidden("#review"), "no page, no link and no script for a review that failed a check"
    assert [row["state"] for row in page.evaluate(ROWS)] == ["ok"] * 4, "the calls themselves ran"


@pytest.mark.slow
def test_a_call_that_does_not_end_well_says_how_it_ended(page) -> None:
    shown(page)
    page.evaluate(
        f"""() => {{ const example = {ASKED};
                   example.calls[3] = {{ id: "T4", tool: "no_such_tool", input: {{}} }};
                   return window.__review.run({{ ...example, known: true }}); }}"""
    )
    last = page.evaluate(ROWS)[3]
    assert (last["state"], last["cells"][5]) == ("invalid", "Not accepted")
    assert "Step 4 was not accepted: the input did not match what the tool takes." in page.text_content("#progress")


def test_on_a_narrow_screen_the_ways_stack_and_each_row_is_a_card(page) -> None:
    page.set_viewport_size({"width": 360, "height": 780})
    own, side = page.locator(".review__own").bounding_box(), page.locator(".review__side").bounding_box()
    assert own["y"] + own["height"] <= side["y"], "a report of your own first, then the examples under it"
    shown(page)
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    assert page.evaluate("getComputedStyle(document.querySelector('#steps tbody tr')).display") == "grid"
    took = page.evaluate("getComputedStyle(document.querySelector('#steps tbody .steps__took'), '::before').content")
    assert "Took, ms" in took, "a cell says what it is when the column heads are out of sight"
    assert page.get_attribute("#steps", "role") == "table", "drawn as cards, and still read out as a table"
