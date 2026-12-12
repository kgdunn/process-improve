"""The review page in Chromium, its Python answered natively by ``web/second-opinion/bootstrap.py``.

The page opens on two ways to a second opinion: a table of runs of your own, which fixed rules review on the
device with no language model, and a report of your own, which is off until the review relay says it takes
reports. At their side, small, are three stored examples and the way to run the reviewer on a computer of your own.
An example opens as it was stored: its report, the record of its tool calls and its review, with no Python started.
A reader can then run the calculations again. The table shows each tool call while it happens: every row waits in
grey when the calls are known from the start, turns to the page's own ink as its tool runs, and ends with the time
it took and how it ended. The review is on the page the moment the last call ends.

A report of the reader's own goes through the relay itself (``deploy/factorial/review_relay.py``), run here behind
the page as the site's web server runs it, with stand-ins for the language model and the mail server
(``tests/deploy/_relay.py``): so no test here costs anything, and none reads what a real model would say.
"""

from __future__ import annotations

import base64
import json
import math
import re
import socket
import threading
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tests.web._browser import close
from tests.web._support import ROOT, WEB, load_module, source

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType, SimpleNamespace

HEADS = ["Step", "Tool", "What it does", "Started", "Took, ms", "Status"]
EXAMPLE = "seal-strength"
READER = "reader@example.com"

#: The relay's address on the site, and what it says of itself when it has no budget: the form stays off.
RELAY = re.compile(r"/api/review(/[a-z]+)?$")
#: The file the page asks for as fixed rules finish a review, so that the site's log can count the review.
BY_RULE = "/second-opinion/by-rule.txt"
NOT_SET_UP = {"ok": True, "open": False, "set_up": False, "trial": False, "characters": 200_000, "kinds": []}
OPEN = NOT_SET_UP | {"open": True, "set_up": True}

#: Let a test hold calls back, one id or a list: the page's Python is asked for one only once
#: ``window.__release(id)`` is called, the first held without an id.
GATE = """(held) => {
  const native = window.__reviewNative;
  const ids = [held].flat(), releases = {};
  const waits = Object.fromEntries(ids.map((id) => [id, new Promise((release) => { releases[id] = release; })]));
  window.__release = (id = ids[0]) => releases[id]();
  window.__reviewNative = async (fn, payload) => {
    if (["api_call", "api_answer"].includes(fn)) await waits[JSON.parse(payload).id];
    return native(fn, payload);
  };
}"""

#: Stand in for the browser's hold on the screen: ``window.__locks`` lists each time it is asked for and let go.
LOCKS = """() => { window.__locks = [];
  const request = async (kind) => (window.__locks.push(kind), { release: async () => window.__locks.push("let go") });
  Object.defineProperty(navigator, "wakeLock", { value: { request }, configurable: true }); }"""

#: Make the page's Python fail to answer the first ``times`` calculations asked of it, as a worker that broke does
#: (``failed``, in worker.js): ``window.__failed`` counts them.
BREAKS = """(times) => {
  const native = window.__reviewNative;
  window.__failed = 0;
  window.__reviewNative = async (fn, payload) => {
    const calculation = fn === "api_answer" && JSON.parse(payload).name === "call";
    if (!calculation || window.__failed >= times) return native(fn, payload);
    window.__failed += 1;
    return JSON.stringify({ ok: false, error: "Python ran out of memory", failed: true });
  };
}"""

#: What the tab keeps of the review it is making (``RUNNING`` in the page's app.js), or null.
HELD = "JSON.parse(sessionStorage.getItem('second-opinion-running'))"

ROWS = """Array.from(document.querySelectorAll('#steps tbody tr[data-id]'), (row) => ({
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
    return load_module("review_bootstrap_e2e", WEB / "second-opinion" / "bootstrap.py")


@pytest.fixture(scope="module")
def stored(build_script: ModuleType) -> dict[str, Any]:
    """Return ``second-opinion/examples.json`` as the build writes it."""
    return build_script.review_examples()


@pytest.fixture(scope="module")
def example(stored: dict[str, Any]) -> dict[str, Any]:
    """Return the stored example the tests open: the finished analysis."""
    return next(each for each in stored["examples"] if each["name"] == EXAMPLE)


@pytest.fixture
def page(chromium: Any, site: str, glue: ModuleType, stored: dict) -> Iterator[Any]:  # noqa: ANN401 - a Playwright Page
    """Open the page with its Python answered here, the build's examples served, and nothing else reachable.

    ``asked`` on the page given holds every question the page put to its Python, in order, and ``errors`` what the
    browser's console called an error: a test that expects one takes it out. The review relay answers that it is
    not set up, so the form is off: a test that opens it puts its own answer in the relay's place, and opens the
    page again.
    """
    context = chromium.new_context(accept_downloads=True)
    context.route(
        re.compile(r".*"), lambda route: route.continue_() if route.request.url.startswith(site) else route.abort()
    )
    context.route(RELAY, lambda route: route.fulfill(json=NOT_SET_UP))
    context.route(
        re.compile(r"/second-opinion/examples\.json$"),
        lambda route: route.fulfill(body=json.dumps(stored), content_type="application/json"),
    )
    opened = context.new_page()
    errors: list[str] = []
    opened.on("pageerror", lambda error: errors.append(str(error)))
    opened.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    opened.asked = []
    opened.errors = errors

    def answer(fn: str, payload: str) -> str:
        opened.asked.append(fn)
        entry = getattr(glue, fn, None) if re.fullmatch(r"api_[a-z_]+", fn) else None
        if not callable(entry):
            return json.dumps({"ok": False, "error": f"{fn} is not an entry point"})
        return entry(payload)

    opened.expose_function("__reviewNative", answer)
    opened.goto(f"{site}second-opinion/index.html")
    opened.wait_for_selector("#examples li")
    yield opened
    close(context)
    assert errors == [], errors


@pytest.fixture
def at_runs(page: Any) -> Any:  # noqa: ANN401
    """Open the page again at "#runs", as Factorial opens it: only there is the form for a table of runs on show."""
    page.evaluate("location.hash = '#runs'")
    page.reload()
    page.wait_for_selector("#examples li")
    return page


def shown(page: Any) -> None:  # noqa: ANN401
    """Open the stored example, and wait until its review is drawn in its frame, at its own height."""
    page.click(f"#examples a[href='#{EXAMPLE}']")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")


def finished(page: Any) -> None:  # noqa: ANN401
    """Wait until the last call has ended and the review is drawn again in its frame, at its own height."""
    page.wait_for_function("document.getElementById('status').textContent.includes('The review is ready')")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 1000")


def on_show(page: Any) -> list[str]:  # noqa: ANN401
    """Return what Feedback, opened from the review's last section, lists as sent; the dialog is closed again."""
    page.click("#say")
    page.wait_for_function("document.querySelector('#feedback-sent').textContent.includes('Tab on show')")
    listed = page.locator("#feedback-sent li").all_text_contents()
    close_feedback(page)
    return listed


def close_feedback(page: Any) -> None:  # noqa: ANN401
    """Close Feedback with its close button, once its screenshot is in: the dialog grows then, and moves the button."""
    page.wait_for_function(
        "!document.querySelector('#feedback-dialog [data-note=\"shot\"]').textContent.startsWith('Taking')"
    )
    page.click("#feedback-dialog .sheet__head [data-close]")
    page.wait_for_function("!document.querySelector('#feedback-dialog').open")


def ink(page: Any, token: str) -> str:  # noqa: ANN401
    """Return one of the page's colors as the browser computes it."""
    return page.evaluate(
        """(token) => { const probe = document.createElement('span'); probe.style.color = `var(${token})`;
                        document.body.append(probe); const color = getComputedStyle(probe).color; probe.remove();
                        return color; }""",
        token,
    )


def test_the_page_opens_on_a_report_of_your_own_with_the_examples_at_its_side(page, stored) -> None:
    lede = "Send in a report of a designed experiment, and get a second opinion on it."
    assert page.inner_text(".review__lede") == lede
    assert page.locator("h2:visible").first.text_content() == "Your report", "the page asks for one thing"
    assert page.locator("[data-runs]").count() == 4, "the form for a table of runs, and the words that go with it"
    assert page.locator("[data-runs]:visible").count() == 0, "are off the page for now"
    assert page.is_hidden("#runs-text")
    own, side = (page.locator(f".review__{part}").bounding_box() for part in ("own", "side"))
    assert own["x"] + own["width"] <= side["x"], "the examples are at the side"
    assert own["width"] > 1.5 * side["width"], "a report of your own takes the room"
    assert all(kind in page.inner_text(".review__own") for kind in ("Word document", "PDF", "Excel workbook"))
    assert page.get_attribute("#file", "accept") == ".docx,.pdf,.xlsx,.txt,.md,.csv"
    assert page.get_attribute("#email", "type") == "email"
    assert page.get_attribute("#code", "autocomplete") == "one-time-code"
    fields = page.evaluate("Array.from(document.querySelectorAll('#own input, #own button'), (each) => each.id)")
    assert fields == ["file", "email", "send-code", "code", "updates", "review-it"], "the report first, then whose"
    said = page.inner_text("#file-hint")
    assert "the file itself goes nowhere" in said, "what leaves the device is said where the file is chosen"
    assert "The text goes to our server and to Anthropic" in said
    assert "We keep no copy." in said
    assert not page.is_checked("#updates"), "nobody is kept up to date who did not tick the box"
    assert page.is_hidden("#updates-box"), "asked only once a relay says it keeps a list of updates"

    # Not open: every control is off, the reason is the controls' description, and nothing is sent.
    assert page.evaluate("document.querySelector('#own fieldset').disabled")
    controls = ("#email", "#file", "#code", "#updates", "#send-code")
    assert all(page.locator(control).is_disabled() for control in controls)
    assert page.is_disabled("#review-it")
    described = page.get_attribute("#own fieldset", "aria-describedby")
    assert page.inner_text(f"#{described}").startswith("Not open yet.")

    listed = page.evaluate("Array.from(document.querySelectorAll('#examples li'), (li) => li.innerText.split('\\n'))")
    assert [title for title, _ in listed] == [each["review"]["title"] for each in stored["examples"]]
    assert all(kind for _, kind in listed), "each says what kind of report it is"
    assert page.is_hidden("#shown"), "no example is opened for the reader"
    assert page.is_hidden("#status"), "Python is not started for a reader who has not asked"
    assert page.is_hidden("#counts"), "no review service answers: there is nothing counted to show"
    assert page.is_hidden("#sofar")
    assert page.asked == []


def test_opened_for_a_study_s_runs_the_two_forms_are_one_choice_and_each_says_where_what_it_is_given_goes(
    at_runs,
) -> None:
    page = at_runs
    assert page.locator("[data-runs]:visible").count() == 4, "the form for a table of runs, with its words"
    titles = page.evaluate("Array.from(document.querySelectorAll('h2'), (h) => h.textContent)")
    assert titles[:2] == ["Your runs", "Your report"], "what costs nothing and waits for nobody comes first"
    runs, own = (page.locator(f".review__{part}").bounding_box() for part in ("runs", "own"))
    assert runs["y"] + runs["height"] <= own["y"], "a report of your own under your runs"
    choose, forms = page.locator("#choose"), page.locator(".review__ways").bounding_box()
    assert choose.text_content() == "Use one of these two forms. You do not need both: each gives a review."
    line = choose.bounding_box()
    assert line["y"] + line["height"] <= forms["y"], "the line that says to use one is over both forms"
    for form, way in (("runs", "Either: stays on your device"), ("own", "Or: sent to a language model")):
        first = page.locator(f".review__{form} > *").first
        assert first.text_content() == way, "a form begins with which of the two it is"
        assert first.bounding_box()["y"] < page.locator(f"#{form}-title").bounding_box()["y"], "over the form's title"


#: What of the framed review could hold a swipe on a phone: whether the framed page can scroll, each part that is wider
#: than the frame outside a table of runs, and each box that scrolls sideways.
HOLDS = """() => {
  const inside = document.getElementById('report').contentDocument;
  const parts = [...inside.querySelectorAll('body *')];
  const edge = inside.documentElement.clientWidth + 0.5;
  return {
    page: inside.documentElement.style.overflow,
    wide: parts.filter((el) => !el.closest('.scroll') && el.getBoundingClientRect().right > edge)
      .map((el) => el.tagName),
    scroll: parts.filter((el) => el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).overflowX !== 'visible')
      .map((el) => el.className || el.tagName),
  };
}"""


def test_on_a_phone_a_swipe_on_the_review_moves_the_page(page, example) -> None:
    """The framed review never scrolls, nothing in it is wider than it, and only a table of runs scrolls sideways."""
    page.set_viewport_size({"width": 320, "height": 700})
    shown(page)
    page.wait_for_function("document.getElementById('report').contentDocument?.querySelector('h1')")
    held = page.evaluate(HOLDS)
    assert held["page"] == "hidden", "a frame that could scroll holds the swipe that was meant for the page"
    assert held["wide"] == []
    assert set(held["scroll"]) <= {"scroll", "PRE"}, "a table of runs, and the lines of the Python code"
    assert page.frame_locator("#report").locator("table").count() == len(example["review"]["reading"]["datasets"])


#: Bring a tag of the framed review that names a calculation to the middle of the window; return what it names and
#: where it is in the window, for a press on it.
TAG = """() => {
  const frame = document.getElementById('report');
  const tag = frame.contentDocument.querySelector("a.chip[href*='#T']");
  const at = () => {
    const [outer, inner] = [frame.getBoundingClientRect(), tag.getBoundingClientRect()];
    return { x: outer.left + inner.left + inner.width / 2, y: outer.top + inner.top + inner.height / 2 };
  };
  scrollTo({ top: at().y + scrollY - innerHeight / 2, behavior: 'instant' });
  return { names: tag.getAttribute('href').split('#')[1], ...at() };
}"""

#: How far under the top of the window a place in the framed review is.
PLACE = """(id) => { const frame = document.getElementById('report');
  return frame.getBoundingClientRect().top + frame.contentDocument.getElementById(id).getBoundingClientRect().top; }"""


def test_a_tag_in_the_review_goes_to_what_it_names_and_the_review_stays_in_its_frame(page, example) -> None:
    shown(page)
    assert "Press a tag to go to what it names." in page.inner_text("#tags-hint")
    tag = page.evaluate(TAG)
    assert tag["names"] in [call["id"] for call in example["calls"]], "the tag names a calculation"
    assert not 0 <= page.evaluate(PLACE, tag["names"]) < page.viewport_size["height"], "which is out of sight"

    # Followed as "#T1", the tag loaded this page into the frame, which the site lets no frame show: the frame went
    # blank. No script runs in the frame, so the link itself has to stay in the review.
    page.mouse.click(tag["x"], tag["y"])
    page.wait_for_function(f"(() => {{ const top = ({PLACE})('{tag['names']}'); return top > -2 && top < 60; }})()")
    frame = "document.getElementById('report')"
    assert page.evaluate(f"{frame}.contentWindow.location.href") == f"about:srcdoc#{tag['names']}"
    assert page.evaluate(f"{frame}.contentDocument.querySelector('h1').innerText") == example["review"]["title"]
    assert page.evaluate(f"{frame}.contentDocument.querySelector(':target').id") == tag["names"], "the place is ringed"
    ringed = f"getComputedStyle({frame}.contentDocument.querySelector(':target')).outlineStyle"
    assert page.evaluate(ringed) == "solid"
    links = f"Array.from({frame}.contentDocument.querySelectorAll('a.chip'), (each) => each.getAttribute('href'))"
    assert all(href.startswith("about:srcdoc#") for href in page.evaluate(links)), "every tag stays in the review"


def test_a_row_of_the_calculations_is_shaded_by_how_its_call_stands(page) -> None:
    """Green once it is done, ochre while it runs, red when it failed; a call that waits or was refused has none."""
    page.emulate_media(reduced_motion="reduce")  # a shade then does not fade in: it is read as soon as it is set
    shown(page)
    page.wait_for_selector("#steps tr[data-state=ok]")
    rows = "document.querySelectorAll('#steps tbody tr')"
    page.evaluate(f"{rows}.forEach((row, n) => {{ row.dataset.state = ['ok', 'running', 'crashed', 'refused'][n]; }})")
    shades = page.evaluate(f"Array.from({rows}, (row) => getComputedStyle(row).backgroundColor)")
    assert len(set(shades)) == 4, "each state has its own shade"
    assert shades[3] == "rgba(0, 0, 0, 0)", "a call that was refused has none: nothing failed"


def test_the_way_to_run_it_yourself_is_folded_away_and_one_link_away(page, site) -> None:
    assert page.is_visible("#yourself-title"), "its heading is on the page, and opens it"
    assert page.is_hidden("#yourself pre"), "the rest is folded away: most readers send a report in"
    page.click(".review__side a[href='#yourself']")
    assert page.locator("#yourself").is_visible()
    assert page.is_visible("#yourself pre")
    page.click("#yourself summary")
    assert page.is_hidden("#yourself pre"), "the heading folds it away again"
    page.click(".review__side a[href='#yourself']")
    assert page.is_visible("#yourself pre"), "and the link opens it again, at the address it already has"
    page.goto(f"{site}second-opinion/index.html")
    # The reviewer skill, where the page first names it, is a link to the same place, and there to its code.
    page.click("#yourself summary")
    page.click("ul[aria-labelledby=happens-title] a[href='#yourself']")
    assert page.is_visible("#yourself pre"), "the link opens what is folded away"
    assert page.evaluate("document.getElementById('yourself').getBoundingClientRect().top") < 200, "and goes to it"
    code = page.locator("#yourself-more > p a")
    assert code.inner_text() == "reviewer skill"
    assert (
        code.get_attribute("href") == "https://github.com/kgdunn/process-improve/tree/main/src/process_improve/review"
    )

    page.goto(f"{site}second-opinion/index.html#yourself")
    page.reload()
    assert page.is_visible("#yourself pre"), "its address opens it too"
    commands = page.locator("#yourself pre").all_inner_texts()
    assert commands[0] == "pip install process-improve"
    assert commands[1].startswith('Run "python -m process_improve.review instructions"')
    assert commands[1].endswith("to review <name of your file>"), "no file is chosen yet: the place of its name"
    assert "/plugin install doe-reviewer@process-improve" in commands[2]
    assert "Only Claude Code has been tested." in page.inner_text("#yourself")


def test_an_example_opens_as_it_was_stored_and_starts_no_python(page, site, example) -> None:
    shown(page)
    assert page.url == f"{site}second-opinion/index.html#{EXAMPLE}", "an example has an address"
    assert page.inner_text("#shown-title") == example["review"]["title"]
    assert page.inner_text("#shown-kind").startswith("A finished analysis. It is made up")
    assert page.get_attribute(f"#examples a[href='#{EXAMPLE}']", "aria-current") == "true"
    assert page.evaluate("document.activeElement.id") == "shown-title"

    page.click("details.review__document summary")
    assert page.text_content("#document").strip() == example["document"].strip()
    written = example["document"].splitlines()
    read = page.locator("#document-read")
    assert read.is_visible(), "a report written in Markdown is drawn as its reader would see it"
    assert page.is_hidden("#document")
    assert read.locator("h4").inner_text() == written[0].removeprefix("# "), "its title, under the page's headings"
    assert read.locator("table").count() == sum(line.startswith("|---") for line in written)
    assert not any(mark in read.inner_text() for mark in ("|", "## ", "---")), "and none of its marks is shown"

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


def test_feedback_is_in_the_top_line_and_the_review_ends_with_a_section_that_opens_it(page, site) -> None:
    posted: list[dict] = []

    def relay(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        posted.append(route.request.post_data_json)
        route.fulfill(json={"ok": True, "reference": "FB-7K3Q2M", "receipt": False})

    page.context.route(f"{site}api/feedback", relay)
    listing = "document.querySelector('#feedback-sent').textContent.includes('Tab on show: Second opinion: {}')"
    topic = "document.querySelector('#feedback-dialog input[name=topic]:checked').value"

    top = page.evaluate("Array.from(document.querySelector('.site-top').children, (each) => each.className)")
    assert top == ["about__back", "feedback-slot", "mode-switch"], "the way back, Feedback, the color mode"
    page.click("#feedback")
    page.wait_for_function(listing.format("the form"))
    assert page.evaluate(topic) == "general"
    assert page.text_content("#feedback-dialog [data-note='shows']").endswith("including your report and its review.")
    assert not page.is_visible("#feedback-study"), "the page has no study to send"
    close_feedback(page)

    assert not page.is_visible("#say"), "no review is on show yet"
    shown(page)
    numbered = page.frame_locator("#report").locator("section > h2 > span").all_inner_texts()
    assert numbered == [str(n) for n in range(1, 9)], "the eight sections of the framed review"
    assert page.text_content("#say-title") == "9 Tell us what you think of this review", "and the page's, after them"
    box = "document.querySelector('{}').getBoundingClientRect().toJSON()"
    frame, said = (page.evaluate(box.format(each)) for each in ("#report", ".review__say"))
    assert said["top"] == pytest.approx(frame["bottom"], abs=1), "in one sheet with the frame"
    assert (said["left"], said["right"]) == (frame["left"], frame["right"])

    page.click("#say")
    page.wait_for_function(listing.format(EXAMPLE))
    assert page.evaluate(topic) == "algorithm", 'the topic is "A result"'
    page.wait_for_selector("#feedback-shot[src^='data:image/jpeg;base64,']")
    page.fill("#feedback-message", "The review calls the centre runs a problem, and they are not one.")
    page.click("#feedback-send")
    page.wait_for_function("document.querySelector('#feedback-dialog [data-part=sent]').hidden === false")
    [report] = posted
    assert report["topic"] == "algorithm"
    assert report["screenshot"].startswith("data:image/jpeg;base64,"), "a screenshot of the page, as the app sends"
    assert report["context"]["tab"] == f"Second opinion: {EXAMPLE}", "which review, by its name"
    assert set(report["context"]) <= {"commit", "tab", "browser", "window"}, "and no word of the report"


def test_an_example_opens_from_its_address(page, site, stored) -> None:
    plan = stored["examples"][0]
    page.goto(f"{site}second-opinion/index.html#{plan['name']}")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 500")
    assert page.inner_text("#shown-title") == plan["review"]["title"]
    assert page.text_content("#verdict") == plan["stored"]["rating"]
    assert page.text_content("#open-study") == f"Open the {plan['said']} in Factorial"


def test_a_link_to_its_address_before_11_december_2026_opens_it_with_the_link_s_query_and_place(
    page, site, stored
) -> None:
    """Links shared to /review/ still open the page, and the example they name; search engines move on."""
    plan = stored["examples"][0]
    page.goto(f"{site}review/?ref=post#{plan['name']}")
    page.wait_for_url(f"{site}second-opinion/?ref=post#{plan['name']}")
    page.wait_for_function("parseFloat(document.getElementById('report').style.height) > 500")
    assert page.inner_text("#shown-title") == plan["review"]["title"]
    old = " ".join(source("review/index.html").split())
    assert '<link rel="canonical" href="https://factori.al/second-opinion/">' in old
    assert '<meta name="robots" content="noindex">' in old
    caddy = (ROOT / "deploy" / "factorial" / "factorial.caddy").read_text(encoding="utf-8")
    redirect = "@opinion path /review /review/ /review/index.html\n\tredir @opinion /second-opinion/{?query} permanent"
    assert redirect in caddy, "a 301 on the server, keeping ?ref="


def test_a_request_its_route_is_still_fetching_when_a_test_ends_fails_no_test_after_it(chromium, site) -> None:
    waiting: list[Any] = []

    def held(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        waiting.append(route)
        route.fulfill(response=route.fetch(url=f"http://127.0.0.1:{silent.getsockname()[1]}/"))

    with socket.create_server(("127.0.0.1", 0)) as silent:  # it takes the request and never answers
        context = chromium.new_context()
        context.route(RELAY, held)
        opened = context.new_page()
        opened.goto(f"{site}second-opinion/index.html")
        while not waiting:
            opened.wait_for_timeout(20)
        close(context)
        after = chromium.new_context()  # Playwright raises what a route left behind from the calls that follow
        after.new_page().goto(f"{site}second-opinion/index.html")
        after.close()


def test_examples_that_cannot_be_read_say_so_where_they_would_be(chromium, site) -> None:
    context = chromium.new_context()
    context.route(re.compile(r"/second-opinion/examples\.json$"), lambda route: route.fulfill(status=503, body="down"))
    opened = context.new_page()
    opened.goto(f"{site}second-opinion/index.html")
    opened.wait_for_selector("#examples li")
    assert opened.inner_text("#examples") == "The examples could not be read (HTTP 503)."
    assert opened.locator("#own-title").is_visible(), "the rest of the page is there"
    close(context)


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
    about = [row["cells"][2] for row in rows]
    assert all(7 <= len(line.split()) <= 10 for line in about[:2]), "what a tool does, in seven to ten words"
    assert [line.split(",")[0] for line in about[2:]] == ["As step 2", "As step 3"], "a tool called again says how"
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
    own, side = (page.locator(f".review__{part}").bounding_box() for part in ("own", "side"))
    assert own["y"] + own["height"] <= side["y"], "a report of your own, then the examples under it"
    shown(page)
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    assert page.evaluate("getComputedStyle(document.querySelector('#steps tbody tr')).display") == "grid"
    took = page.evaluate("getComputedStyle(document.querySelector('#steps tbody .steps__took'), '::before').content")
    assert "Took, ms" in took, "a cell says what it is when the column heads are out of sight"
    assert page.get_attribute("#steps", "role") == "table", "drawn as cards, and still read out as a table"


def test_what_a_review_checks_and_what_happens_stand_side_by_side_and_stack_on_a_narrow_screen(page) -> None:
    # Each list is found by its title, so the title is the list's name to a screen reader too.
    checks, happens = (page.get_by_role("list", name=title) for title in ("What it checks", "What happens"))
    assert checks.locator("li").all_inner_texts() == [
        "Is the design sound?",
        "Could it detect what matters?",
        "Does every number reproduce?",
        "Do the conclusions follow?",
    ]
    assert happens.locator("li").all_inner_texts() == [
        "The reviewer skill of process-improve reads the report.",
        "A language model runs the skill, not a person.",
        "Open-source tools do every calculation.",
        "You can watch each one run.",
        "The tools and the check run in your web browser.",
        "A table of runs needs no language model: fixed rules review it.",
    ]

    def side_by_side(width: int) -> bool:
        page.set_viewport_size({"width": width, "height": 780})
        return checks.bounding_box()["y"] == happens.bounding_box()["y"]

    narrow, wide = 300, 1280
    assert side_by_side(wide), "side by side on a wide screen"
    assert not side_by_side(narrow), "one under the other on a narrow one"
    while wide - narrow > 1:  # close in on the narrowest screen that has them side by side
        middle = (narrow + wide) // 2
        narrow, wide = (narrow, middle) if side_by_side(middle) else (middle, wide)

    assert side_by_side(wide)
    left, right = checks.bounding_box(), happens.bounding_box()
    assert left["x"] + left["width"] <= right["x"]
    line = page.evaluate("parseFloat(getComputedStyle(document.querySelector('.review__points')).lineHeight)")
    heights = page.locator(".review__points li").evaluate_all("(all) => all.map((each) => each.offsetHeight)")
    assert max(heights) < 1.5 * line, f"no line is wrapped at {wide}px, the narrowest screen with two columns"

    for width in (narrow, 360, 300):
        assert not side_by_side(width)
        left, right = checks.bounding_box(), happens.bounding_box()
        assert left["x"] == right["x"], f"one column at {width}px"
        assert left["y"] + left["height"] <= right["y"], f"the second list under the first at {width}px"
        assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth"), width


# --------------------------------------------------------------------------- a report of the reader's own


def unpacked(link: str) -> dict:
    """Return the study a link to Factorial holds: what the app reads after the ``#c=``."""
    packed = link.partition("#c=")[2]
    return json.loads(zlib.decompress(base64.urlsafe_b64decode(packed + "=" * (-len(packed) % 4)), -15))


def reopened(page: Any, site: str, says: dict | int, search: str = "") -> None:  # noqa: ANN401
    """Open the page again with the relay saying ``says`` of itself, or answering with that HTTP status."""
    answer = {"status": says, "body": "Bad Gateway"} if isinstance(says, int) else {"json": says}
    page.context.route(RELAY, lambda route: route.fulfill(**answer))
    page.goto(f"{site}second-opinion/index.html{search}")
    page.wait_for_selector("#examples li")
    page.wait_for_load_state("networkidle")


@pytest.mark.parametrize(
    ("says", "search", "is_open", "note"),
    [
        (OPEN, "", True, None),
        (OPEN | {"open": False}, "", False, "No room right now. No more reports are taken for the moment."),
        (OPEN | {"trial": True}, "", False, "Not open yet."),
        (OPEN | {"trial": True}, "?trial", True, None),
        (OPEN | {"trial": True, "open": False}, "?trial", False, "No room right now."),
        (502, "", False, "Not open yet."),
    ],
    ids=["open", "full", "a trial", "the trial's address", "a full trial", "no relay"],
)
def test_the_form_opens_when_the_relay_says_it_takes_reports(page, site, says, search, is_open, note) -> None:
    reopened(page, site, says, search)
    if says == 502:
        logged = page.errors.pop()
        assert "502" in logged, "the browser's own line for an address that did not answer"
    assert page.evaluate("document.querySelector('#own fieldset').disabled") is not is_open
    assert page.is_hidden("#own-closed") is is_open
    if is_open:
        assert page.get_attribute("#own fieldset", "aria-describedby") is None
        assert all(page.locator(control).is_enabled() for control in ("#file", "#email", "#send-code", "#code"))
    else:
        assert page.inner_text("#own-closed").startswith(note)
    assert page.asked == [], "Python is not started to open a form"


@pytest.fixture(scope="module")
def app() -> ModuleType:
    """Load the designed-experiments page's own Python, which makes the design a review's link opens."""
    return load_module("review_app_e2e", WEB / "bootstrap.py")


@pytest.fixture
def desk(page, site, glue, app, monkeypatch, tmp_path) -> Iterator[SimpleNamespace]:
    """Put the review relay behind the page, and open the page again: the form is on.

    The relay is the site's own, reached as on the site, with stand-ins for the model's API and the mail server
    (``desk`` in ``tests/deploy/_relay.py`` says what is given).
    """
    kit = pytest.importorskip("tests.deploy._relay")
    glue.designs_from(app)
    with kit.desk(site.rstrip("/"), tmp_path, monkeypatch) as running:
        page.context.route(RELAY, running.forward)
        page.goto(f"{site}second-opinion/index.html")
        page.wait_for_selector("#own fieldset:enabled")
        yield running
        # A review that ends asks the relay once more whether it takes reports (openDoor in app.js). A route still
        # fetching that answer as the relay closed was reset, and Playwright raised the reset from the page's own
        # teardown (seen in WebKit). So the page leaves while the relay still answers, and the routes let go, with
        # their errors, before it closes: what a closing relay cuts is then no test's failure.
        page.goto("about:blank", timeout=5_000)
        for routed in (*page.context.pages, page.context):
            routed.unroute_all(behavior="ignoreErrors")


def choose(page: Any, text: str, name: str = "Seal strength.md") -> None:  # noqa: ANN401
    """Choose a report, and wait until its text is read."""
    page.set_input_files("#file", {"name": name, "mimeType": "text/markdown", "buffer": text.encode()})
    page.wait_for_function("document.getElementById('file-said').textContent.includes('characters were read')")


def test_a_report_read_from_a_file_is_drawn_by_what_its_lines_are_and_sent_as_its_text(page, desk) -> None:
    """A Word document's headings, list and table, a PDF's page and a workbook's sheets: the same words, drawn."""
    files = pytest.importorskip("tests.web.review.test_glue")

    def pick(name: str, held: bytes) -> None:
        said = page.locator("#file-said")
        page.set_input_files("#file", {"name": name, "mimeType": "application/octet-stream", "buffer": held})
        page.wait_for_function("name => document.getElementById('shown-title').textContent === name", arg=name)
        assert "characters were read" in said.text_content()

    pick("Seal.docx", files.styled_word_document())
    page.click(".review__document summary")
    assert page.is_hidden("#document"), "the text is there, and what is drawn of it is shown"
    drawn = page.evaluate("[...document.getElementById('document-read').children].map((each) => each.tagName)")
    assert drawn == ["H4", "P", "H5", "UL", "DIV", "P"], "a title under the page's own headings, a list, a table"
    read = page.locator("#document-read")
    assert read.locator("li").all_inner_texts() == ["Eight runs", "y = b0 + b1*x1 + b2*x2"], "a star is a star"
    assert read.locator("th").all_inner_texts() == ["Run", "Strength"]
    assert read.locator("td").all_inner_texts() == ["1", "21.4"]
    sent = page.text_content("#document")
    assert sent.split("\n")[3:8] == ["The runs", "Eight runs", "y = b0 + b1*x1 + b2*x2", "Run | Strength", "1 | 21.4"]
    assert " ".join(read.inner_text().split()) == " ".join(sent.replace(" | ", " ").split()), "word for word"

    lines = [f"Seal strength was measured at setting {n} of the press, in newtons" for n in range(6)]
    pick("Seal.pdf", files.pdf(lines))
    assert read.locator(".review__mark").all_inner_texts() == ["PAGE 1"], "as the page sets it: the text says Page 1"
    assert read.locator(".review__mark").text_content() == "Page 1"
    assert read.locator("pre").inner_text().split("\n") == lines
    assert page.text_content("#document").split("\n") == ["[page 1]", *lines], "what is sent is not changed"

    pick("Seal.xlsx", files.workbook())
    assert read.locator(".review__mark").all_text_contents() == ["Sheet Runs", "Sheet Notes"]
    rows = ["Run\tTemperature\tStrength", "1\t150\t0.3", "2\t\t21.4"]
    assert read.locator("table").first.locator("tr").all_inner_texts() == rows
    assert read.locator("table").last.locator("th").count() == 0, "a sheet of one row has no head"

    words = "It was measured in newtons at each setting of the press. " * 12
    choose(page, f"# Seal strength\n\n{words}")
    assert not page.evaluate("document.getElementById('document-read').classList.contains('review__read--file')")
    assert read.locator("h4").inner_text() == "Seal strength", "a report in Markdown is drawn as before"
    choose(page, f"Seal strength\n{words}", "Seal.txt")
    assert (page.is_visible("#document"), page.is_hidden("#document-read")) == (True, True), "plain text as it is"


def signed_in(page: Any, desk: SimpleNamespace) -> str:  # noqa: ANN401
    """Ask for a code for the reader's address, and type the code the email holds; return it."""
    page.fill("#email", READER)
    page.click("#send-code")
    page.wait_for_function("document.getElementById('code-said').textContent.includes('on its way')")
    code = desk.mail.code()
    page.fill("#code", code)
    return code


def assert_the_calls(page: Any, example: dict) -> None:  # noqa: ANN401
    """Check the calls the page offers to save: each as it ran in the browser, as the example's stored calls ran."""
    with page.expect_download() as saved:
        page.click("#save-calls")
    trace = [json.loads(line) for line in Path(saved.value.path()).read_text(encoding="utf-8").splitlines()]
    ran, stored = (
        dict(leaves([(c["id"], c["tool"], c["input"], c["output"]) for c in calls]))
        for calls in (trace, example["calls"])
    )
    assert ran.keys() == stored.keys()
    # The calls ran here, and the example's on another machine: a fit's last digits follow the processor (6 or
    # 5.9999999999999964), so the numbers agree to 1e-9 and everything else exactly.
    assert [path for path, value in stored.items() if not agree(ran[path], value)] == []


def leaves(value: object, path: tuple = ()) -> Iterator[tuple[tuple, object]]:
    """Yield each value inside nested lists, tuples and dicts with the path to it; an empty one is a value."""
    if isinstance(value, dict) and value:
        for key, inner in value.items():
            yield from leaves(inner, (*path, key))
    elif isinstance(value, (list, tuple)) and value:
        for index, inner in enumerate(value):
            yield from leaves(inner, (*path, index))
    else:
        yield path, value


def agree(ran: object, stored: object) -> bool:
    """Say whether two values agree: numbers to 1e-9 of their size, anything else exactly."""
    numbers = all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in (ran, stored))
    return math.isclose(ran, stored, rel_tol=1e-9, abs_tol=1e-12) if numbers else ran == stored


def why(call: dict) -> str:
    """Return the reason a stand-in reviewer gives for a call: the page shows it in the call's row."""
    return f"To check what {call['tool']} gives for step {call['id']}."


def asks(desk: SimpleNamespace, example: dict) -> list[dict]:
    """Return a reviewer's answers that make the example's review: how a tool is called, its calls, then the check."""
    calls = [desk.use("call", why=why(call), tool=call["tool"], input=call["input"]) for call in example["calls"]]
    return [
        desk.says(desk.use("spec", tool=example["calls"][0]["tool"])),
        desk.says(*calls[:2]),  # two calls asked for in one answer
        *(desk.says(call) for call in calls[2:]),
        desk.says(desk.use("check", review=example["review"])),
    ]


@pytest.mark.slow
def test_a_report_of_your_own_is_reviewed_call_by_call_and_drawn_with_its_link(page, desk, example) -> None:
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    assert page.inner_text("#shown-title") == "Seal strength.md"
    assert page.inner_text("#shown-kind").startswith("Your report: the text of a file of plain text, as the reviewer")
    assert page.is_hidden("#again"), "there is no stored run to make again"
    sent = page.text_content("#document")
    assert sent.split() == example["document"].split(), "the reader sees what is sent before it is sent"
    assert desk.model.requests == [], "choosing a file sends nothing"

    signed_in(page, desk)
    assert desk.mail.sent_to == [[READER]]
    assert page.is_visible("#updates-box"), "the relay of today keeps a list of updates: the reader is asked"
    page.check("#updates")
    page.evaluate(GATE, "T2")
    page.click("#review-it")
    page.wait_for_selector("#steps tr[data-id=T2][data-state=running]")

    # While it runs: a row is added as each call starts, the form is off, and an example does not take the table.
    rows = page.evaluate(ROWS)
    assert [(row["id"], row["state"]) for row in rows] == [("T1", "ok"), ("T2", "running")], "no row waits"
    assert rows[0]["cells"][1] == example["calls"][0]["tool"]
    assert page.text_content("#progress") == f"Step 2: {example['calls'][1]['tool']} is running."
    assert page.evaluate("document.querySelector('#own fieldset').disabled")
    assert "The review is running" in page.inner_text("#own-said")
    assert page.input_value("#code") == "", "a code is good for one review"
    page.click(f"#examples a[href='#{EXAMPLE}']")
    assert page.inner_text("#shown-title") == "Seal strength.md"

    page.evaluate("window.__release()")
    finished(page)
    rows = page.evaluate(ROWS)
    assert [(row["id"], row["state"]) for row in rows] == [(f"T{n}", "ok") for n in (1, 2, 3, 4)]
    assert re.match(r"4 steps ran on this device in \d+ ms\. Read the review\.", page.text_content("#progress"))
    assert page.text_content("#verdict") == example["stored"]["rating"]
    assert page.frame_locator("#report").locator("h1").inner_text() == example["review"]["title"]
    assert page.text_content("#open-study") == f"Open the {example['said']} in Factorial"
    assert page.get_attribute("#open-study", "href").startswith("https://factori.al/#c=")
    assert unpacked(page.get_attribute("#open-study", "href")) == unpacked(example["link"]), "the study the build made"
    assert page.is_hidden("#no-study")
    assert page.asked == ["api_read", *["api_answer"] * 6, "api_study", "api_report"]
    assert page.evaluate("document.querySelector('#own fieldset').disabled") is False
    assert page.inner_text("#own-said") == ""

    # What the model was given: the text on the page, then what each call printed here; and what the relay kept.
    first, *_, last = desk.model.requests
    assert sent.strip() in first["messages"][0]["content"]
    [result] = [block for block in last["messages"][-1]["content"] if block["type"] == "tool_result"]
    assert result["content"].startswith("T4 ok "), "the last call's answer, as the reviewer's command prints one"
    kept = [json.loads(line) for line in desk.relay.journal.read_text(encoding="utf-8").splitlines()]
    steps = [(line["name"], line["outcome"]) for line in kept if "step" in line]
    assert steps == [("spec", "ok"), *[("call", "ok")] * 4, ("check", "passed")]
    assert kept[-1]["ended"] == "passed"
    assert READER not in desk.relay.journal.read_text(encoding="utf-8"), "the journal holds no address"
    assert listed(desk) == [READER], "the box was ticked: the address, and no word of the report"
    assert sorted(path.name for path in desk.relay.journal.parent.iterdir()) == [
        "day.json", "key", "reviewer.json", "reviews.jsonl", "updates.jsonl",
    ], "and no copy of the report"  # fmt: skip
    assert_the_calls(page, example)


@pytest.mark.slow
def test_each_row_of_a_reader_s_own_review_says_why_its_calculation_is_made(page, desk, example) -> None:
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.evaluate(GATE, "T2")
    page.click("#review-it")
    page.wait_for_selector("#steps tr[data-id=T2][data-state=running]")
    reasons = page.locator("#steps .steps__why")
    assert reasons.all_inner_texts() == [why(call) for call in example["calls"][:2]], "as soon as a call starts"
    said, does = (page.locator(f"#steps tr[data-id=T1] .steps__{part}") for part in ("why", "settings"))
    assert said.evaluate("(node) => getComputedStyle(node).color") == ink(page, "--fg"), "in the ink of the row"
    assert said.bounding_box()["y"] < does.bounding_box()["y"], "over the call's settings"
    page.evaluate("window.__release()")
    finished(page)
    assert reasons.all_inner_texts() == [why(call) for call in example["calls"]]
    assert "To check what" not in desk.relay.journal.read_text(encoding="utf-8"), "the relay keeps no word of them"
    listed = on_show(page)
    assert "Tab on show: Second opinion: your report" in listed, "feedback on the review says what it is of"
    assert not any(word in " ".join(listed) for word in (example["review"]["title"], READER)), "and no more of it"
    page.click(f"#examples a[href='#{EXAMPLE}']")
    page.wait_for_function("document.querySelectorAll('#steps .steps__why').length === 0")  # a stored example has none
    page.wait_for_selector("#steps tr[data-state=ok]")


#: What the relay's journal holds of six earlier reviews: each one's tool calls, as (tool, how it ended).
COUNTED = (
    [("evaluate_design", "ok"), ("analyze_experiment", "ok"), ("robust_summary_stats", "ok")],
    [("evaluate_design", "ok"), ("evaluate_design", "ok"), ("analyze_experiment", "ok")],
    [("generate_design", "refused"), ("generate_design", "ok"), ("evaluate_design", "ok")],
    [("evaluate_design", "ok"), ("analyze_experiment", "crashed"), ("analyze_experiment", "ok")],
    [("evaluate_design", "ok"), ("?", "invalid")],
    [("evaluate_design", "ok"), ("robust_summary_stats", "ok")],
)
# How long each of those 16 calls took, in seconds, in the order they are written: the median is 135 ms.
TOOK = (0.004, 6.0, 0.012, 0.25, 0.015, 3.0, 0.03, 0.4, 0.045, 1.5, 0.06, 0.7, 0.08, 0.18, 0.12, 0.15)
PARETO = """(table) => Array.from(document.querySelectorAll(`#${table} tbody tr`), (row) => ({
  cells: Array.from(row.cells, (cell) => cell.innerText.trim()),
  link: row.querySelector('a')?.href ?? null,
  bar: row.querySelector('.bars__mark').getBoundingClientRect().width,
}))"""


def counted(desk: SimpleNamespace) -> None:
    """Write six earlier reviews into the relay's journal, and have it count them at the next request."""
    lines, took = [], iter(TOOK)
    for n, calls in enumerate(COUNTED):
        steps = [
            {"review": f"r{n}", "step": step, "name": "call", "tool": tool, "outcome": outcome, "seconds": next(took)}
            for step, (tool, outcome) in enumerate(calls, 1)
        ]
        end = {"review": f"r{n}", "ended": "passed" if n else "stopped", "day": f"2026-11-{20 + n}", "dollars": 0.4012}
        if n:  # a review that passed says how its numbers fared: here 4 of 5 were computed again
            end["claims"] = {"effect/reproduced/-": 3, "power/differs/source_error": 1, "other/not_checked/no_data": 1}
        lines += [*steps, end]
    desk.relay.journal.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    desk.relay.counts = ("", None, 0)


#: The box of counts and the page under it, whose colours are told apart.
PARTS = ("#sofar", "body")
#: The ochre a running status line is shaded with, as this browser works it out from the page's own colours.
OCHRE = """() => {
  const probe = document.body.appendChild(document.createElement("div"));
  probe.style.background = "color-mix(in srgb, var(--warn) 16%, var(--panel))";
  const shade = getComputedStyle(probe).backgroundColor;
  probe.remove();
  return shade;
}"""


def test_the_reviews_made_in_the_past_week_head_a_box_folded_to_one_line_over_the_form(page, desk, stored) -> None:
    assert page.is_hidden("#sofar"), "no review passed in the week before today"
    yesterday = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 24 * 3600))
    ends = [{"review": f"w{n}", "ended": "passed", "day": yesterday, "dollars": 0.4012} for n in range(3)]
    desk.relay.journal.write_text("".join(json.dumps(line) + "\n" for line in ends), encoding="utf-8")
    desk.relay.counts = ("", None, 0)
    page.reload()
    page.wait_for_selector("#sofar:not([hidden])")
    assert page.inner_text("#sofar summary") == "3 reviews made in the past week"
    assert page.inner_text("#week strong") == "3", "the number stands out, and the line reads as one sentence"
    top = [page.locator(part).bounding_box()["y"] for part in ("#happens-title", "#sofar", "#own")]
    assert top == sorted(top), "under the two lists and over the form"
    assert page.locator("#sofar").bounding_box()["height"] < 60, "folded to its one line: the form is the first sight"
    shade, ground = (page.eval_on_selector(part, "(el) => getComputedStyle(el).backgroundColor") for part in PARTS)
    assert shade != ground, "a shaded box, set apart from the page"
    assert page.is_hidden("#sofar-few")
    page.click("#sofar summary")
    assert page.is_visible("#sofar-few"), "three reviews are too few for the counts: the box says when they come"
    assert page.is_hidden("#counts-totals dd")
    assert page.is_hidden("#sofar-more")


def test_what_the_reviewer_has_done_is_four_numbers_and_three_charts_and_a_tool_opens_its_code(
    page, desk, stored
) -> None:
    assert page.is_hidden("#counts"), "the relay has counted no review yet"
    assert page.is_hidden("#sofar")
    counted(desk)
    page.reload()
    page.wait_for_selector("#counts:not([hidden]) #counts-tools a")
    assert page.inner_text("#sofar summary") == "What the reviewer skill has done so far", "no review this week"
    assert page.is_hidden("#counts-totals"), "folded away"
    page.click("#sofar summary")
    assert page.is_hidden("#sofar-title"), "its summary says it"
    assert page.is_hidden("#sofar-few")
    top = [page.locator(part).bounding_box()["y"] for part in ("#sofar summary", "#counts-totals", "#own", "#counts")]
    assert top == sorted(top), "the four numbers stand at the top of the page, over the form; the charts are under it"
    assert page.get_attribute("#sofar a", "href") == "#counts", "a link at the numbers goes to their charts"
    totals = page.eval_on_selector_all(
        "#counts-totals div", "(pairs) => pairs.map((pair) => pair.innerText.split('\\n'))"
    )
    assert totals == [
        ["Reports reviewed", "6"],
        ["Total cost", "$2.41"],
        ["Median time per tool call", "135 ms"],
        ["Numbers recomputed", "20"],
    ], "four numbers, each with what it counts"
    number, name = (page.locator(f"#counts-totals {tag}").first.bounding_box()["y"] for tag in ("dd", "dt"))
    assert number < name, "the number is drawn over its name"
    assert page.locator("#counts-totals").bounding_box()["y"] < page.locator("#counts-tools").bounding_box()["y"]
    assert page.get_attribute("#counts-since", "datetime") == "2026-11-20"
    assert page.inner_text("#counts-since") == "20 November 2026", "the day first, whatever the browser's language"
    said = " ".join(page.inner_text("#counts .hint").split())
    assert said == "Statistics are recorded from 20 November 2026, only on our server. No report is saved with them."

    tools = page.evaluate(PARETO, "counts-tools")
    assert [row["cells"] for row in tools] == [
        ["evaluate_design", "7", "44%"],
        ["analyze_experiment", "4", "69%"],
        ["generate_design", "2", "81%"],
        ["robust_summary_stats", "2", "94%"],
        ["Not a tool", "1", "100%"],
    ], "the most called first, with the running total"
    code = stored["code"]
    at = f"https://github.com/kgdunn/process-improve/blob/{code['commit']}/"
    assert [row["link"] for row in tools] == [*(at + code["tools"][row["cells"][0]] for row in tools[:4]), None]
    assert page.get_attribute("#counts-tools a", "target") == "_blank"
    widths = [row["bar"] for row in tools]
    assert widths == sorted(widths, reverse=True), "a bar is as long as its count"
    assert widths[1] == pytest.approx(widths[0] * 4 / 7, abs=1)
    assert widths[0] > 60, "the longest bar takes the room its column has"

    endings = page.evaluate(PARETO, "counts-endings")
    assert [row["cells"] for row in endings] == [
        ["Done", "13", "81%"],
        ["Failed", "1", "88%"],
        ["Not accepted", "1", "94%"],
        ["Refused", "1", "100%"],
    ], "the words the table of calls uses for each ending"
    assert all(row["link"] is None for row in endings)

    times = page.evaluate(PARETO, "counts-times")
    assert [row["cells"] for row in times] == [
        ["Under 10", "1", "6%"],
        ["10 to 20", "2", "19%"],
        ["20 to 50", "2", "31%"],
        ["50 to 100", "2", "44%"],
        ["100 to 200", "3", "63%"],
        ["200 to 500", "2", "75%"],
        ["500 to 1,000", "1", "81%"],
        ["1,000 to 2,000", "1", "88%"],
        ["2,000 to 5,000", "1", "94%"],
        ["5,000 or more", "1", "100%"],
    ], "a histogram on its side: ten bins of time, the shortest first"
    assert page.inner_text("#counts-times thead th") == "Milliseconds"
    lengths = [row["bar"] for row in times]
    assert lengths[4] == max(lengths), "the bin with the most calls has the longest bar"
    assert lengths[0] == pytest.approx(lengths[4] / 3, abs=1)
    assert page.evaluate("Array.from(document.querySelectorAll('#counts caption'), (each) => each.textContent)") == [
        "The tools it called",
        "How the calls ended",
        "How long a call took",
    ]
    assert page.evaluate("document.querySelectorAll('#counts tbody th[scope=row]').length") == 19, "read as a table"


def test_a_wrong_code_is_said_as_a_step_to_take_and_the_form_stays_on(page, desk, example) -> None:
    choose(page, example["document"])
    code = signed_in(page, desk)
    page.fill("#code", str((int(code) + 1) % 10**6).zfill(6))
    page.click("#review-it")
    page.wait_for_selector("#own-said.todo")
    logged = page.errors.pop()
    assert "403" in logged, "the browser's own line for a refusal"
    assert page.inner_text("#own-said").endswith("."), "the relay's words, as a sentence"
    assert page.evaluate("document.querySelector('#own fieldset').disabled") is False
    assert page.evaluate(ROWS) == []
    assert desk.model.requests == [], "no model reads a report whose address is not confirmed"


def test_an_address_that_has_had_its_review_is_told_so_when_it_asks_for_the_code(page, desk) -> None:
    ledger = desk.relay.ledger
    ledger.counts["reviews"][ledger.box(READER)] = 1  # it has had its review of today
    page.fill("#email", READER)
    page.click("#send-code")
    page.wait_for_selector("#code-said.todo")
    assert "429" in page.errors.pop(), "the browser's own line for a refusal"
    assert page.inner_text("#code-said") == "That address has had its review for today: try again tomorrow (UTC)."
    assert desk.mail.emails == [], "said before a code is mailed, not after it is typed in"
    assert page.is_enabled("#send-code"), "another address can ask for its code"


def test_the_form_asks_for_what_is_missing_before_it_sends_anything(page, desk, example) -> None:
    page.click("#review-it")
    assert page.inner_text("#own-said") == "Choose your report first."
    assert page.get_attribute("#own-said", "class") == "hint review__said todo"

    page.set_input_files("#file", {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"Too short to be one."})
    page.wait_for_selector("#file-said.todo")
    assert page.is_hidden("#shown"), "a file that is not a report shows no text"
    page.click("#review-it")
    assert page.inner_text("#own-said") == "Choose your report first."

    choose(page, example["document"])
    page.click("#send-code")
    assert page.inner_text("#code-said") == "Type your email address first."
    page.click("#review-it")
    assert page.inner_text("#own-said") == "Type your email address, and ask for the code."
    page.fill("#email", READER)
    page.fill("#code", "12345")
    page.click("#review-it")
    assert page.inner_text("#own-said") == "Type the six digits of the code from the email."
    assert desk.mail.emails == []
    assert desk.model.requests == []


def test_a_report_written_in_markdown_is_drawn_and_puts_nothing_of_its_own_on_the_page(page, desk) -> None:
    written = [
        "# status",
        "",
        "A [link](https://example.com/), <img src=x onerror=alert(1)> and <script>alert(2)</script>,",
        "on two lines.",
        "",
        "| Run | Strength |",
        "|---|---|",
        "| 1 | 20.4 |",
        "",
        "- one",
        "- two",
        "",
        "## Results",
        "",
        "The seal strength was measured on eight pouches, in newtons, and each run was made once. " * 2,
    ]
    choose(page, "\n".join(written), "Notes.md")
    assert page.text_content("#yourself pre >> nth=1").endswith("to review Notes.md"), "to run it yourself"
    page.click("details.review__document summary")
    read = page.locator("#document-read")
    assert read.is_visible()
    assert page.is_hidden("#document")
    assert read.locator("h4").inner_text() == "status"
    assert page.evaluate("document.querySelectorAll('#status').length") == 1, "a heading takes no name of the page's"
    assert page.evaluate("[...document.querySelectorAll('#document-read *')].every((each) => !each.attributes.length)")
    assert read.locator("a, img, script").count() == 0, "no address to follow, no picture and no script"
    said = "A link, <img src=x onerror=alert(1)> and <script>alert(2)</script>, on two lines."
    assert read.locator("p").first.inner_text() == said, "what is not Markdown is shown as it is typed"
    assert read.locator("h5").inner_text() == "Results"
    assert read.locator("th, td").all_inner_texts() == ["Run", "Strength", "1", "20.4"]
    assert read.locator("li").all_inner_texts() == ["one", "two"]

    choose(page, "\n".join(written), "Notes.txt")
    assert page.is_hidden("#document-read"), "any other file is shown as its text was read"
    assert page.inner_html("#document-read") == ""
    assert page.text_content("#document").split() == " ".join(written).split()


#: What the page adds when the relay gave the address its review back.
GIVEN_BACK = "This one does not count as your review of today: ask for a new code, and send the report again."


def journal(desk: SimpleNamespace) -> list[dict]:
    return [json.loads(line) for line in desk.relay.journal.read_text(encoding="utf-8").splitlines()]


def listed(desk: SimpleNamespace) -> list[str]:
    """Return the addresses the relay keeps to tell of Second opinion's news; none before the first."""
    held = desk.relay.updates.read_text(encoding="utf-8") if desk.relay.updates.exists() else ""
    return [json.loads(line)["email"] for line in held.splitlines()]


@pytest.mark.slow
def test_a_review_that_its_check_refuses_is_corrected_by_one_part_and_drawn_whole(page, desk, example) -> None:
    """The reviewer gives the part that was wrong, the relay puts it in, and the page checks the whole as before."""
    *calls, _ = asks(desk, example)
    short = {name: part for name, part in example["review"].items() if name != "summary"}
    revise = desk.use("revise", parts={"summary": example["review"]["summary"]})
    desk.model.script += [*calls, desk.says(desk.use("check", review=short)), desk.says(revise)]
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    finished(page)
    assert page.text_content("#verdict") == example["stored"]["rating"]

    told = [block for block in desk.model.requests[-1]["messages"][-1]["content"] if block["type"] == "tool_result"]
    assert "summary" in told[0]["content"], "the reviewer is told what its review lacks"
    kept = journal(desk)
    steps = [line for line in kept if "step" in line]
    assert [(line["name"], line["outcome"]) for line in steps[-2:]] == [("check", "failed"), ("revise", "passed")]
    assert steps[-1]["asked"] < steps[-2]["asked"] / 5, "it wrote one part, not the review again"
    assert_the_calls(page, example)


@pytest.mark.slow
def test_a_document_with_no_experiment_runs_no_tool_and_the_page_says_so(page, desk, example) -> None:
    """A schedule has no plan to hold: the review calls no tool, and the page waits for no step once it is drawn."""
    review = json.loads(json.dumps(example["review"])) | {"claims": [], "conclusions": [], "next_steps": []}
    review["findings"] = [review["findings"][0] | {"severity": "limits_conclusion", "evidence": ["design_as_stated"]}]
    review["reading"].update(state="plan_only", factors=[], responses=[], design_stated=None, datasets=[])
    for check in review["checks"]:
        check.update(status="not_applicable", reason="The document describes no experiment.", evidence=[])
    desk.model.script += [desk.says(desk.use("check", review=review))]
    shifts = "Line 2 fills product A on the early shift and product B on the late shift.\n\n" * 8
    choose(page, f"# Shifts of next week\n\n{shifts}", "Shifts.md")
    signed_in(page, desk)
    page.click("#review-it")
    finished(page)

    assert page.inner_text("#status").endswith("The review is ready: No designed experiment to review.")
    assert page.text_content("#verdict") == "No designed experiment to review"
    assert page.text_content("#progress") == "No tool was run: the review needed no calculation. Read the review."
    assert page.evaluate(ROWS) == [], "no row was added"
    assert '<p class="eyebrow">Review of a document</p>' in page.get_attribute("#report", "srcdoc")
    assert page.is_hidden("#open-study"), "there are no runs to open in Factorial"
    steps = [(line["name"], line["outcome"]) for line in journal(desk) if "step" in line]
    assert steps == [("check", "passed")]


@pytest.mark.slow
def test_a_review_goes_on_when_its_page_is_loaded_again(page, desk, example, monkeypatch) -> None:
    # One review at a time: the page that is loaded again is told there is no room, and its own review holds it.
    monkeypatch.setattr(pytest.importorskip("tests.deploy._relay").relay, "SESSIONS", 1)
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    sent = page.text_content("#document")
    signed_in(page, desk)
    page.evaluate(GATE, "T2")
    page.evaluate(LOCKS)
    page.click("#review-it")
    page.wait_for_selector("#steps tr[data-id=T2][data-state=running]")
    assert page.evaluate("window.__locks") == ["screen"], "a phone that sleeps would stop the review"
    held = page.evaluate(HELD)
    assert (held["calls"], len(held["body"]["results"])) == ([], 1), "the turn it last gave: what the spec printed"
    assert held["text"] == sent
    assert len(desk.model.requests) == 2

    page.once("dialog", lambda dialog: dialog.accept())  # the browser asks before a page with a review is left
    page.reload()
    finished(page)
    assert page.inner_text("#shown-title") == "Seal strength.md"
    assert page.text_content("#document") == sent
    assert [(row["id"], row["state"]) for row in page.evaluate(ROWS)] == [(f"T{n}", "ok") for n in (1, 2, 3, 4)]
    reasons = page.locator("#steps .steps__why").all_inner_texts()
    assert reasons == [why(call) for call in example["calls"]], "each row still says why its calculation was made"
    assert page.text_content("#verdict") == example["stored"]["rating"]
    assert page.frame_locator("#report").locator("h1").inner_text() == example["review"]["title"]
    assert len(desk.model.requests) == 5, "the model gave each of its answers once"
    kept = journal(desk)
    assert [line["step"] for line in kept if "step" in line] == [1, 2, 3, 4, 5, 6], "each call is counted once"
    assert [line["ended"] for line in kept if "ended" in line] == ["passed"]
    assert_the_calls(page, example)
    assert page.evaluate(HELD) is None, "the tab keeps nothing of a review that has ended"
    page.wait_for_selector("#own fieldset:enabled")  # the relay is asked again: the review's place is free
    assert page.is_hidden("#own-closed")


@pytest.mark.slow
def test_a_copy_of_the_tab_leaves_the_review_to_the_tab_that_makes_it(page, desk, example) -> None:
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.evaluate(GATE, "T2")
    page.click("#review-it")
    page.wait_for_selector("#steps tr[data-id=T2][data-state=running]")
    held = page.evaluate("sessionStorage.getItem('second-opinion-running')")

    copy = page.context.new_page()  # as the browser duplicates a tab: with what the first tab keeps
    copy.add_init_script(f"sessionStorage.setItem('second-opinion-running', {json.dumps(held)})")
    copy.goto(page.url)
    copy.wait_for_selector("#own fieldset:enabled")
    assert copy.evaluate(HELD) == json.loads(held), "it waits for the review's name, which the first tab holds"
    copy.wait_for_function(f"{HELD} === null", timeout=10_000)
    assert copy.is_hidden("#shown"), "it shows no review: it is a page like any other"
    assert (len(desk.relay.sessions), len(desk.model.requests)) == (1, 2), "and it gave the relay nothing"
    copy.close()

    page.evaluate("window.__release()")
    finished(page)
    assert [line["ended"] for line in journal(desk) if "ended" in line] == ["passed"]


@pytest.mark.slow
def test_a_review_that_is_cut_short_is_ended_at_the_relay_and_given_back(page, desk, example) -> None:
    refusal = {"ok": False, "error": "the results must be those of the calls the model asked for, each once"}
    page.context.route(re.compile(r"/api/review/turn$"), lambda route: route.fulfill(status=400, json=refusal))
    choose(page, example["document"])
    signed_in(page, desk)
    page.evaluate(LOCKS)
    page.click("#review-it")
    page.wait_for_selector("#status[data-state=error]")
    assert page.evaluate("window.__locks") == ["screen", "let go"], "the screen is held only while a review runs"
    lines = page.locator("#faults li")
    assert lines.all_inner_texts() == [
        "The review stopped: The results must be those of the calls the model asked for, each once.",
        "We are sorry: the review was cut short, and the fault is not in your report.",
        GIVEN_BACK,
    ]
    colors = lines.evaluate_all("(items) => items.map((item) => getComputedStyle(item).color)")
    red, ochre = ink(page, "--error"), ink(page, "--warn")
    assert colors == [red, red, ochre], "red for what failed, and ochre for what the reader can do"
    line = journal(desk)[-1]
    assert (line["ended"], line["status"], line["given_back"]) == ("broke", 400, True)
    assert not desk.relay.sessions, "the review's place is free at once"
    assert desk.model.requests == []
    assert page.evaluate(HELD) is None
    assert page.evaluate("document.querySelector('#own fieldset').disabled") is False
    assert all("400" in error for error in page.errors), page.errors
    page.errors.clear()  # the browser's console counts the refusal as an error


@pytest.mark.slow
def test_a_start_whose_answer_was_lost_is_sent_again_and_begins_one_review(page, desk, example) -> None:
    lost = []

    def loses_the_first(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        if lost:
            desk.forward(route)
            return
        headers = route.request.all_headers() | {"x-real-ip": "203.0.113.7"}
        lost.append(route.fetch(url=f"http://127.0.0.1:{desk.relay.server_port}/api/review/start", headers=headers))
        route.abort()  # the relay answered, and its answer did not arrive

    page.context.route(re.compile(r"/api/review/start$"), loses_the_first)
    desk.model.script += [desk.says({"type": "text", "text": "I cannot review this."}, stop="end_turn")]
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    page.wait_for_function("document.getElementById('own-said').textContent.includes('Sending it again in 5 seconds')")
    assert len(desk.relay.sessions) == 1, "the relay began the review whose answer was lost"
    page.wait_for_selector("#status[data-state=error]", timeout=20_000)
    assert page.locator("#faults li").first.inner_text() == "The reviewer stopped before its review passed the checker."
    assert [line["ended"] for line in journal(desk)] == ["stopped"], "one review, and no second"
    assert len(desk.mail.emails) == 1, "with the one code"
    assert len(page.errors) <= 1, page.errors
    page.errors.clear()  # Chromium's console counts the request that failed as an error; WebKit's does not


@pytest.mark.slow
def test_a_turn_whose_answer_was_cut_off_is_given_again_and_the_review_goes_on(page, desk, example) -> None:
    cut = []

    def cuts_the_first(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        if cut:
            desk.forward(route)
            return
        headers = route.request.all_headers() | {"x-real-ip": "203.0.113.7"}
        cut.append(route.fetch(url=f"http://127.0.0.1:{desk.relay.server_port}/api/review/turn", headers=headers))
        # the relay answered, and half of its answer arrived: HTTP 200, and no JSON to read
        route.fulfill(status=200, content_type="application/json", body=cut[0].text()[:20])

    page.context.route(re.compile(r"/api/review/turn$"), cuts_the_first)
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    page.wait_for_function("document.getElementById('status').textContent.includes('asking again in 5 seconds')")
    finished(page)
    assert len(desk.model.requests) == 5, "the model gave each of its answers once"
    kept = journal(desk)
    assert [line["step"] for line in kept if "step" in line] == [1, 2, 3, 4, 5, 6], "each call is counted once"
    assert [line["ended"] for line in kept if "ended" in line] == ["passed"]


@pytest.mark.slow
@pytest.mark.parametrize("lost", [1, 6], ids=["the first turn", "the turn that ends the review"])
def test_a_turn_whose_answer_never_comes_is_given_up_once_the_relay_has_it_and_is_given_again(
    page, desk, example, lost
) -> None:
    held, seen = [], []

    def holds_one(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        seen.append(route)
        if held or len(seen) != lost:
            desk.forward(route)
            return
        held.append(route)  # never answered: a connection that died in silence says nothing, and ends nothing
        headers = route.request.all_headers() | {"x-real-ip": "203.0.113.7"}
        route.fetch(url=f"http://127.0.0.1:{desk.relay.server_port}/api/review/turn", headers=headers)

    page.context.route(re.compile(r"/api/review/turn$"), holds_one)
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    finished(page)  # within the test's own time, and not after the 330 seconds a turn may take
    assert len(held) == 1
    assert "asking again" not in page.inner_text("#status"), "no wait of the page's was used up"
    assert len(desk.model.requests) == 5, "the model gave each of its answers once"
    kept = journal(desk)
    assert [line["step"] for line in kept if "step" in line] == [1, 2, 3, 4, 5, 6], "each call is counted once"
    assert [line["ended"] for line in kept if "ended" in line] == ["passed"]


@pytest.mark.slow
@pytest.mark.parametrize("moment", ["the model answers", "a calculation runs"])
def test_a_reader_stops_a_review_and_the_relay_ends_it_at_once(page, desk, example, moment) -> None:
    writing = threading.Event()

    def until_the_stop() -> None:
        writing.set()
        end = time.monotonic() + 30
        while any(not each.halt for each in list(desk.relay.sessions.values())) and time.monotonic() < end:
            time.sleep(0.01)

    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.evaluate(LOCKS)
    assert page.is_hidden("#stop"), "nothing to stop before a review runs"
    if moment == "the model answers":
        desk.model.piece, desk.model.between = 40, until_the_stop
        page.click("#review-it")
        while not writing.is_set():  # not `writing.wait`: the page's requests pass through this thread
            page.wait_for_timeout(20)
    else:
        page.evaluate(GATE, "T1")
        page.click("#review-it")
        page.wait_for_selector("#steps tr[data-id=T1][data-state=running]")
    asked = len(desk.model.requests)
    page.click("#stop")
    page.wait_for_selector("#status[data-state=ok]")
    assert page.inner_text("#status .status__text") == "You stopped the review."
    assert page.is_hidden("#stop")
    assert page.is_hidden("#status .status__clock"), "nothing is waited for"
    lines = page.locator("#faults li")
    assert lines.all_inner_texts() == ["You stopped the review.", "No review was made of this report.", GIVEN_BACK]
    colors = lines.evaluate_all("(items) => items.map((item) => getComputedStyle(item).color)")
    plain, ochre = ink(page, "--fg"), ink(page, "--warn")
    assert colors == [plain, plain, ochre], "nothing failed, so nothing is red"
    if moment == "a calculation runs":
        row = page.locator("#steps tr[data-id=T1]")
        assert (row.get_attribute("data-state"), row.locator(".steps__state").inner_text()) == ("stopped", "Stopped")
        assert page.inner_text("#progress") == f"Step 1: {example['calls'][0]['tool']} was stopped."
    else:
        assert page.inner_text("#progress") == "No step ran.", "and none is waited for"
    line = journal(desk)[-1]
    assert (line["ended"], line["status"], line["given_back"]) == ("quit", 499, True)
    assert not desk.relay.sessions, "the review's place is free at once"
    assert len(desk.model.requests) == asked, "the model is asked nothing more"
    assert page.evaluate("window.__locks") == ["screen", "let go"]
    assert page.evaluate(HELD) is None
    page.wait_for_selector("#own fieldset:enabled")  # another report can be sent
    assert page.evaluate("window.__review.own.quit") is False, "a later review starts its Python afresh when it breaks"
    page.errors.clear()  # the browser's console counts a request that was given up, or refused, as an error


@pytest.mark.slow
def test_a_review_stopped_while_a_turn_waits_to_be_given_again_stays_stopped(page, desk, example) -> None:
    """The turn that waited is given no more: it would put the status back to a wait that never ends."""
    seen = []

    def fails(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        seen.append(route)
        route.abort()

    page.context.route(re.compile(r"/api/review/turn$"), fails)
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    page.wait_for_function("document.getElementById('status').textContent.includes('asking again in 5 seconds')")
    page.click("#stop")
    page.wait_for_selector("#status[data-state=ok]")
    page.wait_for_timeout(6000)  # past the 5 seconds after which the turn was to be given again
    assert page.inner_text("#status .status__text") == "You stopped the review."
    assert page.get_attribute("#status", "data-state") == "ok"
    assert page.is_hidden("#status .status__clock"), "nothing is waited for"
    assert len(seen) == 1, "the turn was not given again"
    assert journal(desk)[-1]["ended"] == "quit"
    page.errors.clear()  # the browser's console counts a request that failed as an error


@pytest.mark.slow
def test_a_review_that_passed_as_its_reader_stopped_it_is_drawn_all_the_same(page, desk, example) -> None:
    """The turn that ends the review reaches the relay, its answer does not come back, and the reader stops."""
    held, seen = [], []

    def holds_last(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        seen.append(route)
        if len(seen) != 6:  # the turn that ends the review
            desk.forward(route)
            return
        headers = route.request.all_headers() | {"x-real-ip": "203.0.113.7"}
        route.fetch(url=f"http://127.0.0.1:{desk.relay.server_port}/api/review/turn", headers=headers)
        held.append(route)  # the relay has ended the review, and the page is never told

    page.context.route(re.compile(r"/api/review/turn$"), holds_last)
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    while not held:  # not a wait on a thread: the page's requests pass through this one
        page.wait_for_timeout(20)
    page.click("#stop")
    finished(page)
    assert len(seen) == 6, "the turn was not given again: the answer to the stop said how the review ended"
    assert page.is_hidden("#stop")
    assert page.is_hidden("#faults"), "a review was made of this report"
    assert "stopped" not in page.inner_text("#progress")
    assert [line["ended"] for line in journal(desk) if "ended" in line] == ["passed"]
    assert page.evaluate(HELD) is None
    page.errors.clear()  # the browser's console counts a request that was given up as an error


@pytest.mark.slow
def test_a_turn_whose_answer_is_slow_to_come_is_given_up_a_few_times_and_then_waited_for(page, desk, example) -> None:
    """A slow link carries a long answer for longer than the relay takes to say it is ready: the page then waits."""
    seen = []

    def never_answers(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        seen.append(route)
        headers = route.request.all_headers() | {"x-real-ip": "203.0.113.7"}
        route.fetch(url=f"http://127.0.0.1:{desk.relay.server_port}/api/review/turn", headers=headers)

    page.context.route(re.compile(r"/api/review/turn$"), never_answers)
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    page.wait_for_function("document.querySelector('#stop:not([hidden])')")
    end = time.monotonic() + 60
    while len(seen) < 4 and time.monotonic() < end:  # given once, and given up three times
        page.wait_for_timeout(100)
    page.wait_for_timeout(9000)  # twice as long as the page took to give the turn up each time
    assert len(seen) == 4, "given up three times, and then waited for"
    assert page.get_attribute("#status", "data-state") == "busy", "the page still waits for the answer"
    assert len(desk.model.requests) == 1, "the model answered the turn once"
    page.click("#stop")
    page.wait_for_selector("#status[data-state=ok]")
    page.errors.clear()  # the browser's console counts a request that was given up as an error


@pytest.mark.slow
def test_the_last_call_to_end_shows_its_result_while_the_next_is_awaited(page, desk, example) -> None:
    """The third call is held back too: the second's result shows only until the next call arrives (#1686)."""
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.evaluate(GATE, ["T2", "T3"])
    page.click("#review-it")
    page.wait_for_selector("#steps tr[data-id=T2][data-state=running]")
    # Something to read while the next call is awaited: what the last one was given, and what it gave.
    assert page.locator("#steps .steps__result").count() == 1
    assert page.get_attribute("#steps tr[data-id=T1] .steps__view", "aria-expanded") == "true"
    given, gave = page.locator("#result-T1 pre.json").all_text_contents()
    assert json.loads(given) == example["calls"][0]["input"], "the input, as the reviewer skill wrote it"
    assert json.loads(gave) == page.evaluate("window.__review.state.calls[0].output"), "the output, as it was computed"
    assert page.inner_text("#result-T1 .result__title >> nth=1").endswith("computed on this device")
    assert page.locator("#steps tr[data-id=T2] .steps__view").count() == 0, "a call that still runs has no result"
    # The reader opens the first call's result again once the second has taken its place: it then stays open.
    page.evaluate("window.__release('T2')")
    page.wait_for_selector("#result-T2")
    assert page.locator("#result-T1").count() == 0, "the result the page opened is folded away for the next"
    page.click("#steps tr[data-id=T1] .steps__view")
    page.evaluate("window.__release('T3')")
    finished(page)
    opened = [row.get_attribute("id") for row in page.locator("#steps .steps__result").all()]
    assert opened == ["result-T1"], "the wait is over: only what the reader opened is still open"
    assert page.locator("#steps .steps__view").all_inner_texts() == ["Hide result", *["View result"] * 3]


@pytest.mark.slow
def test_a_press_on_a_row_s_button_opens_its_result_though_the_next_call_ends_during_it(page, desk, example) -> None:
    """A row that has not changed keeps its elements when the table is drawn again, and stays where it is (#1686).

    The rows were made anew each time a call started or ended, so a press that began on a button ended on another
    and the browser sent no click: on a phone, and in WebKit's run of the test above. With the status line on the
    screen, the page also scrolled to keep it there, which moved the button out from under the press.
    """
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.evaluate(GATE, "T3")
    page.click("#review-it")
    page.wait_for_selector("#steps tr[data-id=T3][data-state=running]")
    page.set_viewport_size({"width": 1280, "height": 1000})
    page.evaluate("document.getElementById('status').scrollIntoView({ block: 'end' })")  # the reader watches it
    page.evaluate("document.querySelector('#steps tr[data-id=T1]').dataset.kept = 'yes'")
    button = page.locator("#steps tr[data-id=T1] .steps__view")
    before = button.bounding_box()
    page.mouse.move(before["x"] + before["width"] / 2, before["y"] + before["height"] / 2)
    page.mouse.down()
    page.evaluate("window.__release()")
    page.wait_for_selector("#steps tr[data-id=T3][data-state=ok]")  # the table is drawn again under the press
    assert page.get_attribute("#steps tr[data-id=T1]", "data-kept") == "yes", "the row that did not change is kept"
    assert button.bounding_box()["y"] == before["y"], "the page is not scrolled under the press"
    page.mouse.up()
    finished(page)
    opened = [row.get_attribute("id") for row in page.locator("#steps .steps__result").all()]
    assert opened == ["result-T1"], "the press opened the first call's result"


#: Let a test put the page away and bring it back, as a phone does when its reader opens another app.
AWAY = """() => { let state = "visible";
  Object.defineProperty(document, "visibilityState", { get: () => state, configurable: true });
  window.__show = (now) => { state = now; document.dispatchEvent(new Event("visibilitychange")); }; }"""


@pytest.mark.slow
def test_a_review_goes_on_each_time_its_reader_leaves_the_page_and_comes_back(page, desk, example) -> None:
    lost = []

    def loses_four(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        if len(lost) == 4:
            desk.forward(route)
        else:
            lost.append(route)  # held: its connection is closed below, once the page is put away

    page.context.route(re.compile(r"/api/review/turn$"), loses_four)
    page.evaluate(AWAY)
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    for times in (1, 2, 3, 4):  # more often than a turn is given again after an answer that was lost
        page.wait_for_function("document.getElementById('status').textContent.includes('reading your report')")
        while len(lost) < times:
            page.wait_for_timeout(20)
        page.evaluate("window.__show('hidden')")
        lost[-1].abort("connectionfailed")  # a tablet that shows another app closes the page's connection
        page.wait_for_timeout(200)
        assert len(lost) == times, "a page that is put away asks nothing"
        assert "No answer came back" not in page.inner_text("#status"), "and reports no failure: nothing is lost"
        page.evaluate("window.__show('visible')")
    page.errors.clear()  # Chromium's console counts each request that failed as an error; WebKit's does not
    finished(page)
    assert len(desk.model.requests) == 5, "the model gave each of its answers once"
    assert [line["ended"] for line in journal(desk) if "ended" in line] == ["passed"]


@pytest.mark.slow
def test_while_the_model_writes_the_status_says_what_and_how_much(page, desk, example, capsys) -> None:
    midway, go = threading.Event(), threading.Event()

    def stops_in_the_review() -> None:
        if len(desk.model.requests) == 5 and not midway.is_set():  # the fifth answer is the review itself
            midway.set()
            go.wait(60)

    desk.model.piece, desk.model.between = 4000, stops_in_the_review
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    try:
        page.wait_for_function("document.querySelector('#status .status__text').textContent.includes('part ')")
        said = page.inner_text("#status .status__text")
        assert re.fullmatch(r"The reviewer skill is writing the review, part \d+ of 10: [a-z' ,]+\.\.\.", said), said
        assert re.fullmatch(r"[\d,]+ characters written", page.inner_text("#status .status__count"))
        assert page.is_visible(".status__clock"), "the time is still counted beside it"
        assert midway.is_set()
    finally:
        go.set()
    finished(page)
    assert page.is_hidden("#status .status__count"), "the count goes with the wait"
    assert "/api/review/progress" not in capsys.readouterr().err, "what a page asks meanwhile is not logged"


@pytest.mark.slow
def test_a_rows_result_opens_and_closes_on_its_button_and_stays_as_the_reader_left_it(page, example) -> None:
    shown(page)
    assert page.locator("#steps .steps__view").all_inner_texts() == ["View result"] * len(example["calls"])
    assert page.locator("#steps .steps__result").count() == 0, "an example opens with every result folded away"
    view = page.locator("#steps tr[data-id=T1] .steps__view")
    assert view.get_attribute("aria-label") == "View result of step 1"
    view.focus()
    page.keyboard.press("Enter")
    assert view.inner_text() == "Hide result"
    assert view.get_attribute("aria-expanded") == "true"
    assert page.evaluate("document.activeElement.dataset.id") == "T1", "the button in use stays the one in use"
    titles = page.locator("#result-T1 .result__title").all_inner_texts()
    tool = example["calls"][0]["tool"]
    assert titles == [
        "Input: what the reviewer skill asked the tool to compute",
        f"Output: what {tool} computed when the review was made",
    ]
    given, gave = page.locator("#result-T1 pre.json").all_text_contents()
    assert json.loads(given) == example["calls"][0]["input"]
    assert json.loads(gave) == example["calls"][0]["output"], "laid out to be read, and still the record's own JSON"
    kinds = page.evaluate("Array.from(document.querySelectorAll('#result-T1 pre.json span'), (s) => s.className)")
    assert set(kinds) >= {"json__key", "json__number", "json__string"}, "keys, texts and numbers each in a color"
    code = page.get_attribute("#result-T1 .result__title a", "href")
    assert code.startswith("https://github.com/kgdunn/process-improve/blob/"), "the tool's name opens its code"
    # A second row opens beside the first, and running the calculations again folds both away.
    page.click("#steps tr[data-id=T2] .steps__view")
    assert page.locator("#steps .steps__result").count() == 2
    view.click()
    assert [row.get_attribute("id") for row in page.locator("#steps .steps__result").all()] == ["result-T2"]
    page.set_viewport_size({"width": 390, "height": 844})
    box, table = page.locator("#result-T2").bounding_box(), page.locator("#steps").bounding_box()
    assert box["width"] <= table["width"] + 1, "on a phone the result is as wide as its card, and no wider"
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (
        "and the page does not scroll sideways"
    )


@pytest.mark.slow
def test_the_wait_for_an_answer_is_counted_beside_the_status_and_a_tool_called_again_says_how(
    page, desk, example
) -> None:
    held = []

    def holds_the_first(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        if held:
            desk.forward(route)
        else:
            held.append(route)  # not answered yet: the page waits, as it does while the model writes

    page.context.route(re.compile(r"/api/review/turn$"), holds_the_first)
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    page.wait_for_function("/^0:0[1-9]$/.test(document.querySelector('.status__clock').textContent)")
    assert page.is_visible(".status__clock"), "the reader sees that the page still waits, and for how long"
    assert "The reviewer skill is reading your report" in page.inner_text("#status .status__text")
    shade = page.eval_on_selector("#status", "(line) => getComputedStyle(line).backgroundColor")
    assert shade == page.evaluate(OCHRE), "shaded ochre while the review runs"
    # A screen reader reads the words out once. The count is a timer beside them, which it does not read each second.
    roles = [page.get_attribute(part, "role") for part in ("#status", "#status .status__text", ".status__clock")]
    assert roles == [None, "status", "timer"]
    desk.forward(held[0])
    finished(page)
    assert page.is_hidden(".status__clock"), "the count ends with the wait"
    ended = page.eval_on_selector("#status", "(line) => getComputedStyle(line).backgroundColor")
    assert ended != shade, "and plain once it has ended"
    about = page.locator("#steps tbody .steps__about").all_inner_texts()
    tools = [call["tool"] for call in example["calls"]]
    assert tools[1] == tools[2], "the example calls one tool twice in a row"
    assert about[2].startswith("As step 2, with other settings"), "and its second row does not read as its first"
    assert len(set(about)) == len(about), "no two rows read the same"


@pytest.mark.slow
def test_a_python_that_broke_is_started_afresh_and_the_review_goes_on(page, desk, example) -> None:
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.evaluate(BREAKS, 1)
    page.click("#review-it")
    finished(page)
    assert page.evaluate("window.__failed") == 1
    assert [(row["id"], row["state"]) for row in page.evaluate(ROWS)] == [(f"T{n}", "ok") for n in (1, 2, 3, 4)]
    kept = journal(desk)
    assert {line["outcome"] for line in kept if "step" in line} <= {"ok", "passed"}, "the model was told of no fault"
    assert [line["ended"] for line in kept if "ended" in line] == ["passed"]


@pytest.mark.slow
def test_a_python_that_keeps_failing_stops_the_review_and_it_is_given_back(page, desk, example) -> None:
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.evaluate(BREAKS, 99)
    page.click("#review-it")
    page.wait_for_selector("#status[data-state=error]")
    assert page.locator("#faults li").all_inner_texts() == [
        "The review stopped: Python ran out of memory.",
        "We are sorry: the review was cut short, and the fault is not in your report.",
        GIVEN_BACK,
    ]
    assert page.evaluate("window.__failed") == 6, "three calculations in a row, each asked of a Python started afresh"
    assert [row["state"] for row in page.evaluate(ROWS)] == ["crashed"], "no row is left as running"
    kept = journal(desk)
    assert [line["outcome"] for line in kept if line.get("name") == "call"] == ["crashed", "crashed"]
    assert (kept[-1]["ended"], kept[-1]["status"], kept[-1]["given_back"]) == ("broke", 0, True)
    assert len(desk.model.requests) == 3, "the model is asked no more: the relay's limits are not what ends it"
    assert not desk.relay.sessions
    assert page.evaluate(HELD) is None


#: Whether an element is on the screen, whole, to the pixel: a browser rounds where a scroll ends.
ON_SCREEN = """(id) => { const { top, bottom } = document.getElementById(id).getBoundingClientRect();
  return top > -1 && bottom < window.innerHeight + 1; }"""


@pytest.mark.slow
@pytest.mark.parametrize("watches", [True, False], ids=["watching", "scrolled away"])
def test_the_page_follows_a_review_as_it_is_made_and_leaves_a_reader_who_scrolled_away(
    page, desk, example, watches
) -> None:
    page.set_viewport_size({"width": 400, "height": 640})  # a phone: the form alone is taller than the screen
    desk.model.script += asks(desk, example)
    choose(page, example["document"])
    signed_in(page, desk)
    page.evaluate(GATE, "T2")
    page.click("#review-it")
    page.wait_for_selector("#steps tr[data-id=T2][data-state=running]")
    assert page.evaluate(ON_SCREEN, "status"), "the page went from the form to where the review is made"
    assert page.evaluate("document.querySelector('#steps tr[data-id=T2]').getBoundingClientRect().bottom") <= 640
    assert page.evaluate("document.activeElement.id") == "shown-title"
    if not watches:
        page.evaluate("window.scrollTo(0, 0)")
    page.evaluate("window.__release()")
    finished(page)
    top = page.evaluate("document.getElementById('report-title').getBoundingClientRect().top")
    if watches:
        assert 0 <= top < 40, "the review is brought to the top of the screen"
    else:
        assert page.evaluate("window.scrollY") == 0, "a reader who went to another part of the page is left there"


@pytest.mark.slow
def test_a_reviewer_that_stops_with_no_review_says_so_under_the_table(page, desk, example) -> None:
    call = example["calls"][0]
    desk.model.script += [
        desk.says(desk.use("call", tool=call["tool"], input=call["input"])),
        desk.says({"type": "text", "text": "I cannot review this."}, stop="end_turn"),
    ]
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    page.wait_for_selector("#status[data-state=error]")
    assert listed(desk) == [], "the box was not ticked: no address is kept"
    assert page.locator("#faults li").all_inner_texts() == [
        "The reviewer stopped before its review passed the checker.",
        "No review was made of this report.",
        GIVEN_BACK,
    ]
    assert page.is_hidden("#review")
    assert [(row["id"], row["state"]) for row in page.evaluate(ROWS)] == [("T1", "ok")], "the call it made is shown"
    assert page.evaluate("document.querySelector('#own fieldset').disabled") is False


@pytest.mark.slow
def test_a_relay_from_before_12_december_2026_is_sent_what_it_takes_and_nobody_is_asked_for_updates(
    page, desk, example
) -> None:
    """That relay takes a start only with ``keep`` and a result only with ``record``: the page sends both, empty."""
    asked = []

    def older(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        if route.request.method == "POST":
            asked.append((route.request.url.rpartition("/")[2], route.request.post_data_json))
            desk.forward(route)
            return
        headers = route.request.all_headers() | {"x-real-ip": "203.0.113.7"}
        said = route.fetch(url=f"http://127.0.0.1:{desk.relay.server_port}/api/review", headers=headers).json()
        route.fulfill(json={key: value for key, value in said.items() if key != "updates"})

    page.context.route(RELAY, older)
    page.reload()
    page.wait_for_selector("#own fieldset:enabled")
    assert page.is_hidden("#updates-box"), "that relay keeps no list of updates"
    call = example["calls"][0]
    desk.model.script += [
        desk.says(desk.use("call", tool=call["tool"], input=call["input"])),
        desk.says({"type": "text", "text": "I cannot review this."}, stop="end_turn"),
    ]
    choose(page, example["document"])
    signed_in(page, desk)
    page.click("#review-it")
    page.wait_for_selector("#status[data-state=error]")
    [start] = [body for step, body in asked if step == "start"]
    assert (sorted(start), start["keep"]) == (["code", "document", "email", "keep"], False), "the keys it takes"
    results = [result for step, body in asked if step == "turn" for result in body["results"].values()]
    assert len(results) == 1
    assert results[0]["record"] is None


# --------------------------------------------------------------------------- a table of runs, reviewed by fixed rules


def pasted(example: dict) -> str:
    """Return an example's table of runs as a spreadsheet's cells are pasted: a tab between cells, a line a row."""
    data = example["review"]["reading"]["datasets"][0]
    return "\n".join("\t".join(str(cell) for cell in row) for row in [data["columns"], *data["rows"]])


def roles(page: Any) -> list[str]:  # noqa: ANN401
    """Return what the form says each column is."""
    return page.evaluate("Array.from(document.querySelectorAll('#runs-columns select'), (each) => each.value)")


def read_runs(page: Any, text: str) -> None:  # noqa: ANN401
    """Paste a table, have it read, and wait until its columns are on show."""
    page.fill("#runs-text", text)
    page.click("#read-runs")
    page.wait_for_selector("#runs-columns:not([hidden])")


INSIDE = "document.getElementById('report').contentDocument.body.innerText"


@pytest.mark.slow
@pytest.mark.usefixtures("at_runs")
def test_a_table_of_runs_is_reviewed_by_fixed_rules_with_no_relay_and_no_model(page, glue, app, example) -> None:
    glue.designs_from(app)
    to_relay: list[str] = []
    page.on("request", lambda request: to_relay.append(request.url) if RELAY.search(request.url) else None)
    counted: list[tuple[str, str | None]] = []
    page.on(
        "request",
        lambda asked: counted.append((asked.method, asked.post_data)) if asked.url.endswith(BY_RULE) else None,
    )
    assert page.evaluate("Array.from(document.querySelectorAll('h2'), (h) => h.textContent)")[:2] == [
        "Your runs",
        "Your report",
    ]
    assert "no language model, no email address, no cost" in page.inner_text(".review__runs")
    assert page.is_enabled("#runs-text"), "this form needs no relay, so it is on while a report's form is off"
    assert all(page.is_hidden(part) for part in ("#runs-columns", "#runs-report-step", "#review-runs"))

    page.click("#read-runs")
    assert page.inner_text("#runs-said") == "Paste your table first, or choose a file."
    assert "todo" in page.get_attribute("#runs-said", "class"), "a step to take, not a failure"

    read_runs(page, pasted(example))
    assert page.inner_text("#runs-said") == "12 rows and 5 columns were read. Check what each column is, below."
    assert roles(page) == ["ignore", "factor", "factor", "factor", "response"], "the page's guess, to correct"
    listed = page.locator("#runs-columns tbody th").all_inner_texts()
    assert listed[1].split("\n") == ["Temperature", "140, 160, 150"], "a column is known by its first values"
    assert page.get_attribute("#runs-columns select >> nth=1", "aria-label") == "What the column Temperature is"
    assert not page.is_checked("#runs-ordered"), "the order of the runs is the reader's to say"

    page.check("#runs-ordered")
    assert counted == [], "reading a table counts nothing"
    with page.expect_request(lambda asked: asked.url.endswith(BY_RULE)):
        page.click("#review-runs")
        finished(page)
    assert counted == [("GET", None)], "the site counts the review: one request, which holds nothing of the table"
    assert page.inner_text("#shown-title") == "Your table of runs"
    assert page.inner_text("#shown-kind").startswith("Your table of runs, as the rules read it. No language model")
    made = page.evaluate(ROWS)
    assert [(row["id"], row["state"]) for row in made] == [("T1", "ok"), ("T2", "ok"), ("T3", "ok")]
    reasons = page.locator("#steps .steps__why").all_inner_texts()
    assert len(reasons) == 3, "each row says why the rules ask for its calculation"
    assert all(reason for reason in reasons)
    asked = [fn for fn in page.asked if fn != "api_tools"]
    assert asked[0] == "api_table"
    assert asked.count("api_call") == 3
    assert asked[-3:] == ["api_rules_review", "api_study", "api_report"]
    assert "api_answer" not in asked, "no language model asked for anything"
    assert to_relay == [], "and nothing was sent to the relay"
    assert len(counted) == 1, "one review, counted once"

    review = page.evaluate(INSIDE)
    assert "Written by fixed rules from what the tools computed: no language model read this." in review
    assert "0.87" in review, "the runs were made in an order that follows a factor"
    assert page.locator("#document-read table tbody tr").count() == 12, "the table that was reviewed is on show"
    assert page.is_hidden("#document")
    assert page.is_visible("#open-study"), "its runs open in Factorial"
    assert page.is_enabled("#review-runs"), "the form is on again"
    assert page.inner_text("#runs-own-said") == ""
    assert "Tab on show: Second opinion: your table" in on_show(page), "feedback on it says what it is of"


@pytest.mark.slow
@pytest.mark.usefixtures("at_runs")
def test_a_table_s_columns_are_the_reader_s_to_name_and_a_file_gives_the_review_its_title(
    page, glue, app, stored
) -> None:
    glue.designs_from(app)
    cover = next(each for each in stored["examples"] if each["name"] == "moulded-cover")
    file = {"name": "Moulded cover.csv", "mimeType": "text/csv", "buffer": pasted(cover).replace("\t", ",").encode()}
    page.set_input_files("#runs-file", file)
    page.wait_for_selector("#runs-columns:not([hidden])")
    assert roles(page) == ["ignore", "block", "factor", "factor", "factor", "response"], "the day groups the runs"

    for at in (2, 3, 4):
        page.select_option(f"#runs-columns select >> nth={at}", "ignore")
    page.click("#review-runs")
    assert page.inner_text("#runs-own-said") == "Name one column or more as a factor."
    assert "todo" in page.get_attribute("#runs-own-said", "class")
    assert page.is_hidden("#shown"), "nothing runs until the table can be reviewed"

    for at in (2, 3, 4):
        page.select_option(f"#runs-columns select >> nth={at}", "factor")
    page.check("#runs-ordered")
    page.click("#review-runs")
    finished(page)
    assert page.inner_text("#shown-title") == "Moulded cover"
    made = page.evaluate(ROWS)
    assert [row["id"] for row in made] == ["T1", "T2", "T3", "T4"], "what a fit gave asked for one more"
    assert "Without row 7" in page.evaluate(INSIDE)


@pytest.mark.slow
@pytest.mark.usefixtures("at_runs")
def test_a_report_given_with_a_table_has_its_numbers_compared(page, glue, app, example) -> None:
    glue.designs_from(app)
    read_runs(page, pasted(example))
    report = {"name": "Seal strength.md", "mimeType": "text/markdown", "buffer": example["document"].encode()}
    page.set_input_files("#runs-report", report)
    page.wait_for_function("document.getElementById('report-said').textContent.includes('characters were read')")
    page.check("#runs-ordered")
    page.click("#review-runs")
    finished(page)
    review = page.evaluate(INSIDE)
    assert "number(s) of the document were reproduced" in review
    assert "6.60" in review, "the effect the report misprints is found"
    drawn = page.text_content("#document-read")  # folded away under "Read the report", so it has no drawn text
    assert "Find the sealing conditions" in drawn, "the report is on show under the table it was compared with"
    assert page.locator("#document-read table").count() == 1, "and the table is drawn as a table"


@pytest.mark.usefixtures("at_runs")
def test_a_table_that_cannot_be_read_or_reviewed_says_what_to_change(page, glue, app) -> None:
    glue.designs_from(app)
    counted: list[str] = []
    page.on("request", lambda asked: counted.append(asked.url) if asked.url.endswith(BY_RULE) else None)
    page.fill("#runs-text", "only one line")
    page.click("#read-runs")
    page.wait_for_function(
        "document.getElementById('runs-said').textContent !== '' && !document.getElementById('read-runs').disabled"
    )
    assert "todo" in page.get_attribute("#runs-said", "class")
    assert page.is_hidden("#runs-columns")

    read_runs(page, "A\tB\tY\n1\t1\t5.1\n2\t2\t6.3")
    page.click("#review-runs")
    page.wait_for_selector("#faults:not([hidden])")
    assert page.locator("#faults li").all_inner_texts() == [
        "A table needs three runs or more, and a factor with two settings or more.",
        "Change what each column is, in the form above, and review the runs again.",
    ]
    assert page.is_enabled("#review-runs")
    assert counted == [], "no review was made, so none is counted"


def test_runs_that_factorial_left_are_read_at_once_and_taken_out_of_the_browser_s_storage(page, glue, app) -> None:
    glue.designs_from(app)
    sheet = "Std order,Run order,Temperature,Pressure,Yield\r\n3,1,140,4,50.9\r\n1,2,140,2,51.2\r\n"
    sheet += "4,3,160,4,61.0\r\n2,4,160,2,60.5\r\n"
    leave = "(left) => localStorage.setItem('second-opinion-runs', JSON.stringify(left))"
    page.evaluate(leave, {"title": "Yield of a reactor", "text": sheet})
    page.evaluate("location.hash = '#runs'")
    page.reload()
    page.wait_for_selector("#runs-columns:not([hidden])")
    assert page.is_visible(".review__runs"), "the page was opened for the runs, so their form is on show"
    assert page.input_value("#runs-text") == sheet.replace("\r\n", "\n"), "as if the reader had pasted it"
    assert roles(page) == ["ignore", "ignore", "factor", "factor", "response"]
    assert page.is_checked("#runs-ordered"), "the app lists the runs in the order to make them"
    assert page.evaluate("window.__review.runs.title") == "Yield of a reactor"
    assert page.evaluate("localStorage.getItem('second-opinion-runs')") is None, "taken out once"

    page.evaluate(leave, {"title": "Another", "text": sheet})
    page.evaluate("location.hash = ''")
    page.reload()
    page.wait_for_selector("#examples li")
    assert page.input_value("#runs-text") == "", "a page that was not opened for the runs reads none"
    assert page.is_hidden(".review__runs"), "and does not show their form"
    assert page.evaluate("localStorage.getItem('second-opinion-runs')") is None, "and leaves none behind"


def test_a_route_still_fetching_from_the_relay_as_it_closes_fails_no_test(page, desk) -> None:
    """A review that ends asks the relay once more whether it takes reports, and the test can end before the answer.

    Here the relay stops taking connections, so the page's request waits in its queue when the test ends, as under a
    loaded runner. The relay's socket then closes under it: the reset is the relay's, and fails no teardown.
    """
    desk.relay.shutdown()
    page.evaluate("() => { fetch('/api/review', { cache: 'no-store' }); }")
    page.wait_for_timeout(500)  # the route's fetch is now queued at the relay
