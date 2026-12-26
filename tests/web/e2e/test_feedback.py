"""The Feedback dialog in the browser: what a reader writes, and only what they choose to add, reaches the relay.

The relay is factori.al's (``deploy/factorial/feedback_relay.py``). Here each test answers
``/api/feedback`` itself and keeps what the page posted, so it reads the report as the relay
would; the local server would refuse a POST. The page posts from loopback, as it does from
factori.al, so every test reaches the post, or the fallback the dialog offers when the post fails.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.web._support import WEB
from tests.web.e2e._page import first_paint_done, overflowing, reveal, settled

#: The parts of the dialog: what the reader writes in, and what it says once the report has gone.
DIALOG = "#feedback-dialog"
WRITE = f'{DIALOG} [data-part="write"]'
SENT = f'{DIALOG} [data-part="sent"]'
FALLBACK = f'{DIALOG} [data-part="fallback"]'
STATUS = f'{DIALOG} [data-note="status"]'
#: The screenshot under its box, once taken.
SHOT = "#feedback-shot[src^='data:image/jpeg;base64,']"
#: The dialog has answered a press of Send: the report went, or the ways to send it otherwise are shown, or it says why
#: the report cannot go.
ANSWERED = f"""() => {{
  const shown = (selector) => document.querySelector(selector)?.hidden === false;
  return shown('{SENT}') || shown('{FALLBACK}') || document.querySelector('{STATUS}').classList.contains('error');
}}"""
MESSAGE = "The surface on Learn reads as a maximum, but the canonical analysis shows a ridge along T."
#: The reference the relay gives a report, as it makes one.
REFERENCE = "FB-7K3Q2M"
PACKED = re.compile(r"[A-Za-z0-9_-]+")
#: A copy of the app at another address than factori.al, as GitHub Pages or a reader's own server serves it.
MIRROR = "http://mirror.test/"


@dataclass
class Relay:
    """The relay as the page reaches it: each report posted, and the status it answers with (None: unreachable)."""

    reports: list[dict] = field(default_factory=list)
    status: int | None = 200


@pytest.fixture
def relay(context: Any, site: str) -> Relay:  # noqa: ANN401 - a Playwright BrowserContext
    """Answer ``/api/feedback`` as the relay does, with ``Relay.status``, keeping each report the page posts."""
    answering = Relay()

    def answer(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        answering.reports.append(route.request.post_data_json)
        if answering.status is None:
            route.abort("internetdisconnected")
            return
        if answering.status == 200:
            receipt = "email" in answering.reports[-1]  # as the relay does: a receipt to the address a report gives
            route.fulfill(status=200, json={"ok": True, "reference": REFERENCE, "receipt": receipt})
        else:
            route.fulfill(status=answering.status, json={"ok": False, "error": "refused"})

    context.route(f"{site}api/feedback", answer)
    return answering


def open_feedback(page: Any, opener: str = "#feedback") -> None:  # noqa: ANN401 - a Playwright Page
    """Open the dialog as a reader would, with the button ``opener``, and wait until it lists what it will send."""
    reveal(page, opener)
    page.click(opener)
    page.wait_for_selector(f"{DIALOG}[open]")
    page.wait_for_function("document.querySelector('#feedback-sent').textContent.includes('Tab on show')")


def send(page: Any, message: str = MESSAGE, email: str = "") -> None:  # noqa: ANN401 - a Playwright Page
    """Write the message, and the address if one is given, then press Send and wait for what the dialog says."""
    page.fill("#feedback-message", message)
    if email:
        page.fill("#feedback-email", email)
    page.click("#feedback-send")
    page.wait_for_function(ANSWERED)


def topic(page: Any) -> str:  # noqa: ANN401 - a Playwright Page
    return page.evaluate(f"document.querySelector('{DIALOG} input[name=topic]:checked').value")


def listed(page: Any) -> list[str]:  # noqa: ANN401 - a Playwright Page
    """Return what the dialog says will be sent, a line each."""
    return page.locator("#feedback-sent li").all_text_contents()


def issue_fields(page: Any) -> dict[str, list[str]]:  # noqa: ANN401 - a Playwright Page
    """Return the fields the dialog's link to a new issue fills in, once its address is checked."""
    href = page.get_attribute("#feedback-issue", "href")
    link = urlsplit(href)
    assert (link.scheme, link.netloc, link.path) == ("https", "github.com", "/kgdunn/process-improve/issues/new")
    assert len(href) <= 8000
    return parse_qs(link.query)


def jpeg_size(jpeg: bytes) -> tuple[int, int]:
    """Read a JPEG's width and height from its start-of-frame marker."""
    at = 2
    while at < len(jpeg):
        marker, length = jpeg[at + 1], int.from_bytes(jpeg[at + 2 : at + 4], "big")
        if marker in {0xC0, 0xC1, 0xC2}:
            height, width = int.from_bytes(jpeg[at + 5 : at + 7], "big"), int.from_bytes(jpeg[at + 7 : at + 9], "big")
            return width, height
        at += 2 + length
    msg = "no start-of-frame marker"
    raise AssertionError(msg)


# --------------------------------------------------------------------------- what is sent
def test_the_header_s_button_sends_the_report_and_what_goes_with_it(page, relay, site, first_paint):
    open_feedback(page)
    assert topic(page) == "general"
    assert not page.is_checked("#feedback-study"), "the study goes only when the reader ticks it"
    send(page, email="reader@example.com")
    thanks = page.text_content(SENT).strip()
    assert thanks.startswith(f"Thank you: your report {REFERENCE} is on its way to the maintainer.")
    assert "A receipt is on its way to reader@example.com." in thanks
    [report] = relay.reports
    assert set(report) == {"topic", "message", "email", "screenshot", "context"}
    assert (report["topic"], report["message"], report["email"]) == ("general", MESSAGE, "reader@example.com")
    context = report["context"]
    assert (context["tab"], context["model"], context["window"]) == ("Learn", "As designed", "1280 x 900")
    assert context["charts"] == [
        "Coefficients",
        "Fitted response surface",
        "True response surface",
        "Residuals against fitted values",
        "How tightly to hold each factor",
    ], "Learn's charts: the map is under the run sheet, in Run"
    assert context["plotly_js"]
    assert "HeadlessChrome" in context["browser"]
    stamp = dict(row.split(": ", 1) for row in context["stamp"])
    assert stamp["With"] == f"Factorial (process-improve {first_paint['version']}) at {site}"
    assert stamp["Run order"] == "In random order (seed 42)."
    assert stamp["Results"].startswith("15 of 15 runs, simulated for practice (")
    assert re.fullmatch(r"[0-9a-f]{64}", stamp["Fingerprint (SHA-256)"])
    assert not any("#c=" in row for row in context["stamp"]), "the stamp's link would carry the study"
    assert context["errors"] == []


def test_what_the_dialog_lists_is_what_is_sent(page, relay):
    open_feedback(page)
    page.fill("#feedback-message", MESSAGE)
    page.fill("#feedback-email", "reader@example.com")
    page.check("#feedback-study")
    shown = listed(page)
    assert shown[:3] == [
        "Topic: Anything else",
        f"Your message: {len(MESSAGE)} characters",
        "Your email address, for a reply and a receipt: reader@example.com",
    ]
    assert shown[4] == "Your study, as a link that opens it with its results"
    assert "Tab on show: Learn" in shown
    page.click("#feedback-send")
    page.wait_for_selector(SENT, state="visible")
    [report] = relay.reports
    assert set(report) == {"topic", "message", "email", "screenshot", "study", "context"}
    assert [line for line in shown if line.startswith(("Run order: ", "Results: "))] == [
        line for line in report["context"]["stamp"] if line.startswith(("Run order: ", "Results: "))
    ]


def test_the_study_goes_when_ticked_as_a_link_that_opens_it(page, relay):
    open_feedback(page)
    page.check("#feedback-study")
    send(page)
    [report] = relay.reports
    assert PACKED.fullmatch(report["study"])
    opened = page.evaluate("async (packed) => (await import('./campaign.js')).unpackCampaign(packed)", report["study"])
    shown = page.evaluate("[...document.querySelectorAll('#design-table tr[data-run]')].length")
    assert len(opened["design"]["rows"]) == shown == 15
    assert opened["responses"], "with its results, so the result can be reproduced"


def test_the_footer_s_link_opens_feedback_on_the_general_topic_as_the_header_s_button_does(page, relay):
    """Learn's one link to Feedback is the ask under a study's answer, which the worked example does not make.

    The header's button is in reach on every stage; the ask is tested in test_ask_feedback.py.
    """
    assert page.locator("#step-analyse [data-feedback]").evaluate_all("(all) => all.map((one) => one.id)") == [
        "ask-feedback-yes"
    ]
    assert page.is_hidden("#ask-feedback")
    open_feedback(page, "footer [data-feedback]")
    assert topic(page) == "general"
    send(page)
    assert relay.reports[0]["topic"] == "general"


def test_an_analysis_that_fails_offers_report_this_result_with_its_error(page, relay):
    page.evaluate(
        "window.__pi.fake('api_analyze_runs', {ok: false, error: 'The fit failed, as a test makes it.', warnings: []})"
    )
    reveal(page, "#model")
    page.select_option("#model", "main_effects")
    page.wait_for_selector("#analysis p.error")
    settled(page)
    assert page.is_hidden("#learn-report"), "the report of the study waits for an analysis"
    open_feedback(page, "#analysis [data-feedback]")
    assert topic(page) == "algorithm"
    assert "Python error: api_analyze_runs: The fit failed, as a test makes it." in listed(page)
    send(page)
    assert relay.reports[0]["context"]["errors"] == ["api_analyze_runs: The fit failed, as a test makes it."]


def test_a_first_visit_has_no_study_to_send(fresh_page, relay):
    page = fresh_page
    open_feedback(page)
    assert page.is_disabled("#feedback-study")
    assert (
        page.text_content(f'{DIALOG} [data-note="study"]') == "There is no run sheet yet, so there is no study to send."
    )
    gray = page.eval_on_selector(f'{DIALOG} [data-note="study"]', "(e) => getComputedStyle(e).color")
    assert page.eval_on_selector("label:has(#feedback-study)", "(e) => getComputedStyle(e).color") == gray, (
        "a box that cannot be ticked reads as one, in the gray of the line that says why"
    )
    send(page)
    [report] = relay.reports
    assert "study" not in report
    assert report["context"]["tab"] == "Design"
    assert [row.split(":")[0] for row in report["context"]["stamp"]] == ["Made", "With", "On"]


def test_a_message_too_short_or_an_address_that_is_not_one_is_said_and_nothing_is_sent(page, relay):
    open_feedback(page)
    send(page, message="Too short")
    assert page.text_content(STATUS) == "Write at least 10 characters."
    assert page.evaluate("document.activeElement.id") == "feedback-message"
    send(page, email="Reader <reader@example.com>")
    assert page.text_content(STATUS) == "Give one email address, such as name@example.com, or leave the box empty."
    assert relay.reports == []
    page.fill("#feedback-email", "")
    page.click("#feedback-send")
    page.wait_for_selector(SENT, state="visible")
    assert len(relay.reports) == 1


def test_a_study_too_large_to_go_says_so_with_run_as_a_link_that_closes_the_dialog(context, site, relay):
    """The dialog names Run as the page does: its dot and a link, and a press on it shows Run with the dialog closed.

    A study is too large to go when it packs to more than ``MAX_STUDY`` characters, which the worked example does
    not come near; the page is served a feedback.js whose limit is 16 characters, so it does.
    """
    source = (WEB / "feedback.js").read_text(encoding="utf-8")
    assert "export const MAX_STUDY = 2 ** 18;" in source
    small = source.replace("export const MAX_STUDY = 2 ** 18;", "export const MAX_STUDY = 2 ** 4;")
    context.route(f"{site}feedback.js", lambda route: route.fulfill(body=small, content_type="text/javascript"))
    page = context.new_page()
    page.goto(f"{site}?example=worked")
    first_paint_done(page)
    open_feedback(page)
    page.check("#feedback-study")
    send(page)
    thanks = page.locator(f'{DIALOG} [data-note="thanks"]')
    assert thanks.text_content().endswith("its workbook, from Run, can go by email.")
    run = thanks.locator("button.stage-link")
    assert run.text_content() == "Run"
    assert "study" not in relay.reports[0], "the study did not go"
    run.click()
    page.wait_for_selector(f"{DIALOG}:not([open])", state="attached")
    assert page.get_attribute("#workspace", "data-phase") == "run"


def test_the_footer_and_a_report_name_the_version_the_app_was_built_from(context, site, relay, plotly_js):
    """The build's manifest names the commit and its day: the foot of the page shows them, and a report carries them."""
    commit = "88ccccbbe212e09c53d9f69b3ee7193262cc165a"
    built = {"plotly_js": plotly_js[0], "commit": commit, "committed": "2026-11-13"}
    context.route(f"{site}wheels/manifest.json", lambda route: route.fulfill(json=built))
    page = context.new_page()
    page.goto(f"{site}?example=worked")
    first_paint_done(page)
    version = page.locator("footer #version")
    version.scroll_into_view_if_needed()
    assert version.text_content() == "Version 88ccccb, 13 November 2026."
    link = version.locator("a")
    assert link.get_attribute("href") == f"https://github.com/kgdunn/process-improve/commit/{commit}"
    assert (link.get_attribute("target"), link.get_attribute("rel")) == ("_blank", "noopener")
    assert link.get_attribute("aria-label") == "Commit 88ccccb on GitHub"
    open_feedback(page)
    assert listed(page)[-1] == f"Version: {commit}, 13 November 2026", "last in what will be sent, as in the email"
    send(page)
    assert relay.reports[0]["context"]["commit"] == f"{commit}, 13 November 2026"


@pytest.mark.parametrize("context_options", [{"locale": locale} for locale in ("en-US", "de-DE", "en-GB")])
def test_the_footer_gives_the_time_of_the_version_in_the_reader_s_time_zone(context, site, plotly_js):
    """A build that names the moment of its commit is dated to the minute, on a 24-hour clock, where the reader is.

    The day comes first, in English, whatever the browser's language.
    """
    moment = "2026-11-13T22:05:30+00:00"
    built = {"plotly_js": plotly_js[0], "commit": "88ccccbbe212e09c53d9f69b3ee7193262cc165a", "committed_at": moment}
    context.route(f"{site}wheels/manifest.json", lambda route: route.fulfill(json={**built, "committed": "2026-11-13"}))
    page = context.new_page()
    page.goto(f"{site}?example=worked")
    first_paint_done(page)
    said = page.locator("footer #version").text_content()
    # The browser says which day and hour it is here: the 13th at 22:05 in a browser at UTC.
    day, hour, minute = page.evaluate(
        "m => { const d = new Date(m); return [d.getDate(), d.getHours(), d.getMinutes()]; }", moment
    )
    assert said == f"Version 88ccccb, {day} November 2026, {hour:02d}:{minute:02d}."


def test_a_page_that_was_not_built_shows_no_version(page):
    """The tests' manifest names no commit, as a plain preview has none: the footer says nothing of a version."""
    assert page.is_hidden("footer #version")


def test_a_link_opens_feedback_with_a_request_for_a_design_written_and_sends_nothing_itself(context, site, relay):
    """What Factorial does links each design the app does not make this way: the reader reads it, and sends it."""
    page = context.new_page()
    page.goto(f"{site}?request=supersaturated")
    page.wait_for_selector(f"{DIALOG}[open]")
    asked = "Please add the supersaturated design, which the process-improve library makes, to Factorial."
    assert page.input_value("#feedback-message") == asked
    assert topic(page) == "interface"
    assert "request" not in page.url, "a reload, or a link copied from here, asks nothing"
    assert relay.reports == [], "nothing goes until Send is pressed"
    page.wait_for_function("document.querySelector('#feedback-sent').textContent.includes('Tab on show')")
    page.click("#feedback-send")
    page.wait_for_selector(SENT, state="visible")
    assert [(report["topic"], report["message"]) for report in relay.reports] == [("interface", asked)]


def test_a_link_that_asks_for_no_design_of_the_library_opens_no_dialog(context, site, relay):
    """A name is lower-case letters and underscores, so an address writes no words of its own into a report."""
    page = context.new_page()
    page.goto(f"{site}?request=Please%20visit%20https%3A%2F%2Fx.test")
    page.wait_for_function("window.__pi.count('api_catalogue') >= 1")
    assert page.locator(f"{DIALOG}[open]").count() == 0
    assert "request" not in page.url


def test_the_message_written_stays_until_it_is_sent(page, relay):
    open_feedback(page)
    page.fill("#feedback-message", MESSAGE)
    page.keyboard.press("Escape")
    assert page.is_hidden(DIALOG)
    open_feedback(page, "footer [data-feedback]")
    assert page.input_value("#feedback-message") == MESSAGE
    page.click("#feedback-send")
    page.wait_for_selector(SENT, state="visible")
    page.click(f"{SENT} [data-close]")
    open_feedback(page)
    assert page.input_value("#feedback-message") == "", "a report sent is not sent again"
    assert page.is_visible(WRITE)


# --------------------------------------------------------------------------- the screenshot
def test_the_screenshot_box_is_ticked_and_a_jpeg_of_the_tab_is_sent(page, relay):
    open_feedback(page)
    assert page.is_checked("#feedback-screenshot"), "ticked unless the reader unticks it"
    assert page.is_visible(
        f"{DIALOG} p.hint >> text=The screenshot shows what is on screen, including your study's data."
    )
    page.wait_for_selector(SHOT, state="visible", timeout=30_000)
    assert any(line.startswith("A screenshot of this tab: a JPEG of ") for line in listed(page))
    shown = page.get_attribute("#feedback-shot", "src")
    send(page)
    [report] = relay.reports
    assert report["screenshot"] == shown, "the screenshot the reader saw"
    assert report["screenshot"].startswith("data:image/jpeg;base64,")
    jpeg = base64.b64decode(report["screenshot"].split(",", 1)[1])
    assert jpeg[:3] == b"\xff\xd8\xff"
    assert len(jpeg) <= 2 * 2**20
    width, height = jpeg_size(jpeg)
    main = page.evaluate(
        "(({width, height}) => [width, height])(document.querySelector('main').getBoundingClientRect())"
    )
    scale = min(2, (16_000_000 / (main[0] * main[1])) ** 0.5)
    assert scale > 1, "the page is drawn larger than it is, so its text is sharp"
    assert width == pytest.approx(main[0] * scale, rel=0.01)
    assert width * height <= 16_000_000 * 1.01
    assert width / height == pytest.approx(main[0] / main[1], rel=0.02), "the whole of the page, its shape kept"


def test_the_screenshot_can_be_looked_at_closely_before_it_is_sent(page, relay):
    """Small, a long page is a strip no one can read, and a reader who cannot see what it shows will not send it."""
    open_feedback(page)
    page.wait_for_selector(SHOT, state="visible", timeout=30_000)
    look, frame, shot = (page.locator(f"#feedback-shot{part}") for part in ("-look", "-frame", ""))
    assert (look.text_content(), look.get_attribute("aria-expanded")) == ("Look at it closely", "false")
    small = shot.bounding_box()
    assert small["height"] <= 162, "small at first: the whole page, as a strip"

    look.click()
    assert (look.text_content(), look.get_attribute("aria-expanded")) == ("Make it small again", "true")
    large = shot.bounding_box()
    assert large["width"] > 3 * small["width"], "wide enough to read"
    assert large["width"] <= frame.bounding_box()["width"], "the form's width, and no wider"
    reached = frame.evaluate("(f) => [f.scrollHeight > f.clientHeight, f.tabIndex, f.getAttribute('aria-label')]")
    assert reached == [True, 0, "The screenshot, at full width"], "a long page scrolls in its frame, by keyboard too"

    shot.click()
    assert look.get_attribute("aria-expanded") == "false", "a press on the picture does the same"
    assert frame.get_attribute("tabindex") is None
    look.click()
    page.uncheck("#feedback-screenshot")
    assert look.is_hidden(), "no screenshot, nothing to look at"
    page.check("#feedback-screenshot")
    page.wait_for_selector(SHOT, state="visible", timeout=30_000)
    assert look.get_attribute("aria-expanded") == "false", "a new screenshot starts small"


def test_untick_the_box_and_no_screenshot_is_sent(page, relay):
    open_feedback(page)
    page.uncheck("#feedback-screenshot")
    assert page.is_hidden("#feedback-shot")
    assert "No screenshot" in listed(page)
    send(page)
    assert "screenshot" not in relay.reports[0]


def test_a_screenshot_that_cannot_be_taken_is_said_and_the_report_goes_without_it(context, site, relay, console):
    console.allow(r"modern-screenshot|404")  # the browser reports the module it could not load
    context.route(re.compile(r"/vendor/modern-screenshot\.mjs$"), lambda route: route.fulfill(status=404, body=""))
    page = context.new_page()
    page.goto(f"{site}?example=worked")
    page.wait_for_function("window.__pi.count('api_catalogue') === 1 && window.__pi.idle()")
    open_feedback(page)
    page.wait_for_function(
        f"document.querySelector('{DIALOG} [data-note=\"shot\"]').textContent.includes('could not be taken')"
    )
    send(page)
    assert "screenshot" not in relay.reports[0]


# --------------------------------------------------------------------------- when the report cannot go
@pytest.mark.parametrize(
    ("status", "why"),
    [
        (503, "The report could not be sent: the site's mail relay is busy or not running."),
        (429, "The report could not be sent: your network has sent as many reports as the site takes in an hour."),
        (None, "The report could not be sent: the page could not reach factori.al."),
    ],
)
def test_a_report_that_does_not_go_is_offered_the_other_ways(page, relay, console, status, why):
    """An issue, without the screenshot, the study or the address; the message stays, to send again."""
    console.allow(r"status of (429|503)|ERR_INTERNET_DISCONNECTED")  # the browser reports the post that failed
    relay.status = status
    open_feedback(page)
    page.check("#feedback-study")
    page.wait_for_selector(SHOT, state="visible", timeout=30_000)
    send(page, email="reader@example.com")
    assert {"screenshot", "study", "email"} <= set(relay.reports[0]), "the post went, with what the reader ticked"
    assert page.text_content(f'{FALLBACK} [data-note="why"]') == f"{why} Send it one of these ways instead:"
    fields = issue_fields(page)
    assert set(fields) == {"template", "title", "topic", "message", "context"}
    assert (fields["template"], fields["topic"], fields["message"]) == (["web_app.yml"], ["Anything else"], [MESSAGE])
    assert "Tab on show: Learn" in fields["context"][0]
    href = page.get_attribute("#feedback-issue", "href")
    assert "reader%40example.com" not in href
    assert "data%3Aimage" not in href
    assert relay.reports[0]["study"] not in href
    assert page.get_attribute("#feedback-issue", "target") == "_blank"
    assert page.get_attribute("#feedback-mail", "href").startswith("mailto:")
    assert page.is_visible(WRITE)
    assert page.input_value("#feedback-message") == MESSAGE


def test_the_report_is_copied_as_text(context, page, relay, site, console):
    console.allow(r"status of 503")
    context.grant_permissions(["clipboard-read", "clipboard-write"], origin=site.rstrip("/"))
    relay.status = 503
    open_feedback(page)
    send(page, email="reader@example.com")
    page.click("#feedback-copy")
    page.wait_for_function(f"document.querySelector('{STATUS}').textContent.startsWith('The report is copied')")
    copied = page.evaluate("navigator.clipboard.readText()")
    assert copied.startswith(f"Topic: Anything else\n\n{MESSAGE}\n\nWhat the page sent with it:\n")
    assert "  Tab on show: Learn\n" in copied
    assert "reader@example.com" not in copied


def test_a_copy_at_another_address_sends_nothing_itself(context, relay, plotly_js, catalog_files):
    """It never posts and takes no screenshot: a reader's report never reaches another server than factori.al's."""
    asked: list[str] = []

    def serve(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
        name = urlsplit(route.request.url).path.lstrip("/") or "index.html"
        asked.append(name)
        built = catalog_files / name.removeprefix("catalog/")  # a copy is built as the app is, with its catalog
        if name == "wheels/manifest.json":
            route.fulfill(json={"plotly_js": plotly_js[0]})
        elif (WEB / name).is_file():
            route.fulfill(path=WEB / name)
        elif name.startswith("catalog/") and built.is_file():
            route.fulfill(path=built)
        else:
            route.fulfill(status=404, body="Not Found")

    context.route(f"{MIRROR}**", serve)
    page = context.new_page()
    page.goto(MIRROR)
    page.wait_for_function("window.__pi.count('api_catalogue') === 1 && window.__pi.idle()")
    open_feedback(page)
    reason = (
        "This copy of Factorial is not at factori.al, so it sends no report itself. Send it one of these ways instead:"
    )
    assert page.text_content(f'{FALLBACK} [data-note="why"]') == reason
    for hidden in ("#feedback-screenshot", "#feedback-study", "#feedback-email", "#feedback-send"):
        assert page.is_hidden(hidden), hidden
    page.fill("#feedback-message", MESSAGE)
    assert issue_fields(page)["message"] == [MESSAGE]
    page.click("#feedback-copy")
    page.wait_for_selector("#feedback-copied", state="visible")
    assert page.input_value("#feedback-copied").startswith(f"Topic: Anything else\n\n{MESSAGE}")
    assert page.text_content(STATUS).startswith("The browser would not copy the report"), "no clipboard over http"
    assert relay.reports == []
    sent = [name for name in asked if name.startswith(("api/", "vendor/")) and not name.startswith("vendor/outfit/")]
    assert not sent, "no post, and no screenshot: the page's typeface is all it takes from vendor/"


# --------------------------------------------------------------------------- the button's words
# The words the Feedback button shows, and the name a screen reader gives it: both are the one label not switched off,
# and with no room for a word that label is still there, out of sight.
WORDS = """() => { const on = [...document.querySelectorAll('#feedback span')]
    .filter((s) => getComputedStyle(s).display !== 'none');
  return { read: on.filter((s) => getComputedStyle(s).position !== 'absolute').map((s) => s.textContent).join(' | '),
           named: on.map((s) => s.textContent).join(' | ') }; }"""
# The button, its words and the header's other parts, as boxes: for whether the words are cut or lie on a neighbor.
FITS = """() => { const button = document.querySelector('#feedback'), box = (e) => e.getBoundingClientRect();
  const row = button.closest('.feedback-slot').parentElement, b = box(button);
  const beside = [...row.children].filter((c) => !c.contains(button)).map((c) => box(c.querySelector('h1') || c));
  const shown = [...button.querySelectorAll('span')].filter((s) => getComputedStyle(s).position !== 'absolute');
  return { cut: shown.some((s) => s.scrollWidth > s.clientWidth + 1),
           on: beside.some((c) => c.left < b.right && b.left < c.right && c.top < b.bottom && b.top < c.bottom),
           inside: b.left >= 0 && b.right <= document.documentElement.clientWidth }; }"""
LONG, MEDIUM, SHORT = "Provide critical feedback please", "Feedback appreciated", "Feedback"


@pytest.mark.parametrize("where", ["", "map/"], ids=["the start page", "the concept map"])
def test_the_button_says_as_much_as_the_header_has_room_for(context, site, where):
    page = context.new_page()
    page.goto(f"{site}{where}")
    page.wait_for_selector("#feedback")
    said, rows = [], []  # the wordings in turn, and for each the width its run began at
    # Up to a wide laptop's window: with four stages in the app's bar, the longest words need more than 1280 px in a
    # wide font.
    for width in range(320, 1441, 8):
        page.set_viewport_size({"width": width, "height": 800})
        words = page.evaluate(WORDS)
        assert words["named"] == (words["read"] or SHORT), f"one name, the words on show, at {width} px: {words}"
        assert page.evaluate(FITS) == {"cut": False, "on": False, "inside": True}, f"at {width} px, saying {words}"
        if not said or said[-1] != words["read"]:
            said.append(words["read"])
            rows.append(width)
    # The app's bar has three layouts: two rows up to 1099 px; one row from 1100 px, where the stages share the
    # button's row; and from 1200 px the link away joins that row. The words start again at each: within a layout a
    # wider window never says less.
    if not where:
        ladder = ["", SHORT, MEDIUM, LONG]
        edges = [0, 1100, 1200, 10_000]
        for low, high in pairwise(edges):
            run = [words for words, width in zip(said, rows, strict=True) if low <= width < high]
            assert run == [words for words in ladder if words in run], f"each change says more, from {low} px"
        assert {"", LONG} <= set(said)
        return
    # A wider window never says less. The narrowest has room for the icon alone, beside what else the row holds, and
    # the widest for the longest words. The map's row holds little else, so each wording has widths of its own. The
    # app's bar also holds the study's name and the steps, and its page is one of two widths: there the font decides
    # whether the middle wording has a width of its own between the short one and the long one.
    ladder = ["", SHORT, MEDIUM, LONG]
    assert said == [words for words in ladder if words in said], "each change says more"
    assert {"", SHORT, LONG} <= set(said)
    if where:
        assert said == ladder


# --------------------------------------------------------------------------- on a phone
@pytest.mark.parametrize(
    "context_options",
    [
        {"viewport": {"width": 390, "height": 844}, "is_mobile": True},
        {"viewport": {"width": 360, "height": 780}, "is_mobile": True},
    ],
    ids=["390", "360"],
)
def test_on_a_phone_the_button_is_its_icon_and_nothing_scrolls_sideways(page, relay, context_options):
    assert page.evaluate(WORDS) == {"read": "", "named": "Feedback"}, "a screen reader still reads its name"
    assert overflowing(page) == []
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    open_feedback(page)
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    box = page.locator(DIALOG).bounding_box()
    assert box["x"] >= 0
    assert box["x"] + box["width"] <= context_options["viewport"]["width"]


@pytest.mark.parametrize("context_options", [{"viewport": {"width": 390, "height": 600}, "is_mobile": True}])
def test_on_a_phone_the_close_button_stays_in_reach_however_far_the_dialog_is_scrolled(page, relay, context_options):
    """A sheet taller than the window scrolls within itself, and its head, with the close button, stays on screen."""
    open_feedback(page)
    reach = page.evaluate(
        """() => {
          const dialog = document.querySelector('#feedback-dialog');
          dialog.scrollTop = dialog.scrollHeight;
          const close = dialog.querySelector('.sheet__head [data-close]').getBoundingClientRect();
          const box = dialog.getBoundingClientRect();
          const x = close.left + close.width / 2, y = close.top + close.height / 2;
          return { scrolled: dialog.scrollTop, top: box.top, bottom: box.bottom, height: innerHeight,
                   hit: Boolean(document.elementFromPoint(x, y)?.closest('[data-close]')) };
        }"""
    )
    assert reach["scrolled"] > 0, "the form is taller than this window"
    assert reach["top"] >= 0
    assert reach["bottom"] <= reach["height"], "the dialog fits the window"
    assert reach["hit"], "the close button is on screen, above the form, with the form scrolled to its end"
    page.click("#feedback-dialog .sheet__head [data-close]")
    assert not page.evaluate("document.querySelector('#feedback-dialog').open")


# --------------------------------------------------------------------------- the concept map
def test_the_concept_map_sends_feedback_the_same_way_with_no_study_offered(context, site, relay):
    page = context.new_page()
    page.goto(f"{site}map/")
    page.wait_for_function("() => window.conceptMap && document.querySelector('#card h2')")
    open_feedback(page)
    assert topic(page) == "general"
    assert not page.is_visible("#feedback-study"), "the map has no study to send"
    send(page)
    assert page.text_content(SENT).strip().startswith(f"Thank you: your report {REFERENCE}")
    [report] = relay.reports
    assert set(report) == {"topic", "message", "screenshot", "context"}
    assert report["screenshot"].startswith("data:image/jpeg;base64,"), "a screenshot of the map, as the app sends"
    assert report["context"]["tab"].startswith("Concept map: "), "with what is open on the map"
    assert "HeadlessChrome" in report["context"]["browser"]
