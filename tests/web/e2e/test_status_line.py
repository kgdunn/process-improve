"""The status line comes and goes under the study's bar, and neither the bar nor the page moves.

The line says what Python is doing. It hangs under the bar, over room the page leaves for it, and is no part of
the bar's height. So the bar is one height with the line and without it, the page is not scrolled, and what is
under a reader's mouse stays there: a word's definition, open or about to open, is left alone.

Each test simulates a run sheet's results with Python's answer held, so the line is sure to come: an answer that
takes less than 400 ms brings no line at all.

While Python starts, the line is part of the page instead, with a fact about Factorial under it to read meanwhile:
it lies on nothing, the fact stays as the line changes, to the end of the first analysis, and when the two go the
page moves up. The last tests here
are of that. They hold the catalog back, as Python still starting, and have the worker say how far it has got, as
the page's own worker does: the tests' worker answers at once and says nothing, and such a start leaves no fact.
"""

from __future__ import annotations

import json

import pytest

from tests.web.e2e._page import UNDER_BAR, WIDE_FONT, generate, reveal, saved_studies, settled
from tests.web.e2e.test_trade_off import contrast

WORD = '#panel-simulate .term[data-term="noise"]'
TIP = ".term-tip:popover-open"

#: Where the page is: how far it is scrolled, how tall the bar is, whether the line shows, and where two things under
#: the bar are in the window: a word with a definition, and the run sheet.
WHERE = f"""() => ({{ y: scrollY, bar: document.querySelector('#studybar').offsetHeight,
  line: !document.querySelector('#status').hidden,
  word: document.querySelector('{WORD}').getBoundingClientRect().top,
  sheet: document.querySelector('#design-table').getBoundingClientRect().top }})"""


@pytest.fixture
def sheet_page(blank_page):
    """Return a study with its run sheet made and the way to simulate its results shown, the status line gone."""
    generate(blank_page)
    reveal(blank_page, "#panel-simulate")
    blank_page.click("#tab-simulate")
    gone(blank_page)
    return blank_page


def gone(page) -> dict:
    """Wait until the status line has gone, and return where the page is."""
    page.locator("#status").wait_for(state="hidden", timeout=15_000)
    return page.evaluate(WHERE)


def come(page) -> dict:
    """Ask for simulated results, hold Python's answer until the line has come to say so; return where the page is."""
    page.evaluate("window.__pi.hold('api_simulate')")
    page.evaluate("document.querySelector('#simulate').click()")  # where the page is: a pointer would scroll to it
    page.locator("#status").wait_for(state="visible")
    return page.evaluate(WHERE)


def answered(page) -> dict:
    """Let Python answer: the results are analyzed and the line says so, for five seconds. Return where the page is."""
    page.evaluate("window.__pi.release('api_simulate')")
    settled(page)
    # Once the models are fitted, What if comes over the runs: the rows of the run sheet move down for it, once.
    page.wait_for_selector("#what-if-settings .goal-bar", state="attached")
    where = page.evaluate(WHERE)
    assert where["line"], "the line says the analysis is complete"
    return where


def test_the_page_under_the_bar_holds_still_as_the_line_comes_and_as_it_goes(sheet_page):
    page = sheet_page
    page.evaluate("scrollTo(0, 500)")
    before = page.evaluate(WHERE)
    assert before["y"] == 500, "the page is long enough to be there"

    # The line comes, and later it goes: each time the page is as it was just before. (Between the two the results
    # are analyzed, and the brief says more.)
    with_line = come(page)
    shown = answered(page)
    after = gone(page)
    for was, now in ((before, with_line), (shown, after)):
        assert now["bar"] == before["bar"], "the line is no part of the bar's height"
        assert now["y"] == was["y"], "the page is not scrolled"
        assert now["sheet"] == was["sheet"], "the run sheet is where it was"
        assert now["word"] == was["word"], "and so is a word under it"


def test_a_definition_that_is_open_stays_open_as_the_line_goes(sheet_page):
    page = sheet_page
    come(page)
    answered(page)
    page.hover(WORD)
    page.locator(TIP).wait_for()
    gone(page)
    page.wait_for_timeout(400)  # longer than a definition takes to close once its word has left the mouse
    assert page.locator(TIP).count() == 1, "its word did not move, so it was not closed"
    assert page.locator(TIP).text_content().startswith("How much the response varies")


def test_a_mouse_put_on_a_word_just_before_the_line_goes_still_opens_its_definition(sheet_page):
    page = sheet_page
    come(page)
    answered(page)
    page.locator(WORD).scroll_into_view_if_needed()
    page.wait_for_function("document.querySelector('#status').classList.contains('fading')", timeout=15_000)
    page.wait_for_timeout(450)  # the line goes 600 ms after it starts to fade: inside the 300 ms the mouse rests
    page.hover(WORD)
    page.locator(TIP).wait_for(timeout=5_000)
    assert not page.evaluate(WHERE)["line"], "the line went while the mouse rested"


def test_a_scroll_that_moves_a_word_still_closes_its_definition(sheet_page):
    page = sheet_page
    page.hover(WORD)
    page.locator(TIP).wait_for()
    page.evaluate("scrollBy(0, -60)")
    page.locator(".term-tip").wait_for(state="hidden")


#: At the top of the page: the bar's foot, the line's box, and the top of what the page puts first under the bar.
TOP = f"""() => {{ const box = (s) => document.querySelector(s).getBoundingClientRect();
  return {{ bar: box('#studybar').bottom, line: [box('#status').top, box('#status').bottom], first: {UNDER_BAR},
           sheet: box('#design-table').top }}; }}"""


@pytest.mark.parametrize(
    "context_options",
    [{"viewport": {"width": 1440, "height": 900}}, {"viewport": {"width": 390, "height": 844}, "is_mobile": True}],
    ids=["a laptop", "a phone"],
)
def test_at_the_top_of_the_page_the_line_has_room_of_its_own_and_the_page_holds_still(sheet_page):
    """The line comes between the bar and what the page puts first: it lies on neither, and nothing moves for it."""
    page = sheet_page
    page.evaluate("scrollTo(0, 0)")
    before = page.evaluate(TOP)
    come(page)
    with_line = page.evaluate(TOP)
    top, foot = with_line["line"]
    assert with_line["bar"] <= top, "the line is under the bar"
    assert foot <= with_line["first"], "and above what the page puts first"
    answered(page)
    shown = page.evaluate(TOP)
    gone(page)
    after = page.evaluate(TOP)
    for was, now in ((before, with_line), (shown, after)):
        assert (now["bar"], now["first"], now["sheet"]) == (was["bar"], was["first"], was["sheet"])
    assert page.evaluate("scrollY") == 0


HEADING = "Did you know that in Factorial you can:"
PHONE = {"viewport": {"width": 390, "height": 844}, "is_mobile": True}
LAPTOP = {"viewport": {"width": 1440, "height": 900}}
WRITTEN = "document.querySelector('#fact-text').textContent !== ''"

#: The fact and the line over it: whether the fact shows, what the two say, and where the box, the bar and what the
#: page puts first under the bar are in the window.
FACT = f"""() => {{ const box = (s) => document.querySelector(s).getBoundingClientRect();
  const shown = (s) => document.querySelector(s).getClientRects().length > 0;
  return {{ shown: shown('#fact'), said: document.querySelector('#fact').textContent.trim(),
           fact: document.querySelector('#fact-text').textContent,
           line: document.querySelector('#status .status__text').textContent,
           box: shown('#status') ? [box('#status').top, box('#status').bottom] : null,
           bar: [box('#studybar').top, box('#studybar').bottom], first: {UNDER_BAR}, y: scrollY }}; }}"""


def facts(page) -> list[str]:
    """Return the facts the page shows in turn, as a reader sees them: a stage's name without its brackets."""
    return page.evaluate(
        "import('./logic.js').then((logic) => logic.FACTS.map((fact) => fact.replaceAll('[', '').replaceAll(']', '')))"
    )


def starting(context, site):
    """Open a first visit with Python still starting, the worker having said how far it has got."""
    context.add_init_script("window.__pi.hold('api_catalogue');")
    page = context.new_page()
    page.goto(site)
    page.wait_for_function("window.__pi.count('api_catalogue') === 1")
    page.locator("#welcome").wait_for(state="visible")  # the page has opened: it scrolls and moves nothing more
    page.evaluate("window.__pi.note('Loading Python and its packages...')")
    return page


def ready(page) -> None:
    """Let Python start, and wait for the page to have its first reply: what waits on Python is then enabled.

    The worker says it is ready just before that reply, so the line alone does not say the page has it.
    """
    page.evaluate("window.__pi.release('api_catalogue')")
    page.wait_for_function("!document.querySelector('#simulate').disabled")


@pytest.mark.slow
@pytest.mark.parametrize("context_options", [LAPTOP, PHONE], ids=["a laptop", "a phone"])
def test_while_python_starts_the_line_has_a_fact_under_it_and_the_two_are_part_of_the_page(context, site):
    page = starting(context, site)
    first = page.evaluate(FACT)
    assert first["shown"]
    assert first["said"] == f"{HEADING} {facts(page)[0]}", "a first visit reads the first fact"
    assert first["line"] == "Loading Python and its packages..."
    top, foot = first["box"]
    assert first["bar"][0] <= top, "the box is in the bar"
    assert foot <= first["bar"][1] <= first["first"], "so it lies on nothing the page puts under it"

    # The start goes on: the line says so, and the fact stays, where it was.
    page.evaluate("window.__pi.note('Installing process-improve...')")
    later = page.evaluate(FACT)
    assert later["line"] == "Installing process-improve..."
    assert (later["fact"], later["box"], later["first"]) == (first["fact"], first["box"], first["first"])

    # Python has started. The fact stays while the line says so, and goes with it: the page moves up.
    ready(page)
    started = page.evaluate(FACT)
    assert started["line"].startswith("Ready")
    assert started["shown"], "a reader in the middle of the fact still has it"
    assert started["first"] == first["first"], "and nothing has moved yet"
    settled(page)
    assert page.evaluate(FACT)["shown"], "nor does what the page asks of Python as it is ready take it away"
    page.locator("#status").wait_for(state="hidden", timeout=15_000)
    after = page.evaluate(FACT)
    assert not after["shown"]
    assert after["first"] < first["first"], "the page has the room back"
    assert after["y"] == 0, "and was not scrolled for it"

    # The line comes back for a later wait, without a fact: over the room the page leaves for it, as ever.
    page.evaluate("window.__pi.note('Installing plotly for the charts...')")
    page.locator("#status").wait_for(state="visible")
    back = page.evaluate(FACT)
    assert not back["shown"]
    assert back["bar"][1] <= back["box"][0], "the line hangs under the bar again"
    assert back["box"][1] <= back["first"] == after["first"]


@pytest.mark.parametrize("context_options", [LAPTOP, PHONE], ids=["a laptop", "a phone"])
def test_the_fact_has_its_heading_and_its_room_before_the_page_writes_it(open_context, site, console):
    """The page as it is first painted, its script not yet run, keeps the room: nothing moves as the fact is written.

    Each is a browser of its own: one refuses the script, and the other runs it. A reload of the first would not
    do, since WebKit keeps the refusal for the page's next load.
    """
    console.allow(r"app\.js|ERR_FAILED")  # the script is refused, to see the page without it
    pages = []
    for _ in range(2):
        browser = open_context()
        browser.add_init_script("window.__pi?.hold('api_catalogue');")
        pages.append(browser.new_page())
    unrun, run = pages
    unrun.route("**/app.js", lambda route: route.abort())
    unrun.goto(site)
    painted = unrun.evaluate(FACT)
    assert painted["shown"]
    assert (painted["said"], painted["fact"]) == (HEADING, "")

    run.goto(site)
    run.wait_for_function(WRITTEN)
    written = run.evaluate(FACT)
    assert written["fact"] == facts(run)[0]
    assert written["box"] == pytest.approx(painted["box"], abs=0.5), "its room was kept, to within what can be seen"


def test_each_visit_reads_the_next_fact(context, site):
    page = starting(context, site)
    every = facts(page)
    assert len(every) == 25
    assert page.evaluate(FACT)["fact"] == every[0]
    for visit in (1, 2):
        page.reload()
        page.wait_for_function(WRITTEN)
        assert page.evaluate(FACT)["fact"] == every[visit]
    assert page.evaluate("localStorage.getItem('factorial-facts')") == "3"


def test_a_stage_a_fact_names_has_its_dot_and_leads_there(context, site):
    # The fact that names a stage is next. A frame with no origin of its own has no storage to write to.
    context.add_init_script("try { localStorage.setItem('factorial-facts', '10'); } catch { /* no storage */ }")
    page = starting(context, site)
    assert page.evaluate(FACT)["fact"] == "Follow better results beyond your ranges: Next lists runs toward them."
    stage = page.locator("#fact-text button.stage-link")
    assert stage.all_text_contents() == ["Next"]
    assert "stage-next" in stage.get_attribute("class"), "which gives it the dot of its stage, in its color"
    stage.click()
    assert page.get_attribute("#workspace", "data-phase") == "next"


def test_only_the_line_is_read_out_when_it_changes(context, site):
    """A screen reader says the line each time it changes; the fact, outside it, is read where it stands."""
    page = starting(context, site)
    assert page.get_attribute("#status .status__text", "role") == "status"
    assert page.evaluate("document.querySelector('#fact').closest('[role=status], [aria-live]')") is None


def test_a_start_that_was_over_at_once_leaves_no_fact(fresh_page):
    """The tests' worker answers at once and says nothing of the start: the line says Python is ready, and no more."""
    assert fresh_page.evaluate(FACT)["line"].startswith("Ready")
    fresh_page.evaluate("window.__pi.note('Installing plotly for the charts...')")
    fresh_page.locator("#status").wait_for(state="visible")
    where = fresh_page.evaluate(FACT)
    assert not where["shown"]
    top, foot = where["box"]
    assert where["bar"][1] <= top, "the line hangs under the bar"
    assert foot <= where["first"], "over the room the page leaves for it"


def test_python_that_cannot_start_has_the_room_for_its_error(context, site):
    refused = "{ok: false, error: 'Python could not start, as a test has it.'}"
    context.add_init_script(f"window.__pi.fake('api_catalogue', {refused});")
    page = starting(context, site)
    assert page.evaluate(FACT)["shown"]
    page.evaluate("window.__pi.release('api_catalogue')")
    page.wait_for_function("document.querySelector('#status').dataset.state === 'error'")
    failed = page.evaluate(FACT)
    assert not failed["shown"], "the fact gives way to what went wrong"
    assert failed["line"] == "Python could not start, as a test has it."
    assert failed["bar"][0] <= failed["box"][0] <= failed["box"][1] <= failed["bar"][1] <= failed["first"]


#: The lines a reopened study's start goes on to, as Python is ready: what a model is fitted with, then the analysis.
AFTER_THE_START = [
    ("Installing statsmodels and scikit-learn for fitting models...", "busy"),
    ("Analyzing...", "busy"),
    ("Analysis complete.", "ok"),
]


def test_the_fact_stays_to_the_end_of_the_first_analysis(context, site):
    """A reopened study is analyzed as Python is ready: the fact stays under each line of it, and goes with the last."""
    page = starting(context, site)
    first = page.evaluate(FACT)
    ready(page)
    for line, state in AFTER_THE_START:
        page.evaluate(f"window.__pi.note({json.dumps(line)}, '{state}')")
        now = page.evaluate(FACT)
        assert (now["line"], now["shown"]) == (line, True)
        assert now["first"] == first["first"], "and nothing under it has moved"
    page.locator("#status").wait_for(state="hidden", timeout=15_000)
    assert not page.evaluate(FACT)["shown"], "it goes with the last line"


@pytest.mark.parametrize("state", ["error", "todo"], ids=["an error", "a step for the reader"])
def test_a_line_that_stays_takes_the_place_of_the_fact_at_once(context, site, state):
    """A line that stays until something else is said would keep the fact for ever: the fact gives way to it."""
    page = starting(context, site)
    ready(page)
    page.evaluate(f"window.__pi.note('Enter the results.', '{state}')")
    after = page.evaluate(FACT)
    assert (after["shown"], after["line"]) == (False, "Enter the results.")


@pytest.mark.parametrize("context_options", [LAPTOP, PHONE], ids=["a laptop", "a phone"])
def test_a_reader_scrolled_down_keeps_their_place_as_the_fact_goes(context, site):
    """The fact goes after the first analysis, whose charts the reader may be reading: what they read stays put."""
    page = starting(context, site)
    page.evaluate("document.body.style.minHeight = '4000px'; scrollTo(0, 600)")
    read = "document.querySelector('#workspace').getBoundingClientRect().top"
    was = page.evaluate(read)
    ready(page)
    page.evaluate("window.__pi.note('Analysis complete.', 'ok')")
    page.locator("#status").wait_for(state="hidden", timeout=15_000)
    assert not page.evaluate(FACT)["shown"]
    page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    assert page.evaluate(read) == pytest.approx(was, abs=0.5), "what the reader reads is where it was in the window"
    assert page.evaluate("scrollY") < 600, "the page was scrolled by the room that went"


#: The tint the fact is on, the box's own background, and the colors of the fact's heading and its text.
TINT = """() => { const style = (s) => getComputedStyle(document.querySelector(s));
  return { fact: style('#fact').backgroundColor, box: style('#status').backgroundColor,
           heading: style('#fact b').color, text: style('#fact-text').color }; }"""


@pytest.mark.parametrize(
    "context_options",
    [{**LAPTOP, "color_scheme": "light"}, {**LAPTOP, "color_scheme": "dark"}],
    ids=["a light page", "a dark page"],
)
def test_the_fact_is_on_a_tint_of_its_own_that_its_words_read_on(context, site):
    page = starting(context, site)
    tint = page.evaluate(TINT)
    assert tint["fact"] != tint["box"], "the fact stands apart from the line over it"
    assert contrast(tint["heading"], tint["fact"]) >= 4.5, "its heading reads on the tint"
    assert contrast(tint["text"], tint["fact"]) >= 4.5, "and so does the fact"
    edges = page.evaluate(
        "[...['#status', '#fact']].map((s) => { const b = document.querySelector(s).getBoundingClientRect();"
        " return [b.left, b.right, b.bottom]; })"
    )
    (box_left, box_right, box_bottom), (left, right, bottom) = edges
    assert (left, right) == (pytest.approx(box_left + 1, abs=0.5), pytest.approx(box_right - 1, abs=0.5)), (
        "edge to edge"
    )
    assert bottom == pytest.approx(box_bottom - 1, abs=0.5), "to the foot of the box"


@pytest.mark.slow
def test_a_line_of_the_pages_own_gives_way_to_the_start_again(blank_page):
    """A reader at work while Python starts: what the page says of it fades, and the start has the line again.

    The box, and the fact in it, never left: the page did not move up and down again.
    """
    page = blank_page
    generate(page)
    saved_studies(page, lambda studies: len(studies) == 1)
    page.context.add_init_script("window.__pi.hold('api_catalogue');")
    page.reload()
    page.wait_for_function("window.__pi.count('api_catalogue') === 1")
    page.evaluate("window.__pi.note('Installing process-improve...')")
    page.click("#go-plan")
    reveal(page, "#add-response")
    page.click("#add-response")
    name = page.locator("#responses tbody tr").last.locator("[name=label]")
    name.fill("Cost")
    name.press("Tab")
    said = page.evaluate(FACT)
    assert said["line"] == "Cost is on the run sheet now, in a column of its own."
    assert said["shown"]

    page.wait_for_function(
        "document.querySelector('#status .status__text').textContent === 'Installing process-improve...'",
        timeout=15_000,
    )
    again = page.evaluate(FACT)
    assert again["shown"]
    assert page.get_attribute("#status", "data-state") == "busy"
    assert again["box"] == pytest.approx(said["box"], abs=0.5)


@pytest.mark.parametrize("context_options", [PHONE], ids=["a phone"])
def test_while_the_fact_shows_the_bar_scrolls_with_the_page(context, site):
    """The bar with a fact is tall, so it is not kept over a phone's page: it is in view again once the fact goes."""
    page = starting(context, site)
    page.evaluate("document.body.style.minHeight = '3000px'; scrollTo(0, 400)")
    assert page.evaluate(FACT)["bar"][1] <= 0, "the bar and the fact are off the top"
    ready(page)
    page.evaluate("window.__pi.note('Analysis complete.', 'ok')")
    page.wait_for_function("document.querySelector('#fact').hidden", timeout=15_000)  # with the line, as it fades
    assert page.evaluate(FACT)["bar"][0] == 0, "the bar stays in view, as ever"


#: How many rows the line takes, how far the middle of its words is under the middle of its icon, and where the
#: status box and the first thing under the bar are.
ROWS = f"""() => {{ const text = document.querySelector('#status .status__text'); const range = document.createRange();
  range.selectNodeContents(text); const words = range.getBoundingClientRect();
  const icon = document.querySelector('#status .status__icon svg').getBoundingClientRect();
  const box = document.querySelector('#status').getBoundingClientRect();
  return {{ rows: Math.round(words.height / parseFloat(getComputedStyle(text).lineHeight)),
            level: (words.top + words.bottom) / 2 - (icon.top + icon.bottom) / 2,
            box: [box.top, box.bottom], first: {UNDER_BAR} }}; }}"""


@pytest.mark.parametrize(
    "context_options",
    [PHONE, {"viewport": {"width": 320, "height": 640}, "is_mobile": True}],
    ids=["a phone", "a small phone"],
)
def test_on_a_phone_a_line_of_two_rows_moves_nothing_while_the_fact_shows(context, site):
    """A line of the page's own can take two rows on a phone: the line has that room, and the page holds still.

    The text is in the system's font, which differs from one device to the next: a wide one is the test.
    """
    page = starting(context, site)
    page.add_style_tag(content=WIDE_FONT)
    page.evaluate("window.__pi.note('Loading Python...')")
    short = page.evaluate(ROWS)
    assert short["rows"] == 1
    assert abs(short["level"]) < 1, "a line of one row is level with its icon, in the middle of the room"
    page.evaluate("window.__pi.note('Showing the worked example while Python starts...')")
    long = page.evaluate(ROWS)
    assert long["rows"] == 2, "the test is of a line that takes two rows"
    assert long["box"] == pytest.approx(short["box"], abs=0.5), "the box had the room"
    assert long["first"] == pytest.approx(short["first"], abs=0.5), "and the page under it stays where it was"
    assert abs(long["level"]) < 1


#: The height the page has measured the bar to have: what stays under the bar is kept that far down.
MEASURED = "parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--bar-height'))"


@pytest.mark.parametrize("context_options", [LAPTOP, PHONE], ids=["a laptop", "a phone"])
def test_what_is_kept_under_the_bar_does_not_move_for_the_fact(context, site):
    """The fact is in the bar for a while only, and scrolls away with the page: the height that the map beside the
    run sheet and a section scrolled to are kept under is the bar's without it, the same once the fact has gone.
    """
    page = starting(context, site)
    top, foot = page.evaluate(FACT)["bar"]
    with_the_fact = page.evaluate(MEASURED)
    assert with_the_fact < foot - top - 40, "the test is of a bar that the fact makes taller"
    ready(page)
    page.evaluate("window.__pi.note('Analysis complete.', 'ok')")
    page.wait_for_function("document.querySelector('#fact').hidden", timeout=15_000)  # with the line, as it fades
    bar = "document.querySelector('#studybar').getBoundingClientRect().height"
    page.wait_for_function(f"Math.abs({MEASURED} - {bar}) < 0.01")
    assert page.evaluate(MEASURED) == pytest.approx(with_the_fact, abs=0.5)


@pytest.mark.parametrize("context_options", [PHONE], ids=["a phone"])
def test_a_section_scrolled_to_stops_under_a_bar_made_taller_by_an_error(blank_page):
    """A section scrolled to is left 120 px of the window, which the bar fits under; an error can make it taller."""
    page = blank_page
    top = "document.querySelector('#factors-card').getBoundingClientRect().top"
    foot = "document.querySelector('#studybar').getBoundingClientRect().bottom"
    page.evaluate("document.body.style.minHeight = '3000px'; document.querySelector('#factors-card').scrollIntoView()")
    assert page.evaluate(top) == pytest.approx(120, abs=0.5), "as ever"
    error = "Python could not do this, as a test has it: " + "the reason goes on, " * 12
    page.evaluate(f"window.__pi.note({json.dumps(error)}, 'error')")
    page.wait_for_function("document.querySelector('#status').dataset.state === 'error'")
    assert page.evaluate(foot) > 120, "the test is of a bar taller than the room a section is left"
    page.wait_for_function(f"{MEASURED} > 120")
    page.evaluate("scrollTo(0, 0); document.querySelector('#factors-card').scrollIntoView()")
    assert page.evaluate(f"{top} - {foot}") == pytest.approx(12, abs=0.5), "under the bar, with the same gap as the map"


#: The facts that take more rows than the room the page keeps for a fact, before it knows which one it is.
TOO_LONG = """async () => { const {FACTS} = await import('./logic.js'); const at = document.querySelector('#fact-text');
  at.textContent = ''; const kept = at.getBoundingClientRect().height; at.style.minHeight = '0';
  return FACTS.filter((fact) => { at.textContent = fact.replace(/[\\[\\]]/g, '');
    return at.getBoundingClientRect().height > kept + 0.5; }); }"""


@pytest.mark.parametrize(
    "context_options",
    [{"viewport": {"width": width, "height": 800}} for width in (320, 360, 660, 1440)],
    ids=["320 px", "360 px", "660 px", "1440 px"],
)
def test_every_fact_fits_the_room_kept_for_it(context, site):
    """A fact longer than its room would move the page as it is written: none is, down to a small phone.

    The text is in the system's font, which differs from one device to the next: a wide one is the test.
    """
    page = starting(context, site)
    page.add_style_tag(content=WIDE_FONT)
    assert page.evaluate(TOO_LONG) == []


@pytest.mark.parametrize("context_options", [LAPTOP], ids=["a laptop"])
def test_a_map_left_floating_near_the_bar_is_not_moved_for_the_fact(context, site):
    """The fact is in the bar for a while only: a floating map kept just under the bar is where it was left."""
    box = {"left": 200, "top": 62, "width": 400, "height": 320, "floating": True}
    context.add_init_script(f"try {{ localStorage.setItem('factorial-map', '{json.dumps(box)}'); }} catch {{}}")
    page = starting(context, site)
    assert page.evaluate(FACT)["shown"]
    assert page.evaluate("document.querySelector('#what-if-map').style.top") == "62px"
