"""Driving the page in the browser tests: waiting for it, reading it, and filling in its form as a reader would.

Every helper takes a Playwright page. ``window.__pi`` is the harness's record of the page's
calls to Python (``harness.js``); a helper that starts work waits until nothing is in flight
and the status line has stopped saying it is busy. The page shows one phase at a time (Design,
Run or Learn), so a helper that types or clicks first shows the phase that holds its element,
as a reader would, by pressing the phase's tab.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

#: The <select>s of the form; every other setting is an <input>.
SELECTS = {
    "design-type",
    "alpha",
    "resolution",
    "n_levels",
    "model_type",
    "lattice_degree",
    "mixture_model",
    "face_dimension",
    "process_model",
    "scenario",
    "model",
    "transform",
    "response-goal",
}

#: The studies kept in this browser, the one saved most recently first, as the page's store reads them.
SAVED = "async () => (await import('./store.js')).savedCampaigns()"


def reveal(page: Any, selector: str) -> None:  # noqa: ANN401 - a Playwright Page
    """Show the phase that holds ``selector``, as a reader would: by pressing its tab in the study bar.

    A part inside a goal of "Where to run" is shown by choosing that goal, once the page offers it.
    """
    pane = page.evaluate("(s) => document.querySelector(s)?.closest('[data-pane]')?.dataset.pane ?? null", selector)
    if pane and page.get_attribute("#workspace", "data-phase") != pane:
        page.click(f"#go-{pane}")
    # In Run, how the results come in is folded when a study opens with every result in: a part inside it is shown by
    # pressing the fold open.
    folded = (
        "(s) => { const fold = document.querySelector(s)?.closest('#run-how'); return Boolean(fold && !fold.open); }"
    )
    if page.evaluate(folded, selector):
        page.click("#run-how > summary")
    goal = page.evaluate("(s) => document.querySelector(s)?.closest('[data-goal]')?.dataset.goal ?? null", selector)
    if not goal:
        return
    # The goal is offered once the study has what it needs, which an analysis on its way may still be bringing: its
    # tab is waited for a while. A goal the study never offers is left as it is, for the test to say so.
    panel, tab = f"#goal-panel-{goal}", f"#goal-{goal}"
    deadline = time.monotonic() + 10
    while page.is_hidden(panel) and not page.is_visible(tab) and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    if page.is_hidden(panel) and page.is_visible(tab):
        page.click(tab)


def copy_link(page: Any) -> str:  # noqa: ANN401 - a Playwright Page
    """Share the study by a plain link, as a reader does: Share this study, then "copy a link" under the question.

    Return the link, once the box under the row shows it.
    """
    reveal(page, "#locker-share")
    page.click("#locker-share")
    page.wait_for_selector("#locker-dialog[open]")
    page.click("#share")
    page.wait_for_selector("#share-out", state="visible")
    return page.input_value("#share-url")


def open_question(page: Any) -> None:  # noqa: ANN401 - a Playwright Page
    """Show the question's form where the page is: Design has it, and over Run and Learn its one line opens to it."""
    if page.is_hidden("#brief"):
        page.click("#question > summary")


#: The top of what the page puts first under the study's bar, whichever part that is.
UNDER_BAR = """(() => { let at = document.querySelector('#studybar').nextElementSibling;
  while (at && !at.getClientRects().length) at = at.nextElementSibling;
  return at.getBoundingClientRect().top; })()"""


def study_menu(page: Any, entry: str) -> None:  # noqa: ANN401 - a Playwright Page
    """Press an entry of the study's menu, as a reader would: the study's name in the bar, then the entry."""
    page.click("#study-button")
    page.click(entry)


def open_library(page: Any) -> None:  # noqa: ANN401 - a Playwright Page
    """Show Your studies, from the study's menu, unless it is on show already."""
    if not page.locator("#library").evaluate("(box) => box.open"):
        study_menu(page, "#open-library")


def open_statistician(page: Any) -> None:  # noqa: ANN401 - a Playwright Page
    """Open Learn's fold of the model, its tables and each run, "For the statistician", unless it is open."""
    if not page.locator("#statistician").evaluate("(fold) => fold.open"):
        page.click("#statistician > summary")


def settled(page: Any, timeout: float = 30_000) -> None:  # noqa: ANN401 - a Playwright Page
    """Wait until no call to Python is in flight and the status line is no longer busy."""
    page.wait_for_function(
        "window.__pi.idle() && document.querySelector('#status').dataset.state !== 'busy'", timeout=timeout
    )


def saved_studies(page: Any, until: Callable[[list[dict]], bool], timeout: float = 10_000) -> list[dict]:  # noqa: ANN401
    """Return the studies kept in this browser once ``until`` holds for them, or as they are at ``timeout`` ms.

    The page saves a study a moment after its last change, so a test reads the store until the
    save it expects has landed. ``page.wait_for_function`` cannot wait for it: a predicate that
    returns a promise counts as true at once, whatever the promise resolves to.
    """
    deadline = time.monotonic() + timeout / 1000
    while not until(saved := page.evaluate(SAVED)) and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    return saved


#: The worked example's charts in Learn: the coefficients, the fitted and the true surface, and the residuals.
EXAMPLE_CHARTS = 4


def first_paint_done(page: Any) -> None:  # noqa: ANN401
    """Wait until the page has drawn the worked example, its charts last, and Python has answered."""
    page.wait_for_function(
        "window.__pi.count('api_catalogue') === 1 && window.__pi.idle()"
        f" && document.querySelectorAll('#charts .js-plotly-plot').length === {EXAMPLE_CHARTS}",
        timeout=30_000,
    )


def candidates_done(page: Any) -> None:  # noqa: ANN401
    """Wait until the designs that can learn the brief are listed, and nothing is in flight."""
    page.wait_for_function(
        "!document.querySelector('#candidates').hasAttribute('aria-busy') && window.__pi.idle()", timeout=30_000
    )


def calls(page: Any, fn: str | None = None) -> list[dict]:  # noqa: ANN401
    """Return the calls the page has made to Python, each ``{fn, payload}``, or only those to ``fn``."""
    return [c for c in page.evaluate("window.__pi.calls") if fn is None or c["fn"] == fn]


def status(page: Any) -> tuple[str, str]:  # noqa: ANN401
    """Return the status line's text and its state: ``busy``, ``ok``, ``todo`` or ``error``."""
    return page.text_content("#status .status__text"), page.get_attribute("#status", "data-state")


def factor_table(page: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """Read the factor table as the reader sees it: a numeric factor's name, low, high and units, and a categorical
    factor's name and levels, as its chips hold them.
    """
    return page.evaluate(
        """() => [...document.querySelectorAll('#factors tbody tr')].map((tr) =>
             tr.querySelector('[name=categorical]').checked
               ? {
                   name: tr.querySelector('[name=name]').value,
                   levels: [...tr.querySelectorAll('.level-chip')].map((c) => c.dataset.level),
                 }
               : Object.fromEntries(
                   ['name', 'low', 'high', 'units'].map((k) => [k, tr.querySelector(`[name=${k}]`).value]),
                 ))"""
    )


def _number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _labels(factor: dict) -> list[str] | None:
    """Return a categorical factor's levels: those listed, or two labels as its low and high; None if it is numeric."""
    if "levels" in factor:
        return [str(v) for v in factor["levels"]]
    pair = [str(factor.get("low", "")).strip(), str(factor.get("high", "")).strip()]
    return None if all(not v or _number(v) for v in pair) else pair


def set_levels(row: Any, levels: list[str]) -> None:  # noqa: ANN401
    """Make a factor categorical, with these levels as its chips, as a reader types them: a list and Enter."""
    if not row.locator("[name=categorical]").is_checked():
        row.locator(".switch").click()
    while row.locator(".level-chip__remove").count():
        row.locator(".level-chip__remove").first.click()
    row.locator("[name=level]").fill(", ".join(levels))
    row.locator("[name=level]").press("Enter")


def set_factors(page: Any, factors: list[dict]) -> None:  # noqa: ANN401
    """Make the factor table hold ``factors``, removing and adding rows and typing as a reader would.

    A factor with ``levels``, or two labels for its low and high, is made categorical with those levels as chips.
    """
    reveal(page, "#factors")
    rows = page.locator("#factors tbody tr")
    while rows.count() > len(factors):
        rows.last.locator("button.remove").click()  # "Remove factor", or "Remove component" in a recipe
    while rows.count() < len(factors):
        page.click("#add-factor:visible, #add-component:visible")  # a recipe has a button of its own
    for row, factor in zip(rows.all(), factors, strict=True):
        row.locator("[name=name]").fill(str(factor.get("name", "")))
        if (levels := _labels(factor)) is not None:
            set_levels(row, levels)
            continue
        if row.locator("[name=categorical]").is_checked():
            row.locator(".switch").click()
        for key in ("low", "high", "units"):
            row.locator(f"[name={key}]").fill(str(factor.get(key, "")))
    page.evaluate("document.activeElement.blur()")  # a name or units is taken when the reader leaves its box


def name_response(page: Any, label: str, units: str = "", **known: object) -> None:  # noqa: ANN401
    """Describe the response in the response card: its name, its units, and any of ``goal``, ``target``,
    ``typical``, ``noise`` and ``change``, as a reader would type them.
    """
    reveal(page, "#response")
    page.fill("#response", label)
    page.fill("#response-units", units)
    if "goal" in known:
        page.select_option("#response-goal", known.pop("goal"))
    if known and not page.evaluate("document.querySelector('#response-known').open"):
        page.click("#response-known summary")
    for key, value in known.items():
        page.fill(f"#response-{key}", str(value))


def set_aim(page: Any, aim: str) -> None:  # noqa: ANN401
    """Choose what the study is to learn, as a reader would."""
    reveal(page, "#aim-card")
    page.check(f'input[name="aim"][value="{aim}"]')


def choose(page: Any, **settings: object) -> None:  # noqa: ANN401
    """Set the form's settings by element id (``design_type`` for ``#design-type``), as a reader would."""
    for key, value in settings.items():
        element = key.replace("design_type", "design-type")
        reveal(page, f"#{element}")
        if element in SELECTS:
            page.select_option(f"#{element}", str(value))
        else:
            page.fill(f"#{element}", str(value))


def generate(page: Any, **settings: object) -> None:  # noqa: ANN401
    """Make the run sheet the plan describes, after choosing any ``settings``, and wait for the page to settle."""
    choose(page, **settings)
    reveal(page, "#generate")
    # Over a run sheet with entered results and a changed design the page asks first: the reader starts the new
    # study. The question is waited for only where the sheet holds an entered result, so no other call is slowed.
    entered = page.evaluate(
        """() => [...document.querySelectorAll('#design-table input[data-response]')]
             .some((box) => box.value !== '' && !box.classList.contains('sim'))"""
    )
    page.click("#generate")
    if entered:
        # Waited for by the clock, with no Playwright name: the jobs without Playwright import this module too.
        deadline = time.monotonic() + 2
        while page.is_hidden("#replace-dialog") and time.monotonic() < deadline:
            page.wait_for_timeout(25)
        if page.is_visible("#replace-dialog"):
            page.click("#replace-go")  # else the design is unchanged: the sheet and its results stay
    settled(page)


def practise(page: Any) -> None:  # noqa: ANN401
    """Simulate the run sheet's results from a known process, as a reader practicing would; wait for the analysis."""
    reveal(page, "#panel-simulate")
    page.click("#tab-simulate")
    page.click("#simulate")
    settled(page)


def run_sheet(page: Any) -> list[list[str]]:  # noqa: ANN401
    """Read the run sheet as the reader sees it: each cell's text, or the result typed into it.

    The words "best so far" under the best run's number are left out, so the number reads as the number it is.
    """
    return page.evaluate(
        """() => [...document.querySelectorAll('#design-table tr[data-run]')].map((tr) =>
             [...tr.cells].map((td) => td.querySelector('input')?.value ?? [...td.childNodes]
               .filter((n) => !n.classList?.contains('best-so-far')).map((n) => n.textContent).join('')))"""
    )


def headers(page: Any, table: str = "#design-table") -> list[str]:  # noqa: ANN401
    """Read a table's column headings, without the units the run sheet shows under them."""
    return page.locator(f"{table} thead th button.sort").all_text_contents()


def enter_results(page: Any, results: dict[int, object]) -> None:  # noqa: ANN401
    """Type results into the sheet as a reader would, and wait until the page asks for the analysis of the last one.

    The page waits for a pause in the typing, and on a slow machine takes one while results are still to come: an
    analysis asked for before the last result was typed is not the one waited for.

    ``results`` maps a run's place in the design (0-based, in run order) to its result; ``""``
    clears it. Clearing the last result takes the analysis away instead of asking for one.
    """
    reveal(page, "#design-table")
    for run, value in results.items():
        page.fill(f'#design-table input[data-index="{run}"]', str(value))
    page.wait_for_function(
        "window.__pi.count('api_analyze_runs') > window.__pi.typed"
        " || [...document.querySelectorAll('#design-table input')].every((i) => i.value === '')"
        " && document.querySelector('#analysis').hidden"
    )


def type_results(page: Any, results: dict[int, object]) -> None:  # noqa: ANN401
    """Type results as :func:`enter_results` does, then wait for the analysis made once typing pauses."""
    enter_results(page, results)
    settled(page)


def sort_by(page: Any, column: str, table: str = "#design-table") -> None:  # noqa: ANN401
    """Click a column heading of a table, as a reader sorting it would."""
    reveal(page, table)
    page.locator(f"{table} th button.sort", has_text=re.compile(f"^{re.escape(column)}$")).click()


def last_reply(page: Any, fn: str) -> dict:  # noqa: ANN401
    """Return the last reply the page got from ``fn``, as the harness recorded it."""
    return page.evaluate("(fn) => window.__pi.replies.filter((r) => r.fn === fn).at(-1).reply", fn)


def definition(page: Any, word: str) -> str:  # noqa: ANN401 - a Playwright Page
    """Rest the mouse on a dotted word and return the definition that opens beside it, then close it.

    The definition is the pop-up's own words: a link to the word's term in the concept map may follow them.
    """
    reveal(page, word)
    page.hover(word)
    tip = page.locator(".term-tip")
    tip.wait_for(state="visible")
    text = tip.evaluate("(tip) => tip.firstChild.textContent")
    page.keyboard.press("Escape")
    return text


def limits_done(page: Any) -> None:  # noqa: ANN401
    """Wait until Python has read the limits as they are typed, and nothing is in flight."""
    page.wait_for_function(
        "window.__pi.idle() && [...document.querySelectorAll('#limit-list .limit-effect, #limit-list .limit-problem')]"
        ".some((p) => p.textContent) || !document.querySelector('#limit-list .limit')",
        timeout=30_000,
    )
    page.wait_for_timeout(300)  # the panel waits for the typing to rest before it asks
    page.wait_for_function("window.__pi.idle()", timeout=30_000)


def type_limit(page: Any, text: str, note: str = "") -> None:  # noqa: ANN401
    """Open the limits on the settings, add a limit and type it (and its note), as a reader would; wait for Python."""
    reveal(page, "#limits")
    if not page.evaluate("document.querySelector('#limits').open"):
        page.click("#limits summary")
    page.click("#add-limit")
    row = page.locator("#limit-list .limit").last
    row.locator("[name=expression]").fill(text)
    if note:
        row.locator("[name=note]").fill(note)
    row.locator("[name=expression]").press("Tab")
    limits_done(page)


def corners_done(page: Any) -> None:  # noqa: ANN401
    """Open the limits on the settings, if they are closed, and wait until Python has drawn the table of corners."""
    reveal(page, "#limits")
    if not page.evaluate("document.querySelector('#limits').open"):
        page.click("#limits summary")
    page.wait_for_timeout(300)  # the panel waits for the clicking to rest before it asks
    page.wait_for_function("window.__pi.idle() && !document.querySelector('#corners').hidden", timeout=30_000)


def mark_corners(page: Any, *rows: int) -> None:  # noqa: ANN401
    """Tick "cannot run" on these rows of the table of corners, and wait for the limit Python proposes."""
    for row in rows:
        page.click(f'#corner-table tr[data-row="{row}"] input')
    corners_done(page)


#: A sans-serif font as wide as a reader's default may be: the page must fit a phone in it too.
WIDE_FONT = "* { font-family: 'DejaVu Sans', sans-serif !important; }"


def overflowing(page: Any) -> list[str]:  # noqa: ANN401
    """Name the elements wider than the window that do not sit in a box of their own that scrolls."""
    return page.evaluate(
        """() => [...document.querySelectorAll('body *')]
             .filter((e) => e.getBoundingClientRect().right > document.documentElement.clientWidth + 1)
             .filter((e) => getComputedStyle(e).display !== 'none')
             .filter((e) => !e.parentElement.closest('.scroll, pre, .js-plotly-plot, dialog'))
             .map((e) => e.tagName.toLowerCase() + (e.id ? `#${e.id}` : ''))"""
    )


def listed_designs(page: Any) -> list[str]:  # noqa: ANN401
    """Return the designs the design list offers."""
    return page.locator("#design-type option").evaluate_all(
        "(options) => options.filter((o) => !o.hidden).map((o) => o.value)"
    )


def more_charts(page: Any) -> list[str]:  # noqa: ANN401
    """Open "More charts" if it is shut, and return the charts under it."""
    if not page.locator("#more-charts").evaluate("(box) => box.open"):
        page.click("#more-charts > summary")
    page.wait_for_function(
        "document.querySelectorAll('#more-charts figure').length === "
        "document.querySelectorAll('#more-charts .js-plotly-plot').length "
        "&& document.querySelectorAll('#more-charts figure').length > 0"
    )
    return page.locator("#more-charts figure").evaluate_all("(cards) => cards.map((c) => c.dataset.chart)")


def said_as_a_step(page: Any, selector: str) -> bool:  # noqa: ANN401 - a Playwright Page
    """Whether a line is said in ochre, the color of the diamond beside it: red is kept for what failed."""
    return page.eval_on_selector(
        selector,
        """(e) => {
          const mark = getComputedStyle(e, "::before");
          return e.classList.contains("todo") && !e.classList.contains("error") && mark.content !== "none"
            && getComputedStyle(e).color === mark.backgroundColor;
        }""",
    )
