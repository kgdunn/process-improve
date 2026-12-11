"""Red on the page says something failed; ochre says what the page waits for the reader to change.

A setting that does not fit yet (a design type that does not take the factors, a limit not read yet) is a step to
take, not a failure, and red made it read as one. The rule is in CONTRIBUTING.md, under "Writing for the browser
app". These checks hold every later change to it: the lines and boxes the page waits on are ochre, and a new place
that sets red text fails ``test_each_place_that_sets_red_is_counted`` until its author has chosen.
"""

from __future__ import annotations

import re

from tests.web._support import WEB, source

#: Each file's lines that set red text (or test for it), outside comments. A line added here or there fails the test
#: below: if it says what the reader should change, give it the class ``todo`` (or the status line's state "todo")
#: instead; if something failed, raise its count. A line taken away lowers it, so the counts stay exact.
RED_LINES = {
    "app.js": 24,
    "catalog.js": 8,
    "features.html": 2,
    "feedback.js": 1,
    "glossary.js": 1,
    "import.js": 1,
    "limits.js": 1,
    "mva/app.js": 1,
    "mva/worker.js": 1,
    "python-boot.js": 2,
    "reproduced.js": 1,
    "second-opinion/app.js": 7,
    "second-opinion/worker.js": 1,
    "worker.js": 1,
}

#: A string that is ``error`` or a list of classes with it ("hint error"), or an HTML class attribute that holds it.
RED = re.compile(r"""["'](?:[a-z-]+ )*error(?: [a-z-]+)*["']|class="[^"]*\berror\b""")
COMMENT = ("//", "*", "/*", "<!--")


def red_lines() -> dict[str, int]:
    counts = {}
    for path in sorted(WEB.rglob("*")):
        if path.suffix not in {".js", ".html"} or "vendor" in path.parts:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        if n := sum(1 for line in lines if RED.search(line) and not line.lstrip().startswith(COMMENT)):
            counts[path.relative_to(WEB).as_posix()] = n
    return counts


def test_each_place_that_sets_red_is_counted():
    found = red_lines()
    changed = {
        name: (RED_LINES.get(name, 0), n)
        for name, n in {**RED_LINES, **found}.items()
        if found.get(name, 0) != RED_LINES.get(name, 0)
    }
    assert not changed, (
        f"Lines that set red text changed (counted, found): {changed}. Red says something failed. A sentence that says "
        "what the reader should change is a step to take: give it the class todo (ochre), or the status line's state "
        "todo. If something did fail, set the count in RED_LINES."
    )


def test_a_line_the_page_waits_on_is_ochre():
    css = source("style.css")
    assert re.search(r"^\.hint\.todo \{ color: var\(--warn\); \}$", css, re.MULTILINE)
    assert re.search(r'^\.status\[data-state="todo"\] \{ color: var\(--warn\); \}$', css, re.MULTILINE)
    for rule in (".warnings li::before", ".todo::before"):
        assert rule in css, "the ochre diamond marks it, so the color is not the only sign"


def test_a_box_the_page_waits_on_has_an_ochre_edge():
    rules = re.findall(r"^[^{\n]*\[aria-invalid\][^{\n]*\{[^}]*\}", source("style.css"), re.MULTILINE)
    assert rules, "the boxes a check flags"
    for rule in rules:
        assert "var(--warn)" in rule, rule
        assert "var(--error)" not in rule, rule


def test_every_problems_line_of_the_page_is_a_step_to_take():
    page = source("index.html")
    lines = re.findall(r'<p id="[\w-]+-problems" class="([^"]*)"', page)
    assert len(lines) >= 6, "the factors, responses, targets, windows, balance and import each check what is typed"
    for classes in lines:
        assert "todo" in classes.split(), classes
        assert "error" not in classes.split(), classes
