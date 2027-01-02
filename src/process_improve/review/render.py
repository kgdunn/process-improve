"""Turn a checked review into one HTML page. No judgement here: the same review gives the same page.

The page has the review's fixed sections, in their fixed order, and ends with the two things a reader
can check it with: the link that opens the runs in Factorial, and the Python code that reproduces
every computed number. A review that fails its checks is not drawn.

Usage
-----
::

    python -m process_improve.review page review.json trace.jsonl report.html [repository]

``repository`` is a checkout of process-improve, for the link (see ``link.py``).

Every text of a review came from a language model that read a document nobody vetted, so every text
is escaped where it is written into the page.
"""

from __future__ import annotations

import json
from collections import Counter
from html import escape as e
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import link as factorial_link
from . import reproduce
from .schema import (
    CHECKS,
    NO_EXPERIMENT,
    RATINGS,
    UNANSWERED,
    UNREPRODUCED,
    Computed,
    Review,
    Stated,
    check_review,
    load_trace,
    rating,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

WORDS = {  # the one word shown for each status, everywhere
    "ok": "OK",
    "concern": "Concern",
    "problem": "Problem",
    "not_applicable": "Not applicable",
    "cannot_tell": "Cannot tell",
    "reproduced": "Reproduced",
    "differs": "Differs",
    "not_checked": "Not checked",
    "changes_conclusion": "Changes the conclusion",
    "limits_conclusion": "Limits the conclusion",
    "presentation": "Presentation",
    "supported": "Supported",
    "supported_with_caveat": "Supported, with a caveat",
    "not_supported": "Not supported",
    "source_error": "error in the document",
    "source_rounding": "rounding in the document",
    "method": "another method",
    "unexplained": "not explained",
    "data_not_printed": "data not printed",
    "library_gap": "no tool for it",
    "not_a_result": "not a result",
    "plan_only": "A plan, with no data yet",
    "data_no_analysis": "Data, with no analysis yet",
    "analysis_done": "Data and a finished analysis",
    "crashed": "Crashed",
    "refused": "Refused",
    "invalid": "Invalid input",
}
TONE = {
    "ok": "good",
    "reproduced": "good",
    "supported": "good",
    "concern": "warn",
    "supported_with_caveat": "warn",
    "limits_conclusion": "warn",
    "refused": "warn",
    "invalid": "warn",
    "problem": "bad",
    "differs": "bad",
    "not_supported": "bad",
    "changes_conclusion": "bad",
    "crashed": "bad",
}
#: The headline's colour: that of the pill of the finding that sets it, green with nothing against the document, and the
#: text's own colour for a document with no experiment in it, or where something was left unanswered. Numbers that
#: were not reproduced are in ochre.
HEADLINE_TONE = (
    {
        headline: TONE.get(severity, "quiet") if severity else "good"
        for severity, headlines in RATINGS.items()
        for headline in headlines
    }
    | dict.fromkeys((RATINGS[None][1], UNANSWERED, NO_EXPERIMENT), "quiet")
    | dict.fromkeys(UNREPRODUCED, "warn")
)
KEY = """<aside class="key"><h2>How to read this report</h2><ul>
<li><q class="stated">In quotes</q> <span class="page">p. 8</span> is what your document says, with its page if it
has one.</li>
<li><span class="computed">24.06<span class="chip">T3 · D2</span></span> is a number a tool computed.
The tag names the tool call and the data table it used.</li>
<li>Plain text is the reviewer's judgement. Each finding and each conclusion cites what it
rests on.</li></ul></aside>"""
UNCONFIRMED = "No number the document prints confirms this table. Check it against your document."
SECTIONS = [  # the reader's question each section answers, and the hint under it
    ("What did the review find?", ""),
    ("Did it read your document correctly?", "Check this first. Everything below rests on it."),
    (
        "Is the design sound, and the analysis right for it?",
        "The same questions for every document, in the same order.",
    ),
    (
        "Do the numbers reproduce?",
        "Numbers taken from the document, beside what the tools give for the same data.",
    ),
    ("Do the conclusions follow?", ""),
    ("What should happen next?", ""),
    ("What was not checked?", ""),
]
COPY = """<script>document.getElementById("copy").addEventListener("click", async () => {
  const said = document.getElementById("copied");
  try {
    await navigator.clipboard.writeText(document.getElementById("script").textContent);
    said.textContent = "Copied.";
  } catch { said.textContent = "Open the script below and copy it from there."; }
});</script>"""


def pill(status: str) -> str:
    """Return a status as its one word, in its one colour."""
    return f'<span class="pill {TONE.get(status, "quiet")}">{e(WORDS.get(status, status))}</span>'


def stated(s: Stated) -> str:
    """Return what the document says, as a quotation with its page."""
    page = f' <span class="page">p. {s.page}</span>' if s.page else ""
    return f'<q class="stated">{e(s.text)}</q>{page}'


def computed(c: Computed) -> str:
    """Return a computed value with the tag of its tool call and its table."""
    value = f"{c.value:.12g}" if isinstance(c.value, float) else e(c.value)
    tag = e(c.call) + (f" · {e(c.data)}" if c.data else "")
    return f'<span class="computed">{value}<a class="chip" href="#{e(c.call)}">{tag}</a></span>'


def refs(ids: list[str]) -> str:
    """Return links to what a judgement rests on."""
    return " ".join(f'<a class="chip" href="#{e(i)}">{e(i.replace("_", " "))}</a>' for i in ids)


def table(head: list[str], rows: list[list[str]]) -> str:
    """Return a table of runs from cells that are already HTML, in a box that scrolls when it is too wide."""
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table class="data"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def facts(pairs: list[tuple[str, str]]) -> str:
    """Return names, each with what it holds, from cells that are already HTML."""
    return '<dl class="facts">' + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in pairs) + "</dl>"


def listed(items: Iterable[tuple[str, ...]]) -> str:
    """Return blocks one under the other: each is a line that names it, then the parts it has.

    Only a table of runs is drawn as a table. A block is as wide as the page, on a phone too, so no column is
    squeezed and nothing scrolls sideways.
    """
    blocks = "".join(
        f'<article class="item"><header>{head}</header>{"".join(parts)}</article>' for head, *parts in items
    )
    return f'<div class="list">{blocks}</div>'


def tally(statuses: list[str]) -> str:
    """Return how many of each status there are."""
    return " ".join(f"<span>{n} {pill(s)}</span>" for s, n in Counter(statuses).items())


def cell(value: float | str) -> str:
    """Return one cell of a table of runs."""
    return f"{value:.12g}" if isinstance(value, float) else e(str(value))


def verdict(r: Review) -> str:
    """Return the headline: the derived verdict, the summary and the counts."""
    counts = [
        ("Findings", len(r.findings), tally([f.severity for f in r.findings])),
        ("Numbers checked", len(r.claims), tally([c.status for c in r.claims])),
        ("Design questions", len(r.checks), tally([c.status for c in r.checks])),
    ]
    cells = "".join(f'<div><dt>{a}</dt><dd>{b}</dd><dd class="sub">{c}</dd></div>' for a, b, c in counts)
    headline = rating(r)
    reviewed = "a document" if headline == NO_EXPERIMENT else "a designed experiment"
    return (
        f'<section class="verdict"><p class="eyebrow">Review of {reviewed}</p><h1>{e(r.title)}</h1>'
        f'<p class="rating {HEADLINE_TONE[headline]}">{e(headline)}</p><p class="lede">{e(r.summary)}</p>'
        f'<dl class="counts">{cells}</dl></section>'
    )


def findings(r: Review) -> str:
    """Return section 1: what is wrong, what it means and what to do, most serious first."""
    return "".join(
        f'<article class="finding {TONE.get(f.severity, "quiet")}" id="{e(f.id)}"><header>{pill(f.severity)}'
        f'<h3>{e(f.title)}</h3><span class="id">{e(f.id)}</span></header><p>{e(f.detail)}</p>'
        f'<p><b>What it means.</b> {e(f.consequence)}</p><p class="todo"><b>To fix.</b> {e(f.action)}</p>'
        f'<p class="evidence">Evidence {refs(f.evidence)}</p></article>'
        for f in r.findings
    )


def datasets(r: Review) -> str:
    """Return each table of runs as read, with the printed numbers that confirm the reading."""
    figures = []
    for d in r.reading.datasets:
        confirmed = "".join(
            f"<li>The {e(a.statistic)} of {e(a.column)} in this table is {a.value:.12g}, as the document prints: "
            f"{stated(a.stated)}</li>"
            for a in d.anchors
        )
        proof = f'<ul class="plain confirmed">{confirmed}</ul>' if confirmed else f'<p class="todo">{UNCONFIRMED}</p>'
        rows = [[cell(v) for v in row] for row in d.rows]
        figures.append(
            f'<figure id="{e(d.id)}"><figcaption><b>{e(d.id)}</b> {e(d.origin)}, from {stated(d.where)}. '
            f"{e(d.note or '')}</figcaption>{table([e(c) for c in d.columns], rows)}{proof}</figure>"
        )
    return f'<div class="pair">{"".join(figures)}</div>'


def reading(r: Review) -> str:
    """Return section 2: what the reviewer took the document to be."""
    rd = r.reading
    responses = "; ".join(f"{e(x.name)} ({e(x.units or '')}), to {e(x.goal)}" for x in rd.responses)
    read = [
        ("Aim", e(rd.objective)),
        ("State", e(WORDS[rd.state])),
        ("Response", responses),
        ("Design, as stated", stated(rd.design_stated) if rd.design_stated else "Not stated"),
        ("Design, as found", e(rd.design_found)),
    ]
    factors = [
        (
            e(f.name),
            (
                f"{e(f.kind)}: low {e(f.low)}, high {e(f.high)}{' ' + e(f.units) if f.units else ''}; "
                f"<code>{e(f.column or f.name)}</code> in the calls"
            ),
        )
        for f in rd.factors
    ]
    return facts(read) + "<h3>The factors</h3>" + facts(factors) + datasets(r)


def checks(r: Review) -> str:
    """Return section 3: the fixed questions, each with its answer."""
    return listed(
        (
            f'<h3 id="{e(c.id)}">{e(CHECKS[c.id])}</h3>{pill(c.status)}',
            f"<p>{e(c.reason)}</p>",
            f'<p class="values">{" ".join(map(computed, c.evidence))}</p>' if c.evidence else "",
        )
        for c in r.checks
    )


def claims(r: Review) -> str:
    """Return section 4: each number the document reports, beside the number the tools give."""
    return listed(
        (
            f'<span class="id" id="{e(c.id)}">{e(c.id)}</span><h3>{e(c.quantity)}</h3>{pill(c.status)}',
            f'<p class="cause">{e(WORDS[c.cause])}</p>' if c.cause else "",
            facts([("Stated", stated(c.stated)), *([("Recomputed", computed(c.recomputed))] if c.recomputed else [])]),
            f"<p>{e(c.note)}</p>" if c.note else "",
        )
        for c in r.claims
    )


def conclusions(r: Review) -> str:
    """Return section 5: each conclusion the document draws, and whether it follows."""
    return listed(
        (
            f"<p>{stated(k.stated)}</p>{pill(k.verdict)}",
            f"<p>{e(k.reason)}</p>",
            f'<p class="evidence">Evidence {refs(k.evidence)}</p>' if k.evidence else "",
        )
        for k in r.conclusions
    )


def calls(trace: dict[str, dict[str, Any]]) -> str:
    """Return the tool calls behind the numbers: the tool, how the call ended, how long it took, the model fitted."""
    return listed(
        (
            f'<span class="id" id="{e(i)}">{e(i)}</span><code>{e(c["tool"])}</code>{pill(c.get("outcome", "ok"))}'
            + (f'<span class="hint">{c["seconds"]:g} s</span>' if "seconds" in c else "")
            + (f'<span class="hint">model: {e(str(c["input"]["model"]))}</span>' if c["input"].get("model") else ""),
        )
        for i, c in trace.items()
    )


def check_it(link: str | None, said: str, code: str, plan: bool = False) -> str:
    """Return section 8: the link that opens the data in Factorial, and the Python code that reproduces the review.

    ``plan`` says the document has no results yet, so the link opens the runs of its plan.
    """
    what = (
        "The runs of the plan, as a study you can open yourself: change the model, see what the runs can estimate, "
        "add runs."
        if plan
        else "The runs and results of the main fit, as a study you can analyze yourself: change the model, look at "
        "the charts, plan the next runs."
    )
    opens = (
        f'<p><a class="button" href="{e(link)}">Open the {e(said)} in Factorial</a></p><p class="hint">The study '
        "travels inside the link, after the <code>#</code>, which a browser sends to no server.</p>"
        if link
        else f'<p class="hint">There is no link for this review: {e(said)}.</p>'
    )
    checked = code.count("\ncheck(")
    return f"""<section id="check"><h2><span>8</span> Can you check it yourself?</h2>
<p class="hint">Two things come with every review. Code makes both from the recorded tool calls: no language
model writes them.</p><div class="pair two">
<article class="card"><h3>Open your data in Factorial</h3><p>{what}</p>{opens}</article>
<article class="card"><h3>The Python code that reproduces this review</h3><p>One script,
{len(code.splitlines())} lines. It makes each tool call again with the open-source <code>process-improve</code>
package, then checks every computed number in this report against what the call returns.</p>
<p><button class="button quiet" type="button" id="copy">Copy the Python code</button>
<span class="hint" id="copied" role="status"></span></p>
<p class="hint">Saved as <code>reproduce_review.py</code>, one command gets what it needs and runs it:
<code>uv run reproduce_review.py</code>. It ends with: <code>{checked} of {checked} numbers reproduced</code>.</p>
</article></div>
<details><summary>Show the Python code</summary><pre id="script">{e(code)}</pre></details>{COPY}</section>"""


def report(r: Review, trace: dict[str, dict[str, Any]], link: str | None, said: str, code: str) -> str:
    """Return the report: the verdict, the key, and the eight sections."""
    steps = "".join(
        f"<li><b>{e(n.action)}</b> {e(n.reason)} {refs([n.call]) if n.call else ''}</li>" for n in r.next_steps
    )
    left_out = "".join(f"<li>{e(x)}</li>" for x in r.not_checked)
    last = f'<ul class="plain">{left_out}</ul><h3>The tool calls behind the numbers</h3>{calls(trace)}'
    drawn = [findings(r), reading(r), checks(r), claims(r), conclusions(r), f'<ol class="steps">{steps}</ol>', last]
    body = ""
    for n, ((title, hint), html) in enumerate(zip(SECTIONS, drawn, strict=True), start=1):
        body += f"<section><h2><span>{n}</span> {title}</h2>"
        body += (f'<p class="hint">{hint}</p>' if hint else "") + html + "</section>"
    return verdict(r) + KEY + body + check_it(link, said, code, plan=r.reading.state == "plan_only")


def drawn(review_json: str, trace: dict[str, dict], link: tuple[str | None, str], document: str | None) -> str:
    """Return the whole page for one review, its calls and its link; raise ``ValueError`` when it fails its checks.

    ``link`` is the link and how many runs it opens, or None and the reason there is none. With the
    ``document``, every quotation is checked against it as well.
    """
    review = Review.model_validate_json(review_json)
    if problems := check_review(review, trace, document):
        msg = "a review that fails its checks is not drawn:\n" + "\n".join(problems)
        raise ValueError(msg)
    code = reproduce.script(json.loads(review_json), list(trace.values()))
    css = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review: {e(review.title)}</title><style>{css}</style></head>
<body><main>{report(review, trace, *link, code)}</main></body></html>
"""


def page(review_json: str, trace_path: Path, repository: Path) -> str:
    """Return the whole page for a review and the trace in a file, with the link the repository's app makes."""
    trace = load_trace(trace_path)
    link = factorial_link.link(json.loads(review_json), list(trace.values()), repository)
    return drawn(review_json, trace, link, None)


def main(argv: list[str]) -> int:
    """Draw one review as a page."""
    if len(argv) not in (3, 4):
        print(__doc__)
        return 1
    repository = Path(argv[3]) if len(argv) == 4 else factorial_link.REPOSITORY
    try:
        html = page(Path(argv[0]).read_text(encoding="utf-8"), Path(argv[1]), repository)
    except ValueError as error:
        print(error)
        return 1
    Path(argv[2]).write_text(html, encoding="utf-8")
    print(f"wrote {argv[2]}: {len(html) // 1024} KB")
    return 0
