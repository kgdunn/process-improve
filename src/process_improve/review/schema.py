"""The review a document gets back: one fixed structure, checked before anyone reads it.

Every statement in a review is one of three kinds, and the structure says which:

    Stated    what the document says: a quotation and its page
    Computed  a number a tool produced: the value and the id of the tool call
    judged    the reviewer's opinion: the plain text fields (reason, detail, consequence, action)

A number that a tool gave enters a review through ``Computed``, and ``check_review`` refuses a
``Computed`` whose value is not in the output of the call it names. It reads no numbers in the
plain text fields.

Usage
-----
Check a review against the trace of its tool calls, and against the document's text when you have it::

    python -m process_improve.review check review.json trace.jsonl [document.txt]

It prints ``OK`` and the verdict, or what to fix, one problem per line. With the document's text, a
quotation that is not in the document is a problem too.

Exit codes
----------
0   the review may be shown
1   the review has problems, or does not fit the structure
"""

from __future__ import annotations

import json
import math
import re
import statistics
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from .readings import rounds_to

#: The questions every review answers, in this order. One Check per id, always.
CHECKS = {
    "design_as_stated": "Are the runs the design the document names?",
    "runs_complete": "Is every planned run there, once?",
    "balance": "Are the factors balanced and uncorrelated?",
    "aliasing": "Which effects can the design not tell apart?",
    "blocking": "Are blocks set up as stated, and in the model?",
    "randomization": "Was the run order randomized?",
    "error_estimate": "Is there an estimate of the noise, and from what?",
    "curvature": "Can the design see curvature?",
    "power": "Could the design detect an effect of a useful size?",
    "data_as_analyzed": "Is the analysis made from the data the document prints?",
    "model": "Is the fitted model right for the design?",
    "residuals": "Do the residuals support the model?",
    "outliers": "Is any run out of line with the others?",
}

State = Literal["plan_only", "data_no_analysis", "analysis_done"]
CheckStatus = Literal["ok", "concern", "problem", "not_applicable", "cannot_tell"]
ClaimStatus = Literal["reproduced", "differs", "not_checked"]
#: Why a number differs (the first four) or was not checked (the last three): the reference catalogue's words.
Cause = Literal[
    "source_error", "source_rounding", "method", "unexplained", "data_not_printed", "library_gap", "not_a_result"
]
#: What kind of number a claim is. The statistics count reproduced and missing numbers by kind.
Kind = Literal[
    "effect",
    "coefficient",
    "standard_error",
    "sum_of_squares",
    "mean_square",
    "degrees_of_freedom",
    "f_ratio",
    "t_ratio",
    "p_value",
    "r_squared",
    "mean",
    "standard_deviation",
    "variance_component",
    "interval",
    "prediction",
    "optimum",
    "power",
    "design_property",
    "other",
]
Severity = Literal["changes_conclusion", "limits_conclusion", "presentation"]  # most serious first
Verdict = Literal["supported", "supported_with_caveat", "not_supported", "cannot_tell"]
#: Every fixed word a review holds, by the field that holds it. Reviews counted by these words alone keep no word
#: of the documents they are about.
WORDS: dict[str, tuple[str, ...]] = {
    "state": get_args(State),
    "status": get_args(ClaimStatus) + get_args(CheckStatus),
    "cause": get_args(Cause),
    "kind": get_args(Kind),
    "severity": get_args(Severity),
    "verdict": get_args(Verdict),
}

# A review is written by a language model that read a document nobody vetted, and is then drawn as a page
# and turned into a script. So an id is a plain word, every text has a longest length, and no list is endless.
Id = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,23}$")]
Name = Annotated[str, Field(min_length=1, max_length=120)]
Text = Annotated[str, Field(max_length=1500)]


class Part(BaseModel):
    """A part of a review: it holds the fields named here, and no others."""

    model_config = ConfigDict(extra="forbid")


class Stated(Part):
    """What the document says, and where."""

    text: str = Field(max_length=300)
    page: int | None = Field(default=None, ge=1, le=2000)


class Computed(Part):
    """A value a tool returned. ``call`` is the id of that call in the trace.

    ``key`` is where in that call's output the value is: the keys and list positions from the top, as
    ``["effects", "Temperature"]``. A number the output holds at more than one place needs it.
    """

    value: float | Name
    call: Id
    key: list[Name | StrictInt] | None = Field(default=None, min_length=1, max_length=12)
    data: Id | None = None  # id of the Dataset it was computed from


class Factor(Part):
    """One factor, with the name of its column in the tool calls when that differs from ``name``."""

    name: Name
    kind: Literal["numeric", "categorical"]
    low: Name
    high: Name
    units: Name | None = None
    column: Name | None = None


class Response(Part):
    """One response, and what the experiment wants of it."""

    name: Name
    units: Name | None = None
    goal: Literal["minimize", "maximize", "target", "none"] = "none"


class Anchor(Part):
    """A number the document prints that follows from one column of a table: the proof the table was read right."""

    column: Name
    statistic: Literal["mean", "sum", "min", "max", "count"]
    value: float
    stated: Stated


class Dataset(Part):
    """One table of runs, as read. ``rebuilt`` means worked back from printed results, not printed itself."""

    id: Id
    origin: Literal["printed", "image", "rebuilt"]
    where: Stated
    columns: list[Name] = Field(max_length=40)
    rows: list[Annotated[list[float | Name], Field(max_length=40)]] = Field(max_length=400)
    anchors: list[Anchor] = Field(default=[], max_length=12)
    note: Text | None = None


class Reading(Part):
    """What the reviewer understood the document to be. The reader checks this first."""

    objective: Text
    state: State
    factors: list[Factor] = Field(max_length=40)
    responses: list[Response] = Field(max_length=20)
    design_stated: Stated | None
    design_found: Text
    datasets: list[Dataset] = Field(max_length=8)


class Check(Part):
    """The answer to one of the fixed questions."""

    id: Literal[*CHECKS]  # type: ignore[valid-type]  # one list of the questions; mypy reads no built Literal
    status: CheckStatus
    reason: Text
    evidence: list[Computed] = Field(default=[], max_length=12)


class Claim(Part):
    """One number or result the document reports, and what the tools gave for it.

    ``printed`` is the number itself, copied from the quotation with its sign, its limit and its percent sign:
    ``6.60``, ``-3.2``, ``< 0.001``, ``94.5 %``. The checker compares it with the tool's.
    """

    id: Id
    quantity: Name
    kind: Kind = "other"
    stated: Stated
    printed: str | None = Field(default=None, min_length=1, max_length=40)
    recomputed: Computed | None = None
    status: ClaimStatus
    cause: Cause | None = None
    note: Text | None = None


class Finding(Part):
    """Something wrong, what it means for the conclusions, and what to do."""

    id: Id
    severity: Severity
    title: Name
    detail: Text
    evidence: list[Id] = Field(max_length=12)  # ids of checks, claims or tool calls
    consequence: Text
    action: Text


class Conclusion(Part):
    """One conclusion the document draws, and whether it follows."""

    stated: Stated
    verdict: Verdict
    reason: Text
    evidence: list[Id] = Field(max_length=12)


class NextStep(Part):
    """What to do next; ``call`` names the tool call that proposed it, if one did."""

    action: Text
    reason: Text
    call: Id | None = None


class Review(Part):
    """The whole review. Its sections are fixed, and so is their order on the page."""

    schema_version: Literal["0.2"]
    title: Name
    summary: Text
    findings: list[Finding] = Field(max_length=20)
    reading: Reading
    checks: list[Check] = Field(max_length=len(CHECKS))
    claims: list[Claim] = Field(max_length=120)
    conclusions: list[Conclusion] = Field(max_length=20)
    next_steps: list[NextStep] = Field(max_length=12)
    not_checked: list[Text] = Field(max_length=20)


#: The headline, by the most serious thing the review marks: for a finished analysis whose conclusions were judged, for
#: one whose conclusions were not, then for a plan (of runs or of an analysis).
RATINGS = {  # derived from the review's marks, never written by the reviewer
    "changes_conclusion": (
        "Do not rely on the conclusions as written",
        "Do not rely on the conclusions as written",
        "Do not go on as planned",
    ),
    "limits_conclusion": (
        "The conclusions hold, with limits",
        "The analysis has limits; no conclusion was judged",
        "The plan holds, with limits",
    ),
    "presentation": (
        "The conclusions hold; the document has errors to fix",
        "The document has errors to fix; no conclusion was judged",
        "The plan holds; the document has errors to fix",
    ),
    None: (
        "The conclusions hold",
        "No check found a problem; no conclusion was judged",
        "No conclusions to check yet; the design is sound",
    ),
}
#: The headline of a plan with nothing against it, where some check was left at "cannot tell".
UNANSWERED = "No check found a problem; some could not be answered"
#: The headline of a finished analysis with nothing else against it, whose numbers were not reproduced: none of them,
#: or not all.
UNREPRODUCED = ("The document's numbers were not reproduced", "Not all of the document's numbers were reproduced")
#: The headline when no check applies and no number is checked: the document holds no experiment to hold or not.
NO_EXPERIMENT = "No designed experiment to review"
STATISTICS: dict[str, Callable[[Sequence[float]], float]] = {
    "mean": statistics.fmean,
    "sum": math.fsum,
    "min": min,
    "max": max,
    "count": len,
}


def rating(review: Review) -> str:
    """Return the one-line verdict: set by the most serious mark of the review, and worded for what the document is.

    The marks are the findings, and also a conclusion not supported or a check that is a problem, which a reviewer can
    leave without a finding. It says no more than the review did: conclusions nobody judged do not hold, and a design
    with a question unanswered is not sound.
    """
    if not review.claims and all(check.status == "not_applicable" for check in review.checks):
        return NO_EXPERIMENT
    verdicts, statuses = ({c.verdict for c in review.conclusions}, {c.status for c in review.checks})
    marks: list[str] = [f.severity for f in review.findings]
    marks += ["changes_conclusion"] if "not_supported" in verdicts else []
    marks += ["limits_conclusion"] if "problem" in statuses or "cannot_tell" in verdicts else []
    worst = min(marks, key=list(RATINGS).index, default=None)
    if review.reading.state == "analysis_done":
        reproduced = [claim.status == "reproduced" for claim in review.claims]
        compared = next((c.status for c in review.checks if c.id == "data_as_analyzed"), "")
        if worst is None and compared == "cannot_tell":
            return UNREPRODUCED[any(reproduced)]
        return RATINGS[worst][0 if verdicts else 1]
    return UNANSWERED if worst is None and "cannot_tell" in statuses else RATINGS[worst][2]


def within(printed: float) -> float:
    """Return how far a tool's number may be from ``printed`` and still be the number the review gives.

    Half a unit of the last decimal ``printed`` is written with, and of its second significant figure at most.
    JSON keeps no trailing zero, so ``6.0`` arrives as ``6``: the second part is what stops it matching 5.5 to 6.5.
    """
    if not math.isfinite(printed):
        return math.nan  # nothing is within it
    # The shortest text that reads back as the number: twelve decimals of 99999.9 are 99999.899999999994.
    written = max(0, -int(Decimal(repr(printed)).normalize().as_tuple().exponent))
    two_figures = 1 - math.floor(math.log10(abs(printed))) if printed else 9  # a zero is a zero, float noise aside
    return 0.5 * 10 ** -max(written, two_figures) + 1e-12


def same(got: float, printed: float) -> bool:
    """Return whether ``got`` is ``printed``, rounded. A NaN is no number, so it is the same as nothing."""
    return abs(got - printed) <= within(printed)


def _texts(node: object) -> list[str]:
    """Return every text anywhere in a tool's output: a name of a term is a key as often as a value."""
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [*map(str, node), *_texts(list(node.values()))]
    return [x for item in node for x in _texts(item)] if isinstance(node, list) else []


def anchor_problems(dataset: Dataset) -> list[str]:
    """Return each number the document prints that the table as read does not give: the table was misread."""
    problems = []
    for anchor in dataset.anchors:
        if anchor.column not in dataset.columns:
            problems.append(f"dataset {dataset.id}: no column {anchor.column!r} for its anchor")
            continue
        at = dataset.columns.index(anchor.column)
        values = [v for row in dataset.rows if len(row) > at and isinstance(v := row[at], int | float)]
        got = float(STATISTICS[anchor.statistic](values)) if values else math.nan
        if not same(got, anchor.value):
            problems.append(
                f"dataset {dataset.id}: the {anchor.statistic} of {anchor.column!r} is {got:.12g} in the table as "
                f"read, and the document prints {anchor.value:.12g}: read the table again"
            )
    return problems


def places(value: float, output: object, key: tuple = ()) -> list[list]:
    """Return the key of each number in a call's output that is ``value``, as rounded, in the order of the output."""
    if isinstance(output, dict | list):
        items = output.items() if isinstance(output, dict) else enumerate(output)
        return [found for k, inner in items for found in places(value, inner, (*key, k))]
    if isinstance(output, bool) or not isinstance(output, int | float):
        return []
    return [list(key)] if same(output, value) else []


def _key_problem(item: Computed, output: object) -> str | None:
    """Return why a call's output does not hold a computed value at its key, or None when it does."""
    found = output
    for k in item.key or []:
        inner = found.get(k) if isinstance(found, dict) and isinstance(k, str) else None
        if isinstance(found, list) and isinstance(k, int) and 0 <= k < len(found):
            inner = found[k]
        if inner is None:
            return f"nothing is at {json.dumps(item.key)} in the output of {item.call}"
        found = inner
    # A number goes through `places`, as without a key, so a true, false or infinity never matches it.
    if found == item.value if isinstance(item.value, str) else places(item.value, found) == [[]]:
        return None
    shown = f"{found:.6g}" if isinstance(found, float) else json.dumps(found)[:60]
    value = json.dumps(item.value) if isinstance(item.value, str) else item.value
    return f"{value} is not in the output of {item.call} at {json.dumps(item.key)}, which holds {shown}"


def _value_problem(item: Computed, output: object) -> str | None:
    """Return why a call's output does not give a computed value, or None when it does.

    With a ``key``, the value must be there. Without one, a number must be at one place only: the value 1 can be
    a variance inflation, a degree of freedom and a correlation of the same call, and the review means one of them.
    """
    if item.key is not None:
        return _key_problem(item, output)
    if isinstance(item.value, str):
        return None if item.value in _texts(output) else f"{item.value} is not in the output of {item.call}"
    at = places(item.value, output)
    if len(at) > 1:
        shown = ", ".join(json.dumps(k) for k in at[:4]) + (", ..." if len(at) > 4 else "")
        return f"{item.value} is at {len(at)} places in the output of {item.call} ({shown}): give its key"
    return None if at else f"{item.value} is not in the output of {item.call}"


def _computed_problems(review: Review, trace: dict[str, dict]) -> list[str]:
    """Return each computed value that no tool call gave, or that names a call or a table that is not there."""
    problems = []
    datasets = {d.id for d in review.reading.datasets}
    computed = [(f"check {c.id}", e) for c in review.checks for e in c.evidence]
    computed += [(f"claim {c.id}", c.recomputed) for c in review.claims if c.recomputed]
    for where, item in computed:
        if item.call not in trace:
            problems.append(f"{where}: no tool call {item.call} in the trace")
        elif problem := _value_problem(item, trace[item.call]["output"]):
            problems.append(f"{where}: {problem}")
        if item.data and item.data not in datasets:
            problems.append(f"{where}: no dataset {item.data}")
    return problems


def _tool_number(item: Computed, trace: dict[str, dict]) -> float | None:
    """Return the number a computed value is of, with every digit the tool gave; None for a text, or a wrong value."""
    if isinstance(item.value, str) or item.call not in trace or _value_problem(item, trace[item.call]["output"]):
        return None
    found = trace[item.call]["output"]
    for k in item.key or places(item.value, found)[0]:
        found = found[k]
    return float(found)


#: The kinds whose whole numbers are exact: 5300 may be a sum of squares of 5312, and 100 runs are not 96.
_EXACT_KINDS = {"degrees_of_freedom", "design_property", "power", "other"}
_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_ONE_NUMBER = re.compile(
    r"(?P<limit>[<>]=?)?\s*(?P<size>[-+]?\s?(?:\d{1,3}(?:[ ,]\d{3})+|\d*)(?:[.,]\d+)?)"
    r"(?:(?:\s*[x×*·⋅]\s*10\s*\^\s*|(?<=\d)[eE])[({]?\s*(?P<power>[-+]?\d+)\s*[)}]?)?\s*(?P<percent>%)?"  # noqa: RUF001
)
_FALL = re.compile(
    r"\b(?:low|fall|fell|drop|reduc|decreas|declin|less|down|minus|negativ|loss|lose|lost)", re.IGNORECASE
)


@dataclass(frozen=True)
class _Printed:
    """A number as a document prints it: its figures, with a point for the decimals, and what stands around them."""

    figures: str
    power: int = 0  # the power of ten it is multiplied by
    limit: str = ""  # "<" or ">" where it is a limit

    def rounds(self, got: float, *, exact: bool) -> bool:
        """Whether ``got`` is this number, rounded; not ``exact``, the zeros that end a whole number may be rounding."""
        got /= 10.0**self.power
        if not exact:
            return rounds_to(got, self.figures)
        decimals = len(self.figures.partition(".")[2])
        return abs(got - float(self.figures)) <= 0.5000001 * 10.0**-decimals

    def holds(self, got: float) -> bool:
        """Whether ``got`` is on the right side of the limit, and its rounding error past it."""
        beyond = got / 10.0**self.power - float(self.figures)
        return beyond <= 1e-9 if self.limit == "<" else beyond >= -1e-9


def _readings_of(printed: str) -> list[_Printed]:
    """Return the ways to read a number that was copied from a document; none where it is not one number in figures.

    ``1,234`` is two numbers in two languages. A fraction, a word and a Roman numeral are not read.
    """
    raised = re.sub(r"(?<=\d)[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+", lambda found: "^" + found.group().translate(_RAISED), printed)
    text = unicodedata.normalize("NFKC", raised).replace("−", "-").replace("≤", "<").replace("≥", ">")  # noqa: RUF001
    text = re.sub(r"^([<>]=?\s*)?10\s*\^", r"\g<1>1x10^", text.strip())  # a power of ten alone
    found = _ONE_NUMBER.fullmatch(text)
    if not found or not re.search(r"\d", found["size"]):
        return []
    size = found["size"].replace(" ", "")
    ways = dict.fromkeys([size.replace(",", ""), size.replace(",", ".")] if "," in size else [size])
    return [_Printed(way, int(found["power"] or 0), (found["limit"] or "")[:1]) for way in ways if way.count(".") <= 1]


def _comparison_problem(claim: Claim, got: float) -> str | None:
    """Return why a claim's status is not what its two numbers say, or None when it is, or cannot be compared.

    Whether a number is reproduced is a calculation, and not the reviewer's word. The two statuses leave a gap between
    them, for a whole number that ends in zeros: 5300 is 5312 rounded to three figures, or is not it.
    """
    quoted, printed = claim.stated.text, claim.printed
    if printed is None:
        return f"give `printed`: the number recomputed, copied from {quoted!r}" if re.search(r"\d", quoted) else None
    if _words(printed) not in _words(quoted):
        return f"`printed` is {printed!r}, which is not in the quotation {quoted!r}: copy it from there"
    # A tool gives a percentage as a fraction or as itself, and a document may print its sign in a heading.
    values = {got, 100 * got} if re.search(r"%|per\s?cent", quoted, re.IGNORECASE) else {got}
    ways = [(way, value) for way in _readings_of(printed) for value in values]
    said = f"'{claim.status}', but the tool gives {got:.6g}, and the document prints {printed}"
    if claim.status == "reproduced":
        # A size may be told without its sign: a fall of 3.2.
        sized = [(way, abs(value) if way.figures[0] not in "+-" else value) for way, value in ways]
        exact = claim.kind in _EXACT_KINDS
        if not ways or any(way.holds(size) if way.limit else way.rounds(size, exact=exact) for way, size in sized):
            return None
        return (
            f"{said}. Copy the right number into `printed`, or run the tool in the document's units, or call it "
            "'differs' with its cause"
        )
    a_fall = _FALL.search(quoted) and not any(way.figures[0] in "+-" for way, _ in ways)
    same_number = any(not way.limit and way.rounds(value, exact=True) for way, value in ways)
    return f"{said}: it is 'reproduced'" if same_number and not a_fall else None


def _claim_problems(review: Review, trace: dict[str, dict]) -> list[str]:
    """Return each claim whose status, cause and values do not go together."""
    problems = []
    confirmed = {d.id for d in review.reading.datasets if d.anchors or d.origin == "rebuilt"}
    for c in review.claims:
        if (c.status == "reproduced") != (c.cause is None):
            problems.append(f"claim {c.id}: a cause goes with every status but 'reproduced', and only with those")
        if c.status != "not_checked" and c.recomputed is None:
            problems.append(f"claim {c.id}: '{c.status}' needs the recomputed value")
        got = _tool_number(c.recomputed, trace) if c.recomputed else None
        if got is not None and c.status != "not_checked" and (problem := _comparison_problem(c, got)):
            problems.append(f"claim {c.id}: {problem}")
        # The reading gate. A number that differs is the document's error only once the table is known to be
        # read right: without an anchor, a misread table and a wrong document look the same.
        if c.cause == "source_error" and c.recomputed and c.recomputed.data not in confirmed:
            problems.append(
                f"claim {c.id}: 'source_error' needs a table whose reading is confirmed. Name the dataset in "
                "`recomputed.data` and give that dataset an anchor, or use 'unexplained'"
            )
    return problems


def _citation_problems(review: Review, trace: dict[str, dict]) -> list[str]:
    """Return each finding, conclusion or next step that cites nothing, or something that is not there."""
    problems = []
    known = set(CHECKS) | {c.id for c in review.claims} | set(trace)
    findings = {f.id for f in review.findings}  # a conclusion may also rest on a finding
    cited = [(f"finding {f.id}", f.evidence, known) for f in review.findings]
    cited += [(f"conclusion {i + 1}", k.evidence, known | findings) for i, k in enumerate(review.conclusions)]
    for where, evidence, allowed in cited:
        if not evidence:
            problems.append(f"{where}: cite at least one check, claim or tool call")
        problems += [f"{where}: nothing has the id {e}" for e in evidence if e not in allowed]
    problems += [f"next step: no tool call {n.call}" for n in review.next_steps if n.call and n.call not in trace]
    return problems


def _words(text: str) -> str:
    """Reduce a text to its words, so that a line break, a ligature or a table's rule does not hide a quotation."""
    return re.sub(r"[\s*_`|]+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def _quotations(node: object) -> list[str]:
    """Return every quotation in a review: the text of each ``Stated``."""
    if isinstance(node, Stated):
        return [node.text]
    if isinstance(node, BaseModel):
        node = [getattr(node, name) for name in type(node).model_fields]
    return [text for item in node for text in _quotations(item)] if isinstance(node, list) else []


def quotation_problems(review: Review, document: str) -> list[str]:
    """Return each quotation that is not in the document: the reviewer made it up, or changed its words."""
    words = _words(document)
    return [
        f"quotation not in the document: {text!r}. Quote the document's own words"
        for text in _quotations(review)
        if _words(text) not in words
    ]


def check_review(review: Review, trace: dict[str, dict], document: str | None = None) -> list[str]:
    """Return what is wrong with a review, in words; an empty list means it may be shown.

    ``trace`` maps the id of each tool call to its record, which holds the call's ``output``.
    ``document`` is the document's text, when there is one to check the quotations against.
    """
    problems = []
    if [c.id for c in review.checks] != list(CHECKS):
        problems.append("checks: give each of the fixed checks once, in the fixed order")
    for dataset in review.reading.datasets:
        problems += anchor_problems(dataset)
    problems += _computed_problems(review, trace) + _claim_problems(review, trace) + _citation_problems(review, trace)
    order = [list(RATINGS).index(f.severity) for f in review.findings]
    if order != sorted(order):
        problems.append("findings: put the most serious first")
    return problems + (quotation_problems(review, document) if document is not None else [])


def load_trace(path: str | Path) -> dict[str, dict]:
    """Read a trace: one tool call per line, by its id."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {call["id"]: call for call in map(json.loads, filter(str.strip, lines))}


def checked(review: str | dict, trace: dict[str, dict], document: str | None = None) -> tuple[bool, str]:
    """Return whether a review may be shown, and what ``check`` prints of it: OK and its rating, or what to fix.

    ``review`` is the review as JSON text, or as the object that text holds.
    """
    try:
        read = Review.model_validate_json(review) if isinstance(review, str) else Review.model_validate(review)
    except ValidationError as error:  # a line for each problem: where it is, and what the structure asks for there
        unfit = [f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}" for problem in error.errors()]
        return False, "\n".join(["the review does not fit the structure:", *unfit])
    problems = check_review(read, trace, document)
    return not problems, "\n".join(problems) or f"OK: {rating(read)}"


def main(argv: list[str]) -> int:
    """Check one review and say what is wrong with it."""
    if len(argv) not in (2, 3):
        print(__doc__)
        return 1
    document = Path(argv[2]).read_text(encoding="utf-8") if len(argv) == 3 else None
    passed, said = checked(Path(argv[0]).read_text(encoding="utf-8"), load_trace(argv[1]), document)
    print(said)
    return 0 if passed else 1
