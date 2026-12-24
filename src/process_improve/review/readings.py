"""The standard ways a report prints an effect and its statistics: a number is wrong only when none of them gives it.

A table of effects prints a coefficient, an effect, a standard error, a t ratio or a p-value of each term, and there is
more than one right way to print each. This module holds those ways once, as readings of a column. A column is read as
a whole: a reading that gives all its numbers is the document's convention, and is named. A number is an error only
where no reading gives it, and the other numbers of its row or of its column leave one reading.

:func:`column_of` reads a heading, :func:`words_of` what a report says of its signs, its p-values and its degrees of
freedom, and :func:`judge` compares the numbers of one table with those of one fit.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import product

from scipy import stats

from .schema import same

HALF = "The document prints half the effect: the coefficient, with each factor from -1 to +1."
TWICE = "The document prints twice the coefficient: the effect, from a factor's low setting to its high."
#: The tools give the coefficient of a square as its effect. No source settles which of the two is meant.
SQUARE_TWICE = "The document prints twice the coefficient of the square, as it does for a factor."
ERROR_TWICE = "The document prints the standard error of the effect: twice the coefficient's."
SIZES = "The document prints the size of the number, without its sign."
OTHER_RESPONSE = "The document says that its model, or its effects, run the other way: each sign is the opposite."
OTHER_LEVELS = "The document gives its levels the other way round: -1 is the high setting."
OTHER_LABELS = "The document codes the two labels in its own way: the other one is +1, or they are 0 and 1."
ONE_SIDED = "The document prints the one-sided p-value."
NORMAL = "The document's p-value is that of the normal distribution, and not of the t distribution."

ANOTHER = (
    "The tools give another number from the table, with the model these rules chose. A fit with other terms, "
    "or other units, can give the printed one."
)
MISPRINT = "The fit that gives the other numbers of this table gives another number here."
OPPOSITE = "The tools give this number with the opposite sign."
AT_ODDS = (
    "The row does not agree with itself: a coefficient over its standard error is its t ratio, and the p-value "
    "follows from the t ratio."
)
#: The notes of a printed number that is an error, and not only another one than the fits here give.
WRONG = (MISPRINT, OPPOSITE, AT_ODDS)

VALUES = ("coefficient", "effects")
#: The statistics that depend on which terms are in the model, also where the runs keep the terms uncorrelated.
OF_THE_ERROR = ("std_error", "t_value", "p_value")


# --------------------------------------------------------------------------- what a column holds
@dataclass(frozen=True)
class Column:
    """What a column of a table of effects prints."""

    key: str  # coefficient, effects, std_error, t_value, p_value, or freedom
    sure: bool = True  # each word of the heading is known, so the column is this and nothing like it
    sizes: bool = False  # the heading says that the numbers have no sign


_LIMIT = re.compile(r"\b(?:lower|upper|limits?|intervals?|ci|confidence)\b|\d\s*%")
_ADJUSTED = re.compile(r"adjusted|\badj\b|corrected|bonferroni|holm|hochberg|[sš]id[aá]k|tukey|dunnett|\bfdr\b|\bq\b")
_KINDS = (  # the first that fits; an estimate is a coefficient unless the heading says effect
    ("freedom", r"^(?:(?:residual|error)\s+)?(?:d\.?\s?f\.?|degrees\s+of\s+freedom)$"),
    ("p_value", r"\bp\b|\bprob|\bpr\b"),
    ("std_error", r"standard\s+error|std\.?\s*err|\bs\.?e\.?(?:\s|$)"),
    ("t_value", r"\bt\b|standardi[sz]ed\s+effect"),
    ("coefficient", r"\bcoef"),
    ("effects", r"effect"),
    ("coefficient", r"estimate"),
)
_ANY = {
    "of",
    "the",
    "for",
    "in",
    "on",
    "term",
    "terms",
    "main",
    "value",
    "values",
    "coded",
    "units",
    "unit",
    "estimated",
}
_ANY |= {"estimate", "absolute", "abs", "magnitude", "size"}
_KNOWN = {
    "freedom": {"residual", "error", "d", "f", "df", "degrees", "freedom"},
    "p_value": {"p", "prob", "pr", "probability", "t", "two", "one", "sided", "tailed", "significance"},
    "std_error": {
        "standard",
        "std",
        "error",
        "err",
        "s",
        "e",
        "se",
        "coefficient",
        "coef",
        "effect",
        "effects",
        "pseudo",
    },
    "t_value": {"t", "ratio", "statistic", "stat", "standardized", "standardised", "effect"},
    "coefficient": {"coefficient", "coefficients", "coef", "regression", "model", "parameter"},
    "effects": {"effect", "effects"},
}


def column_of(heading: str, named: Iterable[str] = ()) -> Column | None:
    """Return what a column prints, by its heading; None when it is none of the statistics compared here.

    A limit of an interval, a p-value adjusted for several tests and a standardized coefficient are others. A word
    that is not known leaves the column unsure: its numbers can be found right, and none is called wrong. ``named``
    holds the words the heading takes from the table: the response, and its units.
    """
    said = heading.lower()
    low, high = (re.search(rf"\b{end}\b", said) for end in ("low", "high"))
    if _LIMIT.search(said) or bool(low) != bool(high) or _ADJUSTED.search(said):
        return None
    if re.search(r"standardi[sz]ed\s+(?:regression\s+)?(?:coef|estimate|beta)", said):
        return None
    key = next((key for key, pattern in _KINDS if re.search(pattern, said)), None)
    if key is None:
        return None
    for name in sorted(filter(None, named), key=len, reverse=True):
        said = said.replace(name.lower(), " ")
    fraction = "%" in said or "percent" in said
    said = re.sub(r"\(\s*[^\s()]{1,6}\s*\)", _unit, said)
    words = set(re.findall(r"[^\W\d_]+", said))
    if low and high:  # an effect, from low to high
        words -= {"low", "high", "to", "from"}
    sizes = bool(re.search(r"\babs(?:olute)?\b|\bmagnitude\b|\bsize\b", said))
    return Column(key, not fraction and words <= _KNOWN[key] | _ANY, sizes)


def _unit(found: re.Match[str]) -> str:
    """Drop a unit in parentheses from a heading, and keep a word the readings know: ``(N)``, but not ``(abs)``."""
    return found.group() if re.search(r"abs|%|sided", found.group()) else " "


# --------------------------------------------------------------------------- what a report says of its numbers
@dataclass(frozen=True)
class Words:
    """What the prose of a report says that changes how its table is read."""

    negated: bool = False  # the model is of a loss, or an effect is low minus high
    swapped: frozenset[str] = frozenset()  # the factors whose level -1 is the high setting
    adjusted: bool = False  # the p-values are adjusted for several tests
    not_student: bool = False  # the p-values are from a simulation, so no t distribution gives them
    several_errors: bool = False  # a split plot tests its terms against more than one error
    freedom: int | None = None  # the one number of residual degrees of freedom it states


_N = r"[-+−]?\d+(?:\.\d+)?"  # noqa: RUF001 - a typeset minus sign
_FREEDOM = r"(?:degrees\s+of\s+freedom|d\.?f\b\.?)"
_NOT_STUDENT = re.compile(
    r"(?i)\blenth|simulat|permut|bootstrap|monte\s+carlo|randomi[sz]ation\s+(?:test|distribution)|pseudo\s+standard"
)
_MANY_TESTS = re.compile(
    r"(?i)bonferroni|\bholm\b|hochberg|[sš]id[aá]k|dunnett|tukey|false\s+discovery|multiplicity|adjusted\s+(?:for|p\b|by)"
)
_SEVERAL_ERRORS = re.compile(
    r"(?i)split[-\s]?(?:split[-\s]?)?plot|whole[-\s]?plot|sub[-\s]?plot|\breml\b|mixed\s+model|random\s+effect|satterthwaite|kenward"
)
_LOW_LESS_HIGH = re.compile(
    r"(?i)\blow\b[^.\n]{0,60}\b(?:minus|less)\b[^.\n]{0,60}\bhigh\b|\bfrom\b[^.\n]{0,20}\bhigh\b[^.\n]{0,30}\bto\b[^.\n]{0,20}\blow\b"
)
_NEGATED = (
    r"\d\s*(?:[-−–]|minus)\s*(?:the\s+)?{response}(?!\w)|(?:negative|minus)\s+(?:of\s+)?(?:the\s+)?(?:response|{response})(?!\w)"  # noqa: RUF001
    r"|(?:times|multiplied\s+by)\s+[-−]\s*1\b|\bsigns?\s+(?:\w+\s+){{0,4}}(?:revers|opposite|flipp|invert|chang)|opposite\s+signs?\b"  # noqa: RUF001
)


def words_of(
    report: str,
    response: str,
    factors: Mapping[str, str],
    tables: Iterable[tuple[list[str], list[tuple[str, list[str]]]]] = (),
) -> Words:
    """Read from a report's text what changes the sign, the p-value or the degrees of freedom of its numbers.

    ``factors`` gives each factor's name by its heading, and ``tables`` the report's tables, one of which can list the
    level of each factor at -1 and at +1.
    """
    negated = bool(re.search("(?i)" + _NEGATED.format(response=re.escape(response)), report))
    negated = negated or bool(_LOW_LESS_HIGH.search(report))
    negated = negated or bool(re.search(r"(?i)\bloss(?:es)?\b", report) and "loss" not in response.lower())
    return Words(
        negated,
        frozenset(name for heading, name in factors.items() if _is_swapped(report, heading, list(factors)))
        | _swapped_in(tables, factors),
        bool(_MANY_TESTS.search(report)),
        bool(_NOT_STUDENT.search(report)),
        bool(_SEVERAL_ERRORS.search(report)),
        _stated_freedom(report),
    )


def _stated_freedom(report: str) -> int | None:
    """Return the residual degrees of freedom a report states, when it states one number, and not of pure error."""
    counted = re.findall(rf"(?i)(pure[-\s]+)?\b(residual|error)\s+{_FREEDOM}[^\d.\n|]{{0,12}}(\d+)\b", report)
    counted += re.findall(rf"(?i)\b(\d+)\s+(pure[-\s]+)?(residual|error)\s+{_FREEDOM}", report)
    numbers = {next(part for part in found if part.isdigit()) for found in counted}
    if len(numbers) != 1 or any(re.match("(?i)pure", part) for found in counted for part in found):
        return None
    return int(numbers.pop()) or None


def _is_swapped(report: str, heading: str, headings: list[str]) -> bool:
    """Whether the words after a factor's name put -1 at a higher setting than +1: "Temp: -1 = 170, +1 = 150"."""
    others = "|".join(re.escape(other) for other in headings if other != heading) or r"(?!)"
    minus, equals = r"[-−]\s*1", r"\s*(?:=|:|is|at|for|means|→)\s*"  # noqa: RUF001
    for found in re.finditer(rf"(?i)(?<!\w){re.escape(heading)}(?!\w)", report):
        clause = re.split(rf"(?i)[;\n]|\.\s|(?<!\w)(?:{others})(?!\w)", report[found.end() : found.end() + 120])[0]
        low = re.search(rf"(?<![\d.]){minus}{equals}({_N})", clause) or re.search(
            rf"({_N})[^\d;,]{{0,12}}\(\s*{minus}\s*\)", clause
        )
        high = re.search(rf"(?<![-−\d.])\+?\s*1{equals}({_N})", clause) or re.search(  # noqa: RUF001
            rf"({_N})[^\d;,]{{0,12}}\(\s*\+?\s*1\s*\)", clause
        )
        if low and high and number(low[1]) > number(high[1]):
            return True
    return False


def _swapped_in(
    tables: Iterable[tuple[list[str], list[tuple[str, list[str]]]]], factors: Mapping[str, str]
) -> frozenset[str]:
    """Return the factors that a table of levels, with a column for -1 and one for +1, gives the other way round."""
    known = {heading.lower(): name for heading, name in factors.items()}
    found = set()
    for header, rows in tables:
        ends = [cell.replace("−", "-").replace(" ", "") for cell in header]  # noqa: RUF001
        low = next((at for at, cell in enumerate(ends) if cell in ("-1", "(-1)", "Low(-1)", "low(-1)")), None)
        high = next((at for at, cell in enumerate(ends) if cell in ("+1", "1", "(+1)", "High(+1)", "high(+1)")), None)
        for _, cells in rows if low is not None and high is not None else []:
            levels = [cells[at] for at in (low, high) if at is not None]
            if cells[0].lower() in known and all(re.fullmatch(_N, cell) for cell in levels):
                found |= {known[cells[0].lower()]} if number(levels[0]) > number(levels[1]) else set()
    return frozenset(found)


# --------------------------------------------------------------------------- a printed number, and its rounding
@dataclass
class Printed:
    """A number of a document's table of effects that the rules can place, by the term of its row and its column."""

    line: str
    row: str  # what the row calls the term
    term: str
    key: str  # what its column holds
    cell: str
    sure: bool = True  # the heading leaves no doubt of the column, and no other column of the table is of its kind
    sizes: bool = False  # the heading says that the numbers have no sign
    place: int = 0  # its row in the table
    freedom: float | None = None  # the residual degrees of freedom its row gives


def number(printed: str) -> float:
    """Return a printed number, with a hyphen or a typeset minus sign."""
    return float(printed.replace("−", "-").replace(" ", ""))  # noqa: RUF001


def half_unit(cell: str) -> float:
    """Return half a unit of the last figure a cell is known to: the zeros that end 5300 may be its rounding."""
    text = Decimal(cell.replace("−", "-"))  # noqa: RUF001 - a typeset minus sign
    exponent = int(text.as_tuple().exponent)
    if exponent == 0 and text != 0:
        exponent = int(text.normalize().as_tuple().exponent)
    return 0.5000001 * 10.0**exponent


def rounds_to(given: float, cell: str) -> bool:
    """Whether a number is the one a cell prints, to the decimals the cell shows: 0.0003 is printed as 0.000."""
    return abs(given - number(cell)) <= half_unit(cell)


def _is(given: float, cell: str) -> bool:
    return same(given, number(cell)) or rounds_to(given, cell)


def _between(cell: str) -> tuple[float, float]:
    """Return the least and the largest size of the number that a cell was rounded from."""
    size, half = abs(number(cell)), half_unit(cell)
    return max(0.0, size - half), size + half


# --------------------------------------------------------------------------- the readings of a column
def names_of(term: str) -> list[str]:
    """Return the factors of a term, in the tools' words; a square holds its factor twice."""
    if term.startswith("I("):
        return [term.removeprefix("I(").removesuffix(" ** 2)")] * 2
    return term.split(":")


@dataclass(frozen=True)
class Table:
    """One table of a report beside one fit: what it prints, what the fit gives for each number, and what is known."""

    numbers: list[Printed]
    given: dict[int, float]  # the fit's number, for each printed one that the fit has
    ratios: dict[str, float]  # the fit's t ratio of each term
    words: Words = field(default_factory=Words)
    labels: frozenset[str] = frozenset()  # the factors that are two labels
    several_labels: frozenset[str] = frozenset()  # the factors that are more
    freedom: int | None = None  # the residual degrees of freedom of the fit of the terms the table lists

    def of(self, *keys: str) -> list[int]:
        """Return the places of the numbers in the columns named that the fit has a number for."""
        return [at for at in self.given if self.numbers[at].key in keys]


@dataclass(frozen=True)
class Reading:
    """One way to read a column: the numbers it gives for a cell, from the fit's; and what to say of it."""

    note: str
    gives: Callable[[int], tuple[float, ...]]


def _signs(table: Table) -> list[tuple[str, Callable[[str], float]]]:
    """Return the ways a report says its signs run, as the sign each gives a term. The first is the fit's own."""

    def swapped(term: str) -> float:
        return math.prod(-1.0 for name in names_of(term) if name in table.words.swapped)

    ways: list[tuple[str, Callable[[str], float]]] = [("", lambda _: 1.0)]
    if table.words.swapped:
        ways.append((OTHER_LEVELS, swapped))
    if table.words.negated:
        ways.append((OTHER_RESPONSE, lambda _: -1.0))
        ways.append((OTHER_RESPONSE, lambda term: (-1.0) ** len(names_of(term))))  # low minus high, for each factor
    if table.words.negated and table.words.swapped:
        ways.append((OTHER_RESPONSE, lambda term: -swapped(term)))
    return ways


def _codings(table: Table, sizes: tuple[float, ...]) -> list[tuple[str, dict[str, float]]]:
    """Return what the coding of each factor of two labels can multiply its terms by: the labels have no order."""
    named = sorted({name for at in table.given for name in names_of(table.numbers[at].term)} & table.labels)
    return [
        (OTHER_LABELS if any(by != 1.0 for by in each) else "", dict(zip(named, each, strict=True)))
        for each in product(sizes, repeat=len(named) if len(named) <= 3 else 0)
    ]


def _multiplied(
    table: Table, scales: list[tuple[str, float, float]], codings: tuple[float, ...], signed: bool
) -> list[Reading]:
    """Return the readings that multiply the fit's numbers: by a scale, for a factor and for a square; and by a sign."""

    def reading(
        scale: tuple[str, float, float],
        way: tuple[str, Callable[[str], float]],
        coding: tuple[str, dict[str, float]],
        size: bool,
    ) -> Reading:
        def gives(at: int) -> tuple[float, ...]:
            term = table.numbers[at].term
            by = scale[2] if term.startswith("I(") else scale[1]
            by *= way[1](term) * math.prod(coding[1].get(name, 1.0) for name in names_of(term))
            return (abs(by * table.given[at]) if size else by * table.given[at],)

        notes = [scale[0], way[0], coding[0], SIZES if size else ""]
        return Reading(" ".join(filter(None, notes)), gives)

    ways = _signs(table) if signed else _signs(table)[:1]
    return [
        reading(*each)
        for each in product(scales, ways, _codings(table, codings), (False, True) if signed else (False,))
    ]


def _readings(table: Table, key: str, doubled: bool) -> list[Reading]:
    """Return the readings of a column, the fit's own numbers first. ``doubled`` says it stands beside effects."""
    if key == "p_value":
        ratio = {at: abs(table.ratios.get(table.numbers[at].term, math.nan)) for at in table.of(key)}
        normal = {at: float(2 * stats.norm.sf(size)) for at, size in ratio.items()}
        return [
            Reading("", lambda at: (table.given[at],)),
            Reading(ONE_SIDED, lambda at: (table.given[at] / 2, 1 - table.given[at] / 2)),
            Reading(NORMAL, lambda at: (normal[at],)),
            Reading(f"{NORMAL} {ONE_SIDED}", lambda at: (normal[at] / 2, 1 - normal[at] / 2)),
        ]
    if key == "std_error":
        scales = [("", 1.0, 1.0), *([(ERROR_TWICE, 2.0, 2.0), (ERROR_TWICE, 2.0, 1.0)] if doubled else [])]
        return _multiplied(table, scales, (1.0, 2.0), signed=False)
    if key == "t_value":
        return _sized(table, key, _multiplied(table, [("", 1.0, 1.0)], (1.0, -1.0), signed=True))
    scales = (
        [("", 1.0, 1.0), (HALF, 0.5, 1.0), (SQUARE_TWICE, 1.0, 2.0)]
        if key == "effects"
        else [("", 1.0, 1.0), (TWICE, 2.0, 2.0), (TWICE, 2.0, 1.0)]
    )
    return _sized(table, key, _multiplied(table, scales, (1.0, -1.0, 2.0, -2.0), signed=True))


def _sized(table: Table, key: str, readings: list[Reading]) -> list[Reading]:
    """Leave out the readings with no sign where a sign is printed: in the column, or in that of the t ratio."""
    cells = [printed for printed in table.numbers if printed.key == key]
    beside = [] if any(printed.sizes for printed in cells) else [p for p in table.numbers if p.key == "t_value"]
    if any(number(printed.cell) < 0 for printed in [*cells, *beside]):
        return [reading for reading in readings if SIZES not in reading.note]
    return readings


def _tells(printed: Printed) -> bool:
    """Whether a number that agrees says anything: a p-value printed as 0.000 or 1.000 agrees with most fits."""
    return printed.key != "p_value" or not (number(printed.cell) == 0 or number(printed.cell) == 1)


def judge(table: Table) -> dict[int, str]:
    """Return a note for each number of a table that the fit has: "" where they are the same, or why they are not.

    A note of :data:`WRONG` calls the number an error, :data:`ANOTHER` leaves it open, and any other names the
    convention by which it is the fit's.
    """
    notes: dict[int, str] = {}
    best: dict[str, Reading] = {}
    doubled = bool(table.of("effects"))
    for key in (*VALUES, *OF_THE_ERROR):
        places = table.of(key)
        if not places:
            continue
        readings = _readings(table, key, doubled)

        def gives(reading: Reading, at: int) -> bool:
            return any(_is(value, table.numbers[at].cell) for value in reading.gives(at))

        telling = [at for at in places if _tells(table.numbers[at])] or places
        best[key] = max(readings, key=lambda reading: sum(gives(reading, at) for at in telling))
        doubled = doubled or TWICE in best[key].note
        for at in places:
            named = "" if gives(readings[0], at) else best[key].note
            notes[at] = named if gives(best[key], at) else ANOTHER  # a number is held to the reading of its column
    wrong = {at: MISPRINT for at in notes if notes[at] == ANOTHER and _misprinted(table, notes, at)}
    wrong |= dict.fromkeys(_at_odds(table, notes), AT_ODDS)
    wrong |= {at: OPPOSITE for at in notes if notes[at] == ANOTHER and _reversed(table, best, at)}
    return notes | wrong


# --------------------------------------------------------------------------- which numbers are errors
def _comparable(table: Table, printed: Printed) -> bool:
    """Whether a number that no reading gives can be called wrong at all: its column is sure, and so is its kind."""
    if printed.key == "p_value" and (table.words.adjusted or table.words.not_student):
        return False
    return printed.sure and not table.several_labels & set(names_of(printed.term))


def _misprinted(table: Table, notes: dict[int, str], at: int) -> bool:
    """Whether the other numbers of a table say that the fit is the one it prints, so that this number is an error.

    A coefficient is judged by the other coefficients, and a standard error, t ratio or p-value by the others of these,
    since the coefficients of a balanced design are the same in every model. More than half of them must agree, and at
    least half of the same column. A term that is part of another one in the table, as A is of A x B, has other numbers
    when the factors are coded in another way: it is judged only where the coefficient or the error of one agrees.
    """
    printed = table.numbers[at]
    if not _comparable(table, printed) or (_is_part(table, printed.term) and not _coded_alike(table, notes)):
        return False
    row = {
        table.numbers[place].key: notes[place] != ANOTHER
        for place in notes
        if table.numbers[place].place == printed.place
    }
    if printed.key == "p_value" and any(row.get(key) for key in VALUES) and row.get("std_error") and row.get("t_value"):
        return True  # the one number of its row that is not the fit's
    family = OF_THE_ERROR if printed.key in OF_THE_ERROR else VALUES
    others = [
        (table.numbers[place].key, notes[place] != ANOTHER)
        for place in table.of(*family)
        if place != at and (notes[place] == ANOTHER or _tells(table.numbers[place]))
    ]
    column = [agrees for key, agrees in others if key == printed.key]
    return 2 * sum(agrees for _, agrees in others) > len(others) and 2 * sum(column) >= len(column)


def _is_part(table: Table, term: str) -> bool:
    """Whether another term of the table holds every factor of this one, and more."""
    mine = names_of(term)
    return any(
        len(names_of(other)) > len(mine) and set(mine) <= set(names_of(other))
        for other in {printed.term for printed in table.numbers}
    )


def _coded_alike(table: Table, notes: dict[int, str]) -> bool:
    """Whether the coefficient or the standard error of a term that is part of another one is the fit's.

    Labels that the report codes in its own way say that it is not: the other terms are then of one label.
    """
    return any(
        notes[at] != ANOTHER and OTHER_LABELS not in notes[at] and _is_part(table, table.numbers[at].term)
        for at in table.of(*VALUES, "std_error")
    )


def _reversed(table: Table, best: dict[str, Reading], at: int) -> bool:
    """Whether a coefficient, effect or t ratio is the fit's but for its sign, and nothing in the report says why.

    Two labels have no high and no low one, so the sign of their terms says nothing.
    """
    printed = table.numbers[at]
    if printed.key not in (*VALUES, "t_value") or not _comparable(table, printed) or number(printed.cell) == 0:
        return False
    if (table.labels | table.several_labels) & set(names_of(printed.term)):
        return False
    return any(_is(-value, printed.cell) for value in (*best[printed.key].gives(at), table.given[at]))


def _at_odds(table: Table, notes: dict[int, str]) -> list[int]:
    """Return the numbers whose row does not agree with itself, by any reading and past the rounding of its cells.

    It is asked only of a row with one column of each kind. A coefficient over its standard error is its t ratio in
    every model, and an effect over its own error, or over that of its coefficient. A p-value follows from the t ratio
    and the degrees of freedom. Of a row that fails, the numbers that are not the fit's are the wrong ones.
    """
    rows: dict[int, dict[str, int]] = {}
    for at, printed in enumerate(table.numbers):
        if printed.sure:
            rows.setdefault(printed.place, {})[printed.key] = at
    wrong: list[int] = []
    for row in rows.values():
        size = {key: _between(table.numbers[at].cell) for key, at in row.items()}
        values = [key for key in VALUES if key in row]
        failed: list[str] = []
        if values and "std_error" in row and "t_value" in row and not any(_is_the_ratio(size, key) for key in values):
            failed = [*values, "std_error", "t_value"]
        if "t_value" in row and "p_value" in row and not _follows(table, size, table.numbers[row["p_value"]]):
            failed += ["p_value"] if notes.get(row["p_value"]) == ANOTHER else ["t_value"]
        wrong += [row[key] for key in failed if notes.get(row[key]) == ANOTHER]
    return wrong


def _is_the_ratio(size: dict[str, tuple[float, float]], value: str) -> bool:
    """Whether a coefficient over its standard error can be the t ratio; an effect may stand over either error."""
    (low, high), (least, most), (smallest, largest) = size[value], size["std_error"], size["t_value"]
    top = high / least if least > 0 else math.inf
    scales = (1.0, 2.0, 0.5) if value == "effects" else (1.0,)
    return any(low / most * by <= largest and smallest <= top * by for by in scales)


def _follows(table: Table, size: dict[str, tuple[float, float]], printed: Printed) -> bool:
    """Whether a p-value, of both tails or of one, can be that of the t ratio beside it.

    The degrees of freedom are those the row gives. Else they are the ones the report states, where the fit of the
    table's terms has as many; else any number. With an error known from earlier work the distribution is the normal
    one, which is the t distribution with no end of them.
    """
    if not _comparable(table, printed):
        return True
    if printed.freedom:
        fewest, most = max(0.5, printed.freedom - 0.5), printed.freedom + 0.5
    else:
        stated = table.words.freedom if not table.words.several_errors else None
        fewest, most = float(stated) if stated and stated == table.freedom else 1.0, math.inf
    smallest, largest = size["t_value"]
    low, high = float(2 * stats.t.sf(largest, most)), float(2 * stats.t.sf(smallest, fewest))
    least, top = size["p_value"]
    ranges = ((low, high), (low / 2, high / 2), (1 - high / 2, 1 - low / 2))
    return any(start <= top and least <= end for start, end in ranges)
