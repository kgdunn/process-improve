"""What the numbers of a report's table are to the fit's: the same, the same by one reading of the column, or wrong.

A table of effects prints a coefficient, an effect, a standard error, a t ratio or a p-value of each term, and there is
more than one right way to print each. This module holds those ways once, as readings of a whole column:

* the column's own heading says what it holds, and by which reading: "Effect", "p-value (one-sided)". The column is
  judged under that reading, and with none in the heading the numbers are the fit's own;
* another reading counts only where it gives every number of the column. Then the review says how the numbers stand to
  the fit's, and leaves it to its reader whether the report says so;
* a number is wrong when it is out of line with its column, or with the other numbers of its row.

A caption or a footnote of the table can only keep a column from being judged, and no other words of a report count.
:func:`columns_of` reads the headings, and :func:`judge` compares the numbers of one table with those of one fit.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from itertools import combinations, product

import numpy as np
from scipy import stats

ANOTHER = (
    "No reading of the column that these rules know gives these numbers. Check them against the data, or ask which "
    "analysis gave them."
)
#: How the note ends of a number that is out of line with the others that the fit gives, which it names.
MISPRINT = "gives another number here."
AT_ODDS = (
    "The row does not agree with itself: a coefficient over its standard error is its t ratio, and the p-value "
    "follows from the t ratio."
)
#: How the note ends of the numbers that are out of line with a column, and that another reading gives.
MIXED = "one column holds one or the other."
#: How the note ends of a column that is held to its own row alone.
UNJUDGED = "so that column was not judged by the fit."
#: How the note of a reading ends that a heading states, and that of one that no heading does.
SAID = "says."
CHECK = "Check that the report says so."
#: The note of a number that is worked out from the printed numbers of its row, and not from those before rounding.
BY_HAND = "Others follow from the numbers printed beside them, to the decimals that these show."

VALUES = ("coefficient", "effects")
#: The statistics that depend on which terms are in the model, also where the runs keep the terms uncorrelated.
OF_THE_ERROR = ("std_error", "t_value", "p_value")
CALLED = {
    "coefficient": "coefficient",
    "effects": "effect",
    "std_error": "standard error",
    "t_value": "t ratio",
    "p_value": "p-value",
}


def is_wrong(note: str) -> bool:
    """Whether a note calls its number an error, and not only another one than the fits here give."""
    return note == AT_ODDS or note.endswith((MIXED, MISPRINT))


def is_open(note: str) -> bool:
    """Whether a note leaves a number open: no reading gives it, and nothing shows that it is wrong."""
    return note == ANOTHER or note.endswith(UNJUDGED)


def is_stated(note: str) -> bool:
    """Whether a number needs no assumption: a heading states its reading, or its row gives it."""
    return note in ("", BY_HAND) or note.endswith(SAID)


# --------------------------------------------------------------------------- what a column holds
@dataclass(frozen=True)
class Column:
    """What a column of a table of effects prints, by its heading; and why it is not judged, if it is not."""

    key: str  # coefficient, effects, std_error, t_value, p_value; or freedom or variance, which are not compared
    heading: str = ""
    unjudged: str = ""

    def says(self, pattern: str) -> bool:
        """Whether the heading holds a word."""
        return re.search(pattern, self.heading, re.IGNORECASE) is not None


_KINDS = (  # the first that fits; an estimate is a coefficient unless the heading says effect
    ("freedom", r"^(?:(?:residual|error)\s+)?(?:d\.?\s?f\.?|degrees\s+of\s+freedom)$"),
    ("p_value", r"\bp\b|\bprob|\bpr\b|^sig(?:nificance)?\b"),
    ("variance", r"sums?\s+of\s+squares|mean\s+squares?|^(?:(?:adj|seq)\.?\s+)?[sm]\.?s\.?$|^f\b"),
    ("std_error", r"standard\s+error|std\.?\s*err|\bs\.?e\.?(?:\s|$)"),
    ("t_value", r"\bt\b|standardi[sz]ed\s+effect"),
    ("coefficient", r"\bcoef|^b$"),
    ("effects", r"effect"),
    ("coefficient", r"estimate"),
)
_LIMIT = re.compile(r"\b(?:lower|upper|limits?|intervals?|ci|confidence)\b|\d\s*%")

# The words of a heading that name a reading which these rules compute.
ONE_SIDED = r"\b(?:one|1)[-\s](?:side|tail)"
TWO_SIDED = r"\b(?:two|2)[-\s](?:side|tail)"
SIZES = r"\babs|magnitude|\bsize"
NATURAL = r"natural|actual|uncoded|\bper\s+unit\b"
FROM_ZERO = r"\b0\s*(?:to|and|/|-)\s*1\b"
FAMILY = {"Bonferroni": r"bonferroni", "Sidak": r"[sš]id[aá]k", "Holm": r"\bholm"}
ADJUSTED = r"adjusted|corrected|family|simultaneous"
#: And those that name what they do not compute; in ``_OTHER`` the ones that they do for another kind of number.
_UNKNOWN = (
    r"robust|\bhc\d|%|percent|contribution|variation|\brank|\bper\b(?!\s+unit)|permut|simulat|bootstrap|pseudo"
    r"|\bfdr\b|false\s+discovery|benjamini|\bbh\b"
)
_OTHER = {"p_value": "", "effects": rf"|{ADJUSTED}|{NATURAL}"}


def without_name(heading: str, name: str) -> str:
    """Return a heading without the name of a response, or its units, where that stands in it as a word.

    A name that is also what a statistic is called, as t, p or SE, is the statistic's where the heading starts with it.
    """
    a_statistic = any(re.fullmatch(pattern, name.lower()) for _, pattern in _KINDS)

    def kept(found: re.Match[str]) -> str:
        return found.group() if a_statistic and not heading[: found.start()].strip() else " "

    return re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", kept, heading, flags=re.IGNORECASE)


def column_of(heading: str, named: Iterable[str] = (), beside: str = "") -> Column | None:
    """Return what a column prints, by its heading; None when it is none of the statistics known here.

    A limit of an interval and a standardized coefficient are others. ``named`` holds the words the heading takes from
    the table, the response and its units, and ``beside`` the table's caption and footnote.
    """
    for name in sorted(filter(None, named), key=len, reverse=True):
        heading = without_name(heading, name)
    said = heading.lower().strip()
    low, high = (re.search(rf"\b{end}\b", said) for end in ("low", "high"))
    if _LIMIT.search(said) or bool(low) != bool(high):
        return None
    if re.search(r"standardi[sz]ed\s+(?:regression\s+)?(?:coef|estimate|beta)", said):
        return None
    key = next((key for key, pattern in _KINDS if re.search(pattern, said)), None)
    if not key:
        return None
    column = Column(key, " ".join(heading.split()))
    if key not in CALLED:
        return column
    if unknown := re.search(rf"(?:{_UNKNOWN}{_OTHER.get(key, rf'|{ADJUSTED}')})\w*", said):
        words = f"The heading '{column.heading}' says '{unknown.group()}': these rules do not compute that, {UNJUDGED}"
        return replace(column, unjudged=words)
    return column if _states(column) else replace(column, unjudged=_cautioned(key, beside))


def _states(column: Column) -> bool:
    """Whether a heading names a reading, so that what the caption says of the numbers adds nothing."""
    words = [ONE_SIDED, ADJUSTED, *FAMILY.values()] if column.key == "p_value" else [SIZES]
    return any(column.says(word) for word in (NATURAL, FROM_ZERO, *words))


#: What a caption or a footnote calls each statistic, the words of it that give the numbers another meaning, and those
#: that do so after "from", "by" or "in". A word counts only beside the statistic's name: "yield corrected for
#: moisture" and "adjusted R2" say nothing of a p-value.
_TESTS = (
    r"permut\w+|randomi[sz]ation|bootstrap\w*|simulat\w+|one[-\s](?:sided|tailed)|normal|bonferroni|holm|[sš]id[aá]k"
    r"|benjamini\S*|fdr|false\s+discovery"
)
_ERRORS = r"robust|hc\d|sandwich|pseudo|bootstrap\w*"
_UNITS = r"(?:natural|actual|uncoded)"
_PHRASES = {
    "p_value": (r"p[-\s]?values?", rf"adjusted|corrected|{_TESTS}", _TESTS),
    "std_error": (r"(?:standard|std\.?)\s+err(?:ors?|\.)?|ses?", rf"adjusted|corrected|{_ERRORS}", _ERRORS),
    "t_value": (r"t[-\s](?:ratio|value|statistic)s?", rf"absolute|{_ERRORS}", _ERRORS),
    "coefficient": (r"coefficients?|estimates?", rf"absolute|adjusted|corrected|{_UNITS}", rf"{_UNITS}\s+units?"),
    "effects": (r"effects?", rf"absolute|adjusted|corrected|{_UNITS}", rf"{_UNITS}\s+units?"),
}


def _cautioned(key: str, beside: str) -> str:
    """Return why the words beside a table keep a column from being judged: they tie a caution to its statistic."""
    name, words, after = _PHRASES[key]
    is_ = r"(?:(?:are|were|is|was|(?:have|has)\s+been)\s+)?"
    ties = (
        rf"\b(?:{words})\)?(?:\s+\(?(?:hc\d|\w+-sided)\)?)?[-\s]+(?:{name})\b",
        rf"\b(?:{name})[\s,(]+{is_}(?:all\s+)?(?:{words})\b",
        rf"\b(?:{name})\s+{is_}(?:\w+ed\s+|taken\s+)?(?:from|by|of|with|in|using)\s+(?:an?\s+|the\s+)?(?:{after})\b",
    )
    found = min(filter(None, (re.search(tie, beside, re.IGNORECASE) for tie in ties)), key=re.Match.start, default=None)
    if not found:
        return ""
    clause = re.split(r"(?<=[\w)])[.;](?:\s|$)|\n", beside[found.start() :])[0][:120].strip()
    return f"The table's caption or footnote says '{clause}', {UNJUDGED}"


def columns_of(headings: Sequence[str], named: Iterable[str] = (), beside: str = "") -> list[Column | None]:
    """Return what each column of a table prints: a t ratio follows from its standard error, and a p-value from both."""
    named = list(named)
    found = [column_of(heading, named, beside) for heading in headings]
    kinds = {column.key for column in found if column}
    # Any table can have a column headed "Value": beside a standard error, a t ratio or a p-value it is an estimate.
    if kinds & {*OF_THE_ERROR} and not kinds & {*VALUES, "variance"}:
        found = [
            Column("coefficient", heading.strip()) if heading.strip().lower() == "value" else column
            for heading, column in zip(headings, found, strict=True)
        ]
    for at, key in enumerate(OF_THE_ERROR[:2]):
        cause = [column for column in found if column and column.key == key]
        if cause and all(column.unjudged for column in cause):
            for place, column in enumerate(found):
                if column and column.key in OF_THE_ERROR[at + 1 :] and not column.unjudged:
                    words = f"The {CALLED[column.key]}s follow from the {CALLED[key]}s, {UNJUDGED}"
                    found[place] = replace(column, unjudged=words)
    return found


# --------------------------------------------------------------------------- a printed number, and its rounding
@dataclass
class Printed:
    """A number of a document's table of effects that the rules can place, by the term of its row and its column."""

    line: str
    row: str  # what the row calls the term
    term: str
    column: Column
    cell: str
    place: int = 0  # its row in the table
    freedom: float | None = None  # the residual degrees of freedom its row gives
    tests: int = 0  # how many rows of its column print something: "<0.001" is a p-value too
    smaller: int = 0  # and how many of these only a bound that their number is below

    @property
    def key(self) -> str:
        """What its column holds."""
        return self.column.key


#: A number as a document prints it. Neither part of a power is one: 10^-3 is not 10, and not -3. A star or a dagger
#: raised after a number is a mark on it, as in 0.03^*.
NUMBER = re.compile(r"(?<![\w.^])(?<!\^[-+−])[-+−]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\w|\^(?![*†‡])|\.\d)")  # noqa: RUF001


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
    """Whether a number is the one a cell prints, to the decimals the cell shows: 9.6 is printed as 10, not as 10.0."""
    return abs(given - number(cell)) <= half_unit(cell)


def _cut(given: float, cell: str) -> float:
    """Return a number with the decimals a cell does not show cut off."""
    unit = 2 * half_unit(cell) / 1.0000002
    return math.trunc(given / unit) * unit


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


Row = Mapping[str, float]  # a term's coefficient, standard error, t ratio and p-value


@dataclass(frozen=True)
class Table:
    """One table of a report beside one fit: what it prints, what the fit gives for each number, and what is known."""

    numbers: list[Printed]
    given: dict[int, float]  # the fit's number, for each printed one that the fit has
    ratios: dict[str, float]  # the fit's t ratio of each term
    other_units: dict[str, dict[str, Row]] = field(default_factory=dict)  # the fit in other codings, by their names
    labels: frozenset[str] = frozenset()  # the factors that are two labels
    freedom: int | None = None  # the residual degrees of freedom of the fit
    headings: Mapping[str, str] = field(default_factory=dict)  # what the report calls each factor

    def columns(self) -> list[list[int]]:
        """Return the places of the numbers of each column that the fit has a number for, coefficients first."""
        found: dict[Column, list[int]] = {}
        for at in self.given:
            found.setdefault(self.numbers[at].column, []).append(at)
        return sorted(found.values(), key=lambda places: [*CALLED].index(self.numbers[places[0]].key))

    def heading(self, pattern: str = "", keys: Sequence[str] = VALUES) -> str:
        """Return the first heading of a kind that holds a word, or that is there at all."""
        return next((p.column.heading for p in self.numbers if p.key in keys and p.column.says(pattern)), "")

    def called(self, at: int) -> str:
        """Return what the report calls a number: "the p-value of Temp"."""
        return f"{CALLED[self.numbers[at].key]} of {self.numbers[at].row}"


@dataclass(frozen=True)
class Reading:
    """One way to read a whole column: the numbers it gives for a cell, from the fit's, and how to say what they are."""

    gives: Callable[[int], tuple[float, ...]]
    what: str = ""  # what each number then is or has; none for the fit's own
    whole: str = ""  # the sentence for a reading that is not of each number
    stated: str = ""  # the heading that says so
    mixes: bool = False  # whether a single number can be so by mistake


#: The readings that multiply the fit's numbers: by how much for a factor and for a square.
TWICE = ("is twice the fit's", 2.0, 2.0)
TWICE_FACTORS = ("is twice the fit's, but for a square", 2.0, 1.0)
HALF = ("is half the fit's", 0.5, 1.0)
#: The tools give the coefficient of a square as its effect. No source settles which of the two is meant.
SQUARES = ("is twice the fit's for a square", 1.0, 2.0)
CODINGS = {
    "natural": ("is the fit's in the units of the table", NATURAL),
    "from 0 to 1": ("is the fit's with every factor coded from 0 to 1", FROM_ZERO),
}
CUT = "is the fit's cut off at its last decimal, and not rounded"
STANDS = "is the fit's as it stands"
OTHER_LABELS = "is the fit's as when two labels are coded another way"


@dataclass(frozen=True)
class _Cells:
    """One column of a table, and the numbers that its row gives for a cell beside the fit's own."""

    table: Table
    places: list[int]
    by_hand: dict[int, tuple[float, ...]]

    @property
    def column(self) -> Column:
        return self.table.numbers[self.places[0]].column

    def reading(self, turn: Callable[[int, float], tuple[float, ...]], what: str = "", **more: str | bool) -> Reading:
        """Return the reading that makes these numbers of the fit's.

        What a row gives is of its printed numbers, which are in that reading already; but a p-value is of the t ratio.
        """
        of_p = self.column.key == "p_value"

        def gives(at: int) -> tuple[float, ...]:
            hand, turned = self.by_hand.get(at, ()), turn(at, self.table.given[at])
            if of_p:  # the first is of the printed t ratio
                return (*turned, *(v for h in (hand[:1] if what else hand) for v in turn(at, h)))
            return (*turned, *(h for h in hand if any(h * v >= 0 for v in turned)))

        return Reading(gives, what, **more)  # type: ignore[arg-type]

    def fixed(self, values: Mapping[int, float], what: str, **more: str | bool) -> Reading:
        """Return the reading that gives one number for each cell, and a p-value by no other way than the fit's."""
        hand = {} if self.column.key == "p_value" else self.by_hand
        return Reading(lambda at: (values[at], *hand.get(at, ())), what, **more)  # type: ignore[arg-type]

    def scaled(self, way: tuple[str, float, float], stated: str = "") -> Reading:
        what, factor, square = way
        terms = self.table.numbers
        return self.reading(
            lambda at, v: (v * (square if terms[at].term.startswith("I(") else factor),),
            what,
            stated=stated,
            mixes=True,
        )

    def coded(self, way: str, stated: str = "") -> list[Reading]:
        """Return the reading of a fit with its factors in other units, where the fit has it."""
        rows, numbers = self.table.other_units.get(way, {}), self.table.numbers
        if self.column.key == "effects" or not all(numbers[at].term in rows for at in self.places):
            return []
        values = {at: rows[numbers[at].term][self.column.key] for at in self.places}
        return [self.fixed(values, CODINGS[way][0], stated=stated)]

    def sizes(self, stated: str = "") -> Reading:
        return self.reading(lambda _, v: (abs(v),), "is the fit's without its minus sign", stated=stated)

    def signs(self) -> list[Reading]:
        """Return the readings in which the signs run another way: of every term, or of those that hold some factors."""
        numbers, headings = self.table.numbers, self.table.headings
        held = {at: names_of(numbers[at].term) for at in self.places}
        names = sorted({name for each in held.values() for name in each} - self.table.labels)
        found = [self.reading(lambda _, v: (-v,), "has the opposite sign of the fit's", mixes=True)]
        for group in (group for size in range(1, len(names) + 1) for group in combinations(names[:6], size)):
            signs = {at: math.prod(-1.0 for name in each if name in group) for at, each in held.items()}
            turned = [numbers[at].row for at in self.places if signs[at] < 0]
            if not turned:
                continue
            called = [headings.get(name, name) for name in group]
            way, are = ("signs", "are") if len(turned) > 1 else ("sign", "is")
            held_by_it = sum(group[0] in each for each in held.values())
            whose, high = _and(turned), f"the high level of {_and(called)}"
            if len(group) == 1 and len(turned) == held_by_it:  # it has no square, whose sign stays
                whose, high = f"{called[0]}'s term{'s' if held_by_it > 1 else ''}", "its high level"
            whole = f"The {way} of {whose} {are} opposite to the fit's, as when -1 is {high}."
            found.append(self.reading(_signed(signs), whole=whole))
        return found

    def labelled(self, sizes: tuple[float, ...]) -> list[Reading]:
        """Return the readings in which a report codes two labels in its own way: they have no order."""
        numbers = self.table.numbers
        named = sorted({name for at in self.places for name in names_of(numbers[at].term)} & self.table.labels)[:3]
        ways = [dict(zip(named, each, strict=True)) for each in product(sizes, repeat=len(named)) if named]

        def reading(by: dict[str, float]) -> Reading:
            return self.reading(
                lambda at, v: (v * math.prod(by.get(name, 1.0) for name in names_of(numbers[at].term)),), OTHER_LABELS
            )

        return [reading(by) for by in ways]

    def one_sided(self, stated: str = "") -> Reading:
        """Return the reading of a test of one side: the half on the side that was expected, or 1 less that half."""
        given, numbers = self.table.given, self.table.numbers
        other = any(not rounds_to(given[at] / 2, numbers[at].cell) for at in self.places)
        what = "is half the fit's, " + ("or 1 less that half, " if other else "") + "as in a one-sided test"
        return self.reading(lambda _, v: (v / 2, 1 - v / 2), what, stated=stated, mixes=True)

    def normal(self, stated: str = "") -> Reading:
        """Return the reading in which the error is known, and not estimated from the runs."""
        numbers, ratios = self.table.numbers, self.table.ratios
        values = {at: float(2 * stats.norm.sf(abs(ratios[numbers[at].term]))) for at in self.places}
        return self.fixed(values, "is what the normal distribution gives for the fit's t ratio", stated=stated)

    def for_several(self, stated: str = "") -> dict[str, Reading]:
        """Return the readings of p-values that are adjusted for as many tests as the column holds."""
        given = self.table.given
        one = self.table.numbers[self.places[0]]
        count = max(len(self.places), one.tests)
        left = count - one.smaller  # a p-value printed as "<0.001" is one of the tests, and among the smallest
        ranked = sorted(self.places, key=lambda at: given[at])
        steps = np.minimum(1, [given[at] * (left - rank) for rank, at in enumerate(ranked)])
        holm = dict(zip(ranked, np.maximum.accumulate(steps).tolist(), strict=True))
        why = ": an adjustment for several tests" if stated else ""
        times = f"is {count} times the fit's, none above 1"
        falling = f"is the fit's times the number of tests that remain, from {left} for the smallest one printed"
        return {
            "Bonferroni": self.reading(lambda _, v: (min(1.0, count * v),), times + why, stated=stated),
            "Sidak": self.reading(
                lambda _, v: (1 - (1 - v) ** count,),
                f"is 1 less the power {count} of (1 less the fit's)",
                stated=stated,
            ),
            "Holm": self.fixed(holm, f"{falling}, and never less than the one before{why}", stated=stated),
        }


def _signed(signs: Mapping[int, float]) -> Callable[[int, float], tuple[float, ...]]:
    return lambda at, v: (signs[at] * v,)


def _and(words: Sequence[str]) -> str:
    """Return a list in words."""
    return " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def _expected(cells: _Cells) -> list[Reading]:
    """Return the readings that a column's own heading states, or that of the coefficients beside it: any will do."""
    table, column, key = cells.table, cells.column, cells.column.key
    own = column.heading
    if stated := _of_tests(cells) if key == "p_value" else []:
        return stated
    for way, (_, pattern) in CODINGS.items():
        if column.says(pattern):
            return cells.coded(way, own)
    found = [cells.reading(lambda _, v: (v,))]
    if key == "std_error":
        effect = "" if column.says(r"\bcoef") else table.heading(keys=("effects",))
        found += [cells.scaled(way, effect) for way in (TWICE, TWICE_FACTORS) if effect]
    elif key != "p_value":
        ways = {
            "t_value": (),
            "effects": ((HALF, r"\bhalf\b"), (SQUARES, "effect")),
            "coefficient": ((TWICE, "effect"), (TWICE_FACTORS, "effect")),
        }[key]
        found += [cells.scaled(way, own) for way, word in ways if column.says(word)]
        found += [cells.sizes(own)] if column.says(SIZES) else []
    units = {way: table.heading(pattern, ("coefficient",)) for way, (_, pattern) in CODINGS.items()}
    return found + [
        each for way, said in units.items() if said and key in OF_THE_ERROR for each in cells.coded(way, said)
    ]


def _of_tests(cells: _Cells) -> list[Reading]:
    """Return the readings that the heading of a column of p-values states: a method that has no name is any of them."""
    column, own = cells.column, cells.column.heading
    if column.says(ONE_SIDED):
        return [cells.one_sided(own)]
    if column.says("normal"):
        return [cells.normal(own)]
    ways = cells.for_several(own)
    named = [ways[name] for name, pattern in FAMILY.items() if column.says(pattern)]
    return named or (list(ways.values()) if column.says(ADJUSTED) else [])


def _others(cells: _Cells) -> list[Reading]:
    """Return the readings of a column that no heading states, the simplest first."""
    column, key = cells.column, cells.column.key
    # A table with a column of each says which is which.
    both = {*VALUES} <= {printed.key for printed in cells.table.numbers}
    found: list[Reading] = []
    if key == "p_value":
        found += [] if column.says(TWO_SIDED) else [cells.one_sided()]
        found += [cells.normal(), *cells.for_several().values()]
    elif key == "std_error":
        found += [] if both else [cells.scaled(TWICE), cells.scaled(TWICE_FACTORS)]
        found += cells.labelled((2.0,))
    else:
        if key in VALUES and not both:
            found += [cells.scaled(way) for way in ((TWICE, TWICE_FACTORS) if key == "coefficient" else (HALF,))]
        found += cells.signs()
        found += cells.labelled((1.0, -1.0) if key == "t_value" else (1.0, -1.0, 2.0, -2.0))
        found.append(cells.sizes())
    for way in CODINGS:
        found += cells.coded(way)
    numbers = cells.table.numbers
    given = cells.table.given
    return [*found, cells.fixed({at: _cut(given[at], numbers[at].cell) for at in cells.places}, CUT)]


# --------------------------------------------------------------------------- the notes of a table
def judge(table: Table) -> dict[int, str]:
    """Return a note for each number of a table that the fit has: "" where they are the same, or why they are not.

    :func:`is_wrong` says whether a note calls its number an error, :func:`is_open` whether it leaves the number open,
    and :func:`is_stated` whether it needs no assumption. The other notes name a reading that the review assumes.
    """
    notes: dict[int, str] = {}
    for places in table.columns():
        notes |= _of_column(table, places, notes)
    for places in table.columns():
        notes |= _mixed(_Cells(table, places, {}), notes)
    notes |= {at: _misprint(table, notes, at) for at in notes if notes[at] == ANOTHER and _misprinted(table, notes, at)}
    return notes | {at: AT_ODDS for at in _at_odds(table, notes) if not notes[at].endswith(MIXED)}


def _gives(table: Table, reading: Reading, at: int) -> bool:
    return any(rounds_to(value, table.numbers[at].cell) for value in reading.gives(at))


def _tells(printed: Printed) -> bool:
    """Whether a number that agrees says anything: a p-value printed as 0.000 or 1.000 agrees with most fits."""
    return printed.key != "p_value" or not (number(printed.cell) == 0 or number(printed.cell) == 1)


def _of_column(table: Table, places: list[int], notes: Mapping[int, str]) -> dict[int, str]:
    """Return the notes of one column: by the reading its heading states, else by another that gives all of it."""
    column = table.numbers[places[0]].column
    plain = {at for at in places if rounds_to(table.given[at], table.numbers[at].cell)}
    if column.unjudged and not (column.key in VALUES and len(plain) == len(places)):
        return dict.fromkeys(places, column.unjudged)
    # What a row gives for a cell, from numbers that need no assumption, and from any that a reading gives.
    sure, any_ = (
        _Cells(table, places, {at: _by_hand(table, kept, at) for at in places})
        for kept in (
            {at for at, note in notes.items() if is_stated(note)},
            {at for at, note in notes.items() if not is_open(note)},
        )
    )
    if column.key == "p_value":  # the p-value of a printed t ratio is that, whatever reading gives the t ratio
        sure = any_
    expected = _expected(sure)
    if not expected:  # the heading names a coding that the fit has no numbers in
        return dict.fromkeys(places, f"The fit has no numbers for the heading '{column.heading}', {UNJUDGED}")

    def given_by(reading: Reading) -> list[int]:
        return [at for at in places if _gives(table, reading, at)]

    chosen = next((reading for reading in expected if len(given_by(reading)) == len(places)), None)
    if chosen is None and expected[0].stated and len(plain) == len(places):
        words = (
            f"{_each(table, places, places, STANDS)}, and not as the heading '{column.heading}' {SAID} Check which one "
        )
        return dict.fromkeys(places, words + "the report means.")
    chosen = chosen or next((reading for reading in _others(any_) if len(given_by(reading)) == len(places)), None)
    chosen = chosen or max(expected, key=lambda reading: sum(_tells(table.numbers[at]) for at in given_by(reading)))
    held = given_by(chosen)
    if len(held) < len(places) and not _comparable(table.numbers[places[0]]):
        held = []  # the heading names no method, and none that these rules know gives the column
    by_it = [
        at
        for at in held
        if (chosen.what or chosen.whole) and (expected[0].stated or not _gives(table, expected[0], at))
    ]
    found = dict.fromkeys(places, ANOTHER) | dict.fromkeys(held, BY_HAND)
    found |= dict.fromkeys(by_it, _note(table, chosen, by_it, places)) if by_it else {}
    return found | dict.fromkeys(plain & {*held}, "")


def _each(table: Table, some: list[int], places: list[int], what: str) -> str:
    """Say what some numbers of a column are: "2 of the 3 coefficients are twice the fit's", or "Each of the 3 ..."."""
    if len(some) == 1:
        return f"The {table.called(some[0])} {what}"
    one = table.numbers[some[0]]
    held = max(one.tests, len(places))
    if len(some) == held:
        return f"Each of the {held} {CALLED[one.key]}s {what}"
    return f"{len(some)} of the {held} {CALLED[one.key]}s {_plural(what)}"


def _plural(what: str) -> str:
    """Return what each number is or has, of several: "is twice the fit's" is "are twice the fit's"."""
    return re.sub("^is ", "are ", re.sub("^has ", "have ", what))


def _note(table: Table, reading: Reading, by_it: list[int], places: list[int]) -> str:
    """Return the sentence for the numbers that only a reading gives, of the ones that a column holds."""
    if reading.stated:
        return f"{_each(table, by_it, places, reading.what)}, as the heading '{reading.stated}' {SAID}"
    numbers, one = table.numbers, table.numbers[by_it[0]]
    others = (max(one.tests, len(places)) if one.key == "p_value" else len(places)) - len(by_it)
    if reading.whole or not others:
        return f"{reading.whole or _each(table, by_it, places, reading.what) + '.'} {CHECK}"
    rows = _and([numbers[at].row for at in by_it]) if len(by_it) <= 3 else f"{len(by_it)} rows"
    many = len(by_it) > 1
    small = one.key == "p_value" and all(
        number(numbers[at].cell) <= 2 * half_unit(numbers[at].cell) for at in places if at not in by_it
    )
    which, each = ("s", "each") if many else ("", "it")
    rest = "too small to say" if small else "the same either way"
    said = f"Only the {CALLED[one.key]}{which} of {rows} can tell: {each} {reading.what}"
    return f"{said}; the other{'s are' if others > 1 else ' is'} {rest}. {CHECK}"


# --------------------------------------------------------------------------- what a row says of its own numbers
def _row_of(table: Table, at: int) -> dict[str, list[int]]:
    """Return the numbers of a row by what they are: a table can have two columns of one kind."""
    row: dict[str, list[int]] = {}
    for place, printed in enumerate(table.numbers):
        if printed.place == table.numbers[at].place:
            row.setdefault(printed.key, []).append(place)
    return row


def _by_hand(table: Table, kept: set[int], at: int) -> tuple[float, ...]:
    """Return what the numbers printed in a row give for another of its cells: those of them that are ``kept``.

    So a report's t ratio can be that of its rounded coefficient and error, and its coefficient half the rounded effect.
    """
    numbers, printed, row = table.numbers, table.numbers[at], _row_of(table, at)
    held = {key: [n for n in places if n in kept] for key, places in row.items()}

    def value(n: int) -> float:
        return number(numbers[n].cell)

    if printed.key in VALUES:
        other, by = ("effects", 0.5) if printed.key == "coefficient" else ("coefficient", 2.0)
        by = 1.0 if printed.term.startswith("I(") else by
        return tuple(
            value(n) * by for n in row.get(other, []) if n in table.given and rounds_to(table.given[n], numbers[n].cell)
        )
    if printed.key == "std_error":
        return ()
    # An effect stands over its own error, which is twice the coefficient's, or over the coefficient's.
    ratios = [
        value(c) / value(s) * by
        for key in VALUES
        for c in held.get(key, [])
        for s in held.get("std_error", [])
        for by in ((1.0, 0.5) if key == "effects" else (1.0,))
        if value(s) and (by == 1.0) == (key == "coefficient" or not rounds_to(table.given[s], numbers[s].cell))
    ]
    if printed.key == "t_value":
        return tuple(ratios)
    ratios = [*(value(n) for n in held.get("t_value", [])), *ratios]
    return tuple(float(2 * stats.t.sf(abs(t), table.freedom)) for t in ratios) if table.freedom else ()


# --------------------------------------------------------------------------- which numbers are errors
def _of_several(printed: Printed) -> bool:
    """Whether the heading of a p-value says that it is adjusted for several tests."""
    words = "|".join([ADJUSTED, *FAMILY.values()])
    return printed.key == "p_value" and printed.column.says(words)


def _comparable(printed: Printed) -> bool:
    """Whether a number that no reading gives can be called wrong: not where its heading leaves the method open."""
    return not _of_several(printed) or any(printed.column.says(pattern) for pattern in FAMILY.values())


def _accusable(table: Table, notes: Mapping[int, str], at: int) -> bool:
    """Whether the other numbers of its column can say that a number is an error.

    A term that is part of another one in the table, as A is of A x B, has other numbers when the factors are coded in
    another way: it is judged only where the coefficient or the error of one agrees.
    """
    printed = table.numbers[at]
    return _comparable(printed) and (not _is_part(table, printed.term) or _coded_alike(table, notes))


def _mixed(cells: _Cells, notes: Mapping[int, str]) -> dict[int, str]:
    """Return the notes of the numbers that one other reading gives, in a column whose other numbers are right."""
    table, places = cells.table, cells.places
    odd = [at for at in places if notes[at] == ANOTHER]
    right = [at for at in places if not is_open(notes[at])]
    if not odd or not any(_tells(table.numbers[at]) for at in right):
        return {}
    out = _Cells(table, odd, {})
    stands = out.reading(lambda _, v: (v,), STANDS, mixes=True)
    ways = [reading for reading in (stands, *_expected(out), *_others(out)) if reading.mixes]
    found = next((way for way in ways if all(_gives(table, way, at) for at in odd)), None)
    if found is None:
        return {}
    first = f"{len(odd)} of the {len(places)} {CALLED[cells.column.key]}s {_plural(found.what)}"
    first = first if len(odd) > 1 else f"The {table.called(odd[0])} {found.what}"
    rest = "the other is" if len(right) == 1 else f"the other {len(right)} are"
    ours = "as the heading says" if any(notes[at].endswith(SAID) for at in right) else "the fit's"
    return dict.fromkeys(odd, f"{first}; {rest} {ours}: {MIXED}")


def _misprinted(table: Table, notes: Mapping[int, str], at: int) -> bool:
    """Whether the other numbers of a table say that the fit is the one it prints, so that this number is an error.

    A coefficient is judged by the other coefficients, and a standard error, t ratio or p-value by the others of these,
    since the coefficients of a balanced design are the same in every model. More than half of them must agree, and at
    least half of the same column: two at least of p-values that are adjusted for several tests, by a count that the
    table may not show.
    """
    printed = table.numbers[at]
    if not _accusable(table, notes, at):
        return False
    row = {key for key, places in _row_of(table, at).items() if any(is_stated(notes.get(n, ANOTHER)) for n in places)}
    if printed.key == "p_value" and row & {*VALUES} and row >= {"std_error", "t_value"} and not _of_several(printed):
        return True  # the one number of its row that is not the fit's
    family = OF_THE_ERROR if printed.key in OF_THE_ERROR else VALUES
    others = [
        (table.numbers[place].column, is_stated(notes[place]))
        for place in table.given
        if place != at and table.numbers[place].key in family and not notes[place].endswith(UNJUDGED)
        if not is_stated(notes[place]) or _tells(table.numbers[place])
    ]
    column = [agrees for its, agrees in others if its == printed.column]
    if _of_several(printed) and sum(column) <= 1:
        return False
    return 2 * sum(agrees for _, agrees in others) > len(others) and 2 * sum(column) >= len(column)


def _misprint(table: Table, notes: Mapping[int, str], at: int) -> str:
    """Return the note of a misprinted number, with what the fit gives beside it: most of the others of its kind.

    Else most of a kind that depends on the same model, or else the numbers of its row.
    """
    key = table.numbers[at].key

    def most(kind: str) -> bool:
        gives = [notes[n] != BY_HAND and is_stated(notes[n]) for n in table.given if table.numbers[n].key == kind]
        return 2 * sum(gives) > len(gives) - (kind == key)  # but for the number itself, which it does not give

    if most(key):
        return f"The fit that gives most of the other {CALLED[key]}s of this table {MISPRINT}"
    kinds = [f"{CALLED[kind]}s" for kind in (OF_THE_ERROR if key in OF_THE_ERROR else VALUES) if most(kind)]
    if kinds:
        return f"The fit that gives most of the {_and(kinds)} of this table {MISPRINT}"
    row = [CALLED[kind] for kind, places in _row_of(table, at).items() if any(notes.get(n) == "" for n in places)]
    return f"The fit that gives the {_and(row)} of this row {MISPRINT}" if row else f"The fit {MISPRINT}"


def _is_part(table: Table, term: str) -> bool:
    """Whether another term of the table holds every factor of this one, and more."""
    mine = names_of(term)
    return any(
        len(names_of(other)) > len(mine) and set(mine) <= set(names_of(other))
        for other in {printed.term for printed in table.numbers}
    )


def _coded_alike(table: Table, notes: Mapping[int, str]) -> bool:
    """Whether the coefficient or the standard error of a term that is part of another one is the fit's.

    Labels that the report codes in its own way say that it is not: the other terms are then of one label.
    """
    return any(
        not is_open(notes[at]) and OTHER_LABELS not in notes[at] and _is_part(table, table.numbers[at].term)
        for at in table.given
        if table.numbers[at].key in (*VALUES, "std_error")
    )


def _at_odds(table: Table, notes: dict[int, str]) -> list[int]:
    """Return the numbers whose row does not agree with itself.

    A coefficient over its standard error is its t ratio in every model, and an effect over its own error, or over that
    of its coefficient. A p-value follows from the t ratio and the degrees of freedom. Where the coefficients and their
    errors are the fit's, so are the t ratios, and then the p-values. Else a row disagrees only where the rounding of
    its cells cannot explain it, and the numbers that are not plainly the fit's are the wrong ones; not those cut off at
    their last decimal, which rounding misses.
    """
    wrong: list[int] = []

    def settled(at: int) -> bool:
        """Whether a number is the fit's, and so is every other of its column that is not an error."""
        mine = [notes[n] for n in table.given if table.numbers[n].column == table.numbers[at].column]
        return is_stated(notes[at]) and all(is_stated(note) or is_wrong(note) for note in mine)

    for first in {table.numbers[at].place: at for at in table.given}.values():
        row = {
            key: [n for n in found if n in notes and _comparable(table.numbers[n])]
            for key, found in _row_of(table, first).items()
        }
        values = [n for key in VALUES for n in row.get(key, []) if not notes[n].endswith(UNJUDGED)]
        errors, ratios, chances = (row.get(key, []) for key in OF_THE_ERROR)
        chances = [n for n in chances if not _of_several(table.numbers[n])]
        if any(notes[n].endswith(UNJUDGED) for n in (*errors, *ratios, *chances)):
            chances = []  # the t ratio, or its error, is not that of the t distribution
        failed: list[int] = []
        if (
            values
            and errors
            and ratios
            and not any(_is_the_ratio(table, notes, *n) for n in product(values, errors, ratios))
        ):
            failed = _to_blame(table, values, errors, ratios) or [*values, *errors, *ratios]
        elif values and ratios and not any(_same_sign(table, *each) for each in product(values, ratios)):
            failed = [*values, *ratios]
        elif values and errors and all(any(settled(n) for n in each) for each in (values, errors)):
            failed = [n for n in ratios if is_open(notes[n])]
        if ratios and chances and any(settled(n) for n in ratios):
            failed += [n for n in chances if is_open(notes[n])]
        elif ratios and chances and not any(_follows(table, *each) for each in product(ratios, chances)):
            failed += [n for n in chances if is_open(notes[n])] or [n for n in ratios if is_open(notes[n])]
        # The wrong ones are those that no reading gives, else those that only an assumed one does.
        ours = [n for n in failed if not rounds_to(table.given[n], table.numbers[n].cell) and CUT not in notes[n]]
        grades = ([n for n in ours if fails(notes[n])] for fails in (is_open, lambda note: not is_stated(note)))
        wrong += next(filter(None, grades), [])
    return wrong


def _to_blame(table: Table, values: list[int], errors: list[int], ratios: list[int]) -> list[int]:
    """Return the coefficients that are out of line with a row which the fit's own coefficient agrees with."""
    return [
        n
        for n in values
        if not rounds_to(table.given[n], table.numbers[n].cell)
        and any(
            _over(abs(table.given[n]), abs(table.given[n]), table, *pair, (1.0,)) for pair in product(errors, ratios)
        )
    ]


def _same_sign(table: Table, value: int, ratio: int) -> bool:
    """Whether a coefficient and its t ratio have one sign, where the report prints signs in both columns."""
    mine, its = (number(table.numbers[at].cell) for at in (value, ratio))
    if mine * its >= 0:
        return True
    column = table.numbers[ratio if its > 0 else value].column
    signed = any(number(p.cell) < 0 for p in table.numbers if p.column == column)
    return not signed and (column.key == "t_value" or column.says(SIZES))


def _is_the_ratio(table: Table, notes: Mapping[int, str], value: int, error: int, ratio: int) -> bool:
    """Whether a coefficient over its standard error can be the t ratio, before the three were rounded."""
    doubled = table.numbers[value].key == "effects" or TWICE[0] in notes[value]
    low, high = _between(table.numbers[value].cell)
    return _same_sign(table, value, ratio) and _over(low, high, table, error, ratio, (1.0, 0.5) if doubled else (1.0,))


def _over(low: float, high: float, table: Table, error: int, ratio: int, scales: tuple[float, ...]) -> bool:
    """Whether a number between two limits, over a printed standard error, can be a printed t ratio."""
    (least, most), (smallest, largest) = (_between(table.numbers[at].cell) for at in (error, ratio))
    top = high / least if least > 0 else math.inf
    return any(low / most * by <= largest and smallest <= top * by for by in scales) if most else False


def _follows(table: Table, ratio: int, chance: int) -> bool:
    """Whether a p-value, of both sides or of one, can be that of the t ratio beside it.

    The degrees of freedom are those the row gives, else any number: with an error known from earlier work the
    distribution is the normal one, which is the t distribution with no end of them.
    """
    printed = table.numbers[chance]
    fewest, most = (max(0.5, printed.freedom - 0.5), printed.freedom + 0.5) if printed.freedom else (1.0, math.inf)
    smallest, largest = _between(table.numbers[ratio].cell)
    low, high = float(2 * stats.t.sf(largest, most)), float(2 * stats.t.sf(smallest, fewest))
    least, top = _between(printed.cell)
    ranges = [(low, high), (low / 2, high / 2), (1 - high / 2, 1 - low / 2)]
    if printed.column.says(TWO_SIDED):
        ranges = ranges[:1]
    return any(start <= top and least <= end for start, end in ranges)


# --------------------------------------------------------------------------- the fit with its factors in other units
def recoded(
    rows: Mapping[str, Row],
    correlations: Mapping[str, Mapping[str, float]],
    units: Mapping[str, tuple[float, float]],
    freedom: float,
) -> dict[str, Row]:
    """Return the coefficients of a fit, and their statistics, with its factors in other units.

    ``rows`` are of the factors from -1 to +1, and ``units`` gives what 0 is in the other units and what 1 is more than
    that. The product of two factors then holds each of them too, so a coefficient is a sum of those of the fit, and
    its error follows from theirs and their ``correlations``. None ({}) when the fit lacks a term that it would need.
    """
    terms = list(rows)
    known = {tuple(sorted(names_of(term))): at for at, term in enumerate(terms)}
    change = np.zeros((len(terms), len(terms)))
    for at, term in enumerate(terms):
        names = names_of(term)
        for kept in product((True, False), repeat=len(names)):
            left = tuple(sorted(name for name, keep in zip(names, kept, strict=True) if keep))
            centres = [units.get(name, (0.0, 1.0)) for name in names]
            by = math.prod((1.0 if keep else -c) / h for (c, h), keep in zip(centres, kept, strict=True))
            if left and by and left not in known:
                return {}
            if left and by:
                change[known[left], at] += by
    b, error = (np.array([rows[term][key] for term in terms]) for key in ("coefficient", "std_error"))
    held = np.array([[correlations.get(one, {}).get(two, float(one == two)) for two in terms] for one in terms])
    values = change @ b
    errors = np.sqrt(np.clip(np.diag(change @ (held * np.outer(error, error)) @ change.T), 0, None))
    ratios = values / np.where(errors > 0, errors, np.nan)
    chances = 2 * stats.t.sf(np.abs(ratios), freedom)
    found = zip(terms, values.tolist(), errors.tolist(), ratios.tolist(), chances.tolist(), strict=True)
    return {term: {"coefficient": v, "std_error": s, "t_value": t, "p_value": p} for term, v, s, t, p in found}
