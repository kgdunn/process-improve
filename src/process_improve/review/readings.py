"""What the numbers of a report's table are to the fit's: the same, the same by one reading of the column, or wrong.

A table of effects prints a coefficient, an effect, a standard error, a t ratio or a p-value of each term, and there is
more than one right way to print each. This module holds those ways once, as readings of a whole column, and the
numbers alone decide between them:

* a number that is the fit's agrees;
* a column that one reading gives as a whole agrees by that reading. Where the table's own heading, caption or footnote
  says so, it is what the table prints; else it is an assumption, which the review names and leaves to its reader;
* a number is wrong when it is out of line with its column, or when its row contradicts itself.

No sentence of the report decides any of it. :func:`column_of` reads a heading, and :func:`judge` compares the numbers
of one table with those of one fit.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import combinations, product

import numpy as np
from scipy import stats

from .schema import same

ANOTHER = (
    "No reading of the table that these rules know gives them: a model with other terms, another estimate of the "
    "error or another scale can."
)
MISPRINT = "The fit that gives the other numbers of this table gives another number here."
OPPOSITE = "The tools give this number with the opposite sign."
AT_ODDS = (
    "The row does not agree with itself: a coefficient over its standard error is its t ratio, and the p-value "
    "follows from the t ratio."
)
#: The notes of a printed number that is an error, and not only another one than the fits here give.
WRONG = (MISPRINT, OPPOSITE, AT_ODDS)
#: How the note of a reading ends that the table itself states.
SAID = "as the table says."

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


# --------------------------------------------------------------------------- what a column holds
@dataclass(frozen=True)
class Column:
    """What a column of a table of effects prints, and what the table says of it: its heading, caption and footnote."""

    key: str  # coefficient, effects, std_error, t_value, p_value, or freedom
    heading: str = ""
    says: str = ""

    @property
    def caution(self) -> str:
        """The word of the heading that gives its numbers another meaning than the fit's, if any."""
        found = _CAUTION.search(self.heading)
        return found.group() if found else ""

    def states(self, pattern: str) -> bool:
        """Whether the table's own words name a reading."""
        return bool(pattern) and re.search(pattern, self.says, re.IGNORECASE) is not None


_KINDS = (  # the first that fits; an estimate is a coefficient unless the heading says effect
    ("freedom", r"^(?:(?:residual|error)\s+)?(?:d\.?\s?f\.?|degrees\s+of\s+freedom)$"),
    ("p_value", r"\bp\b|\bprob|\bpr\b"),
    ("std_error", r"standard\s+error|std\.?\s*err|\bs\.?e\.?(?:\s|$)"),
    ("t_value", r"\bt\b|standardi[sz]ed\s+effect"),
    ("coefficient", r"\bcoef"),
    ("effects", r"effect"),
    ("coefficient", r"estimate"),
)
_LIMIT = re.compile(r"\b(?:lower|upper|limits?|intervals?|ci|confidence)\b|\d\s*%")
#: The words that change what a number under them is, in a way that no reading computes.
_CAUTION = re.compile(
    r"(?i)natural|actual|uncoded|robust|\bhc\d|%|percent|contribution|variation|\brank|\bper\b|permut|simulat|bootstrap"
    r"|pseudo|adjusted|corrected"
)


def column_of(heading: str, named: Iterable[str] = (), beside: str = "") -> Column | None:
    """Return what a column prints, by its heading; None when it is none of the statistics compared here.

    A limit of an interval and a standardized coefficient are others. ``named`` holds the words the heading takes from
    the table, the response and its units, and ``beside`` the table's caption and footnote.
    """
    for name in sorted(filter(None, named), key=len, reverse=True):
        heading = re.sub(re.escape(name), " ", heading, flags=re.IGNORECASE)
    said = heading.lower().strip()
    low, high = (re.search(rf"\b{end}\b", said) for end in ("low", "high"))
    if _LIMIT.search(said) or bool(low) != bool(high):
        return None
    if re.search(r"standardi[sz]ed\s+(?:regression\s+)?(?:coef|estimate|beta)", said):
        return None
    key = next((key for key, pattern in _KINDS if re.search(pattern, said)), None)
    return Column(key, " ".join(heading.split()), f"{heading} {beside}") if key else None


# --------------------------------------------------------------------------- the levels a report lists
_N = r"[-+−]?\d+(?:\.\d+)?"  # noqa: RUF001 - a typeset minus sign


def swapped_levels(
    report: str, factors: Mapping[str, str], tables: Iterable[tuple[list[str], list[tuple[str, list[str]]], str]]
) -> frozenset[str]:
    """Return the factors, by heading in ``factors``, whose level -1 a report lists as the high setting."""
    listed = {name for heading, name in factors.items() if _is_swapped(report, heading, list(factors))}
    return frozenset(listed) | _swapped_in(tables, factors)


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
    tables: Iterable[tuple[list[str], list[tuple[str, list[str]]], str]], factors: Mapping[str, str]
) -> frozenset[str]:
    """Return the factors that a table of levels, with a column for -1 and one for +1, gives the other way round."""
    known = {heading.lower(): name for heading, name in factors.items()}
    found = set()
    for header, rows, _ in tables:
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
    column: Column
    cell: str
    place: int = 0  # its row in the table
    freedom: float | None = None  # the residual degrees of freedom its row gives

    @property
    def key(self) -> str:
        """What its column holds."""
        return self.column.key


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


def _cut(given: float, cell: str) -> float:
    """Return a number with the decimals a cell does not show cut off."""
    unit = 2 * half_unit(cell) / 1.0000002
    return math.trunc(given / unit) * unit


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


Row = Mapping[str, float]  # a term's coefficient, standard error, t ratio and p-value


@dataclass(frozen=True)
class Table:
    """One table of a report beside one fit: what it prints, what the fit gives for each number, and what is known."""

    numbers: list[Printed]
    given: dict[int, float]  # the fit's number, for each printed one that the fit has
    ratios: dict[str, float]  # the fit's t ratio of each term
    other_units: dict[str, dict[str, Row]] = field(default_factory=dict)  # the fit in other codings, by their names
    swapped: frozenset[str] = frozenset()  # the factors whose level -1 the report lists as the high setting
    labels: frozenset[str] = frozenset()  # the factors that are two labels
    several_labels: frozenset[str] = frozenset()  # the factors that are more
    freedom: int | None = None  # the residual degrees of freedom of the fit
    headings: Mapping[str, str] = field(default_factory=dict)  # what the report calls each factor

    def columns(self) -> list[list[int]]:
        """Return the places of the numbers of each column that the fit has a number for, coefficients first."""
        found: dict[Column, list[int]] = {}
        for at in self.given:
            found.setdefault(self.numbers[at].column, []).append(at)
        return sorted(found.values(), key=lambda places: [*CALLED].index(self.numbers[places[0]].key))


@dataclass(frozen=True)
class Reading:
    """One way to read a whole column: the numbers it gives for a cell, from the fit's, and what to say of it."""

    gives: Callable[[int], tuple[float, ...]]
    what: str = ""  # what the numbers then are; none for the fit's own
    perhaps: str = ""  # what the report may do
    stated: str = ""  # the words of a table that say so
    whole: str = ""  # the sentence for a reading that is not of the numbers' size


#: The readings that multiply the fit's numbers: by how much for a factor and for a square.
TWICE = ("twice the fit's", 2.0, 2.0, "print effects under the heading '{}'", r"effect")
TWICE_FACTORS = ("twice the fit's, but for a square", 2.0, 1.0, "print effects under the heading '{}'", r"effect")
HALF = ("half the fit's", 0.5, 1.0, "print coefficients under the heading '{}'", r"coef|\bhalf\b")
#: The tools give the coefficient of a square as its effect. No source settles which of the two is meant.
SQUARES = ("twice the fit's for a square", 1.0, 2.0, "double a square's coefficient too", r"effect")
ONE_SIDED = "those of a one-sided test"
NORMAL = "those of the normal distribution"
SIZES = "the fit's but for a minus sign"
OTHER_RESPONSE = (
    "Every sign is the opposite of the fit's: the report may code its levels, or its response, the other way round."
)
OTHER_LABELS = "the fit's with two labels coded another way"
CUT = "the fit's cut off at the last decimal, and not rounded"
CODINGS = {
    "natural": ("the fit's in the units of the table", "fit the factors in their own units", r"natural|actual|uncoded"),
    "from 0 to 1": ("the fit's with each factor from 0 to 1", "code the factors so", r"\b0\s*(?:to|and|/|-)\s*1\b"),
}


def _fixed(
    values: Mapping[int, float], what: str = "", perhaps: str = "", stated: str = "", whole: str = ""
) -> Reading:
    """Return a reading that gives one number for each cell."""
    return Reading(lambda at: (values[at],), what, perhaps, stated, whole)


def _scaled(table: Table, way: tuple[str, float, float, str, str]) -> Reading:
    what, factor, square, perhaps, stated = way

    def gives(at: int) -> tuple[float, ...]:
        return (table.given[at] * (square if table.numbers[at].term.startswith("I(") else factor),)

    return Reading(gives, what, perhaps, stated)


def _signed(table: Table, places: list[int]) -> list[Reading]:
    """Return the readings in which the signs run another way: of every term, or of those that hold some factors.

    One sign out of line is no reading: a factor turned round changes each term that holds it an odd number of times.
    """
    names = sorted({name for at in places for name in names_of(table.numbers[at].term)} - table.labels)
    found = [Reading(lambda at: (-table.given[at],), whole=OTHER_RESPONSE)]
    chosen = [group for size in range(1, len(names)) for group in combinations(names[:6], size)]
    for group in sorted(chosen, key=lambda group: set(group) != table.swapped):
        signs = {at: math.prod(-1.0 for n in names_of(table.numbers[at].term) if n in group) for at in places}
        listed = set(group) == table.swapped
        if sum(sign < 0 for sign in signs.values()) < 2 and not listed:
            continue
        said = " and ".join(table.headings.get(name, name) for name in group)
        whole = f"The signs of the terms that hold {said} are the opposite of the fit's: "
        whole += f"-1 is the high level, {SAID}" if listed else "the report may code it the other way round."
        found.append(_fixed({at: sign * table.given[at] for at, sign in signs.items()}, whole=whole))
    return found


def _labelled(table: Table, places: list[int], sizes: tuple[float, ...]) -> list[Reading]:
    """Return the readings in which a report codes two labels in its own way: they have no order."""
    named = sorted({name for at in places for name in names_of(table.numbers[at].term)} & table.labels)[:3]

    def reading(by: dict[str, float]) -> Reading:
        def gives(at: int) -> tuple[float, ...]:
            return (table.given[at] * math.prod(by.get(name, 1.0) for name in names_of(table.numbers[at].term)),)

        return Reading(gives, OTHER_LABELS, "give +1 to the other label, or code the two as 0 and 1")

    return [reading(dict(zip(named, each, strict=True))) for each in product(sizes, repeat=len(named)) if named]


def _of_p(table: Table, places: list[int]) -> list[Reading]:
    """Return the readings of a column of p-values: of one side, for several tests, or of the normal distribution."""
    ranked = sorted(places, key=lambda at: table.given[at])
    count = len(places)
    steps = np.minimum(1, [table.given[at] * (count - rank) for rank, at in enumerate(ranked)])
    holm = dict(zip(ranked, np.maximum.accumulate(steps).tolist(), strict=True))
    ways = {
        "Bonferroni": {at: min(1.0, count * table.given[at]) for at in places},
        "Sidak": {at: 1 - (1 - table.given[at]) ** count for at in places},
        "Holm": holm,
    }
    normal = {at: float(2 * stats.norm.sf(abs(table.ratios[table.numbers[at].term]))) for at in places}
    return [
        Reading(
            lambda at: (table.given[at] / 2, 1 - table.given[at] / 2),
            ONE_SIDED,
            "test one side",
            r"one[-\s](?:side|tail)",
        ),
        _fixed(normal, NORMAL, "take its error as known", r"normal"),
        *(
            _fixed(
                by,
                f"the fit's adjusted for {count} tests by the {name} method",
                "adjust them",
                rf"(?:adjusted|corrected|family|simultaneous|{name})",
            )
            for name, by in ways.items()
            if count > 1
        ),
    ]


def _readings(table: Table, places: list[int], of_effects: bool) -> list[Reading]:
    """Return the readings of a column, the fit's own numbers first. ``of_effects`` says it stands beside effects."""
    column = table.numbers[places[0]].column
    found = [Reading(lambda at: (table.given[at],))]
    # A table with a column of each says which is which, and a heading "SE Coef" whose error it is.
    both = {*VALUES} <= {printed.key for printed in table.numbers}
    of_effects = of_effects and not column.states(r"\bcoef")
    if column.key == "p_value":
        found += _of_p(table, places)
    elif column.key == "std_error":
        found += [_scaled(table, way) for way in (TWICE, TWICE_FACTORS)] if of_effects else []
        found += _labelled(table, places, (2.0,))
    else:
        ways: tuple[tuple[str, float, float, str, str], ...] = ()
        if column.key in VALUES:
            ways = (TWICE, TWICE_FACTORS) if column.key == "coefficient" else (HALF, SQUARES)
        ways = tuple(way for way in ways if not (both and way in (TWICE, TWICE_FACTORS, HALF)))
        found += [_scaled(table, way) for way in ways]
        found += _signed(table, places)
        found += _labelled(table, places, (1.0, -1.0) if column.key == "t_value" else (1.0, -1.0, 2.0, -2.0))
        found.append(
            Reading(
                lambda at: (abs(table.given[at]),),
                SIZES,
                "print sizes under the heading '{}'",
                r"\babs|magnitude|\bsize",
            )
        )
    for name, rows in table.other_units.items() if column.key != "effects" else []:
        if all(table.numbers[at].term in rows for at in places):
            what, perhaps, stated = CODINGS[name]
            by_term = {at: rows[table.numbers[at].term][column.key] for at in places}
            found.append(_fixed(by_term, what, perhaps, stated))
    found.append(Reading(lambda at: (_cut(table.given[at], table.numbers[at].cell),), CUT, "cut its numbers off"))
    if column.states(r"two[-\s](?:side|tail)"):
        found = [reading for reading in found if reading.what != ONE_SIDED]
    return found


def _tells(printed: Printed) -> bool:
    """Whether a number that agrees says anything: a p-value printed as 0.000 or 1.000 agrees with most fits."""
    return printed.key != "p_value" or not (number(printed.cell) == 0 or number(printed.cell) == 1)


def _note(table: Table, reading: Reading, places: list[int], headed: bool) -> str:
    """Return the sentence for the numbers that are the fit's by a reading only. ``headed``: a column says effects."""
    if reading.whole:
        return reading.whole
    column = table.numbers[places[0]].column
    kind = CALLED[column.key]
    many = f"The {len(places)} {kind}s are" if len(places) > 1 else f"The {kind} is"
    what = reading.what if len(places) > 1 else reading.what.replace("those of", "that of")
    if column.states(reading.stated) or (column.key == "std_error" and headed and "effect" in reading.stated):
        return f"{many} {what}, {SAID}"
    return f"{many} {what}: the report may {reading.perhaps.format(column.heading)}."


def judge(table: Table) -> dict[int, str]:
    """Return a note for each number of a table that the fit has: "" where they are the same, or why they are not.

    A note of :data:`WRONG` calls the number an error. One that ends with :data:`SAID` names the reading that the table
    states; the others name one that the review assumes, or say why a number is left open (:func:`is_open`).
    """
    notes: dict[int, str] = {}
    best: dict[int, Reading] = {}
    headed = any(table.numbers[at].key == "effects" for at in table.given)
    of_effects = headed
    for places in table.columns():
        readings = _readings(table, places, of_effects)
        telling = [at for at in places if _tells(table.numbers[at])] or places
        # The first of the readings that give as many: the fit's own numbers need no assumption.
        chosen = max(readings, key=lambda reading: sum(_gives(table, reading, at) for at in telling))
        by_it = [at for at in places if _gives(table, chosen, at) and not _gives(table, readings[0], at)]
        note = _note(table, chosen, by_it, headed) if by_it else ""
        of_effects = of_effects or chosen.perhaps == TWICE[3]
        for at in places:
            best[at] = chosen
            notes[at] = (note if at in by_it else "") if _gives(table, chosen, at) else _why_open(table.numbers[at])
    for at, note in list(notes.items()):  # the t ratio before the p-value that follows from it
        if (is_open(note) or CUT in note) and _from_the_row(table, notes, at):
            notes[at] = ""
    wrong = {at: MISPRINT for at in notes if is_open(notes[at]) and _misprinted(table, notes, at)}
    wrong |= {at: OPPOSITE for at in notes if is_open(notes[at]) and _reversed(table, best[at], at)}
    return notes | wrong | dict.fromkeys(_at_odds(table, notes, best), AT_ODDS)


def _gives(table: Table, reading: Reading, at: int) -> bool:
    return any(_is(value, table.numbers[at].cell) for value in reading.gives(at))


def _why_open(printed: Printed) -> str:
    """Say why a number that no reading gives is not called wrong."""
    if printed.column.caution:
        said = f"The heading '{printed.column.heading}' says '{printed.column.caution.lower()}'"
        return f"{said}: these rules do not compute that, so no number under it was called wrong."
    return ANOTHER


def is_open(note: str) -> bool:
    """Whether a note leaves a number open: no reading gives it, and nothing shows that it is wrong."""
    return note == ANOTHER or note.startswith("The heading '")


# --------------------------------------------------------------------------- which numbers are errors
def _comparable(table: Table, printed: Printed) -> bool:
    """Whether a number that no reading gives can be called wrong at all: no word of its heading gives it a meaning."""
    return not printed.column.caution and not table.several_labels & set(names_of(printed.term))


def _row_of(table: Table, at: int) -> dict[str, list[int]]:
    """Return the numbers of a row by what they are: a table can have two columns of one kind."""
    row: dict[str, list[int]] = {}
    for place, printed in enumerate(table.numbers):
        if printed.place == table.numbers[at].place:
            row.setdefault(printed.key, []).append(place)
    return row


def _from_the_row(table: Table, notes: dict[int, str], at: int) -> bool:
    """Whether a number is worked out from the other cells of its row, as they are printed, and they agree.

    So a report's t ratio can be that of its rounded coefficient and error, and its coefficient half the rounded effect.
    """
    printed, row = table.numbers[at], _row_of(table, at)
    agree = {key: [place for place in places if notes.get(place) == ""] for key, places in row.items()}
    value = next((agree[key][0] for key in VALUES if agree.get(key)), None)
    if value is None:
        return False
    if printed.key == "t_value" and agree.get("std_error"):
        scales = (1.0, 2.0) if of(table, value) else (1.0,)
        return _same_sign(table, value, at) and _is_the_ratio(table, value, agree["std_error"][0], at, scales)
    if printed.key == "p_value" and agree.get("t_value") and table.freedom:
        low, high = _between(table.numbers[agree["t_value"][0]].cell)
        least, most = _between(printed.cell)
        return bool(2 * stats.t.sf(high, table.freedom) <= most and least <= 2 * stats.t.sf(low, table.freedom))
    if printed.key in VALUES and printed.key != table.numbers[value].key:
        by = 1.0 if printed.term.startswith("I(") else 0.5 if printed.key == "coefficient" else 2.0
        low, high = _between(table.numbers[value].cell)
        least, most = _between(printed.cell)
        alike = number(printed.cell) * number(table.numbers[value].cell) >= 0
        return alike and low * by <= most and least <= high * by
    return False


def of(table: Table, at: int) -> bool:
    """Whether a number is an effect, and no coefficient."""
    return table.numbers[at].key == "effects"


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
    row = {key: any(not is_open(notes.get(n, ANOTHER)) for n in places) for key, places in _row_of(table, at).items()}
    if printed.key == "p_value" and any(row.get(key) for key in VALUES) and row.get("std_error") and row.get("t_value"):
        return True  # the one number of its row that is not the fit's
    family = OF_THE_ERROR if printed.key in OF_THE_ERROR else VALUES
    others = [
        (table.numbers[place].column, not is_open(notes[place]))
        for place in table.given
        if place != at and table.numbers[place].key in family
        if is_open(notes[place]) or _tells(table.numbers[place])
    ]
    column = [agrees for its, agrees in others if its == printed.column]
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
        not is_open(notes[at]) and OTHER_LABELS not in notes[at] and _is_part(table, table.numbers[at].term)
        for at in table.given
        if table.numbers[at].key in (*VALUES, "std_error")
    )


def _reversed(table: Table, reading: Reading, at: int) -> bool:
    """Whether a coefficient, effect or t ratio is what its column's reading gives but for its sign.

    Two labels have no high and no low one, so the sign of their terms says nothing.
    """
    printed = table.numbers[at]
    if printed.key not in (*VALUES, "t_value") or not _comparable(table, printed) or number(printed.cell) == 0:
        return False
    if (table.labels | table.several_labels) & set(names_of(printed.term)):
        return False
    return any(_is(-value, printed.cell) for value in (*reading.gives(at), table.given[at]))


def _at_odds(table: Table, notes: dict[int, str], best: dict[int, Reading]) -> list[int]:
    """Return the numbers whose row does not agree with itself, past the rounding of its cells.

    A coefficient over its standard error is its t ratio in every model, and an effect over its own error, or over that
    of its coefficient. A p-value follows from the t ratio and the degrees of freedom. Of a row that fails, the numbers
    that are not plainly the fit's are the wrong ones; not those cut off at their last decimal, which rounding misses.
    """
    wrong: list[int] = []
    for first in {printed.place: at for at, printed in enumerate(table.numbers)}.values():
        row = {
            key: [n for n in found if _comparable(table, table.numbers[n])]
            for key, found in _row_of(table, first).items()
        }
        if any(table.numbers[n].column.caution for found in _row_of(table, first).values() for n in found):
            row.pop("p_value", None)  # the t ratio, or its error, is not that of the t distribution
        values = [n for key in VALUES for n in row.get(key, [])]
        errors, ratios, chances = (row.get(key, []) for key in OF_THE_ERROR)
        failed: list[int] = []

        def agree(value: int, error: int, ratio: int) -> bool:
            doubled = of(table, value) or (value in best and best[value].perhaps == TWICE[3])
            scales = (1.0, 2.0, 0.5) if doubled else (1.0,)
            return _same_sign(table, value, ratio) and _is_the_ratio(table, value, error, ratio, scales)

        if values and errors and ratios and not any(agree(*each) for each in product(values, errors, ratios)):
            failed = [*values, *errors, *ratios]
        elif values and ratios and not any(_same_sign(table, *each) for each in product(values, ratios)):
            failed = [*values, *ratios]
        if ratios and chances and not any(_follows(table, *each) for each in product(ratios, chances)):
            open_ones = [n for n in chances if is_open(notes.get(n, ""))]
            failed += open_ones or ratios
        wrong += [n for n in failed if notes.get(n) and CUT not in notes[n]]
    return wrong


def _same_sign(table: Table, value: int, ratio: int) -> bool:
    """Whether a coefficient and its t ratio have one sign, where the report prints signs in both columns."""
    mine, its = (number(table.numbers[at].cell) for at in (value, ratio))
    if mine * its >= 0:
        return True
    column = table.numbers[ratio if its > 0 else value].column
    signed = any(number(p.cell) < 0 for p in table.numbers if p.column == column)
    return not signed and (column.key == "t_value" or column.states(r"\babs|magnitude|\bsize"))


def _is_the_ratio(table: Table, value: int, error: int, ratio: int, scales: tuple[float, ...]) -> bool:
    """Whether a coefficient over its standard error can be the t ratio; an effect may stand over either error."""
    (low, high), (least, most), (smallest, largest) = (_between(table.numbers[at].cell) for at in (value, error, ratio))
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
    if printed.column.states(r"two[-\s](?:side|tail)"):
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
