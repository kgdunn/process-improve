"""Write a review by fixed rules, from what the tools compute. No language model reads anything.

A review answers 13 checks (``schema.CHECKS``). A language model answers them by reading a document. This
module answers the ones a rule can answer, from a table of runs whose columns the reader has named: which are
the factors, which the responses. It asks for tool calls as a reviewer does, and writes the same structure, so
the checker, the page and the Python code that reproduces a review take its review as they take any other.

A rule here is one small function: it takes what a tool gave, compares a number with a line in ``LIMITS``, and
gives an ``Answer`` in fixed words. What a rule cannot do, the review says. It reads no sentence, so it judges
no conclusion. Given a document, it compares two kinds of number with the numbers the tools gave: a number in a
table of effects, whose row names the term and whose column names the statistic, and a number in a sentence
that names what the number is of.

The table
---------
A JSON object, as the page's form leaves it::

    {"title": "Seal strength",
     "columns": [{"name": "Temperature", "role": "factor", "units": "°C"}, {"name": "Strength", "role": "response"}],
     "rows": [[140, 16.3], [160, 19.6]],
     "in_run_order": true}

A column's ``role`` is ``factor``, ``response``, ``block``, ``order`` or ``ignore``. The ``order`` column holds
each run's place in the order the runs were made, and the runs are taken in that order. Without one,
``in_run_order`` says the rows are in that order; with neither, the review cannot tell whether the order was
randomized.

Usage
-----
::

    python -m process_improve.review rules TABLE REVIEW TRACE [DOCUMENT]

writes the review and its trace, which ``check``, ``page`` and ``code`` then read.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from process_improve.experiments._analyses.lenth import FEW_EFFECTS
from process_improve.experiments._analyses.mixture import BLEND_SUM_TOLERANCE, _mixture_components
from process_improve.experiments.analysis import _looks_like_mixture
from process_improve.experiments.designs_mixture_process import (
    MixtureProcessModel,
    mixture_process_model,
    scheffe_terms,
)

from . import calls, readings
from .readings import NUMBER
from .schema import CHECKS, same

#: Where each rule draws its lines: at or past the first number a concern, at or past the second a problem.
LIMITS = {
    "vif": (2.0, 5.0),  # a term's variance inflation; 1 is a balanced, uncorrelated design
    # At or under, for the three below. The first two are chances that a sound table of this size and this model looks
    # as bad: a fixed line on the correlation or on the residual itself called most sound tables of 8 runs unsound.
    "run_order": (0.05, 0.01),  # of a random order of these runs that follows a factor as closely
    "out_of_line": (0.1, 0.05),  # of a largest externally studentized residual as large in any of the runs
    "power": (0.8, 0.5),  # the chance to detect an effect of twice the noise's standard deviation
}
P_VALUE = 0.05
#: The fewest degrees of freedom for the noise that let a rule say that nothing is wrong with the residuals. With 4, a
#: run wrong by ten times the noise's standard deviation is found in about 3 tables of 10; with 5, in 4 to 9 of 10.
LEAST_FREEDOM = 5
ORDERS = 4000  # the random orders of the runs that the order made is compared with
MOST_RESPONSES = 5
MOST_CLAIMS = 120
MOST_REDUCED = 5  # the tables of a report whose own model is fitted
NAMED_MOST = 3  # the rows named where a model cannot say which run is out of line
QUOTED_MOST = 300  # a quotation's longest length in a review
#: The names the tools keep for themselves: the block of a run, and its place in the order the runs were made.
KEPT_NAMES = {"Block", "RunOrder"}
#: The longest whole number written in full. Past it a float skips whole numbers, so digits written out would be ones
#: that nobody typed: the exponent it gets there does not pass for exact.
LONGEST_WHOLE = 2**53
#: Of several responses, the check takes the worst status: one that cannot be judged counts before one that is fine.
WORST_FIRST = ("problem", "concern", "cannot_tell", "ok")

Fit = dict[str, Any]  # what ``analyze_experiment`` gave for one response
Trace = dict[str, dict[str, Any]]  # each call's record, by the call's id


# --------------------------------------------------------------------------- the table as the rules read it
@dataclass
class Runs:
    """A table of runs: its factors and responses, and each run that has a setting for every factor."""

    title: str
    factors: list[dict[str, Any]]  # each with ``name``, which the tools know, and ``heading``, which the reader wrote
    responses: list[dict[str, Any]]
    block: bool
    rows: list[dict[str, Any]]  # by name: every factor's setting, each response (None where not measured), Block
    numbers: list[int]  # each run's row in the table, from 1
    ordered: bool  # the rows are in the order the runs were made
    left_out: int  # rows with no setting for some factor
    parts: list[str]  # the factors that are the parts of a mixture; none of a table of independent factors
    total: float  # what the parts of each run add up to

    @property
    def names(self) -> list[str]:
        """The factors' names, in the table's order."""
        return [factor["name"] for factor in self.factors]

    def heading(self, name: str) -> str:
        """Return a column's heading in the table, for the name the tools know it by."""
        return next((c["heading"] for c in self.factors + self.responses if c["name"] == name), name)

    def headed(self, term: str) -> str:
        """Return a term of the model in the table's headings: ``A:B`` as ``A x B``, and ``C[S.P]`` as ``C at P``."""
        found = (re.fullmatch(r"(\w+)\[S\.(.*)\]", part) for part in re.split(r":(?![^\[]*\])", term))
        parts = zip(re.split(r":(?![^\[]*\])", term), found, strict=True)
        return " x ".join(f"{self.heading(at[1])} at {at[2]}" if at else self.heading(part) for part, at in parts)

    def worded(self, aliases: str) -> str:
        """Return a chain of aliases, ``A = B:C + D:E``, in the table's headings."""
        return re.sub(r"[A-Za-z_]\w*(?::[A-Za-z_]\w*)*", lambda term: self.headed(term.group()), aliases)

    def numeric(self, name: str) -> bool:
        """Whether every setting of a factor is a number."""
        return all(isinstance(row[name], int | float) for row in self.rows)

    def settings(self, row: dict[str, Any]) -> tuple[Any, ...]:
        """Return the setting of every factor in one run."""
        return tuple(row[name] for name in self.names)

    def coded(self) -> list[dict[str, Any]]:
        """Return the factors' settings with each numeric factor from -1 at its lowest to +1 at its highest.

        The parts of a mixture are fractions of its run's own total instead, so thirds printed as 0.33 add up to 1.
        """
        ends = {n: (min(r[n] for r in self.rows), max(r[n] for r in self.rows)) for n in self.names if self.numeric(n)}

        def code(name: str, row: dict[str, Any]) -> Any:  # noqa: ANN401 - a setting: a number, or a category's name
            value = row[name]
            if name in self.parts:
                return value / sum(row[part] for part in self.parts)
            if name not in ends:
                return value
            low, high = ends[name]
            return round(2 * (value - low) / (high - low) - 1, 6)

        return [{name: code(name, row) for name in self.names} for row in self.rows]

    def centre(self) -> list[bool]:
        """Say of each run whether it is a centre run: every factor a number, at the middle of its range."""
        if self.parts or not all(self.numeric(name) for name in self.names):
            return [False] * len(self.rows)
        return [not any(row.values()) for row in self.coded()]

    def middle(self) -> list[bool]:
        """Say of each run whether it is a centre run, or one as near to it as settings typed as measured are."""
        if self.parts or not all(self.numeric(name) for name in self.names):
            return [False] * len(self.rows)
        return [all(abs(setting) < 1 - MIDDLE for setting in row.values()) for row in self.coded()]

    def two_level(self) -> bool:
        """Whether every factor is at two settings, the centre runs aside. The parts of a mixture have no levels."""
        if self.parts:
            return False
        corners = [row for row, centre in zip(self.rows, self.centre(), strict=True) if not centre]
        return all(len({row[name] for row in corners}) == 2 for name in self.names)


def _named(heading: str, taken: set[str]) -> str:
    """Make the name a model's formula knows a column by, from its heading: letters, digits and _, and its own."""
    name = re.sub(r"[^A-Za-z0-9_]+", "_", heading).strip("_")[:40] or "column"
    name = name if name[0].isalpha() else f"x_{name}"
    first, at = name, 2
    while name in taken or name in KEPT_NAMES:
        name, at = f"{first}_{at}", at + 1
    taken.add(name)
    return name


def read(table: dict[str, Any]) -> Runs:
    """Read the table the form leaves: check it, and keep the runs that have a setting for every factor."""
    columns, rows = table.get("columns"), table.get("rows")
    if not isinstance(columns, list) or not isinstance(rows, list) or not all(isinstance(c, dict) for c in columns):
        raise TypeError("A table has columns, each an object, and rows.")
    if not all(isinstance(row, list) and len(row) == len(columns) for row in rows):
        raise ValueError("Each row of the table has one cell for each column.")
    taken: set[str] = set()
    headed = [dict(c, heading=str(c.get("name") or f"Column {at}").strip()[:120]) for at, c in enumerate(columns, 1)]
    named: list[dict[str, Any]] = [dict(c, at=at, name=_named(c["heading"], taken)) for at, c in enumerate(headed)]
    factors, responses, blocks, orders = (
        [c for c in named if c.get("role") == role] for role in ("factor", "response", "block", "order")
    )
    if not factors:
        raise ValueError("A table needs a factor: name one of its columns as a factor.")
    if len(blocks) > 1 or len(orders) > 1 or len(responses) > MOST_RESPONSES:
        raise ValueError(
            f"A table has one block column at most, one run order at most, and at most {MOST_RESPONSES} responses."
        )
    set_up = [c["at"] for c in factors + blocks]
    kept = [(number, row) for number, row in enumerate(rows, 1) if all(row[at] not in (None, "") for at in set_up)]
    if orders:
        kept = _in_order(kept, orders[0]["at"], blocks[0]["at"] if blocks else None)
    runs = [
        {c["name"]: row[c["at"]] for c in factors}
        | {c["name"]: row[c["at"]] if isinstance(row[c["at"]], int | float) else None for c in responses}
        | ({"Block": row[blocks[0]["at"]]} if blocks else {})
        for _, row in kept
    ]
    factors = [c for c in factors if len({run[c["name"]] for run in runs}) > 1]
    if len(runs) < 3 or not factors:
        raise ValueError("A table needs three runs or more, and a factor with two settings or more.")
    title = str(table.get("title") or f"A table of {len(runs)} runs")[:120]
    numbers, ordered = [number for number, _ in kept], bool(orders) or table.get("in_run_order") is True
    left_out, blend = len(rows) - len(kept), _parts([c["name"] for c in factors], runs)
    return Runs(title, factors, responses, bool(blocks), runs, numbers, ordered, left_out, *blend)


def _parts(names: list[str], runs: list[dict[str, Any]]) -> tuple[list[str], float]:
    """Return the factors that are the parts of a mixture, and what the parts of each run add up to; or none, and 1.

    The library says what a mixture is, of fractions that add up to 1. A table can give the parts as percentages or
    amounts, beside the settings of a process: so the parts are the factors that a least-squares fit needs to give 1
    in every run, and the library is asked of their fractions. Two amounts with one sum are left as factors: nothing
    tells them from two settings that were changed together.
    """
    numeric = [name for name in names if all(isinstance(run[name], int | float) for run in runs)]
    settings = pd.DataFrame(runs)[names]
    values = settings[numeric].to_numpy(dtype=float)
    if len(numeric) < 2 or not np.isfinite(values).all():
        return [], 1.0
    weights = np.linalg.lstsq(values, np.ones(len(values)), rcond=None)[0]
    parts = [name for name, weight in zip(numeric, weights, strict=True) if weight > weights.max() / 2]
    sums = settings[parts].to_numpy(dtype=float).sum(axis=1)
    total = float(np.median(sums))
    if len(parts) < (2 if abs(total - 1) <= BLEND_SUM_TOLERANCE else 3) or sums.min() <= 0:
        return [], 1.0
    # Independent factors that hardly move add up to nearly one sum too, so the sum must move less than each part does:
    # ten times less, or half as much where the rounding of the cells, half a unit of their last decimal, explains it.
    cells = settings[parts].to_numpy(dtype=float).ravel().tolist()
    decimals = max(0, *(-int(Decimal(repr(cell)).normalize().as_tuple().exponent) for cell in cells))
    rounded = float(np.abs(sums - total).max()) <= len(parts) * 0.5000001 * 10.0**-decimals
    moved = float(np.ptp(settings[parts].to_numpy(dtype=float), axis=0).min())
    if float(np.ptp(sums)) > moved / (2 if rounded else 10):
        return [], 1.0
    others = [name for name in names if name not in parts]
    blend = settings[parts].astype(float).div(sums, axis=0)  # so that thirds printed as 0.33 add up to 1
    if not others:
        return (parts, total) if _looks_like_mixture(blend, parts) else ([], 1.0)
    # The process settings only have to be outside 0 to 1, where the library would take them for parts too.
    beside = blend.assign(**{name: 2.0 + np.arange(len(blend)) for name in others})
    return (parts, total) if _mixture_components(beside, names) else ([], 1.0)


def _in_order(kept: list[tuple[int, list[Any]]], at: int, block: int | None) -> list[tuple[int, list[Any]]]:
    """Sort the runs by each one's place in the order they were made; refuse a run with no place, or two with one.

    A run order that starts again in each block sorts the blocks in the order the table first gives them.
    """
    for number, row in kept:
        place = row[at]
        finite = isinstance(place, int) or (isinstance(place, float) and math.isfinite(place))
        if isinstance(place, bool) or not finite:
            raise ValueError(f"Row {number} of the table has no number in its run order: each run has its place.")
    rank: dict[Any, int] = {}
    for _, row in kept:
        rank.setdefault(row[block] if block is not None else None, len(rank))
    again = block is not None and len({row[at] for _, row in kept}) < len(kept)  # the places start again in each block

    def key(run: tuple[int, list[Any]]) -> tuple[int, float]:
        return (rank[run[1][block]] if again and block is not None else 0, run[1][at])

    first: dict[tuple[int, float], int] = {}
    for number, row in kept:
        if (twice := first.setdefault(key((number, row)), number)) != number:
            raise ValueError(
                f"Rows {twice} and {number} of the table have the same place in the run order, {_shown(row[at])}: "
                "each run has a place of its own."
            )
    return sorted(kept, key=key)


@dataclass(frozen=True)
class Model:
    """The model the rules fit to the runs that have a result, and what those runs cannot tell apart."""

    kind: str  # quadratic, interactions or main_effects; of a mixture, quadratic, linear, or none that can be estimated
    tool: str  # as the tools take it: a name they know, or a formula
    terms: tuple[str, ...]
    confounded: tuple[str, ...] = ()  # the terms left out because they cannot be told from the blocks
    together: tuple[tuple[str, ...], ...] = ()  # a factor left out, and the ones it moves with in every run
    choice: bool = False  # another term could be left out for the blocks in place of the one that is
    missing: tuple[str, ...] = ()  # the blending terms left out because the results they need are blank


#: The kinds of model, the richest first.
RICHEST_FIRST = ("quadratic", "interactions", "linear", "main_effects", "")
#: A square or a product is a term only where at least this much of it is no other term's. Settings typed as they were
#: measured tell apart the squares of a two-level design, and the products a fraction aliases, by their scatter alone.
#: A run is judged by its residual only where the fit leaves it as much of its own error.
OWN = 0.1
#: The least that a square, or the sum of them, moves over the runs before it can show a curve, with each setting from
#: -1 to +1: less is the scatter of settings that were typed as measured.
LEAST_BEND = 0.5
#: A factor that follows from so many others is said to move with them; past it, the runs are too few for the factors.
MOST_PARTNERS = 3


def model_for(runs: Runs, response: str = "") -> str:
    """Name the richest model whose terms can be estimated, as the tools take it: from the results of a response.

    With no response named, it is the richest of the responses' models, or that of a plan's runs.
    """
    return _model_of(runs, response).tool


def _model_of(runs: Runs, response: str = "") -> Model:
    """Choose the model by the matrix that is fitted: the runs with a result, and their blocks beside the factors."""
    if response:
        rows = [at for at, row in enumerate(runs.rows) if row[response] is not None]
        return (_blending if runs.parts else _factorial)(runs, rows)
    measured = [c["name"] for c in runs.responses if sum(row[c["name"]] is not None for row in runs.rows) >= 3]
    if not measured:
        return (_blending if runs.parts else _factorial)(runs, list(range(len(runs.rows))))
    return min((_model_of(runs, name) for name in measured), key=lambda model: RICHEST_FIRST.index(model.kind))


def _factorial(runs: Runs, rows: list[int]) -> Model:
    """Choose the model of independent factors: quadratic, with two-factor interactions, or main effects.

    The number of distinct settings does not say it: the centre runs of a two-level design give each factor a third
    setting, and one degree of freedom for all the squares together; and a fraction of resolution IV can hold more
    settings than there are two-factor interactions, and alias them with one another. A term that cannot be told from
    the blocks is left out and named, as is a factor that moves with others in every run.
    """
    coded = [runs.coded()[at] for at in rows]
    ones, blocks = np.ones((len(rows), 1)), _blocks_of(runs, rows)
    main: dict[str, np.ndarray] = {}
    together = []
    for name in runs.names:
        column = _columns_of([row[name] for row in coded], runs.numeric(name))
        if column.shape[1] and _estimable([ones, *main.values(), column]):
            main[name] = column
            continue
        weights = np.linalg.lstsq(np.hstack([ones, *main.values()]), column, rcond=None)[0][1:]
        owners = [other for other, columns in main.items() for _ in range(columns.shape[1])]
        partners = tuple(dict.fromkeys(o for o, w in zip(owners, weights, strict=True) if np.abs(w).max() > 1e-6))
        # Where the factors before it use up the settings, any column follows from them all: only a twin says anything.
        spent = 1 + len(owners) >= len({runs.settings(runs.rows[at]) for at in rows})
        if (
            not 1 <= len(partners) <= (1 if spent else MOST_PARTNERS)
        ):  # too few runs, or a factor that never moved in them
            return Model("main_effects", "main_effects", tuple(runs.names))
        together.append((name, *partners))
    crossed = {
        f"{a}:{b}": np.hstack([main[a][:, [i]] * main[b] for i in range(main[a].shape[1])])
        for a, b in combinations(main, 2)
    }
    squares = {f"I({name} ** 2)": column**2 for name, column in main.items()} if _all_numbers(runs, main) else {}
    straight = [ones, *main.values(), *crossed.values()]
    if squares and _estimable([*straight, *squares.values()]) and _stands_alone(straight, list(squares.values())):
        kind, terms = "quadratic", main | crossed | squares
    elif _estimable(straight) and _stands_alone([ones, *main.values()], list(crossed.values())):
        kind, terms = "interactions", main | crossed
    else:
        kind, terms = "main_effects", dict(main)
    kept, confounded = _beside_blocks([ones, *blocks], terms, [name for name in terms if name in crossed])
    if not kept:
        return Model("main_effects", "main_effects", tuple(runs.names), confounded, tuple(together))
    formula = " + ".join([*kept, *(["Block"] if runs.block else [])])
    return Model(kind, formula if confounded or together else kind, kept, confounded, tuple(together))


def _all_numbers(runs: Runs, names: Iterable[str]) -> bool:
    return all(runs.numeric(name) for name in names)


def _stands_alone(others: list[np.ndarray], terms: list[np.ndarray]) -> bool:
    """Whether each square or product is more than what the other terms, its like among them, already say."""
    for at, term in enumerate(terms):
        # Four settings or more, all near the two ends of the range, are two that were typed as measured.
        if len(np.unique(term)) > 3 and np.ptp(term) < LEAST_BEND:
            return False
        rest = np.hstack([*others, *terms[:at], *terms[at + 1 :]])
        left = term - rest @ np.linalg.lstsq(rest, term, rcond=None)[0]
        if np.any(np.linalg.norm(left, axis=0) < OWN * np.linalg.norm(term - term.mean(axis=0), axis=0)):
            return False
    return True


def _blocks_of(runs: Runs, rows: list[int]) -> list[np.ndarray]:
    """Return the columns the blocks of some runs take in a model: none for one block."""
    columns = [_columns_of([runs.rows[at]["Block"] for at in rows], numeric=False)] if runs.block else []
    return [block for block in columns if block.shape[1]]


def _beside_blocks(
    held: list[np.ndarray], terms: dict[str, np.ndarray], products: Sequence[str] = ()
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split the terms of a model into the ones the runs can tell from the blocks, and the ones they cannot.

    Without a factor, its products and its square mean nothing: they are left out with it. A product of ``products``
    that is told from the blocks by the scatter of measured settings alone is not told from them.
    """
    others = {name: [*held, *(columns for other, columns in terms.items() if other != name)] for name in products}
    alone = {name for name in products if not _stands_alone(others[name], [terms[name]])}
    if _estimable([*held, *terms.values()]) and not alone:
        return tuple(terms), ()
    kept: dict[str, np.ndarray] = {}
    lost: list[str] = []
    for term, columns in terms.items():
        whole = not any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", term) for name in lost)
        rest = [*held, *kept.values()]
        if whole and _estimable([*rest, columns]) and (term not in products or _stands_alone(rest, [columns])):
            kept[term] = columns
        else:
            lost.append(term)
    return tuple(kept), tuple(lost)


def _could_be_another(
    held: list[np.ndarray], terms: dict[str, np.ndarray], kept: tuple[str, ...], lost: tuple[str, ...]
) -> bool:
    """Whether leaving out another product in place of a lost one would do as well: the blocks hide a sum of them."""
    return any(
        _estimable([*held, *(terms[term] for term in kept if term != other), *(terms[term] for term in lost)])
        for other in kept
        if ":" in other and len(lost) == 1
    )


def _blending(runs: Runs, rows: list[int]) -> Model:
    """Choose the blending model of a mixture: the quadratic or the linear one of Scheffe, with any process factors.

    With process factors the quadratic model lets each of them change the linear blending, or else shift the response.
    The tools leave the blocks out of a mixture model they know by name, so with blocks it goes to them as a formula.
    """
    coded = {name: np.array([runs.coded()[at][name] for at in rows]) for name in runs.names}
    process = [name for name in runs.names if name not in runs.parts]
    labels = {name: sorted({str(value) for value in coded[name]}) for name in process if not runs.numeric(name)}
    beside = (
        ("quadratic", "interactions"),
        ("quadratic", "scheffe_quadratic + main_effects"),
        ("linear", "main_effects"),
    )
    alone = (("quadratic", "scheffe_quadratic"), ("linear", "scheffe_linear"))
    blocks = _blocks_of(runs, rows)

    def built(name: str) -> tuple[MixtureProcessModel, dict[str, np.ndarray]]:
        model = (
            mixture_process_model(runs.parts, process, name, labels)
            if process
            else MixtureProcessModel(name, tuple(scheffe_terms(runs.parts, name)))
        )
        codes = [":".join(atom.code for atom in term) for term in model.terms]
        columns = [MixtureProcessModel(name, (term,)).matrix(coded) for term in model.terms]
        return model, dict(zip(codes, columns, strict=True))

    beside_it = " + Block" if runs.block else ""
    blanks = len(rows) < len(runs.rows)
    known = beside if process else alone
    for rich, name in known:
        model, terms = built(name)
        if _estimable([*blocks, *terms.values()]):
            tool = model.formula_rhs() + beside_it if process or beside_it else name
            return Model(rich, tool, tuple(terms))
        # A model that the blocks or the blank results spoil is fitted without the terms they cost, and no others.
        hidden = _estimable(list(terms.values()))
        if hidden or (blanks and _blending(runs, list(range(len(runs.rows)))).terms == tuple(terms)):
            kept, lost = _beside_blocks(blocks, terms)
            if len(rows) > sum(columns.shape[1] for columns in [*blocks, *(terms[term] for term in kept)]):
                tool = " + ".join(["-1", *kept]) + beside_it
                if hidden:
                    return Model(rich, tool, kept, lost, choice=_could_be_another(blocks, terms, kept, lost))
                return Model(rich, tool, kept, missing=lost)
    model, terms = built(known[-1][1])  # asked for all the same: the fit then says it fails
    return Model("", model.formula_rhs() + beside_it if process or beside_it else known[-1][1], tuple(terms))


def _columns_of(settings: list[Any], numeric: bool) -> np.ndarray:
    """Return a factor's columns in a model: its coded settings, or one for each label but the first."""
    if numeric:
        return np.array(settings, dtype=float)[:, None]
    labels = list(dict.fromkeys(settings))
    return np.array([[float(value == label) for label in labels[1:]] for value in settings])


def _estimable(columns: list[np.ndarray]) -> bool:
    """Whether the runs can estimate every column of a model: none is a sum of the others."""
    matrix = np.hstack(columns)
    return matrix.shape[1] <= len(matrix) and int(np.linalg.matrix_rank(matrix)) == matrix.shape[1]


# --------------------------------------------------------------------------- the calls a rule asks for
@dataclass
class Ask:
    """One call the rules ask for, and what it is of: a response's fit, or that fit again without one run."""

    tool: str
    input: dict[str, Any]
    why: str
    response: str = ""  # the response a fit is of, by the name the tools know; none for a call on the design
    without: int = 0  # the row of the table that a second fit leaves out; 0 for a first fit
    id: str = ""
    model: Model | None = None  # what the rules chose to fit, of a first fit
    curved: bool = False  # the fit has a term for the curvature that the centre runs can show
    terms: tuple[str, ...] = ()  # the fit is of the terms a report's table lists, and no others
    lenth: bool = False  # the effects judged by Lenth's method, where the model leaves nothing for the noise


def plan(runs: Runs, trace: Trace | None = None, report: str = "") -> list[dict[str, Any]]:
    """List the calls the rules need, each with the reason the page shows: {"id", "tool", "input", "why"}.

    ``trace`` holds the records of the calls made so far, by id. With it the list grows by the calls their
    results ask for, as a reviewer would ask: a fit again without the run that stands furthest out of line. So
    the caller makes the calls it has not made yet, and asks again, until the list stops growing. ``report`` is the
    text of a report on the same runs: a table of it that lists some terms of the model asks for a fit of those.
    """
    return [
        {"id": ask.id, "tool": ask.tool, "input": ask.input, "why": ask.why}
        for ask in _asked(runs, trace or {}, report)
    ]


def _asked(runs: Runs, trace: Trace, report: str = "") -> list[Ask]:
    """List the calls as the rules keep them: the first ones, then a second fit for each run far out of line."""
    asked = [*_first(runs)]
    asked += _reduced(runs, asked, report)
    for at, ask in enumerate(asked, 1):
        ask.id = f"T{at}"
    curved = {ask.response: ask for ask in asked if ask.curved}
    for first in [ask for ask in asked if ask.model]:
        ask = curved.get(first.response, first)  # with a term for it, the curvature is no fault of a centre run
        worst, table = _furthest(_ok(trace.get(ask.id)), len(runs.responses)), ask.input["design_matrix"]
        if worst is None or worst.status == "ok" or len(table) < 5 or not worst.clear:
            continue
        if runs.parts and "effects" not in ask.input["analysis_type"]:  # no effect to compare the two fits by
            continue
        fewer = table[: worst.at] + table[worst.at + 1 :]
        row, heading = _rows_of(runs, ask.response)[worst.at], runs.heading(ask.response)
        why = f"The fit of {heading} again, without row {row} of the table: whether that one run decides the result."
        kinds = [kind for kind in ask.input["analysis_type"] if kind in ("effects", "coefficients")]
        again = dict(ask.input, design_matrix=fewer, analysis_type=kinds)
        asked.append(Ask("analyze_experiment", again, why, ask.response, row, f"T{len(asked) + 1}"))
    for first in [ask for ask in asked if ask.model and runs.two_level()]:
        fit = _ok(trace.get(first.id))
        if not _exact(fit) or len(_effects(fit)) <= FEW_EFFECTS:  # of so few, none can stand out from the others
            continue
        why = f"The effects on {runs.heading(first.response)}, against one another: no run is left for the noise."
        alone = dict(first.input, analysis_type=["lenth_method"])
        asked.append(Ask("analyze_experiment", alone, why, first.response, id=f"T{len(asked) + 1}", lenth=True))
    return asked


def _first(runs: Runs) -> list[Ask]:
    """List the calls every table gets: the design, its run order, and a fit of each response."""
    chosen, coded, centre = _model_of(runs), runs.coded(), runs.centre()
    blocked = (
        [dict(row, Block=run["Block"]) for row, run in zip(coded, runs.rows, strict=True)] if runs.block else coded
    )
    measures = ["degrees_of_freedom", "vif", "power", "resolution", "alias_structure", "column_correlation"]
    design = {"design_matrix": blocked, "model": chosen.tool, "metric": measures, "effect_size": 1.0, "sigma": 1.0}
    if chosen.tool == "main_effects":
        design["alias_terms"] = "interactions"
    if runs.parts:  # what its other measures say of a mixture, no rule reads
        design["metric"] = ["degrees_of_freedom", "column_correlation"]
    asked = [
        Ask("evaluate_design", design, "What the runs can estimate: balance, aliasing, degrees of freedom and power.")
    ]
    if runs.ordered and all(runs.numeric(name) for name in runs.names):
        # The centre runs aside: they change no factor, and listed last they would hide a standard order.
        placed = zip(coded, _places(runs), centre, strict=True)
        corners = [dict(row, RunOrder=place) for row, place, at_centre in placed if not at_centre]
        trend = {
            "design_matrix": corners,
            "model": " + ".join([*runs.names, "RunOrder"]),
            "metric": ["column_correlation"],
        }
        asked.append(
            Ask("evaluate_design", trend, "Whether a factor's settings follow the order the runs were made in.")
        )
    # Beside the parts of a mixture, a process factor and a block leave the tool no effect of a part to give. Three
    # labels have no one effect either, and the tool refuses the whole call that asks for it.
    several = any(len({row[name] for row in runs.rows}) > 2 for name in runs.names if not runs.numeric(name))
    no_effect = several or (runs.parts and (runs.block or len(runs.parts) < len(runs.names)))
    kinds = ["anova", *([] if no_effect else ["effects"]), "coefficients", "residual_diagnostics"]
    for response in runs.responses:
        name = response["name"]
        # The tools take a mixture as fractions of its total, and any other factor in the units of the table.
        given = [row | settings for row, settings in zip(runs.rows, coded, strict=True)] if runs.parts else runs.rows
        measured = [(place, row) for place, row in enumerate(given, 1) if row[name] is not None]
        if len(measured) < 3:
            continue
        keep = [*runs.names, name, *(["Block"] if runs.block else [])]
        table = [
            {key: row[key] for key in keep} | ({"RunOrder": place} if runs.ordered else {}) for place, row in measured
        ]
        replicated = len({runs.settings(row) for _, row in measured}) < len(measured)
        model = _model_of(runs, name)
        square = _square(runs, name)
        exact = bool(square) and runs.two_level()
        fit = {"design_matrix": table, "response_column": name, "model": model.tool}
        fit["analysis_type"] = [
            *kinds,
            *(["curvature_test"] if exact else []),
            *(["lack_of_fit"] if replicated else []),
        ]
        why = f"The fit of {response['heading']}: its effects, its residuals, and each run against the others."
        plain = Ask("analyze_experiment", fit, why, name, model=model)
        bent = [_curved(runs, response, fit, model, square)] if square else []
        # A link opens the last fit of all the runs, and its settings are to be those of the table, not coded ones.
        asked += [plain, *bent] if exact else [*bent, plain]
    return asked


def _curved(runs: Runs, response: dict[str, Any], fit: dict[str, Any], model: Model, square: str) -> Ask:
    """Ask for a fit again with a term for the curvature: one square, or a sum of them, which stands for them all.

    The centre runs of a two-level design see the squares together and no one of them apart. Without the term, the
    curvature is in the residuals of the centre runs, and a single centre run then looks like a fault.
    """
    terms = [*model.terms, square, *(["Block"] if runs.block else [])]
    kinds = [kind for kind in fit["analysis_type"] if kind in ("effects", "coefficients", "residual_diagnostics")]
    again = dict(fit, model=" + ".join(terms), analysis_type=kinds)
    if not runs.two_level():  # a sum of squares is of the coded settings, where each factor counts alike
        again["design_matrix"] = _coded_rows(runs, response, fit)
    why = f"The fit of {response['heading']} with a term for curvature, so that a centre run is not taken for a fault."
    return Ask("analyze_experiment", again, why, response["name"], curved=True)


def _coded_rows(runs: Runs, response: dict[str, Any], fit: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the rows of a fit with each factor in coded units."""
    coded = [row for row, run in zip(runs.coded(), runs.rows, strict=True) if run[response["name"]] is not None]
    return [row | settings for row, settings in zip(fit["design_matrix"], coded, strict=True)]


def _reduced(runs: Runs, asked: list[Ask], report: str) -> list[Ask]:
    """Ask for a fit of the terms each table of a report lists, where they are not all the terms of the rules' model.

    To report the model without the terms that are not significant is the usual practice. Its standard errors, t ratios
    and p-values are not those of the richest model, and they are right.
    """
    first = {ask.response: ask for ask in asked if ask.model}
    found: dict[tuple[str, tuple[str, ...]], Ask] = {}
    for response, numbers in _printed(report, runs, list(first)) if report and not runs.parts else []:
        terms = tuple(dict.fromkeys(number.term for number in numbers))
        fit = first[response].input
        chosen = first[response].model
        if (chosen and set(terms) == set(chosen.terms)) or (response, terms) in found or len(found) == MOST_REDUCED:
            continue
        table, mains = fit["design_matrix"], set(terms)
        if not all(set(term.split(":")) <= mains for term in terms if not term.startswith("I(")):
            # A product without its factors means something else in other units, and a report's is in coded units.
            coded = [row for row, run in zip(runs.coded(), runs.rows, strict=True) if run[response] is not None]
            table = [row | settings for row, settings in zip(table, coded, strict=True)]
        again = dict(fit, design_matrix=table, model=" + ".join([*terms, *(["Block"] if runs.block else [])]))
        again["analysis_type"] = [kind for kind in fit["analysis_type"] if kind in ("effects", "coefficients")]
        listed = ", ".join(map(runs.headed, terms))[:300]
        why = f"The fit of {runs.heading(response)} with the terms that a table of the report lists: {listed}."
        found[response, terms] = Ask("analyze_experiment", again, why, response, terms=terms)
    return list(found.values())


#: The most that the sum may go with a product of two factors that the model leaves out.
MOST_SHARED = 0.2


def _square(runs: Runs, response: str) -> str:
    """Name the term that can show curvature in a fit that has none: the sum of the squared settings, coded.

    At the centre and the corners of a two-level design every square is the same, so one of them stands for the sum,
    and its t test is that of the centre runs. With settings typed as they were measured no two squares are the same,
    and the test of their sum is that test as nearly as the settings are the nominal ones. None ("") where the model
    holds its squares, where no run is off the corners, and where the sum goes with a term the model leaves out.
    """
    model = _model_of(runs, response)
    if runs.parts or model.kind == "quadratic":
        return ""
    if runs.two_level():
        named = next((name for name in runs.names if name != "I"), runs.names[0])
        return f"I({named} ** 2)" if any(_at_centre(runs, response)) else ""
    rows = [settings for settings, run in zip(runs.coded(), runs.rows, strict=True) if run[response] is not None]
    names = [name for name in model.terms if name in runs.names and name != "I" and runs.numeric(name)]
    names = [name for name in names if len({row[name] for row in rows}) > 2]
    if not names:
        return ""
    bend = np.sum([_columns_of([row[name] for row in rows], numeric=True) ** 2 for name in names], axis=0)
    held = [
        np.ones((len(rows), 1)),
        *_blocks_of(runs, [n for n, run in enumerate(runs.rows) if run[response] is not None]),
    ]
    held += [_product(runs, rows, term.split(":")) for term in model.terms]
    if np.ptp(bend) < LEAST_BEND or not _estimable([*held, bend]) or not _stands_alone(held, [bend]):
        return ""
    products = [pair for pair in combinations(runs.names, 2) if ":".join(pair) not in model.terms]
    if any(_goes_with(bend, _product(runs, rows, pair), held) for pair in products):
        return ""
    return f"I({' + '.join(f'{name} ** 2' for name in names)})"


def _at_centre(runs: Runs, response: str) -> list[bool]:
    """Say of each run with a result whether it is a centre run."""
    return [centre for centre, run in zip(runs.centre(), runs.rows, strict=True) if run[response] is not None]


def _product(runs: Runs, rows: list[dict[str, Any]], names: Iterable[str]) -> np.ndarray:
    """Return the columns of a term: the products of those of its factors."""
    columns = np.ones((len(rows), 1))
    for name in names:
        factor = _columns_of([row[name] for row in rows], runs.numeric(name))
        columns = np.hstack([columns[:, [at]] * factor for at in range(columns.shape[1])])
    return columns


def _goes_with(bend: np.ndarray, product: np.ndarray, held: list[np.ndarray]) -> bool:
    """Whether a column goes with a product of factors, past the model's own terms, so that it looks like it."""
    model = np.hstack(held)
    left, other = (x - model @ np.linalg.lstsq(model, x, rcond=None)[0] for x in (bend, product))
    sizes = np.linalg.norm(left) * np.linalg.norm(other, axis=0)
    real = np.linalg.norm(other, axis=0) > 1e-9 * max(1.0, float(np.linalg.norm(product)))
    return bool(np.any(np.abs(left.T @ other)[0][real] > MOST_SHARED * sizes[real]))


def _places(runs: Runs) -> list[int]:
    """Return each run's place in its block, in the table's order: 1, 2, 3 and so on in each block.

    The runs of a block were made together, so a factor that follows the order inside each block was not randomized.
    A table with no block is one block.
    """
    made: Counter[Any] = Counter()
    places = []
    for run in runs.rows:
        made[run.get("Block")] += 1
        places.append(made[run.get("Block")])
    return places


def _one_way(groups: list[np.ndarray]) -> np.ndarray:
    """Return the factors that change in one direction only over the runs of a group, the same one in every group."""
    steps = np.vstack([np.diff(group, axis=0) for group in groups])
    return np.flatnonzero(((steps >= 0).all(axis=0) | (steps <= 0).all(axis=0)) & steps.any(axis=0))


def _listed(groups: list[np.ndarray]) -> bool:
    """Whether runs are listed by their settings, as in standard order: one factor changes slowest, then a second.

    ``groups`` holds the settings of the runs in the order made: those of each block at first, and then the runs that
    the slower factors hold together. Of two factors that go one way, either can be taken for the slower one.
    """
    if not any(np.ptp(group, axis=0).any() for group in groups):
        return True
    slowest = _one_way(groups)[:1]
    return bool(slowest.size) and _listed(
        [group[group[:, at] == level] for group in groups for at in slowest for level in np.unique(group[:, at])]
    )


def _listed_in_parts(settings: np.ndarray, blocks: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """Return whether each order of the runs lists a plan of several parts, one part after another, by its settings.

    The runs of a block with the same factors at their middle are a part: the corners of a central composite design,
    its axial runs on one factor, or the four runs of a Box-Behnken design on two factors. A plan made twice has each
    part twice, and a run is of the second when its settings were run before; of three levels, each time is one part.
    Parts of one kind go the same way, as two runs by themselves always go one way. ``orders`` holds the runs in the
    order made, one order to a row.
    """
    middle = np.unique(np.isclose(settings, 0), axis=0, return_inverse=True)[1].reshape(-1)
    setting = np.unique(settings.round(9), axis=0, return_inverse=True)[1].reshape(-1)[orders]
    earlier = np.zeros_like(orders)
    for one in range(setting.max() + 1):
        here = setting == one
        earlier += np.where(here, np.cumsum(here, axis=1) - 1, 0)
    listed = np.zeros(len(orders), dtype=bool)
    for shape in (middle, np.zeros_like(middle)):
        kinds = shape.max() + 1
        parts = (blocks[orders] * (earlier.max() + 1) + earlier) * kinds + shape[orders]
        count = len(np.unique(parts[0]))
        if count == len(np.unique(blocks)):
            continue  # a plan of one part, which the order of all its runs is judged by
        together = np.sum(np.diff(parts, axis=1) != 0, axis=1) == count - 1  # no part is left and taken up again
        for at in np.flatnonzero(together & ~listed):
            ends = np.flatnonzero(np.diff(parts[at])) + 1
            groups = np.split(settings[orders[at]], ends)
            of = shape[orders[at]][[0, *ends]]
            listed[at] = all(
                _listed([group for group, kind in zip(groups, of, strict=True) if kind == one]) for one in set(of)
            )
    return listed


def _by_chance(runs: Runs) -> tuple[float, str, bool, bool]:
    """Return how often a random order follows the settings as closely, which factor does, and if it goes one way.

    The last is whether the runs are instead listed part by part, and no one factor follows them.

    A factor of a small design follows a random order closely more often than not: in 8 runs the largest correlation of
    three factors with the order is 0.5 or more in half of all random orders. So the order made is compared with random
    orders of the same runs, each block's runs kept in the block: by the largest correlation in size, and by whether
    the runs are listed by their settings, which in 8 runs the correlation alone cannot tell from chance. The axial
    runs of a response surface, listed first or last, hide the order of the others, so the runs with no factor at its
    middle are looked at alone too.
    """
    places, corner = np.array(_places(runs), dtype=float), ~np.array(runs.centre())
    settings = np.array([[row[name] for name in runs.names] for row in runs.coded()], dtype=float)[corner]
    within = np.unique([str(row.get("Block")) for row in runs.rows], return_inverse=True)[1]
    blocks = within[corner]
    scaled = settings - settings.mean(axis=0)
    scaled /= np.maximum(np.linalg.norm(scaled, axis=0), np.finfo(float).tiny)

    def follows(made: np.ndarray) -> np.ndarray:
        centred = made - made.mean(axis=1, keepdims=True)
        return np.abs(centred @ scaled) / np.maximum(np.linalg.norm(centred, axis=1), np.finfo(float).tiny)[:, None]

    def in_order(made: np.ndarray, rows: np.ndarray) -> list[np.ndarray]:
        each = [rows & (blocks == block) for block in np.unique(blocks[rows])]
        return [settings[these][np.argsort(made[these])] for these in each]

    def chance_listed(rows: np.ndarray) -> float:
        return (1 + sum(_listed(in_order(order, rows)) for order in orders)) / (1 + ORDERS)

    # Fixed draw: the random orders that the order made is compared with.
    draws = np.random.default_rng(0).random((ORDERS, len(places)))
    orders = np.empty_like(draws)
    for block in np.unique(within):  # the places of a block, dealt again to its runs
        orders[:, within == block] = draws[:, within == block].argsort(axis=1).argsort(axis=1) + 1.0
    orders, made = orders[:, corner], places[corner]
    # The order made is counted among them, so that no chance is zero.
    closest = follows(made[None])[0]
    chance = float((1 + np.sum(follows(orders).max(axis=1) >= closest.max() - 1e-9)) / (1 + ORDERS))
    every, cube = np.ones(len(settings), dtype=bool), ~np.isclose(settings, 0).any(axis=1)
    factor, one_way = int(closest.argmax()), _one_way(in_order(made, every))
    if one_way.size and _listed(in_order(made, every)):
        chance, factor = min(chance, chance_listed(every)), factor if factor in one_way else int(one_way[0])
    elif 0 < cube.sum() < len(cube) and _listed(in_order(made, cube)):
        alone = chance_listed(cube)  # of a few such runs a random order is often listed, and that says nothing
        chance = min(chance, alone) if alone <= LIMITS["run_order"][0] else chance
    in_time = blocks * (len(places) + 1)  # one block after another
    if _listed_in_parts(settings, blocks, (in_time + made).argsort()[None])[0]:
        by_part = float(
            (1 + _listed_in_parts(settings, blocks, (in_time + orders).argsort(axis=1)).sum()) / (1 + ORDERS)
        )
        if by_part <= LIMITS["run_order"][0] and by_part < chance:
            return by_part, runs.names[factor], False, True
    return chance, runs.names[factor], factor in one_way, False


def _rows_of(runs: Runs, response: str) -> list[int]:
    """Return the row of the table of each run a response's fit holds: the runs where it was measured."""
    return [number for number, row in zip(runs.numbers, runs.rows, strict=True) if row[response] is not None]


def _worst(fit: Fit) -> tuple[float, int] | None:
    """Return the largest externally studentized residual of a fit, in size, and which of its runs has it."""
    residuals = _judged(fit, "externally_studentized_residuals")
    return max(((abs(v), at) for v, at in residuals if abs(v) < math.inf), default=None)


def _judged(fit: Fit, measure: str) -> list[tuple[float, int]]:
    """Return a measure of each run whose residual says something: a run of leverage 1 is fitted whatever it gave."""
    diagnostics = fit.get("residual_diagnostics") or {}
    values, leverage = diagnostics.get(measure) or [], diagnostics.get("leverage") or []
    return [
        (value, at)
        for at, value in enumerate(values)
        if isinstance(value, int | float) and not (at < len(leverage) and 1 - leverage[at] < OWN**2)
    ]


# --------------------------------------------------------------------------- an answer, and what it rests on
@dataclass
class Answer:
    """One check's answer: its status, why, and the tool's numbers it rests on."""

    status: str
    reason: str
    evidence: tuple[dict[str, Any], ...] = ()
    means: str = ""  # the entry of ``MEANS`` its finding takes, where that is not the check's own


UNKNOWN = Answer("cannot_tell", "The call this check rests on gave nothing.")
NO_READER = Answer(
    "cannot_tell", "No language model read anything: this check takes a document's words, which no rule reads."
)
MISFIT = Answer(
    "cannot_tell",
    "The model does not fit, so its residuals cannot say whether a run is out of line or how the noise behaves. "
    "Fit a model that fits, and look again.",
)


def _ok(record: dict[str, Any] | None) -> dict[str, Any]:
    """Return a call's output when the tool gave one, and nothing when it did not."""
    given = record.get("output") if record and record.get("outcome") == "ok" else None
    return given if isinstance(given, dict) else {}


def _level(value: float, limits: tuple[float, float], under: bool = False) -> str:
    """Grade a number against a rule's two lines: ok, concern or problem."""
    concern, problem = limits
    if under:
        return "problem" if value <= problem else "concern" if value <= concern else "ok"
    return "problem" if value >= problem else "concern" if value >= concern else "ok"


def _figures(value: float, figures: int = 2) -> float:
    """Round to a few significant figures, as a review writes a number: the checker looks for it in the call.

    A number with more whole digits than ``figures`` is rounded to the unit instead: JSON writes 2200 with no
    mark of which of its digits were kept, so the checker reads it as exact to the unit
    (:func:`~process_improve.review.schema.within`), and 2194.29 quoted as 2200 was not the number of the call.
    """
    if math.isfinite(value) and abs(value) >= 10**figures:
        return float(round(value))
    return float(f"{value:.{figures}g}")


def _said(value: float) -> str:
    """Return a rounded number as the words of a review give it: in full, 2330952 and not 2.33095e+06."""
    return f"{_figures(value):.12g}"


def _cited(value: float, call: str, *key: str | int) -> dict[str, Any]:
    """Return a number as a review cites it: rounded, with the call that gave it and its place in that call's output.

    The checker reads the number at that place: without it, a 1 could be any of the 1s a call gives.
    """
    return {"value": _figures(value), "call": call, "key": list(key), "data": "D1"}


def _numbers(values: object) -> list[tuple[float, str | int]]:
    """Return the numbers among a tool's values, each with its name or its position.

    A term's value can be null where the runs cannot estimate it.
    """
    held = values.items() if isinstance(values, dict) else enumerate(values) if isinstance(values, list) else []
    return [(v, at) for at, v in held if isinstance(v, int | float)]


def _in_a_hundred(chance: float) -> str:
    """Return a chance as a reader takes it: how many times in 100."""
    if chance > 0.5:
        return "more often than not"
    return "less than once in 100" if chance < 0.01 else f"about {_times(round(100 * chance))} in 100"


def _times(count: int) -> str:
    return f"{count} time{'' if count == 1 else 's'}"


# --------------------------------------------------------------------------- the checks of the design
def _complete(runs: Runs) -> Answer:
    """Say whether each setting was run as often as the others: the centre runs aside, which are often repeated."""
    corners = [runs.settings(row) for row, centre in zip(runs.rows, runs.centre(), strict=True) if not centre]
    times = Counter(corners)
    # In a mixture some blends are repeated on purpose, such as the pure ones and the centroid.
    usual = 1 if runs.parts else Counter(times.values()).most_common(1)[0][0]
    odd = [f"{', '.join(map(_shown, point))} ({_times(count)})" for point, count in times.items() if count != usual]
    words = (
        f"The table holds {len(runs.rows)} runs at {len({runs.settings(row) for row in runs.rows})} different settings."
    )
    if odd:
        more = "; ..." if len(odd) > 3 else ""
        said = "These were run again" if runs.parts else f"Most settings were run {_times(usual)}, but not"
        words += f" {said}: {'; '.join(odd[:3])}{more}."
        words += "" if runs.parts else " A run may be missing, or a setting mistyped."
    if runs.left_out:
        words += f" {runs.left_out} row(s) with no setting for some factor were left out."
    words += " No rule knows which runs were planned, so it cannot say whether one is missing."
    return Answer("concern" if (odd and not runs.parts) or runs.left_out else "cannot_tell", words)


BALANCE = {
    "ok": "the factors are balanced and not correlated",
    "concern": "some terms are correlated, so their effects are known less precisely",
    "problem": "some terms are so correlated that their effects can hardly be told apart",
}


def _balance(design: dict[str, Any]) -> Answer | None:
    inflation = _numbers(design.get("vif"))
    if not inflation:
        return None
    worst, term = max(inflation)
    status = _level(worst, LIMITS["vif"])
    words = f"The largest variance inflation of a term is {_said(worst)}: {BALANCE[status]}."
    return Answer(status, words, (_cited(worst, "T1", "vif", term),))


ALIASED = {
    "problem": "a main effect is aliased with two-factor interactions",
    "concern": "two-factor interactions are aliased with one another",
    "ok": "no main effect or two-factor interaction is aliased with another",
}


def _aliasing(runs: Runs, design: dict[str, Any]) -> Answer | None:
    resolution, chains = design.get("resolution"), design.get("alias_structure") or []
    if isinstance(resolution, int):
        status = "problem" if resolution <= 3 else "concern" if resolution == 4 else "ok"
        words = f"A fractional factorial of resolution {design.get('roman', resolution)}: {ALIASED[status]}."
        if chains:
            more = "; ..." if len(chains) > 4 else ""
            words += f" The aliases: {'; '.join(runs.worded(str(chain)) for chain in chains[:4])}{more}."
        return Answer(status, words, ({"value": resolution, "call": "T1", "key": ["resolution"], "data": "D1"},))
    if "resolution" not in (design.get("notes") or {}):
        return None
    if "full factorial" in str(design["notes"]["resolution"]):  # the tool's own word for it, centre runs or not
        return Answer("ok", "The runs are a full two-level factorial: no effect is aliased with another.")
    words = "The runs are no regular fraction of a two-level factorial. "
    chosen = _model_of(runs)
    if chosen.kind == "main_effects":
        return Answer(
            "cannot_tell",
            words + "They cannot fit every two-factor interaction, and no rule lists which effects then go together.",
        )
    aside = ", the terms the blocks hide aside" if chosen.confounded else ""
    return Answer("ok", f"{words}They can fit every main effect and two-factor interaction{aside}.")


def _together(runs: Runs) -> dict[str, Answer]:
    """Say which settings move together in every run: whatever the model, the runs cannot tell their effects apart."""
    found = _model_of(runs).together
    if not found:
        return {}
    # The settings of the runs with no result can tell them apart: then it is the blanks that cost the effect.
    blanks = set(found) - set(_in_full(runs).together)
    where = "in every run with a result" if blanks else "in every run"
    said = [
        f"{runs.heading(name)} moves with {' and '.join(map(runs.heading, others))} {where}" for name, *others in found
    ]
    left = ", ".join(runs.heading(name) for name, *_ in found)
    words = f"{'; '.join(said)}, so the runs cannot tell their effects apart. The fits leave out {left}."
    words += " The runs with a blank result would tell them apart." if blanks else ""
    return {
        "balance": Answer("problem", words, means="together"),
        "aliasing": Answer("concern", words),
    }


def _blocking(runs: Runs) -> Answer:
    if not runs.block:
        return Answer("not_applicable", "The table names no blocks.")
    words = f"The table names blocks, and the fits hold them: {len({row['Block'] for row in runs.rows})} blocks."
    chosen = _model_of(runs)
    if hidden := chosen.confounded:
        if chosen.choice:
            words += " One blending term cannot be told from the blocks: the fits leave out "
            words += f"{runs.headed(hidden[0])}, and leaving out another would do as well."
            return Answer("concern", words)
        out = "" if set(hidden) >= set(chosen.terms) else ", and left out of the fits"
        words += f" Confounded with the blocks{out}: {', '.join(map(runs.headed, hidden))}."
        return Answer("concern", words + " A difference between the blocks and such an effect look the same.")
    return Answer("ok", words)


def _error(design: dict[str, Any]) -> Answer | None:
    freedom = design.get("degrees_of_freedom") or {}
    pure, residual = freedom.get("pure_error"), freedom.get("residual")
    if not isinstance(pure, int) or not isinstance(residual, int):
        return None
    if pure > 0:
        words, status, source = f"Repeated runs give {pure} degree(s) of freedom of pure error.", "ok", "pure_error"
    elif residual > 0:
        words = f"No setting is repeated. The noise is estimated from the {residual} degree(s) of freedom the model "
        words, status, source = words + "leaves, so a term the model lacks counts as noise.", "concern", "residual"
    else:
        words = "The model uses every run: nothing is left to estimate the noise from but the effects themselves."
        status, source = "problem", "residual"
    cited = {"value": freedom[source], "call": "T1", "key": ["degrees_of_freedom", source], "data": "D1"}
    return Answer(status, words, (cited,))


def _power(design: dict[str, Any]) -> Answer | None:
    power = _numbers(design.get("power"))
    if not power:
        return None
    least, term = min(power)
    words = "The table names no size of effect that matters. For an effect of twice the noise's standard deviation, "
    words += f"from low to high, the least power among the model's terms is {_said(least)}."
    return Answer(_level(least, LIMITS["power"], under=True), words, (_cited(least, "T1", "power", term),))


def _order(runs: Runs, trend: dict[str, Any], call: str) -> Answer:
    """Say whether a factor's settings follow the run order: a factor that does was not randomized."""
    if not runs.ordered:
        return Answer("cannot_tell", "The table does not say in what order the runs were made.")
    held = trend.get("column_correlation") or {}
    terms, matrix = held.get("terms") or [], held.get("matrix") or []
    if "RunOrder" not in terms:
        return Answer(
            "cannot_tell", "With a factor that is not a number, no rule compares the settings with the run order."
        )
    chance, factor, one_way, in_parts = _by_chance(runs)
    name, status = runs.heading(factor), _level(chance, LIMITS["run_order"], under=True)
    if one_way and status == "ok":
        status = "cannot_tell"
    words = {
        "ok": "No factor's settings follow the order of the runs more closely than in a random order.",
        "cannot_tell": f"The settings of {name} change in one direction only over the runs, and the runs are too few "
        "to tell that from a random order.",
        "concern": f"The settings of {name} partly follow the order of the runs.",
        "problem": f"The settings of {name} follow the order of the runs, as in a table listed in standard order: "
        f"a drift over the runs would look like an effect of {name}.",
    }[status]
    cited: tuple[dict[str, Any], ...] = ()
    if in_parts:
        words = "The runs are listed by their settings, one part of the plan after another, as in a table in standard "
        words += "order: that is the order of a plan, and not one drawn at random."
    elif matrix:  # the tool leaves it out where the factors and their interactions are more than 100 terms
        row, order = terms.index(factor), terms.index("RunOrder")
        found = _said(matrix[row][order])
        closest = f"The closest is {name}, with a correlation of {found}."
        words += f" {closest if status == 'ok' else f'The correlation of {name} with the run order is {found}.'}"
        cited = (_cited(matrix[row][order], call, "column_correlation", "matrix", row, order),)
    words += f" A random order of these runs follows their settings as closely {_in_a_hundred(chance)}."
    return Answer(status, words, cited)


def _design_checks(runs: Runs, design: dict[str, Any], trend: dict[str, Any], trend_call: str) -> dict[str, Answer]:
    """Answer the checks of the design: from the call that evaluated it (T1), and the call on its run order."""
    answers = {
        "runs_complete": _complete(runs),
        "balance": _balance(design),
        "aliasing": _aliasing(runs, design),
        "blocking": _blocking(runs),
        "randomization": _order(runs, trend, trend_call),
        "error_estimate": _error(design),
        "power": _power(design),
    }
    given = {check: answer for check, answer in answers.items() if answer}
    return given | (_of_a_mixture(runs) if runs.parts else _together(runs))


def _of_a_mixture(runs: Runs) -> dict[str, Answer]:
    """Answer the checks of the design that a mixture turns round: its parts cannot be balanced against one another."""
    parts = f"{', '.join(map(runs.heading, runs.parts))} are the parts of a mixture: they add up to {_said(runs.total)}"
    chosen = _model_of(runs)
    lost = ", ".join(map(runs.headed, [*chosen.confounded, *chosen.missing]))
    every = f"The runs can estimate a quadratic blending model without {lost}" if lost else ""
    every += ", or without another blending term in its place" if chosen.choice else ""
    blending = {
        "quadratic": Answer(
            "concern" if lost else "ok",
            f"{parts}. {every or 'The runs can estimate every term of a quadratic blending model'}.",
        ),
        "linear": Answer(
            "cannot_tell",
            f"{parts}. The runs can estimate a linear blending model only, and no rule lists which of the terms it "
            "leaves out go together.",
        ),
        "": Answer("cannot_tell", f"{parts}. The runs cannot estimate any of the blending models these rules know."),
    }
    return {
        "balance": Answer(
            "not_applicable",
            f"{parts}, so more of one is less of the others. Every such design has them correlated: that is no fault.",
        ),
        "aliasing": blending[chosen.kind],
        "power": Answer(
            "cannot_tell",
            f"{parts}. No part changes alone, so no rule says what effect of one would matter or how often it shows.",
        ),
    }


# --------------------------------------------------------------------------- the checks of one response's fit
def _curvature(name: str, fit: Fit, call: str, curved: Answer | None = None) -> Answer | None:
    if "curvature_test" not in fit:  # not asked: the settings are not those of two levels and their centre
        return curved
    curve = fit.get("curvature_test") or {}
    if isinstance(curve.get("error"), str):  # asked only of runs with centre runs, so they are not missing
        if curved:
            return curved
        return Answer("cannot_tell", f"{name}: the centre runs cannot show curvature. {curve['error']}")
    difference, p_value = curve.get("difference"), curve.get("p_value")
    if not isinstance(difference, int | float) or not isinstance(p_value, int | float):
        return None
    side = "more" if difference < 0 else "less"
    words = f"{name}: the centre runs average {_said(abs(difference))} {side} than the other runs"
    words += ", with the blocks and the factors' own effects allowed for" if curve.get("note") else ""
    cited = (
        _cited(difference, call, "curvature_test", "difference"),
        _cited(p_value, call, "curvature_test", "p_value"),
    )
    if p_value < P_VALUE:
        words += ", more than the noise explains: the response is curved, and the model has no term for it."
        return Answer("problem", words, cited)
    return Answer("ok", words + ", which the noise explains: no sign of curvature.", cited)


def _by_the_residual(runs: Runs, response: str, fit: Fit, call: str) -> Answer | None:
    """Judge the curvature by the fit that has a term for it, where no setting was repeated to give pure error."""
    if (fit.get("model_summary") or {}).get("rank_deficient") is not False:  # the blocks hide the curvature, or no fit
        return None
    square = _square(runs, response)
    rows = [(at, row) for at, row in enumerate(fit.get("coefficients") or []) if row.get("term") == square]
    if not rows or not isinstance(rows[0][1].get("coefficient"), int | float):
        return None
    (at, row), name = rows[0], runs.heading(response)
    difference, p_value = row["coefficient"], row.get("p_value")
    side = "more" if difference < 0 else "less"
    one = sum(_at_centre(runs, response)) == 1
    if runs.two_level():
        average = "run is" if one else "runs average"
        words = f"{name}: the centre {average} {_said(abs(difference))} {side} than the average of the other runs"
    else:
        words = (
            f"{name}: with each factor from -1 to +1, the result falls " if difference < 0 else f"{name}: with each "
        )
        words += "" if difference < 0 else "factor from -1 to +1, the result rises "
        words += f"by {_said(abs(difference))} for each unit that the sum of the squared settings grows"
    cited: tuple[dict[str, Any], ...] = (_cited(difference, call, "coefficients", at, "coefficient"),)
    if not isinstance(p_value, int | float):
        words += ". No setting was repeated and the model leaves nothing to estimate the noise from, so no rule can "
        return Answer("cannot_tell", words + "say whether the response is curved. Repeat a run at the centre.", cited)
    cited = (*cited, _cited(p_value, call, "coefficients", at, "p_value"))
    if p_value < P_VALUE:
        words += ", more than the noise the model leaves explains: the response is curved, and the model has no term "
        words += "for it." + (" One centre run cannot tell a curve from a fault of that run: repeat it." if one else "")
        return Answer("problem", words, cited)
    words += ", which the noise the model leaves explains: no sign of curvature."
    return Answer("ok", words + (" One centre run shows only a large curvature." if one else ""), cited)


def _seen(runs: Runs) -> Answer:
    """Say whether the settings can show curvature, where no fit tested it."""
    if runs.parts:
        if _model_of(runs).kind == "quadratic":
            words = "The model has terms for the pairs of the mixture's parts, so it can follow a curved response."
            return Answer("ok", words)
        words = "The runs are too few for a term for each pair of the mixture's parts, so the model cannot follow a "
        return Answer("concern", words + "blend that does better or worse than its parts alone give.")
    numeric = [name for name in runs.names if runs.numeric(name)]
    if not numeric:
        return Answer("not_applicable", "No factor is a number: the response has no curve between labels.")
    if _model_of(runs).kind == "quadratic":
        return Answer("ok", "Some factor has three settings or more, so the runs can see curvature in it.")
    asked = any(_square(runs, response["name"]) for response in runs.responses)  # a test was, and it gave nothing
    return UNKNOWN if asked else _unseen(runs, numeric)


def _unseen(runs: Runs, numeric: list[str]) -> Answer:
    """Say why the settings of a model with no square show no curvature: a count of the settings does not tell."""
    if any(len({row[name] for row in runs.rows}) > 2 for name in numeric):
        # Settings typed as they were measured are many, and near the two ends of the range all the same.
        if all(abs(row[name]) > MIDDLE for row in runs.coded() for name in numeric):
            words = "The settings lie near the two ends of each range and none near the middle, so the runs cannot see "
            return Answer("concern", words + "curvature: the model is a straight line between the ends.")
        words = "Some factor has three settings or more, but the runs cannot tell its curve from the other effects, so "
        return Answer("cannot_tell", words + "no test of curvature was made.")
    each = "Each factor" if len(numeric) == len(runs.names) else "Each factor that is a number"
    words = f"{each} has two settings and there are no centre runs, so the runs cannot see curvature: "
    return Answer("concern", words + "the model is a straight line between the two settings of each factor.")


MIDDLE = 0.7  # a coded setting that is no further from 0 is on the way to the middle of its range
UNTESTED = "nothing tested whether the model lacks a curved term"
EXACT = "the model uses every run, so it fits the results exactly"


def _exact(fit: Fit) -> bool:
    """Whether the model has a term for every run: no residual is left, so the fit cannot be judged by its own."""
    return (fit.get("model_summary") or {}).get("df_residual") == 0


def _too_few(runs: Runs, response: str) -> str:
    """Say that the results of one response estimate less than those of another can, or the runs with no blank."""
    model, all_runs = _model_of(runs, response), _in_full(runs)
    if model.missing:
        lost = ", ".join(map(runs.headed, model.missing))
        return f" Its blank results leave {lost} out of the model."
    if RICHEST_FIRST.index(model.kind) <= RICHEST_FIRST.index(all_runs.kind) or not model.kind:
        return ""
    count = sum(row[response] is not None for row in runs.rows)
    words = {"interactions": "main effects and two-factor interactions", "linear": "linear blending"}
    said = f" Its {count} results can estimate {words.get(model.kind, 'main effects')} only"
    return f"{said}, where the {len(runs.rows)} runs could estimate more."


def _in_full(runs: Runs) -> Model:
    return (_blending if runs.parts else _factorial)(runs, list(range(len(runs.rows))))


def _not_estimated(name: str, blend: bool, hidden: bool) -> Answer:
    """Say why no model the rules know can be estimated: of a mixture, beside the blocks, or for want of results."""
    if blend:
        return Answer("cannot_tell", f"{name}: the runs cannot estimate any of the blending models these rules know.")
    if hidden:
        words = f"{name}: every factor is confounded with the blocks, so no model tells an effect from a difference "
        return Answer("cannot_tell", words + "between the blocks.")
    words = f"{name}: the runs with a result are too few to estimate an effect for each factor."
    return Answer("problem", words, means="too_few")


def _model(name: str, fit: Fit, call: str, blend: bool = False, hidden: bool = False) -> Answer | None:
    summary, lack = fit.get("model_summary") or {}, (fit.get("lack_of_fit") or {}).get("p_value")
    if summary.get("rank_deficient"):
        return _not_estimated(name, blend, hidden)
    if _exact(fit):
        return Answer("cannot_tell", f"{name}: {EXACT}. Nothing is left to show whether it lacks a term.")
    if isinstance(lack, int | float) and lack < P_VALUE:
        words = f"{name}: the model does not fit. Its lack of fit is larger than the repeated runs' noise explains "
        return Answer("problem", words + f"(p-value {_said(lack)}).", (_cited(lack, call, "lack_of_fit", "p_value"),))
    explained = summary.get("r_squared")
    if not isinstance(explained, int | float):
        return None
    words = f"{name}: no sign that the model lacks a term. It explains {_said(100 * explained)}% of the variation."
    return Answer("ok", words, (_cited(explained, call, "model_summary", "r_squared"),))


def _residuals(name: str, fit: Fit, call: str, responses: int = 1) -> Answer | None:
    checks = fit.get("residual_diagnostics") or {}
    if _exact(fit):
        return Answer("cannot_tell", f"{name}: {EXACT}. Every residual is zero, and says nothing of the noise.")
    if not checks:
        return None
    if "shapiro_wilk" in checks and (checks["shapiro_wilk"] or {}).get("statistic") is None:
        said = "The model fits every run exactly, so its residuals say nothing of the noise."
        return Answer("cannot_tell", f"{name}: {said}")
    here = "residual_diagnostics"
    doubts, cited = [], []
    # The p-value of a test on these runs: the published one of Shapiro and Wilk is for independent values, and the
    # residuals of a small design are not.
    tests = {
        "shapiro_wilk": ("p_value_by_simulation", "they are not close to normal"),
        "breusch_pagan": ("p_value", "their spread changes with the factors"),
        "run_order": ("p_value", "they depend on one another in run order"),
    }
    given = {test: (checks.get(test) or {}).get(key) for test, (key, _) in tests.items()}
    made = {test: float(p_value) for test, p_value in given.items() if isinstance(p_value, int | float)}
    for test, p_value in made.items():
        # So that these tests doubt a sound table once in 20, and not once for each test of each response
        if p_value < P_VALUE / (len(made) * responses):
            doubts.append(tests[test][1])
            cited.append(_cited(p_value, call, here, test, tests[test][0]))
    if doubts:
        return Answer(
            "concern", f"{name}: the residuals raise {len(doubts)} doubt(s): {', and '.join(doubts)}.", tuple(cited)
        )
    # A test the runs cannot give, as of the spread with every setting run twice and a term for each, says nothing.
    subjects = {
        "shapiro_wilk": "normal noise",
        "breusch_pagan": "an even spread",
        "run_order": "independence in run order",
    }
    passed = [subjects[test] for test in made]
    if _few(fit) or not passed:
        few = _few(fit) or "no test can be made on these runs"
        return Answer("cannot_tell", f"{name}: {few} to tell by its residuals whether the noise is normal or even.")
    return Answer("ok", f"{name}: the residuals raise no doubt in the tests for {_and(passed)}.")


def _few(fit: Fit) -> str:
    """Say that a model leaves too few degrees of freedom for the noise to call its residuals sound, if it does."""
    freedom = (fit.get("model_summary") or {}).get("df_residual")
    if not isinstance(freedom, int) or freedom >= LEAST_FREEDOM:
        return ""
    return f"the model leaves {freedom} degree{'' if freedom == 1 else 's'} of freedom for the noise, too few"


def _and(words: Sequence[str]) -> str:
    """Return a list of words as a sentence gives it: a, b and c."""
    return " and ".join(filter(None, [", ".join(words[:-1]), *words[-1:]]))


def _effects(fit: Fit) -> dict[str, float]:
    """Return a fit's effect for each term: the change from low to high, or the coefficient where no effect is given."""
    rows = fit.get("coefficients") or []
    kept = {str(r["term"]): r["coefficient"] for r in rows if not str(r.get("term")).startswith(("Intercept", "Block"))}
    return {term: value for term, value in (fit.get("effects") or kept).items() if isinstance(value, int | float)}


def _effect_key(fit: Fit, term: str) -> list[str | int]:
    """Return where a fit holds a term's effect: among its effects, or its coefficient where no effect is given."""
    if fit.get("effects"):
        return ["effects", term]
    rows = fit.get("coefficients") or []
    return ["coefficients", next(at for at, row in enumerate(rows) if str(row.get("term")) == term), "coefficient"]


@dataclass
class Furthest:
    """The run of a fit that stands furthest out of line, and the grade that gives."""

    status: str
    at: int  # the run with the largest externally studentized residual
    chance: float  # that one of the runs of a sound table has a residual as large, for one of its responses
    tied: tuple[int, ...] = ()  # the runs of which one is out of line, in 95 of 100 cases: see ``_suspects``
    clear: bool = True  # that run is likelier than all the others together


def _suspects(judged: list[tuple[float, int]], leverage: list[float], freedom: int) -> tuple[tuple[int, ...], float]:
    """Return the runs that hold 95% of the chance to be the one out of line, if one is, and the chance of the first.

    In a small design a wrong result moves the residuals of other runs too, and the largest can be another run's: with
    the four factors of a 2^(4-1) and three centre runs, in 2 of 10 tables with a run wrong by ten times the noise.
    The chance of a run is that of Box and Tiao (1968, Biometrika 55, 119-129) with the shift of the run unknown: it
    rises as the sum of squares that is left without the run falls, and as its leverage rises.
    """
    sizes = np.array([value for value, _ in judged])
    log_odds = (freedom - 1) / 2 * np.log1p(sizes**2 / (freedom - 1))
    if leverage:
        log_odds -= 0.5 * np.log(1 - np.array([leverage[at] for _, at in judged]))
    chances = np.exp(log_odds - log_odds.max()).round(9)  # two runs of one size in the order of the table
    order = np.argsort(-chances, kind="stable")
    enough = int(np.searchsorted(np.cumsum(chances[order]) / chances.sum(), 0.95))
    runs = tuple(judged[place][1] for place in order if chances[place] >= chances[order[enough]])
    return runs, float(chances[order[0]] / chances.sum())


def _furthest(fit: Fit, responses: int = 1) -> Furthest | None:
    """Grade the run of a fit that stands furthest out of line.

    An externally studentized residual follows Student's t on one degree of freedom fewer than the model leaves, so how
    large is large depends on the runs and on the model: with 2 degrees of freedom left, the largest of 8 runs is
    above 4 in a third of sound tables. The chance is Bonferroni's for the largest of all the runs judged, over the
    responses of the table.
    Cook's distance is quoted and sets no grade: in a small design every run has a high leverage, and some run
    a distance of 0.5.
    """
    worst = _worst(fit)
    freedom = (fit.get("model_summary") or {}).get("df_residual")
    if worst is None or not isinstance(freedom, int) or freedom < 2:
        return None
    size, at = worst
    judged = _judged(fit, "externally_studentized_residuals")
    chance = 2 * len(judged) * responses * float(stats.t.sf(size, freedom - 1))
    finite = [(value, run) for value, run in judged if abs(value) < math.inf]
    tied, first = _suspects(finite, fit["residual_diagnostics"].get("leverage") or [], freedom)
    status = _level(chance, LIMITS["out_of_line"], under=True)
    return Furthest(status, at, min(chance, 1.0), tied, clear=first > 0.5 and tied[0] == at)


def _which_row(rows: list[int], clear: bool) -> tuple[str, str]:
    """Name the row that is out of line, and say when another may be the wrong one: ``clear`` is ``Furthest``'s."""
    if clear:
        others = " or ".join(f"row {row}" for row in rows[1:NAMED_MOST])
        others = others if len(rows) <= NAMED_MOST else f"one of {len(rows) - 1} more"
        return f"Row {rows[0]}", f", though {others} may be the wrong one" if len(rows) > 1 else ""
    if len(rows) <= NAMED_MOST:
        return f"Row {' or row '.join(map(str, rows))}", ", and the model cannot say which of them"
    likeliest = _and([str(row) for row in rows[:NAMED_MOST]])
    return "One row", f", and the model cannot say which: rows {likeliest} are the likeliest of {len(rows)}"


def _outliers(
    runs: Runs,
    response: str,
    first: tuple[str, Fit],
    second: tuple[str, Fit, int] | None,
    curved: tuple[str, Fit] | None,
) -> Answer | None:
    """Say whether a run is out of line, and what the fit gives without it: ``second`` is that fit, and its call.

    Where centre runs can show curvature, a run is out of line only when it is with a term for the curvature and
    without: the milder answer of the two fits is the one given.
    """
    call, fit = first
    found = _furthest(fit, len(runs.responses))
    if curved:
        with_term = _furthest(curved[1], len(runs.responses))
        if with_term is None or found is None:
            words = f"{runs.heading(response)}: with a term for the curvature that the runs can show, the model "
            return Answer("cannot_tell", words + "leaves too little to judge one run against the others.")
        if WORST_FIRST.index(with_term.status) >= WORST_FIRST.index(found.status):
            (call, fit), found = curved, with_term
    if found is None:
        few = _few(fit)
        words = f"{runs.heading(response)}: {few} to tell one run from the others."
        return Answer("cannot_tell", words) if few else None
    here = "residual_diagnostics"
    residual = fit[here]["externally_studentized_residuals"][found.at]
    far, where = max(_judged(fit, "cooks_distance"), default=(0.0, None))
    rows = _rows_of(runs, response)
    row = rows[found.at]
    which, unsure = _which_row([rows[at] for at in found.tied], found.clear)
    status = "cannot_tell" if found.status == "ok" and _few(fit) else found.status
    words = {
        "ok": "No run is out of line",
        "cannot_tell": f"{_few(fit)} to tell one run from the others",
        "concern": f"{which} of the table stands apart from the others{unsure}",
        "problem": f"{which} of the table is out of line with the others{unsure}",
    }[status]
    words = f"{runs.heading(response)}: {words}. The largest externally studentized residual is {_said(residual)}"
    cited = [_cited(residual, call, here, "externally_studentized_residuals", found.at)]
    if where is not None:  # the tool gave a Cook's distance
        words += f", and the largest Cook's distance {_said(far)}"
        cited.append(_cited(far, call, here, "cooks_distance", where))
    words += f". A sound table has a residual as large {_in_a_hundred(found.chance)}."
    leverage = fit[here].get("leverage") or []
    if beyond := len(leverage) - len(_judged(fit, "leverage")):
        words += f" {beyond} of the {len(leverage)} runs could not be judged: "
        words += f"the fit goes through {'each' if beyond > 1 else 'it'} whatever its result."
    without = second if second and second[2] == row and found.status != "ok" else None
    with_it, less = _effects(fit), _effects(without[1]) if without else {}
    with_it = {term: value for term, value in with_it.items() if not curved or term != _square(runs, response)}
    if runs.parts and not fit.get("effects"):  # a blending coefficient is the response of a pure part, and no effect
        with_it = {}
    term = max(with_it, key=lambda t: abs(with_it[t]), default=None)
    if without and term in less:
        was, now = with_it[term], less[term]
        kind = "effect" if fit.get("effects") else "coefficient"
        words += f" Without row {row} the largest {kind}, of {runs.headed(term)}, is {_said(now)}; "
        words += f"with it, {_said(was)}." + (" Its sign changes." if was * now < 0 else "")
        cited += [_cited(now, without[0], *_effect_key(without[1], term)), _cited(was, call, *_effect_key(fit, term))]
    return Answer(status, words, tuple(cited))


def _by_lenth(runs: Runs, error: Answer, judged: list[tuple[str, str, Fit]]) -> Answer:
    """Say which effects stand out from the others, where the model leaves nothing to estimate the noise from.

    ``judged`` holds each response with Lenth's method for it, and the call. The method takes the noise from the small
    effects, on the understanding that most of them are none, so the check is a concern and no finding. An effect
    stands out by its p-value for all the effects at once: by that for one effect, some effect of pure noise stands
    out in a quarter of 2^(5-1) tables.
    """
    found, cited = [], []
    for response, call, fit in judged:
        effects = (fit.get("lenth_method") or {}).get("effects") or []
        chances = [effect.get("p_value_simultaneous") for effect in effects]
        if not chances or not all(isinstance(chance, int | float) for chance in chances):
            continue
        beyond = [runs.headed(e["term"]) for e, chance in zip(effects, chances, strict=True) if chance < P_VALUE]
        least = min(range(len(chances)), key=chances.__getitem__)
        found.append(
            f"{runs.heading(response)}: "
            + (f"{_and(beyond)} stand{'s' if len(beyond) == 1 else ''} out" if beyond else "no effect stands out")
            + f"; the least p-value of an effect, for all of them at once, is {_said(chances[least])}."
        )
        cited.append(_cited(chances[least], call, "lenth_method", "effects", least, "p_value_simultaneous"))
    if not cited:
        return error
    words = [error.reason]
    if error.status != "problem":  # the design leaves noise to estimate, and the runs with a result do not
        names = _and([runs.heading(response) for response, _, _ in judged])
        words.append(f"For {names} the model uses every run with a result, and leaves nothing to estimate it from.")
    words.append("Lenth's method judges the effects against one another, taking most of them for none.")
    return Answer("concern", " ".join([*words, *found]), (*error.evidence, *cited))


def _fit_checks(
    runs: Runs,
    fits: dict[str, tuple[str, Fit]],
    second: dict[str, tuple[str, Fit, int]],
    curved: dict[str, tuple[str, Fit]],
) -> dict[str, Answer]:
    """Answer the checks of the analysis, from each response's fit: the worst response sets the status.

    ``second`` holds, for a response with a run far out of line, the fit without that run: its call, what the
    call gave, and the row of the table that was left out. ``curved`` holds, for a two-level design with centre
    runs, the fit with a term for the curvature.
    """
    said: dict[str, list[Answer]] = {"curvature": [], "model": [], "residuals": [], "outliers": []}
    for response, (call, fit) in fits.items():
        name = runs.heading(response)
        bent = curved.get(response)
        curvature = _curvature(name, fit, call, _by_the_residual(runs, response, bent[1], bent[0]) if bent else None)
        model = _model(name, fit, call, bool(runs.parts), bool(_model_of(runs, response).confounded))
        if model:
            model.reason += _too_few(runs, response)
        if curvature and curvature.status == "problem" and model and model.status == "ok":
            model = Answer("problem", f"{name}: the model has no term for the curvature that the runs show.")
        if model and model.status == "ok" and curvature is None and _seen(runs).status == "cannot_tell":
            model.reason = model.reason.replace("no sign that the model lacks a term", UNTESTED)
        of_this = {
            "curvature": curvature,
            "model": model,
            "residuals": _residuals(name, fit, call, len(runs.responses)),
            "outliers": _outliers(runs, response, (call, fit), second.get(response), bent),
        }
        for check, answer in of_this.items():
            said[check] += [answer] if answer else []
    found = {}
    for check, answers in said.items():
        if answers:
            status = min((answer.status for answer in answers), key=WORST_FIRST.index)
            cited = tuple(each for answer in answers for each in answer.evidence)[:12]
            means = next((answer.means for answer in answers if answer.status == status), "")
            found[check] = Answer(status, " ".join(answer.reason for answer in answers), cited, means)
    if "problem" in (found.get("curvature", UNKNOWN).status, found.get("model", UNKNOWN).status):
        found |= {
            check: MISFIT for check in ("residuals", "outliers") if check in found and found[check].status != "ok"
        }
    if "curvature" not in found:
        found["curvature"] = _seen(runs)
    return found


# --------------------------------------------------------------------------- a document's numbers
SENTENCE = re.compile(r"[^.!?\n]*(?:\.\d[^.!?\n]*)*[.!?]?")
#: The words a document uses for each statistic of a fit, and the kind of number it is.
STATISTICS = {
    "r_squared_adj": (r"adjusted\s+r|r.{0,3}adj", "r_squared"),
    "r_squared_pred": (r"predicted\s+r|r.{0,3}pred", "r_squared"),
    "r_squared": (r"r\s*-?\s*squared|r\s*(?:\^\s*2|2|²)", "r_squared"),
    "f_statistic": (r"\bf\b|f[- ]?(?:ratio|value|statistic)", "f_ratio"),
    "mse_residual": (r"mean\s+square|mse", "mean_square"),
    "p_value": (r"\bp\b|p[- ]?value", "p_value"),
    "effects": (r"effect", "effect"),
    "coefficient": (r"coefficient|estimate", "coefficient"),
    "std_error": (r"standard\s+error|std\.?\s*err", "standard_error"),
    "t_value": (r"\bt\b|t[- ]?(?:ratio|value|statistic)", "t_ratio"),
}


def _cells_of(line: str) -> list[str]:
    """Return the cells of a line that is a row of a table: a bar or a tab between them. No cell if it is none."""
    if "\t" in line:  # a bar is then of a heading, such as Pr(>|t|), and the first cell can be empty
        return [cell.strip() for cell in line.split("\t")]
    return [cell.strip() for cell in line.strip().strip("|").split("|")] if "|" in line else []


Tables = list[tuple[list[str], list[tuple[str, list[str]]], str]]
#: A line that is of the table it touches: its caption, or a footnote.
BESIDE = re.compile(r"(?i)^[\W_]*(?:table|tab\.|notes?)\b|^[*†‡]")


def _tables(document: str) -> Tables:
    """Return each table of a document: the cells of its first row; each later row, as its line and its cells; and the
    caption and the footnote that touch it.
    """
    found: Tables = []
    block: list[tuple[str, list[str]]] = []
    above = before = ""
    for line in [*document.splitlines(), ""]:
        cells = _cells_of(line)
        if block and len(cells) != len(block[0][1]):  # the table ends here
            beside = " ".join(each for each in (above, line) if BESIDE.search(each))
            found += [(block[0][1], block[1:], beside)] if len(block) > 1 else []
            block = []
        if len(cells) > 1 and not all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):  # not Markdown's rule
            above = above if block else before
            block.append((line.strip().strip("|").strip(), cells))
        before = line
    return found


def _term(cell: str, runs: Runs) -> str | None:
    """Return the term a cell names, as the tools name it: ``B x A`` is ``A:B``, and ``A²`` is ``I(A ** 2)``."""
    known = {str(c[key]).lower(): c["name"] for c in runs.factors for key in ("heading", "name")}
    squared = re.fullmatch(r"(.+?)\s*(?:²|\^\s*2|\*\*\s*2)", cell.strip())
    parts = [squared[1]] * 2 if squared else re.split(r"\s+x\s+|[×*:]", cell)  # noqa: RUF001
    names = [known.get(part.strip().lower()) for part in parts]
    if None in names:
        return None
    if len(names) == 2 and names[0] == names[1]:
        return f"I({names[0]} ** 2)"
    return ":".join(sorted({name for name in names if name}, key=runs.names.index))


def _of_response(header: list[str], runs: Runs, responses: list[str]) -> str:
    """Return the response a table is of, by its headings; none ("") when it does not say."""
    named = [
        name for name in responses if any(readings.without_name(cell, runs.heading(name)) != cell for cell in header)
    ]
    chosen = named if len(named) == 1 else responses if len(responses) == 1 else []
    return chosen[0] if chosen else ""


def _columns(runs: Runs, response: str, header: list[str], beside: str = "") -> list[readings.Column | None]:
    """Return what each column of a table holds, by its heading; none for the terms, and for one that is not read."""
    units = next((column.get("units") for column in runs.responses if column["name"] == response), None)
    named = [runs.heading(response), str(units or "")]
    return [None, *readings.columns_of(header[1:], named, beside)]


def _printed(document: str, runs: Runs, responses: list[str]) -> list[tuple[str, list[readings.Printed]]]:
    """Return the numbers of each table of effects of a document, with the response the table is of."""
    found = []
    for header, rows, beside in _tables(document):
        response = _of_response(header, runs, responses)
        numbers = _placed(runs, rows, _columns(runs, response, header, beside)) if response else []
        found += [(response, numbers)] if numbers else []
    return found


def _placed(
    runs: Runs, rows: list[tuple[str, list[str]]], columns: list[readings.Column | None]
) -> list[readings.Printed]:
    """Return the numbers of one table that the rules can place, by what its columns hold."""
    freedom = next((at for at, column in enumerate(columns) if column and column.key == "freedom"), None)
    given = {
        cells[0]: float(cells[freedom])
        for _, cells in rows
        if freedom is not None and _term(cells[0], runs) and re.fullmatch(r"\d+(?:\.\d+)?", cells[freedom])
    }
    # A column of ones holds the degrees of freedom of the terms, and not those of the error they are tested against.
    given = {} if set(given.values()) <= {1.0} else given
    said = [[cells[at] for _, cells in rows if _term(cells[0], runs)] for at in range(len(columns))]
    held = [[cell for cell in each if cell.strip("-–. ").lower() not in ("", "n/a")] for each in said]  # noqa: RUF001
    tests = [(len(each), sum("<" in cell for cell in each)) for each in held]
    return [
        readings.Printed(line, cells[0], term, column, cells[at], place, given.get(cells[0]), *tests[at])
        for place, (line, cells) in enumerate(rows)
        if (term := _term(cells[0], runs))
        for at, column in enumerate(columns)
        if column and column.key in readings.CALLED and NUMBER.fullmatch(cells[at])
    ]


def _unread(document: str, runs: Runs, responses: list[str], made: list[dict[str, Any]]) -> tuple[str, bool]:
    """Say what of the tables of effects was not read, and whether numbers that a fit gives can then be wrong unseen.

    They can where a table has no value of a term that was read, and where it has no headings. A table whose headings
    name no statistic at all, such as one of the factors' levels, says nothing of a fit, but where it lists products of
    factors and no other table gives their numbers; nor does the F ratio of an analysis of variance count as such a
    value, whose p-value is read.
    """
    said: dict[str, None] = {}
    no_value = False
    headings: dict[str, None] = {}
    placed = any(claim["kind"] in ("effect", "coefficient") for claim in made)
    for header, rows, beside in _tables(document):
        response = _of_response(header, runs, responses)
        cells = [row for _, row in rows if _term(row[0], runs)] if response else []
        columns = _columns(runs, response, header, beside) if cells else []
        kinds = {column.key for column in columns if column}
        numbers = [at for at in range(1, len(columns)) if any(NUMBER.fullmatch(row[at]) for row in cells)]
        if numbers and not kinds:
            bare = _term(header[0], runs) is not None and all(NUMBER.fullmatch(header[at]) for at in numbers)
            named = f"its headings ({', '.join(header)}) name no statistic these rules know"
            said[" A table with no headings was not read." if bare else f" A table was not read: {named}."] = None
            crossed = any(len(readings.names_of(_term(row[0], runs) or "")) > 1 for row in cells)
            no_value |= bare or (crossed and not placed)  # a table of levels has no row for a product of factors
            continue
        blank = [at for at in numbers if not columns[at]]
        headings |= dict.fromkeys(header[at] for at in numbers if not (known := columns[at]) or known.key == "variance")
        no_value |= bool(blank) and not kinds & {*readings.VALUES, "variance"}
    if headings:
        named = ", ".join(f"'{heading}'" for heading in headings)
        said[f" The column{'s' if len(headings) > 1 else ''} headed {named} {_was(len(headings))} not read."] = None
    if not placed and any(_gives_an_effect(sentence, runs) for sentence in SENTENCE.findall(document)):
        said[" An effect given in a sentence was not read: the rules read a table of effects."] = None
        no_value = True
    return "".join(said), no_value


def _was(count: int) -> str:
    return "were" if count > 1 else "was"


def _gives_an_effect(sentence: str, runs: Runs) -> bool:
    """Whether a sentence gives a number for the effect of a term: "the effect of A was 3.2", or its like."""
    one = "|".join(re.escape(factor["heading"]) for factor in runs.factors)
    term = rf"(?:the\s+)?(?:{one})(?:\s*(?:,|and|x|×|\*|:|by)\s*(?:the\s+)?(?:{one}))*"  # noqa: RUF001
    value = rf"(?:about\s+|only\s+|approximately\s+)?{NUMBER.pattern}"
    ties = (
        rf"\beffects?\s+(?:of|for)\s+{term}(?:\s+on\s+(?:the\s+)?\w+)?\s*(?:was|were|is|are|=|:|\()\s*{value}",
        rf"(?<!\w){term}\s+(?:had|has|have|gave|showed)\s+(?:an?\s+)?(?:\w+\s+)?effects?\s+of\s+{value}",
        rf"(?<!\w){term}\s+effect\s*(?:was|is|=|:|of)\s*{value}",
    )
    return any(re.search(tie, sentence, re.IGNORECASE) for tie in ties)


def _of_term(fit: Fit, key: str, term: str) -> tuple[float, list[str | int]] | None:
    """Return a fit's number for a term, and its place in the fit. None if the fit has none.

    The number is the term's effect, or a statistic of its coefficient.
    """
    found: list[tuple[Any, list[str | int]]]
    if key == "effects":
        found = [(value, ["effects", name]) for name, value in (fit.get("effects") or {}).items() if name == term]
    else:
        rows = enumerate(fit.get("coefficients") or [])
        found = [(row.get(key), ["coefficients", at, key]) for at, row in rows if row.get("term") == term]
    return found[0] if len(found) == 1 and isinstance(found[0][0], int | float) else None


def _table_claims(document: str, fits: dict[str, list[tuple[str, Fit]]], runs: Runs) -> list[dict[str, Any]]:
    """Compare the numbers of a document's tables of effects with the fit's: reproduced, or not the same.

    A number is such a claim when its row starts with a term of the model, by the factors' headings, and its
    column is headed by the word for a statistic of a term. So the rule knows what the number is of, and
    :mod:`~process_improve.review.readings` says what it is to the fit's.

    A table does not say which model it is of. So of the fits of its response, the table is compared with the one that
    gives the most of its numbers as they are, and then by a reading.
    """
    made: list[dict[str, Any]] = []
    for response, numbers in _printed(document, runs, list(fits)):
        tried = [_against(numbers, call, fit, runs, response) for call, fit in fits[response]]
        made += max(tried, key=_agreed)
    return made


def _agreed(made: list[dict[str, Any]]) -> tuple[int, int]:
    """Count the claims of a table that are a fit's as they stand or are rounded, and those that are by a reading."""
    causes = Counter(claim.get("cause") for claim in made)
    return causes[None] + causes["source_rounding"], causes["method"]


def _against(numbers: list[readings.Printed], call: str, fit: Fit, runs: Runs, response: str) -> list[dict[str, Any]]:
    """Return the claims a fit makes of a table's numbers; none for a term the fit lacks."""
    held = {at: _of_term(fit, printed.key, printed.term) for at, printed in enumerate(numbers)}
    given = {at: found for at, found in held.items() if found}
    ratios = {printed.term: _of_term(fit, "t_value", printed.term) for printed in numbers}
    labels = {name: len({row[name] for row in runs.rows}) for name in runs.names if not runs.numeric(name)}
    table = readings.Table(
        numbers,
        {at: value for at, (value, _) in given.items()},
        {printed.term: found[0] if (found := ratios[printed.term]) else math.nan for printed in numbers},
        _in_other_units(fit),
        frozenset(name for name, count in labels.items() if count == 2),
        (fit.get("model_summary") or {}).get("df_residual"),
        {factor["name"]: factor["heading"] for factor in runs.factors},
    )
    notes = readings.judge(table)
    made = []
    for at, (value, place) in given.items():
        printed = numbers[at]
        statistic = "Effect" if printed.key == "effects" else printed.key.replace("_", " ").capitalize()
        claim: dict[str, Any] = {"quantity": f"{statistic} of {printed.row} on {runs.heading(response)}"[:120]}
        claim |= {"kind": STATISTICS[printed.key][1], "stated": {"text": _quoted(printed.line, printed.cell)}}
        claim["printed"] = printed.cell
        given_as = {"call": call, "key": place, "data": "D1"}
        note = notes[at]
        exact = readings.number(printed.cell)
        if readings.rounds_to(value, printed.cell):  # the checker does not see the zeros that a cell ends with
            claim |= {"recomputed": {"value": exact if same(value, exact) else _figures(value, 6)} | given_as}
            made.append(claim | {"status": "reproduced"} | ({"note": note} if note else {}))
            continue
        cause = "unexplained" if readings.is_open(note) or readings.is_wrong(note) else "method"
        cause = "source_rounding" if note == readings.BY_HAND else cause
        claim |= {"recomputed": {"value": _figures(value, 6)} | given_as, "status": "differs"}
        made.append(claim | {"cause": cause, "note": note})
    return made


def _in_other_units(fit: Fit) -> dict[str, dict[str, readings.Row]]:
    """Return a fit with its factors in the units of the table, and from 0 to 1."""
    rows = {str(row["term"]): row for row in fit.get("coefficients") or [] if row.get("term") != "Intercept"}
    freedom = (fit.get("model_summary") or {}).get("df_residual")
    ranges = {name: (ends.get("low"), ends.get("high")) for name, ends in (fit.get("factor_coding") or {}).items()}
    ranges = {name: ends for name, ends in ranges.items() if all(isinstance(end, int | float) for end in ends)}
    if not rows or not freedom or not all(isinstance(row.get("std_error"), float) for row in rows.values()):
        return {}
    units = {
        "natural": {name: ((low + high) / 2, (high - low) / 2) for name, (low, high) in ranges.items()},
        "from 0 to 1": dict.fromkeys({name for term in rows for name in readings.names_of(term)}, (0.5, 0.5)),
    }
    held = fit.get("estimate_correlations") or {}
    return {way: readings.recoded(rows, held, each, freedom) for way, each in units.items() if each}


Candidate = tuple[float, dict[str, Any], str, str, tuple[str, ...]]


def _candidates(call: str, fit: Fit, name: str, runs: Runs) -> list[Candidate]:
    """List a fit's numbers a sentence may print: (value, its call and place, what it is, its kind, its words)."""
    found: list[Candidate] = []
    response = runs.heading(name)

    def words(term: str) -> tuple[str, ...]:
        return tuple(rf"(?<!\w){re.escape(runs.heading(part))}(?!\w)" for part in term.split(":"))

    for key, value in (fit.get("model_summary") or {}).items():
        if key in STATISTICS and isinstance(value, int | float):
            pattern, kind = STATISTICS[key]
            where = {"call": call, "key": ["model_summary", key], "data": "D1"}
            found.append((value, where, f"{key.replace('_', ' ')} of {response}", kind, (pattern,)))
    for term, value in _effects(fit).items() if fit.get("effects") else []:
        what = f"Effect of {runs.headed(term)} on {response}"
        where = {"call": call, "key": ["effects", term], "data": "D1"}
        found.append((value, where, what, "effect", (STATISTICS["effects"][0], *words(term))))
    return found


def claims(document: str, fits: dict[str, list[tuple[str, Fit]]], runs: Runs) -> list[dict[str, Any]]:
    """Compare a document's numbers with the fits' numbers: a claim for each number the rules can place.

    A number in a table of effects is placed by its row and its column (``_table_claims``). A number in a
    sentence is placed when a fit gave the same number, to the decimals the document prints, and the sentence
    holds the words for it: the statistic's name, and the factors' for an effect. Nothing else in the document is
    a claim: a rule cannot tell a result from a setting or a page number. ``fits`` holds each response's fits: that of
    the rules' own model, then those of the terms a table of the document lists.
    """
    pool = [each for name, made in fits.items() for call, fit in made for each in _candidates(call, fit, name, runs)]
    made = _table_claims(document, fits, runs)
    used: set[tuple[str, str]] = set()
    prose = "\n".join(line for line in document.splitlines() if len(_cells_of(line)) < 2)
    for sentence in filter(None, (found.group().strip() for found in SENTENCE.finditer(prose))):
        for printed in NUMBER.findall(sentence):
            value = readings.number(printed)
            near = [c for c in pool if same(c[0], value) and readings.rounds_to(c[0], printed)]
            hits = [c for c in near if all(re.search(w, sentence, re.IGNORECASE) for w in c[4])]
            if len({hit[2] for hit in hits}) != 1 or (hits[0][2], printed) in used:  # two fits can give one number
                continue
            _, where, what, kind, _ = hits[0]
            used.add((what, printed))
            claim = {
                "quantity": what[:120],
                "kind": kind,
                "stated": {"text": _quoted(sentence, printed)},
                "printed": printed,
            }
            made.append(claim | {"recomputed": {"value": value} | where, "status": "reproduced"})
    return [{"id": f"C{at}"} | claim for at, claim in enumerate(made[:MOST_CLAIMS], 1)]


def _quoted(sentence: str, printed: str) -> str:
    """Return the sentence as a quotation: whole, or the part around the number when it is too long."""
    if len(sentence) <= QUOTED_MOST:
        return sentence
    start = max(0, min(sentence.index(printed) - QUOTED_MOST // 2, len(sentence) - QUOTED_MOST))
    return sentence[start : start + QUOTED_MOST].strip()


# --------------------------------------------------------------------------- the review
#: What each check that fails means for the reader, and what to do: a finding's title, consequence and action.
MEANS = {
    "balance": (
        "The factors are correlated",
        "Effects of correlated terms are known less precisely, and one can pass for another.",
        "Check the settings of each run against the plan; add runs that break the correlation.",
    ),
    "together": (
        "Some settings move together",
        "A change in one is always a change in another, so an effect found for one may be the other's.",
        "Add runs that change one and not the others. If that cannot be, as with the two parts of a blend, study one.",
    ),
    "too_few": (
        "The results are too few for the factors",
        "The effects of the factors cannot all be told apart.",
        "Add runs, or study fewer factors.",
    ),
    "aliasing": (
        "Effects are aliased",
        "An effect the analysis gives to one term may belong to a term it is aliased with.",
        "Name the aliases beside each effect, and add runs (a foldover) to tell apart the ones that matter.",
    ),
    "randomization": (
        "The settings follow the run order",
        "A drift over the runs cannot be told from the effect of the factor that follows the order.",
        "State the order the runs were made in. If it was this order, repeat some runs in a random order.",
    ),
    "error_estimate": (
        "No estimate of the noise",
        "No effect can be tested against a noise that was estimated apart from the effects.",
        "Repeat some runs, the centre for example, or fit a smaller model.",
    ),
    "curvature": (
        "The response is curved",
        "A model of straight lines predicts wrongly between the settings, and the best settings may be at no corner.",
        "Add runs that can estimate the curved terms: axial runs, to make a central composite design.",
    ),
    "power": (
        "The runs may miss an effect that matters",
        "An effect of twice the noise's standard deviation would often go undetected: 'no effect' is weak evidence.",
        "Add replicates, or say which size of effect matters and how large the noise is.",
    ),
    "model": (
        "The model does not fit",
        "Conclusions and predictions from this model are not reliable.",
        "Fit a model with the terms the data ask for, or add runs that can estimate them.",
    ),
    "outliers": (
        "A run is out of line",
        "One run can move an effect or hide it.",
        "Check the record of each row named. Report the analysis with the run and without it.",
    ),
}
NOT_CHECKED = [
    "The document's sentences and conclusions: no language model read them.",
    "Whether the runs are the ones that were planned, and which design the document names.",
    "A number of the document that the rules could not place: a rule cannot tell a result from a setting.",
]


def _shown(value: object) -> str:
    """Write a cell of the table: a whole number with all its digits, and any other with 15, which leaves no noise.

    So 20261201.0 is 20261201, which is not the next day's, and 0.1 + 0.2, as a workbook's formula gives it, is 0.3. A
    whole number past :data:`LONGEST_WHOLE` has 15 digits too: the page sends the nearest number it can hold.
    """
    if not isinstance(value, int | float) or isinstance(value, bool):
        return str(value)
    if abs(value) <= LONGEST_WHOLE and value == int(value):
        return str(int(value))
    return f"{value:.15g}"


def text_of(table: dict[str, Any]) -> str:
    """Write the table as tab-separated text: the document a review of a table alone quotes."""
    columns = [str(c.get("name") or f"Column {at}") for at, c in enumerate(table["columns"], 1)]
    rows = ["\t".join("" if cell is None else _shown(cell) for cell in row) for row in table["rows"]]
    return "\n".join(["\t".join(columns), *rows])


def document_of(table: dict[str, Any], report: str = "") -> str:
    """Return the text a review by rule quotes, which the checker holds it to: the table, then the report."""
    return f"{text_of(table)}\n\n{report}" if report else text_of(table)


def _cell(cell: object) -> float | str:
    """Return a cell as a review holds it: a number, or a text that is not empty."""
    if isinstance(cell, int | float) and not isinstance(cell, bool):
        return cell
    return str(cell if cell is not None else "") or "-"


def _reading(runs: Runs, table: dict[str, Any], design: dict[str, Any], state: str) -> dict[str, Any]:
    """Describe what the rules took the table to be: its factors, its responses, its design, and the table itself."""

    def factor(each: dict[str, Any]) -> dict[str, Any]:
        # in the table's own order, whatever order the runs were made in: a categorical factor's first and last value
        values = [row[each["name"]] for _, row in sorted(zip(runs.numbers, runs.rows, strict=True), key=lambda r: r[0])]
        numeric = runs.numeric(each["name"])
        low, high = (min(values), max(values)) if numeric else (values[0], values[-1])
        said = {"name": each["heading"], "column": each["heading"], "kind": "numeric" if numeric else "categorical"}
        return said | {"low": _shown(low), "high": _shown(high)} | _units(each)

    header = text_of(table).splitlines()[0]
    rows = [[_cell(cell) for cell in row[:40]] for row in table["rows"][:400]]
    data = {
        "id": "D1",
        "origin": "printed",
        "where": {"text": header[:QUOTED_MOST]},
        "columns": header.split("\t")[:40],
    }
    return {
        "objective": "Not read: the rules take the table as the reader named its columns.",
        "state": state,
        "factors": [factor(each) for each in runs.factors],
        "responses": [{"name": each["heading"]} | _units(each) for each in runs.responses],
        "design_stated": None,
        "design_found": _design_found(runs, design),
        "datasets": [data | {"rows": rows}],
    }


def _units(column: dict[str, Any]) -> dict[str, str]:
    return {"units": str(column["units"])[:120]} if column.get("units") else {}


def _design_found(runs: Runs, design: dict[str, Any]) -> str:
    centre, points = sum(runs.centre()), len({runs.settings(row) for row in runs.rows})
    what = f"A design in {len(runs.names)} factors at {points} settings"
    if runs.parts:
        beside = len(runs.names) - len(runs.parts)
        what = f"A mixture of {len(runs.parts)} parts" + (f" and {beside} other factor(s)" if beside else "")
        what += f" at {points} settings"
    if runs.two_level() and _model_of(runs).kind != "quadratic":
        corners = points - bool(centre)
        fraction = f"fractional factorial of resolution {design['roman']}" if design.get("roman") else "design"
        kind = "full factorial" if corners == 2 ** len(runs.names) else fraction
        what = f"A two-level {kind} in {len(runs.names)} factors: {corners} settings"
    return f"{what}, {len(runs.rows)} runs" + (f", {centre} of them at the centre." if centre else ".")


def _findings(
    checks: list[dict[str, Any]], wrong: list[dict[str, Any]], means: dict[str, str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Write a finding for each check that found a problem, and one for the printed numbers that are wrong."""
    failed = [check for check in checks if check["status"] == "problem" and means[check["id"]] in MEANS]
    if {"curvature", "model"} <= {check["id"] for check in failed}:  # one cause: the model lacks the curved terms
        failed = [check for check in failed if check["id"] != "model"]
    findings = []
    for check in failed:
        title, consequence, action = MEANS[means[check["id"]]]
        found = {"severity": "limits_conclusion", "title": title, "detail": check["reason"], "evidence": [check["id"]]}
        findings.append(found | {"consequence": consequence, "action": action})
    if wrong:  # the least serious kind of finding, so it comes last
        printed = [
            f'{c["quantity"]}: the document prints "{c["stated"]["text"]}", '
            f"the tools give {c['recomputed']['value']:.12g}"
            for c in wrong[:3]
        ]
        found = {"severity": "presentation", "title": "A printed number is not the one the table gives"}
        odd = dict.fromkeys(c["note"] for c in wrong if not c["note"].endswith(readings.MISPRINT))
        found |= {"detail": " ".join(["; ".join(printed) + ".", *odd]), "evidence": [c["id"] for c in wrong[:12]]}
        found |= {"consequence": "A reader who relies on the printed number is misled."}
        findings.append(
            found | {"action": "Check each such number against the data, and say which model it was computed with."}
        )
    steps = [{"action": MEANS[means[each["id"]]][2], "reason": MEANS[means[each["id"]]][1]} for each in failed]
    return [{"id": f"F{at}"} | found for at, found in enumerate(findings, 1)], steps[:12]


def _as_analyzed(made: list[dict[str, Any]], unread: str, no_value: bool) -> Answer:
    """Say how many of a document's numbers the fits give, how many they give by a reading, and which are wrong.

    The three are counted apart. A reading that no heading states is an assumption, and so are numbers that no reading
    gives: neither is an answer that all is well.
    """
    plain = sum(claim["status"] == "reproduced" for claim in made)
    words = f"Of the document's numbers that the rules could place, {plain} {_are(plain)} those these fits give."
    noted = [claim for claim in made if claim.get("note")]
    wrong = [claim for claim in noted if readings.is_wrong(claim["note"])]
    still = [claim for claim in noted if readings.is_open(claim["note"])]
    notes = list(dict.fromkeys(claim["note"] for claim in noted if claim not in still and claim not in wrong))
    words += "".join(f" {note}" for note in notes)
    differ = [claim for claim in still if claim["status"] == "differs"]
    for claims_, said in ((wrong, "wrong"), (differ, "not given by any fit here")):
        if claims_:
            listed = "; ".join(claim["quantity"] for claim in claims_[:3]) + ("; ..." if len(claims_) > 3 else "")
            words += f" {len(claims_)} {_are(len(claims_))} {said}: {listed}."
    mixed = [claim["note"] for claim in wrong if claim["note"].endswith(readings.MIXED)]
    words += "".join(f" {note}" for note in dict.fromkeys([*mixed, *(claim["note"] for claim in still)])) + unread
    if wrong:
        return Answer("concern", words)
    sure = all(readings.is_stated(note) for note in notes)
    return Answer("ok" if sure and not still and not no_value else "cannot_tell", words)


def _are(count: int) -> str:
    return "is" if count == 1 else "are"


def _refused(runs: Runs, asked: list[Ask], trace: Trace) -> list[str]:
    """Say of each response whose fit was made and gave nothing that the fit failed, with the tool's own reason."""
    first = [ask for ask in asked if ask.model]
    said = []
    for ask in first:
        record = trace.get(ask.id)
        if record and not _ok(record):
            output = record.get("output")
            reason = output.get("error") if isinstance(output, dict) else None
            said.append(f"The tool did not fit {runs.heading(ask.response)}: {reason or 'it gave nothing'}"[:1500])
    return said


def write(table: dict[str, Any], trace: Trace, report: str = "") -> dict[str, Any]:
    """Write the review of a table from what its calls gave. ``report`` is a report whose numbers to compare."""
    runs = read(table)
    document = document_of(table, report) if report else ""
    asked = _asked(runs, trace, report)
    design = _ok(trace.get("T1"))
    order = next((ask.id for ask in asked[1:] if ask.tool == "evaluate_design"), "")
    gave = [(ask, _ok(trace.get(ask.id))) for ask in asked if ask.response]
    fits = {ask.response: (ask.id, fit) for ask, fit in gave if fit and ask.model}
    curved = {ask.response: (ask.id, fit) for ask, fit in gave if fit and ask.curved}  # each by the response's name
    second = {ask.response: (ask.id, fit, ask.without) for ask, fit in gave if fit and ask.without}
    answers = {"design_as_stated": NO_READER} | _design_checks(runs, design, _ok(trace.get(order)), order)
    answers |= _fit_checks(runs, fits, second, curved) if fits else {}
    judged = [(ask.response, ask.id, fit) for ask, fit in gave if fit and ask.lenth]
    if judged and "error_estimate" in answers:
        answers["error_estimate"] = _by_lenth(runs, answers["error_estimate"], judged)
    reduced = [
        (ask.response, (ask.id, fit))
        for ask, fit in gave
        if ask.terms and fit and not (fit.get("model_summary") or {}).get("rank_deficient")
    ]
    tried = {name: [fit, *(each for response, each in reduced if response == name)] for name, fit in fits.items()}
    made = claims(document, tried, runs) if document else []
    unread, no_value = _unread(document, runs, list(fits), made) if document else ("", False)
    wrong = [claim for claim in made if readings.is_wrong(claim.get("note", ""))]
    if made:
        answers["data_as_analyzed"] = _as_analyzed(made, unread, no_value)
    elif document and fits:
        words = "No number of the document was placed among the numbers of these fits."
        answers["data_as_analyzed"] = Answer("cannot_tell", words + unread)
    refused = _refused(runs, asked, trace)
    absent = Answer("not_applicable", "The table holds no result to fit.")
    if refused and not fits:
        absent = Answer("cannot_tell", " ".join(refused))
    elif fits:
        absent = Answer("not_applicable", "No document was given beside the table.")
    checks = []
    means: dict[str, str] = {}  # the entry of ``MEANS`` that each check's finding takes
    for check in CHECKS:
        of_a_fit = check in ("curvature", "model", "residuals", "outliers") and not fits
        answer = answers.get(check) or (absent if of_a_fit or check == "data_as_analyzed" else UNKNOWN)
        means[check] = answer.means or check
        checks.append(
            {"id": check, "status": answer.status, "reason": answer.reason[:1500], "evidence": list(answer.evidence)}
        )
    findings, steps = _findings(checks, wrong, means)
    count = Counter(check["status"] for check in checks)
    summary = "Written by fixed rules from what the tools computed: no language model read this. "
    summary += f"Of the {len(checks)} checks: nothing wrong in {count['ok']}, a concern in {count['concern']}, "
    summary += f"a problem in {count['problem']}, {count['cannot_tell']} left to a reader, "
    summary += f"{count['not_applicable']} not applicable."
    causes = Counter(claim.get("cause") for claim in made)
    summary += f" {causes[None]} number(s) of the document were reproduced" if document else ""
    summary += f", and {causes['method']} more by a reading of the table" if causes["method"] else ""
    summary += "." if document else ""
    state = "analysis_done" if made or no_value else "data_no_analysis" if fits or refused else "plan_only"
    return {
        "schema_version": "0.2",
        "title": runs.title,
        "summary": summary,
        "findings": findings,
        "reading": _reading(runs, table, design, state),
        "checks": checks,
        "claims": made,
        "conclusions": [],
        "next_steps": steps,
        "not_checked": [*NOT_CHECKED, *refused],
    }


def by_rule(table: dict[str, Any], report: str = "") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Make every call the rules ask for, and write the review: (review, the trace's lines)."""
    runs = read(table)
    trace: Trace = {}
    while new := [
        each for each in plan(runs, trace, report) if each["id"] not in trace
    ]:  # a result can ask for another call
        trace |= {each["id"]: calls.run(each["tool"], each["input"], each["id"]) for each in new}
    return write(table, trace, report), list(trace.values())


def main(argv: list[str]) -> int:
    """Write the review of a table, and its trace."""
    if len(argv) not in (3, 4):
        print(__doc__)
        return 1
    table = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    document = Path(argv[3]).read_text(encoding="utf-8") if len(argv) == 4 else ""
    review, records = by_rule(table, document)
    Path(argv[1]).write_text(json.dumps(review, indent=1) + "\n", encoding="utf-8")
    Path(argv[2]).write_text("".join(json.dumps(record, default=str) + "\n" for record in records), encoding="utf-8")
    print(f"Wrote {argv[1]} and {argv[2]}: {len(records)} calls.")
    return 0
