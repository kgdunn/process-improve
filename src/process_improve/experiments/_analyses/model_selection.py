# (c) Kevin Dunn, 2010-2026. MIT License.
"""Stepwise model selection with effect heredity, scored by AICc (ENG-02, #639).

The search moves one term at a time, taking whichever single addition or removal
improves the score most, and stops when no move helps. Two rules keep it sensible
for designed experiments:

- **Strong heredity.** An interaction ``A:B`` may enter only once ``A`` and ``B`` are
  in, and a square ``I(A ** 2)`` only once ``A`` is; a main effect may leave only
  when no interaction or square built on it remains. A caller may free the squares
  from it (``square_heredity=False``): a factor whose best setting is in the middle of
  its range has a square and no main effect.
- **AICc**, ``AIC + 2K(K + 1) / (N - K - 1)``, by default, where ``K = p + 1``
  counts the ``p`` regression coefficients and the error variance (Hurvich and
  Tsai 1989; Burnham and Anderson 2002, section 2.4). It equals AIC when the runs
  far outnumber the terms, and is infinite once ``N - p - 2 <= 0``, so in a
  supersaturated design (more factors than runs) the search cannot buy a smaller
  residual with ever more terms. AIC and BIC count ``K`` the same way.

The search starts from the full candidate model (backward) when the runs can
estimate every term of it and leave at least two residual degrees of freedom. It
starts from the intercept alone (forward) when the runs are too few for that, as in a
screening or supersaturated design.

Between the two lie the designs whose runs are enough but whose candidates are
aliased with each other, as ``A:B`` and ``C:D`` are in a half fraction run twice, or
the squares of a two-level factorial with center runs; and those where the runs
estimate a candidate only in part, as an interaction of two categories whose levels
never all meet. Started from all of them, neither of an aliased pair could leave,
since the model fits as well without either one. So the search is run twice, and the
better result kept: forward from none, where the first of an aliased pair to enter is
the one whose main effects are in; and backward from the candidates the runs estimate
together, those named first, which finds an interaction one of whose main effects is
not active, as forward cannot.

A candidate that adds nothing to what every model holds is no candidate: an
interaction confounded with the blocks, or the square of a factor run at two levels,
which is the intercept again. Of two moves that score the same, the search takes the
one that leaves the term named first in the model, so the result does not depend on
rounding.

A Scheffe mixture model has no intercept, since the components sum to 1: every
linear blending term stays in, and the search chooses among the non-linear blending
terms (``x1:x2``, and ``x1:x2:x3`` for the special cubic). A formula analyzed as a
mixture model is searched the same way, over its own terms. So are mixture components
beside process factors: a formula over them without an intercept is searched over its
own terms, and a standard model is the mixture-process model of that order
(:func:`~process_improve.experiments.designs_mixture_process.mixture_process_model`),
whose process main effects enter through the products ``x1:T``. A categorical factor
beside the components is coded in ``L - 1`` columns, as ``analyze_experiment`` codes it.

Any other formula is searched over its own terms too, each one free to enter once
every term of the formula that it contains is in: ``A:B`` after ``A`` and ``B``,
``A:B:C`` after those and ``A:B``, ``A:C`` and ``B:C`` as well, and ``I(A ** 2)``
after ``A``. A categorical factor enters and leaves whole, all its contrasts at once,
and has no square. The blocks of a blocked design are in every model the search
scores: left out, their differences would go to the residual and hide real effects.

**By p-value** (``criterion="p_value"``, #1588) the same candidates are searched under the
same heredity, one term at a time, by the partial F test of each term: the test of what
the term adds to the model that holds the others. Going forward, the term with the
smallest p-value enters while that p-value is below ``p_enter``; going backward, the term
with the largest leaves while it is above ``p_leave``; ``"mixed"`` is Efroymson's stepwise
regression (1960), which enters a term and then lets any term leave that the entry has
made redundant. A test of one term named beforehand holds its level. A search does not:
it takes the best of many tests at each step, so it finds a term in pure noise more often
than ``p_enter`` says. How often is a property of the runs and the thresholds, not of the
response, since the F tests do not depend on the response's location or scale. So the
search is run on responses of pure noise on the same runs, and the result says how often
it selected a term (``familywise_error_rate``).
"""

from __future__ import annotations

import itertools
import numbers
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import dmatrix
from scipy import special

from process_improve.experiments._analyses._shared import with_block_contrasts
from process_improve.experiments._analyses.mixture import _mixture_components, spans_constant
from process_improve.experiments.designs_mixture_constrained import (
    SCHEFFE_DEGREE,
    SCHEFFE_MODELS,
    cubic_difference_term,
)
from process_improve.experiments.designs_mixture_process import (
    PROCESS_MODELS,
    ReducedRankFormula,
    mixture_process_model,
)
from process_improve.experiments.designs_utils import BLOCK_COL

_INFORMATION_CRITERIA = ("aicc", "aic", "bic")
_CRITERIA = (*_INFORMATION_CRITERIA, "p_value")
_DIRECTIONS = ("forward", "backward", "mixed")

#: Responses of pure noise the search by p-value is run on. A rate found from them has a standard
#: error of 0.011 at most, and of 0.005 near 0.05.
_NOISE_DRAWS = 2000

#: A residual sum of squares below this fraction of the response's is none: the model fits exactly.
_NO_RESIDUAL = 1e-24

#: The numbers held in the bases a scorer keeps, before it drops them and starts again (64 MB).
_MOST_KEPT = 8_000_000

#: The searches on noise that go backward together, at a time: each holds a matrix of the terms' size.
_AT_ONCE = 250

#: A whole power of one column, as a formula writes it: ``I(A ** 2)``.
_POWER = re.compile(r"I\((\w+) \*\* \d+\)")

#: Two scores closer than this are the same score: the difference is rounding, not the data.
_SAME_SCORE = 1e-9

#: Two p-values are the same when they differ by less than this fraction of themselves.
_SAME_P = 1e-9


@dataclass(frozen=True)
class _Term:
    """A candidate model term and the terms it needs in the model before it (strong heredity)."""

    name: str
    parents: frozenset[str]


@dataclass(frozen=True)
class _PValues:
    """A search by p-value: its direction, its two thresholds, and the level its error rate is solved at."""

    direction: str
    p_enter: float
    p_leave: float
    alpha: float


def selection_rule(
    criterion: str, direction: str | None, p_enter: float | None, p_leave: float | None, alpha: float
) -> str | _PValues:
    """Check how the terms are to be chosen; return the criterion as :func:`_run_model_selection` takes it.

    An information criterion is its name. ``"p_value"`` is the direction of the search, ``"mixed"``
    unless given, and its thresholds, each ``alpha`` unless given. An option the search would not
    use is refused: left to pass, it would look as if it had been applied. A mixed search needs
    ``p_enter <= p_leave``: a term with a p-value between the two would enter and leave without end.
    """
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {', '.join(_CRITERIA)}; got {criterion!r}.")
    options = {"direction": direction, "p_enter": p_enter, "p_leave": p_leave}
    search = f"criterion={criterion!r}"
    if criterion != "p_value":
        unused = list(options)
    else:
        direction = "mixed" if direction is None else direction
        if direction not in _DIRECTIONS:
            raise ValueError(f"direction must be one of {', '.join(_DIRECTIONS)}; got {direction!r}.")
        unused = {"forward": ["p_leave"], "backward": ["p_enter"], "mixed": []}[direction]
        search += f" and direction={direction!r}"
    if given := [f"{name}={options[name]!r}" for name in unused if options[name] is not None]:
        raise ValueError(
            f"{', '.join(given)}: a search with {search} does not use {'it' if len(given) == 1 else 'them'}."
        )
    if not isinstance(direction, str):
        return criterion
    enter, leave = (alpha if p is None else p for p in (p_enter, p_leave))
    for name, value in (("p_enter", enter), ("p_leave", leave)):
        if not (isinstance(value, numbers.Real) and 0 < value < 1):
            raise ValueError(f"{name} must be a number in (0, 1); got {value!r}.")
    if direction == "mixed" and enter > leave:
        raise ValueError(
            f"direction='mixed' needs p_enter <= p_leave; got p_enter={enter!r} and p_leave={leave!r}. A term "
            "with a p-value between the two would enter and leave without end."
        )
    return _PValues(direction, enter, leave, alpha)


@dataclass(frozen=True)
class _Formula:
    """An explicit formula as the search needs it.

    ``terms`` holds each term of the formula, less its intercept and its blocks, as the codes of its factors:
    ``("A",)``, ``("A", "B")`` for ``A:B``, ``("I(A ** 2)",)``. ``mixture`` says the formula was analyzed as a
    mixture model, or holds the constant without an intercept over mixture components beside process factors,
    so its linear blending terms stay in and it has no intercept; ``intercept`` says whether any other formula
    has one.
    """

    terms: list[tuple[str, ...]]
    mixture: bool = False
    intercept: bool = True


def _formula_terms(terms: list[tuple[str, ...]]) -> list[_Term]:
    """Give each term of a formula the terms of the formula it needs in the model before it.

    A term needs every other term whose factors are among its own, and a whole power of a column needs the
    column: so an interaction follows its main effects and the interactions inside it, and a square its main
    effect, wherever the formula has them. A term the formula leaves out is not needed.
    """
    names = [":".join(codes) for codes in terms]
    sets = [frozenset(codes) for codes in terms]
    candidates = []
    for name, codes in zip(names, sets, strict=True):
        below = {other for other, inside in zip(names, sets, strict=True) if inside < codes}
        power = _POWER.fullmatch(name)
        if power and power[1] in names:
            below.add(power[1])
        candidates.append(_Term(name, frozenset(below)))
    return candidates


def _candidate_terms(
    factors: list[str], model: str | None, *, square_heredity: bool = True, categorical: Collection[str] = ()
) -> list[_Term]:
    """Terms the search may use: main effects, plus 2FIs for interactions, plus squares for quadratic.

    For a Scheffe model, the non-linear blending terms (the linear ones are always in). A square
    needs its main effect in the model only with ``square_heredity``, and a ``categorical`` factor
    has none: a category has no square.
    """
    if model in SCHEFFE_MODELS:
        blends = [
            _Term(":".join(combo), frozenset())
            for size in range(2, SCHEFFE_DEGREE[model] + 1)
            for combo in itertools.combinations(factors, size)
        ]
        if model == "scheffe_cubic":
            blends += [_Term(cubic_difference_term(a, b), frozenset()) for a, b in itertools.combinations(factors, 2)]
        return blends
    terms = [_Term(f, frozenset()) for f in factors]
    if model == "main_effects":
        return terms
    terms += [_Term(f"{a}:{b}", frozenset({a, b})) for a, b in itertools.combinations(factors, 2)]
    if model == "quadratic":
        numeric = [f for f in factors if f not in categorical]
        terms += [_Term(f"I({f} ** 2)", frozenset({f} if square_heredity else ())) for f in numeric]
    return terms


def _mixture_process_terms(
    components: list[str], process: list[str], model: str, categorical: Collection[str]
) -> list[_Term]:
    """Terms the search may use on mixture-process data: the mixture-process ``model`` less its linear blending terms.

    They are searched free of heredity, as a Scheffe model's are: a process main effect enters
    through the products ``x_i:z_k``, so ``z_k:z_l`` and ``I(z_k ** 2)`` have no term ``z_k`` to need.
    """
    levels = dict.fromkeys(categorical, ())  # only which factors are categorical matters here: they have no square
    terms = mixture_process_model(components, process, model, levels).terms
    return [_Term(name, frozenset()) for name in (":".join(a.code for a in t) for t in terms) if name not in components]


def _coded(formula: str, categorical: Collection[str]) -> str:
    """Return ``formula`` with each ``categorical`` factor coded in ``L - 1`` columns wherever it appears.

    ``analyze_experiment`` codes the factors beside mixture components so (see
    :class:`~process_improve.experiments.designs_mixture_process.ReducedRankFormula`): with no intercept,
    patsy would give a categorical factor a column for every level wherever the term below it is missing,
    and those columns would add up to ones the blends already span. Any other formula is returned as it is.
    """
    return ReducedRankFormula(formula, list(categorical)) if categorical else formula


class _Scorer:
    """Score subsets of terms.

    ``fixed`` names the terms every model keeps: the linear blending terms of a mixture model, and the
    blocks. Every model has an intercept unless ``intercept`` is false, as for a mixture model, whose
    blending terms make up the constant. A term of several columns, a categorical factor or an interaction
    with one, is scored whole.

    Each term is coded by patsy on its own, a categorical factor with a column for every level. Coded within
    a formula, a term's columns depend on the other terms there: the second of two categorical factors is a
    column short where the first holds the constant, and a slope within each level (``P:x``) is one short
    where ``x`` is a term. The model of some terms is the span of their columns, so with each term coded in
    full a subset is scored as the model patsy fits when given those terms alone, whichever subset it is.
    The columns of a model are then more than its rank; the coefficients counted are its rank. A factor in
    ``categorical``, beside mixture components, is coded in ``L - 1`` columns wherever it appears, as
    ``analyze_experiment`` fits it there.

    ``terms`` holds the candidates the search may use: those given, less any that adds nothing to what every
    model keeps. The runs cannot tell such a term from the blocks or the intercept, so no model is better
    for it, and left in it would hold its parents in the model with it.
    """

    def __init__(
        self,
        design_df: pd.DataFrame,
        y: np.ndarray,
        terms: list[_Term],
        criterion: str,
        fixed: Sequence[str] = (),
        *,
        intercept: bool = True,
        categorical: Collection[str] = (),
    ) -> None:
        def coded(term: str) -> np.ndarray:
            return np.asarray(dmatrix(_coded(f"0 + {term}", categorical), design_df), dtype=float)

        blocks = [np.ones((len(y), int(intercept))), *(coded(name) for name in [*fixed, *(t.name for t in terms)])]
        ends = np.cumsum([block.shape[1] for block in blocks])
        spans = [np.arange(end - block.shape[1], end) for block, end in zip(blocks, ends, strict=True)]
        self._x = np.column_stack(blocks)
        self._fixed = [*itertools.chain.from_iterable(spans[: 1 + len(fixed)])]
        self._y, self._n, self._criterion = y, len(y), criterion
        always = self._rank(self._fixed)
        columns = dict(zip((t.name for t in terms), spans[1 + len(fixed) :], strict=True))
        told = {name for name, span in columns.items() if self._rank([*self._fixed, *span]) > always}
        self.terms = [_Term(t.name, t.parents & told) for t in terms if t.name in told]
        self._columns = {t.name: columns[t.name] for t in self.terms}
        # Coded together, the terms have as many columns as coefficients: where the runs give them all, the
        # candidates are estimable in full, and not only in part (a category's level some runs never meet).
        kept = [*fixed, *(t.name for t in self.terms)]
        together = dmatrix(_coded(" + ".join(kept if intercept else ["-1", *kept]) or "1", categorical), design_df)
        every = [*self._fixed, *itertools.chain.from_iterable(self._columns.values())]
        self.in_full = self._rank(every) == together.shape[1]
        self._bases: dict[frozenset[str], np.ndarray] = {}
        self._kept = 0

    def _rank(self, columns: Sequence[int]) -> int:
        """Rank of some columns of the model matrix: how many coefficients the runs can estimate of them."""
        return int(np.linalg.matrix_rank(self._x[:, columns])) if len(columns) else 0

    def together(self) -> frozenset[str] | None:
        """Return the candidates the runs estimate together, those named first; None where they leave no runs over.

        Each candidate is taken, in the order given and once its parents are, if it adds to what the runs
        estimate of the terms taken before it. One that adds nothing is aliased with those: it waits for one
        of them to leave, and whatever needs it waits with it. A term named before its parents is come back
        to once the others have had their turn. The model of the terms taken must leave two residual degrees
        of freedom, or no search can start from it.
        """
        held, rank = list(self._fixed), self._rank(self._fixed)
        taken: set[str] = set()
        waiting, turned_away = list(self.terms), 0
        while len(waiting) != turned_away:  # until a turn through those left decides none of them
            turned_away, late = len(waiting), []
            for term in waiting:
                if not term.parents <= taken:
                    late.append(term)
                    continue
                with_it = [*held, *self._columns[term.name]]
                if (added := self._rank(with_it)) > rank:
                    held, rank = with_it, added
                    taken.add(term.name)
            waiting = late
        return frozenset(taken) if self._n - rank >= 2 else None

    def columns(self, terms: Sequence[str]) -> np.ndarray:
        """Return the columns of ``terms``, side by side: one a term, unless a categorical factor is in it."""
        return self._x[:, [*itertools.chain.from_iterable(self._columns[term] for term in terms)]]

    def basis(self, included: frozenset[str]) -> np.ndarray:
        """Return an orthonormal basis of the model of the ``included`` terms: its columns number the model's rank.

        The search by p-value fits the same few models to every response of pure noise, so each
        model's basis is kept. A search that goes through more models than memory should hold
        starts the store again.
        """
        basis = self._bases.get(included)
        if basis is None:
            cols = [*self._fixed, *itertools.chain.from_iterable(self._columns[t] for t in sorted(included))]
            u, s, _ = np.linalg.svd(self._x[:, cols], full_matrices=False)
            # The rank numpy's least squares finds: singular values above eps times the larger dimension.
            basis = u[:, s > s.max(initial=0.0) * max(self._n, len(cols)) * np.finfo(float).eps]
            if self._kept > _MOST_KEPT:
                self._bases.clear()
                self._kept = 0
            self._bases[included] = basis
            self._kept += basis.size
        return basis

    def residual(self, included: frozenset[str], y: np.ndarray) -> tuple[np.ndarray, int]:
        """Return the residual sum of squares of ``y`` on the model of the ``included`` terms, and the model's rank.

        ``y`` is one response, or a row for each of several.
        """
        basis = self.basis(included)
        left = y - (y @ basis) @ basis.T
        return np.sum(left * left, axis=-1), basis.shape[1]

    def __call__(self, included: frozenset[str]) -> float:
        """Score the model with the fixed columns and the ``included`` terms (lower is better)."""
        cols = [*self._fixed, *itertools.chain.from_iterable(self._columns[t] for t in sorted(included))]
        if not cols:
            return np.inf  # no intercept, nothing kept and no term: that is no model, so one term stays
        x = self._x[:, cols]
        beta, _, rank, _ = np.linalg.lstsq(x, self._y, rcond=None)
        rss = max(float(np.sum((self._y - x @ beta) ** 2)), 1e-300)
        n = self._n
        k = int(rank) + 1  # the coefficients and the error variance
        log_lik_term = n * np.log(2 * np.pi * rss / n) + n  # -2 log L for a Gaussian model
        if self._criterion == "bic":
            return float(log_lik_term + k * np.log(n))
        aic = log_lik_term + 2 * k
        if self._criterion == "aic":
            return float(aic)
        return float(aic + 2 * k * (k + 1) / (n - k - 1)) if n - k - 1 > 0 else np.inf


def _moves(current: frozenset[str], terms: list[_Term]) -> list[frozenset[str]]:
    """Every model one heredity-respecting addition or removal away from ``current``.

    The additions are in the order of ``terms`` and the removals in the reverse of it, so of moves that
    score the same the first leaves the term named first in the model, whether it enters or another leaves.
    """
    held = [t for t in terms if t.name in current]
    needed = frozenset().union(*(t.parents for t in held))
    additions = [current | {t.name} for t in terms if t.name not in current and t.parents <= current]
    removals = [current - {t.name} for t in reversed(held) if t.name not in needed]
    return additions + removals


def _stepwise(score: _Scorer, start: frozenset[str]) -> tuple[frozenset[str], float]:
    """Take the best single move while it improves the score; each step strictly lowers it, so this ends.

    Of moves that score the same, the first is taken (see :func:`_moves`). So of two terms the runs can
    barely tell apart, the one named first is the one kept, whatever the rounding of their scores.
    """
    current, best = start, score(start)
    while True:
        scored = [(score(candidate), candidate) for candidate in _moves(current, score.terms)]
        lowest = min((value for value, _ in scored), default=np.inf)
        if not lowest < best - _SAME_SCORE:
            return current, best
        best, current = next(pair for pair in scored if pair[0] <= lowest + _SAME_SCORE)


def _search(score: _Scorer) -> tuple[frozenset[str], float, str]:
    """Search backward from the candidates the runs estimate together, and forward from none unless those are all.

    Backward alone is for candidates the runs estimate every one of, in full. Too few runs for a backward start
    leave the forward search alone. Where both are run, the lower score is kept, and of two that score the same
    the model of fewer terms.
    """
    start = score.together()
    found = []
    if start is not None:
        found.append((*_stepwise(score, start), "backward"))
    if start is None or len(start) < len(score.terms) or not score.in_full:
        found.append((*_stepwise(score, frozenset()), "forward"))
    lowest = min(value for _, value, _ in found)
    return min((result for result in found if result[1] <= lowest + _SAME_SCORE), key=lambda result: len(result[0]))


def _partial_p(
    smaller: tuple[np.ndarray, np.ndarray | int],
    larger: tuple[np.ndarray, np.ndarray | int],
    n: int,
    total: np.ndarray | float,
) -> np.ndarray:
    """Return the p-value of the partial F test of what each ``larger`` model adds to its ``smaller`` one.

    A model is its residual sum of squares and its rank; ``total`` is the response's own sum of squares.
    Either side may be one model against several, or several responses on one model. The p-value is 1
    where the runs cannot make the test: the larger model has no coefficient more than the smaller, it
    leaves no residual degrees of freedom, or the smaller one fits exactly.
    """
    (rss_0, rank_0), (rss_1, rank_1) = smaller, larger
    added, left = np.asarray(rank_1 - rank_0), np.asarray(n - rank_1)
    tested = (added > 0) & (left > 0) & (rss_0 > _NO_RESIDUAL * total)
    added, left = np.maximum(added, 1), np.maximum(left, 1)
    ratio = (np.maximum(rss_0 - rss_1, 0.0) / added) / np.maximum(rss_1 / left, 1e-300)
    return np.where(tested, special.fdtrc(added, left, ratio), 1.0)


def _fits(score: _Scorer, models: list[frozenset[str]], y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the residual sum of squares and the rank of each of ``models``, as two arrays."""
    fits = [score.residual(model, y) for model in models]
    return np.array([rss for rss, _ in fits]), np.array([rank for _, rank in fits])


def _by_p_value(
    score: _Scorer, y: np.ndarray, start: frozenset[str], rule: _PValues
) -> tuple[frozenset[str], list[dict[str, Any]]]:
    """Search from ``start`` by the p-value of each term's partial F test; return the terms kept and the steps taken.

    A term leaves when its p-value is above ``p_leave``, the largest first, unless the direction is
    ``"forward"``; then a term enters when its p-value is below ``p_enter``, the smallest first, unless it
    is ``"backward"``. Heredity holds as in :func:`_moves`, and of two terms with the same p-value the one
    named first in the model is the one kept, whatever the rounding of the two. A move back to a model
    already held ends the search.
    """
    n, total = len(y), float(y @ y)
    current, seen = start, {start}
    steps: list[dict[str, Any]] = []
    while True:
        here = score.residual(current, y)
        held = [t for t in score.terms if t.name in current]
        needed = frozenset().union(*(t.parents for t in held))
        move = None
        leaving = [t.name for t in reversed(held) if t.name not in needed] if rule.direction != "forward" else []
        if leaving:
            p_values = _partial_p(_fits(score, [current - {name} for name in leaving], y), here, n, total)
            worst = int(np.argmax(p_values >= p_values.max() * (1 - _SAME_P)))  # of equals, the term named last
            if p_values[worst] > rule.p_leave:
                move = ("leave", leaving[worst], float(p_values[worst]))
        entering = [t.name for t in score.terms if t.name not in current and t.parents <= current]
        if move is None and entering and rule.direction != "backward":
            p_values = _partial_p(here, _fits(score, [current | {name} for name in entering], y), n, total)
            best = int(np.argmax(p_values <= p_values.min() * (1 + _SAME_P)))  # of equals, the term named first
            if p_values[best] < rule.p_enter:
                move = ("enter", entering[best], float(p_values[best]))
        if move is None or (after := current ^ {move[1]}) in seen:
            return current, steps
        current = after
        seen.add(current)
        steps.append({"step": len(steps) + 1, "action": move[0], "term": move[1], "p_value": move[2]})


def _first_p(score: _Scorer, responses: np.ndarray) -> np.ndarray:
    """Return, for each row of ``responses``, the smallest p-value among the terms that may enter first."""
    n = responses.shape[1]
    total = np.sum(responses * responses, axis=1)
    none = score.residual(frozenset(), responses)
    first = [t.name for t in score.terms if not t.parents]
    p_values = [_partial_p(none, score.residual(frozenset({name}), responses), n, total) for name in first]
    return np.min(p_values, axis=0) if first else np.ones(len(responses))


def _kept_backward(score: _Scorer, responses: np.ndarray, start: frozenset[str], p_leave: float) -> np.ndarray:
    r"""Return whether the search backward from ``start`` keeps a term, for each row of ``responses``.

    The same search as :func:`_by_p_value`, for terms of one column each, with every response's search
    taking its step at the same time. Each search holds the coefficients :math:`b` of its model, the
    inverse :math:`C` of the model's :math:`X^\top X`, and its residual sum of squares. The partial F
    test of term :math:`j` is the square of its t statistic, :math:`b_j^2 / C_{jj}` over the residual
    mean square. When the term leaves, that :math:`b_j^2 / C_{jj}` goes back to the residual, and what
    is left of the model follows without a new fit:
    :math:`b \leftarrow b - C_{\cdot j} b_j / C_{jj}` and
    :math:`C \leftarrow C - C_{\cdot j} C_{j \cdot} / C_{jj}`.
    """
    names = [t.name for t in score.terms if t.name in start]
    always = score.basis(frozenset())
    x = score.columns(names)
    x = x - always @ (always.T @ x)  # what every model holds is taken out of the terms, and of the responses
    responses = responses - (responses @ always) @ always.T
    # needed[i, j]: term i is held in the model by term j, which is built on it
    needed = np.array([[upper in t.parents for t in score.terms if t.name in start] for upper in names], dtype=float)
    inverse = np.linalg.inv(x.T @ x)
    kept = []
    for part in np.array_split(responses, max(1, len(responses) // _AT_ONCE)):
        c = np.tile(inverse, (len(part), 1, 1))
        b = part @ x @ inverse
        rss = np.sum(part * part, axis=1) - np.sum((part @ x) * b, axis=1)
        held = np.ones(b.shape, dtype=bool)
        going = np.arange(len(part))  # the searches that have not ended
        while going.size:
            free = held[going] & ~(held[going] @ needed.T > 0)
            left = len(x) - always.shape[1] - held[going].sum(axis=1)
            given_back = np.divide(
                b[going] ** 2, np.diagonal(c[going], axis1=1, axis2=2), where=free, out=np.zeros(free.shape)
            )
            p_values = np.where(free, special.fdtrc(1, left[:, None], given_back / (rss[going] / left)[:, None]), -1.0)
            # The largest p-value leaves, and of equals the term named last, as in the search of one response.
            largest = p_values.max(axis=1, keepdims=True) * (1 - _SAME_P)
            last = p_values.shape[1] - 1 - np.argmax(p_values[:, ::-1] >= largest, axis=1)
            leaves = p_values[np.arange(going.size), last] > p_leave
            going, last = going[leaves], last[leaves]
            column = c[going, :, last]
            pivot, b_last = column[np.arange(going.size), last], b[going, last]
            rss[going] += b_last**2 / pivot
            b[going] -= column * (b_last / pivot)[:, None]
            c[going] -= column[:, :, None] * column[:, None, :] / pivot[:, None, None]
            held[going, last] = False
        kept.append(held.any(axis=1))
    return np.concatenate(kept)


def _select_by_p_value(score: _Scorer, y: np.ndarray, rule: _PValues) -> tuple[frozenset[str], dict[str, Any]]:
    """Search by p-value; return the terms kept, and the steps with the search's error rate on these runs.

    The error rate is found on ``_NOISE_DRAWS`` responses of pure noise: the fraction of them from which
    the same search, with the same thresholds, selects at least one term. The draws are a fixed table for
    the runs and the candidates, as a design's margins are in :mod:`~process_improve.experiments._analyses.lenth`:
    the rate is a property of the design, so the same call gives the same rate.

    Going forward or mixed, the search starts from no term, and it ends with none only if none enters at
    the first step: a term that has entered leaves only for a model the search has not held, and it has
    held the model of no term. So the smallest p-value of the first step decides it, and its ``alpha``
    quantile over the draws is the ``p_enter`` at which noise brings a first term in with probability
    ``alpha``. Going backward there is no such step, and each response of noise is searched to its end:
    all of them together where every term is one column, and one after another otherwise.
    """
    direction, p_enter, p_leave = rule.direction, rule.p_enter, rule.p_leave
    start = score.together() if direction == "backward" else frozenset()
    if start is None:
        raise ValueError(
            f"direction='backward' starts from every candidate term, which {len(y)} run(s) cannot fit with two "
            "residual degrees of freedom left over. Use direction='forward' or 'mixed'."
        )
    selected, steps = _by_p_value(score, y, start, rule)
    # Fixed draw: the responses of noise behind the family-wise error rate.
    noise = np.random.default_rng([len(y), len(score.terms)]).standard_normal((_NOISE_DRAWS, len(y)))
    first = None
    if direction != "backward":
        first = _first_p(score, noise)
        found = first < p_enter
    elif start and score.columns(sorted(start)).shape[1] == len(start):  # every term is one column
        found = _kept_backward(score, noise, start, p_leave)
    else:
        found = np.array([bool(_by_p_value(score, draw, start, rule)[0]) for draw in noise])
    return selected, {
        "direction": direction,
        "p_enter": None if direction == "backward" else p_enter,
        "p_leave": None if direction == "forward" else p_leave,
        "steps": steps,
        "familywise_error_rate": float(np.mean(found)),
        "p_enter_for_significance_level": None if first is None else float(np.quantile(first, rule.alpha)),
    }


def _proposed_terms(design_df: pd.DataFrame, response_col: str, factor_cols: list[str], model: str) -> list[str]:
    """Return the terms of a standard ``model`` that the stepwise search (AICc) selects, squares free of heredity.

    The same search as :func:`_run_model_selection`, except that a square may enter before its
    main effect does: a factor whose best setting is in the middle of its range has a square and
    no main effect, and strong heredity would keep that square out for ever.
    """
    terms = _candidate_terms(factor_cols, model, square_heredity=False)
    data = design_df[design_df[[response_col, *factor_cols]].notna().all(axis=1)]
    y = data[response_col].to_numpy(dtype=float)
    selected, _, _ = _search(_Scorer(data, y, terms, "aicc"))
    return [t.name for t in terms if t.name in selected]


def _numeric(column: pd.Series) -> bool:
    """Whether patsy reads ``column`` as a number: a column of booleans or of labels is a category."""
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)


def _candidates(
    design_df: pd.DataFrame,
    factor_cols: list[str],
    model: str | None,
    formula: _Formula | None,
    components: Sequence[str] = (),
) -> tuple[str | None, list[str], list[_Term], bool]:
    """Return the model searched, the linear blending terms it keeps, its candidates, and whether it has an intercept.

    A named model is searched as itself, and None as the interactions model. A Scheffe model, and a formula
    analyzed as a mixture model, keep the factors as their linear blending terms and have no intercept. Beside
    process factors, the linear blending terms are the ``components``, and a standard model is the
    mixture-process model of that order.
    """
    categorical = [f for f in factor_cols if not _numeric(design_df[f])]
    if formula is None:
        searched = model if model in ("main_effects", "interactions", "quadratic", *SCHEFFE_MODELS) else "interactions"
        if components and searched in PROCESS_MODELS:
            process = [f for f in factor_cols if f not in components]
            return (
                searched,
                list(components),
                _mixture_process_terms(list(components), process, searched, categorical),
                False,
            )
        linear = list(factor_cols) if searched in SCHEFFE_MODELS else []
        return searched, linear, _candidate_terms(factor_cols, searched, categorical=categorical), not linear
    names = [":".join(codes) for codes in formula.terms]
    if formula.mixture:
        linear = [name for name in names if name in (components or factor_cols)]
        return model, linear, [_Term(name, frozenset()) for name in names if name not in linear], False
    return model, [], _formula_terms(formula.terms), formula.intercept


def _run_model_selection(
    design_df: pd.DataFrame,
    response_col: str,
    factor_cols: list[str],
    model: str | None = None,
    criterion: str | _PValues = "aicc",
    formula: _Formula | None = None,
    blocks: Sequence[str] = (),
) -> dict[str, Any]:
    """Select the terms of ``model`` that the data support, by stepwise search with heredity.

    Parameters
    ----------
    design_df : pandas.DataFrame
        Factor settings and the response.
    response_col : str
        Name of the response column.
    factor_cols : list[str]
        Factor column names. One that is not numeric is a categorical factor: all its
        contrasts enter and leave together, and it has no square. Where some are mixture
        components beside process factors, a standard model is searched as the
        mixture-process model of that order, without an intercept: its linear blending
        terms stay in. A categorical factor beside the components is coded in ``L - 1``
        columns, as ``analyze_experiment`` codes it.
    model : str or None
        ``"main_effects"``, ``"interactions"`` (also for ``None``), ``"quadratic"`` or a
        Scheffé model: the largest model the search may reach. An explicit formula is
        searched over its own terms, which ``formula`` holds.
    criterion : str or _PValues
        ``"aicc"`` (default), ``"aic"`` or ``"bic"``; or the rule of a search by p-value, which
        :func:`selection_rule` makes.
    formula : _Formula or None
        The terms of ``model``, an explicit formula, and how it was fitted; None for a
        named model. A formula analyzed as a mixture model, or one without an intercept
        over mixture components that holds the constant, keeps its linear blending terms
        (the components), as a Scheffé model does, and the search chooses among the others.
        Any other formula may lose any term that no remaining term contains.
    blocks : Sequence[str]
        The terms that fit the blocks, as the model was fitted: the contrast columns of
        ``design_df``, or a formula's own block terms. They are in every model scored.

    Returns
    -------
    dict[str, Any]
        ``{"model_selection": {...}}`` with the selected formula and terms, the
        criterion and its value, the direction the search started in, and the fit
        statistics of the selected model. A search by p-value has no criterion value: it
        gives its direction and thresholds, the ``steps`` it took (the term that entered
        or left at each, with its p-value), the ``familywise_error_rate`` (how often the
        same search selects a term from pure noise on these runs) and
        ``p_enter_for_significance_level`` (the ``p_enter`` that holds that rate at the
        level, forward or mixed). ``selected_terms`` holds the terms chosen, and
        the linear blending terms of a mixture model; the blocks are not among them, and
        ``selected_formula`` names them as a formula given to ``analyze_experiment``
        does, by the ``Block`` column. ``n_terms`` counts the coefficients the selected
        model estimates, intercept and blocks included, as ``model_summary`` does: its
        rank.
    """
    name = "p_value" if isinstance(criterion, _PValues) else criterion
    if name != "p_value" and name not in _INFORMATION_CRITERIA:
        raise ValueError(f"criterion must be one of {', '.join(_INFORMATION_CRITERIA)}; got {criterion!r}.")
    components = _mixture_components(design_df, factor_cols)
    searched, linear, terms, intercept = _candidates(design_df, factor_cols, model, formula, components)
    categorical = [f for f in factor_cols if not _numeric(design_df[f])] if components else []
    # A term of the formula that names Block, as Block:A, is scored and fitted with the blocks as levels (#1236).
    contrasts = [block for block in blocks if block in design_df.columns]
    fixed = [*linear, *(with_block_contrasts(block, contrasts) for block in blocks)]
    data = design_df[design_df[[response_col, *factor_cols]].notna().all(axis=1)]
    y = data[response_col].to_numpy(dtype=float)
    score = _Scorer(
        data, y, terms, "aicc" if name == "p_value" else name, fixed, intercept=intercept, categorical=categorical
    )
    if isinstance(criterion, _PValues):
        selected, found = _select_by_p_value(score, y, criterion)
    else:
        selected, value, direction = _search(score)
        found = {"criterion_value": float(value), "direction": direction}

    chosen = [t.name for t in terms if t.name in selected]  # in candidate order: mains, 2FIs, squares
    if not (intercept or fixed or chosen):
        why = "is selected by its p-value" if name == "p_value" else f"can be scored by {name.upper()}"
        raise ValueError(
            f"No term of the model {why} with {len(y)} run(s) and no intercept: "
            "model selection has nothing to choose between."
        )
    rhs = " + ".join([*([] if intercept else ["-1"]), *fixed, *chosen]) or "1"
    coded = _coded(f"{response_col} ~ {rhs}", categorical)
    fit = smf.ols(coded, data=data).fit()
    if not fit.k_constant and spans_constant(fit):
        # As analyze_experiment does: statsmodels misses the constant of blends rounded for printing.
        fit = smf.ols(coded, data=data, hasconst=True).fit()
    # The contrast columns analyze_experiment made for the blocks are no columns of the caller's own data: the
    # formula names the Block column in their place, as a formula given to analyze_experiment does. A term of
    # the caller's formula that names the blocks itself (``C(Block)``, ``Block:A``) is written as it was.
    own = [block for block in blocks if block not in design_df.columns]
    shown = [*linear, *([BLOCK_COL] if len(own) < len(blocks) else []), *own, *chosen]
    result: dict[str, Any] = {
        "selected_formula": f"{response_col} ~ {' + '.join([*([] if intercept else ['-1']), *shown]) or '1'}",
        "selected_terms": [*linear, *chosen],
        "candidate_model": searched,
        "criterion": name,
        **found,
        "r_squared": float(fit.rsquared),
        "r_squared_adj": float(fit.rsquared_adj),
        "n_terms": int(np.linalg.matrix_rank(fit.model.exog)),
    }
    return {"model_selection": result}
