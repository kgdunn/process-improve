r"""Covering arrays: every combination of the levels of any few factors, in at least one run.

A covering array of strength :math:`t` holds every combination of the levels of every set of
:math:`t` factors in at least one run. It is a plan for finding a failure that a combination of
settings causes (software configurations, the parts of an assembly, the ingredients of a recipe):
any run that holds the combination fails. It is not a plan for estimating effects, so it needs
far fewer runs than a design does, and their number grows only slowly with the number of factors.

**Constructions.** :func:`covering_array` starts from the smallest of up to three arrays:

- For two-level factors and strength 2, the array of Katona (1973) and of Kleitman and Spencer
  (1973). One run holds the first level of every factor. In the other :math:`n - 1` runs, each
  factor holds its second level in its own set of :math:`\lceil n/2 \rceil` runs. Two such sets
  always meet and neither holds the other, so each pair of factors shows all four combinations.
  No array of :math:`n` runs covers more factors than the
  :math:`\binom{n-1}{\lceil n/2 \rceil}` this one does.
- For up to :math:`q + 1` factors of at most :math:`q` levels, :math:`q` a prime power, the
  orthogonal array of Bush (1952) with :math:`q^t` runs. Its runs are the polynomials of degree
  below :math:`t` over the field of :math:`q` elements; a factor's level is the polynomial's
  value at that factor's element, and the last factor's is its leading coefficient. A factor
  with fewer levels takes the value modulo its number of levels.
- For any factors, with or without disallowed combinations, a greedy array. Each new run starts
  from a combination that no run holds yet, is completed at random several times, and the
  completion that adds the most new combinations is improved one factor at a time.

**Reduction.** The array then loses one run at a time. The run that is alone in holding the
fewest combinations goes, and simulated annealing rewrites the others until every combination
is held again: a move writes a missing combination into a run, and is taken if it does not
raise the number missing, or with a probability that falls as the search cools. The reduction
stops at the first run count the annealing cannot reach, or at the lower bound.

**The lower bound.** Each run holds one combination of each set of :math:`t` factors, so the
array needs as many runs as the largest number of combinations any one set has. For two-level
factors, strength 2 and ``times`` 1 the bound is the run count of the first construction, which is
the best possible.

**Each combination more than once.** With ``times`` above 1 the array holds every combination in
at least that many runs: a covering array of index :math:`\lambda` = ``times``. A failure that does not
show every time, or a run lost, then still leaves each combination in a run that was made. The
constructions above are repeated ``times`` over, the greedy array and the annealing count each
combination up to ``times``, and the lower bound is ``times`` the largest number of combinations
that one set of factors has.

**Disallowed combinations.** A run never holds a disallowed combination. A combination of
:math:`t` levels that no allowed run can hold, because it contains a disallowed one or because
every completion of it does, is not counted.
A rule such as ``"browser == 'safari' and system != 'mac'"`` is checked on every combination of
the levels of the factors it names, and the combinations where it holds are disallowed. Each is
first cut to the factors it needs: a factor is left out where the rule holds at each of its
levels, so ``"a == 1 or b == 2"`` disallows ``a = 1`` with any ``b``, and ``b = 2`` with any ``a``.

References
----------
Bush, K. A. (1952), "Orthogonal arrays of index unity", *Annals of Mathematical Statistics*
23(3), 426-434.
Cohen, D. M., Dalal, S. R., Fredman, M. L. and Patton, G. C. (1997), "The AETG system: an
approach to testing based on combinatorial design", *IEEE Transactions on Software Engineering*
23(7), 437-444.
Katona, G. O. H. (1973), "Two applications (for search theory and truth functions) of Sperner
type theorems", *Periodica Mathematica Hungarica* 3, 19-26.
Kleitman, D. J. and Spencer, J. (1973), "Families of k-independent sets", *Discrete
Mathematics* 6(3), 255-262.
"""

from __future__ import annotations

import ast
import itertools
import math
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from process_improve._random import check_random_state
from process_improve.experiments._finite_fields import _field_tables, prime_power

#: The most combinations of ``strength`` levels an array is asked to cover.
_MAX_COMBINATIONS = 2_000_000
#: The most runs an orthogonal array is built with.
_MAX_ORTHOGONAL_RUNS = 20_000
#: The most runs that ``covering_array`` asks each combination to be in.
_MAX_TIMES = 10
#: The most levels the search for one allowed run tries. Disallowed pairs can pose a graph colouring, which
#: no search solves fast in every case, so past this the search stops with an error.
_MAX_SEARCH_TRIES = 20_000
#: The most combinations of the levels of the factors one disallowed rule names; the rule is checked on each.
_MAX_RULE_COMBINATIONS = 10_000
_RULE_LANGUAGE = (
    "A rule compares factors with their levels (==, !=, <, <=, >, >=) and joins the comparisons with and, or, not; "
    "a factor with levels True and False stands alone, as in 'not flag', and a factor whose name is not a plain "
    "word, or is a Python keyword, goes in back-ticks, as in `class` == 1."
)
#: The number of random completions a new run of the greedy array is chosen from.
_N_COMPLETIONS = 20
#: The annealing moves for one run count: this many for each cell of the array, up to the limit.
_MOVES_PER_CELL = 1000
_MAX_MOVES = 100_000
#: The most moves for all the run counts together, which bounds the time (about 40 microseconds a move).
_MAX_TOTAL_MOVES = 300_000
#: The temperature of the annealing at its first and at its last move.
_HOT = 1.0
_COLD = 0.05


def covering_array(
    levels: Mapping[str, Sequence[Hashable]],
    strength: int = 2,
    disallowed: Sequence[Mapping[str, Hashable] | str] | None = None,
    existing_runs: pd.DataFrame | None = None,
    times: int = 1,
    random_state: int | np.random.Generator | None = None,
    higher_strength: Sequence[tuple[Sequence[str], int]] | None = None,
) -> dict[str, Any]:
    """Build runs that hold every combination of the levels of any ``strength`` factors.

    Parameters
    ----------
    levels : mapping
        The levels of each factor, by its name: ``{"browser": ["chrome", "firefox"], ...}``.
        Every factor has at least two levels, and the factors may differ in their number.
    strength : int, default 2
        The number of factors whose every combination of levels is in at least ``times`` runs. With
        2, every pair of levels of every two factors is covered.
    disallowed : sequence of mapping or str, optional
        Combinations of levels that cannot be run together, each a mapping from factor to
        level, ``{"browser": "safari", "system": "linux"}``, or a rule that holds for the runs
        that cannot be made, ``"browser == 'safari' and system != 'mac'"``. No run holds one. A
        rule compares factors with their levels (``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``,
        and ``+``, ``-``, ``*``, ``/`` on numeric levels) and joins the comparisons with ``and``,
        ``or`` and ``not``. A level it compares a factor with is one of the factor's levels, a
        factor with levels True and False stands alone (``"not flag"``), and a factor whose name
        is not a Python name is written in back-ticks. It names at most as many factors as have
        10,000 combinations of levels, and it must hold for some of them and not for all.
    existing_runs : pandas.DataFrame, optional
        Runs already made, one column per factor. The array keeps them, first and in their
        order, and adds runs for the combinations they do not hold ``times`` times.
    times : int, default 1
        The number of runs, from 1 to 10, that hold each combination at least: the index of the
        covering array. With 2, a combination is still in a run made when one of its runs is
        lost or when a failure does not show in every run.
    random_state : int or numpy.random.Generator, optional
        The seed of the search. The same seed gives the same array.
    higher_strength : sequence of tuple, optional
        Pairs ``(names, strength)``, each a set of factors whose combinations need a higher
        strength than the others: with ``[(["system", "browser", "database"], 3)]`` every
        combination of the levels of those three factors is in at least ``times`` runs, and every
        pair of all the factors as ``strength`` 2 asks. This is a covering array of variable
        strength. Each strength is above ``strength`` and at most the number of factors in its set.

    Returns
    -------
    dict
        ``"design"``
            A DataFrame with one row per run and one column per factor: the ``existing_runs``,
            then the runs added.
        ``"lower_bound"``
            A number of runs that no covering array for these factors and ``times``, and that
            holds the ``existing_runs``, is below. The design is the smallest there is when it has this
            many runs.

    Raises
    ------
    ValueError
        When an argument is not one of those above, when there are more than 2,000,000
        combinations to cover (those of ``higher_strength`` included), when ``disallowed``
        leaves no run that is allowed or holds a rule that breaks one of the conditions above,
        or when a run of ``existing_runs`` holds a level that is not in ``levels`` or a
        disallowed combination.
    TypeError
        When ``disallowed`` or ``higher_strength`` is not a list.

    See Also
    --------
    combination_coverage : The fraction of the combinations that a set of runs holds.
    failing_combinations : The combinations found only in runs that failed.

    Notes
    -----
    The design is a covering array for certain: the search ends only when every combination is
    held. Its run count is the smallest the search found. That is the smallest possible where
    it equals ``"lower_bound"``. Elsewhere the bound may be a run count that no array reaches,
    and the design may have more runs than the smallest array.

    Examples
    --------
    >>> from process_improve.experiments import covering_array
    >>> levels = {name: ["off", "on"] for name in "abcdefghij"}
    >>> result = covering_array(levels, strength=2, random_state=0)
    >>> len(result["design"]), result["lower_bound"]
    (6, 6)
    """
    names, values, n_levels = _factors(levels)
    if isinstance(strength, bool) or not isinstance(strength, int) or not 1 <= strength <= len(names):
        raise ValueError(
            f"strength must be a whole number from 1 to the number of factors, {len(names)}. Got {strength!r}."
        )
    if isinstance(times, bool) or not isinstance(times, int) or not 1 <= times <= _MAX_TIMES:
        raise ValueError(f"times must be a whole number from 1 to {_MAX_TIMES}. Got {times!r}.")
    stronger = _stronger(higher_strength, names, strength)
    coverage = _Coverage.of(n_levels, strength, _coded(disallowed, names, values), stronger)
    made = _made(existing_runs, names, values, coverage)
    # The runs already made hold some combinations, so the runs added need only the rest of each one's times.
    coverage.need = np.maximum(times - coverage.counts(made), 0)
    coverage.required[coverage.need == 0] = False
    rng = check_random_state(random_state)
    starts = [_greedy(coverage, rng)]
    if not len(starts[0]) and not len(made):
        raise ValueError("disallowed leaves no run that is allowed. Remove one of its combinations.")
    lower_bound = coverage.lower_bound()
    if not coverage.disallowed and not len(made):
        # An orthogonal array of the highest strength holds the combinations of every lower strength too.
        top = max([strength, *(higher for _, higher in stronger)])
        pairs = _two_level_pairs(n_levels, top)
        if pairs is not None:
            # No smaller array holds every pair of levels of this many two-level factors, once. A set at a higher
            # strength than all the factors' makes the pairs a start only: its bound is of every pair, not of the set's.
            lower_bound = len(pairs) if times == 1 and top == strength else lower_bound
            starts.append(np.tile(pairs, (times, 1)))
        orthogonal = _bush(n_levels, top)
        if orthogonal is not None:
            starts.append(np.tile(orthogonal, (times, 1)))
    runs = np.vstack([made, _reduced(coverage, min(starts, key=len), lower_bound, rng)])
    # A factor whose levels are of more than one type keeps them as given: as one dtype, 1 would read 1.0.
    design = pd.DataFrame(
        {
            name: pd.Series(
                [values[column][level] for level in runs[:, column]],
                dtype=object if len({type(level) for level in values[column]}) > 1 else None,
            )
            for column, name in enumerate(names)
        }
    )
    return {"design": design, "lower_bound": len(made) + int(lower_bound)}


def combination_coverage(
    design: pd.DataFrame,
    strength: int = 2,
    levels: Mapping[str, Sequence[Hashable]] | None = None,
    disallowed: Sequence[Mapping[str, Hashable] | str] | None = None,
    times: int = 1,
) -> float:
    """Return the fraction of the combinations of any ``strength`` factors' levels that the runs hold.

    Parameters
    ----------
    design : pandas.DataFrame
        One row per run and one column per factor.
    strength : int, default 2
        The number of factors in a combination.
    levels : mapping, optional
        The levels of each factor, by its name. The default is the levels found in ``design``,
        so a level that no run holds is not missed unless it is given here.
    disallowed : sequence of mapping or str, optional
        Combinations of levels that cannot be run together, each a mapping from factor to level
        or a rule, as in :func:`covering_array`. A combination that no allowed run can hold is not
        counted, even where a run of ``design`` that holds a disallowed combination holds it.
    times : int, default 1
        The number of runs that must hold a combination for it to count as held. A run of ``design``
        that holds a disallowed combination counts toward the others it holds, as with ``times`` 1.

    Returns
    -------
    float
        The combinations held in at least ``times`` runs, over the combinations that an allowed
        run can hold. A covering array of this strength and ``times`` gives 1.0.

    Raises
    ------
    ValueError
        When an argument is not one of those above, or when a run holds a level that is not in
        ``levels``.
    TypeError
        When ``disallowed`` is not a list.

    See Also
    --------
    covering_array : Runs with a coverage of 1.0.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments import combination_coverage
    >>> runs = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1], "c": [0, 1, 1, 0]})
    >>> combination_coverage(runs, strength=2), combination_coverage(runs, strength=3)
    (1.0, 0.5)
    """
    if not isinstance(design, pd.DataFrame) or design.empty:
        raise ValueError("design must be a DataFrame with at least one run.")
    design = design.set_axis([str(name) for name in design.columns], axis=1)
    found = {name: list(dict.fromkeys(design[name])) for name in design.columns}
    names, values, n_levels = _factors(found if levels is None else levels, at_least=1)
    if sorted(names) != sorted(found):
        raise ValueError(f"levels must name the columns of design: {', '.join(found)}. Got {', '.join(names)}.")
    if isinstance(strength, bool) or not isinstance(strength, int) or not 1 <= strength <= len(names):
        raise ValueError(
            f"strength must be a whole number from 1 to the number of factors, {len(names)}. Got {strength!r}."
        )
    if isinstance(times, bool) or not isinstance(times, int) or times < 1:
        raise ValueError(f"times must be a whole number of at least 1. Got {times!r}.")
    coverage = _Coverage.of(n_levels, strength, _coded(disallowed, names, values))
    runs = _numbered(design, names, values, "design")
    held = coverage.counts(runs) >= times
    # Only an allowed run shows that an allowed run can hold its combinations: one that only a disallowed
    # run holds is checked as one no run holds is, whatever number of factors the disallowed one names.
    shown = coverage.counts(runs[[coverage.allowed(run) for run in runs]]) > 0
    rng = np.random.default_rng(0)
    for index in np.flatnonzero(coverage.required & ~shown) if coverage.disallowed else ():
        if coverage.completed(coverage.combination(int(index)), rng) is None:
            coverage.required[index] = False
    return float((held & coverage.required).sum() / coverage.required.sum())


def failing_combinations(design: pd.DataFrame, passed: Sequence[bool], strength: int = 2) -> pd.DataFrame:
    """List the combinations of levels that are found only in the runs that failed.

    A failure caused by one combination of levels shows in every run that holds it, and in no
    run that passed. The combinations of up to ``strength`` factors that are in a failing run
    and in no passing run are the candidates for the cause.

    Parameters
    ----------
    design : pandas.DataFrame
        One row per run and one column per factor.
    passed : sequence of bool
        Whether each run passed, in the order of the runs.
    strength : int, default 2
        The most factors in a combination.

    Returns
    -------
    pandas.DataFrame
        One row per candidate, those of the fewest factors and the most failing runs first:
        ``"combination"`` (a mapping from factor to level), ``"n_factors"`` and
        ``"n_failing_runs"``, the number of failing runs that hold it. A combination that
        contains a smaller candidate is left out. The frame is empty when no run failed.

    Raises
    ------
    ValueError
        When an argument is not one of those above.

    See Also
    --------
    covering_array : Runs in which a failing combination of ``strength`` factors must show.

    Notes
    -----
    A candidate is not proof. A covering array shows that a failing combination exists, and it
    does not always say which one it is: in the example, the failing run holds three pairs that
    no passing run holds. Run each candidate again with the other factors changed to confirm it.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments import failing_combinations
    >>> runs = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1], "c": [0, 1, 1, 0]})
    >>> failing_combinations(runs, passed=[True, True, True, False])
            combination  n_factors  n_failing_runs
    0  {'a': 1, 'b': 1}          2               1
    1  {'a': 1, 'c': 0}          2               1
    2  {'b': 1, 'c': 0}          2               1
    """
    if not isinstance(design, pd.DataFrame) or design.empty:
        raise ValueError("design must be a DataFrame with at least one run.")
    outcome = np.asarray(passed)
    if outcome.shape != (len(design),) or outcome.dtype != bool:
        raise ValueError(f"passed must hold one True or False for each of the {len(design)} runs.")
    if isinstance(strength, bool) or not isinstance(strength, int) or not 1 <= strength <= design.shape[1]:
        raise ValueError(
            f"strength must be a whole number from 1 to the number of factors, {design.shape[1]}. Got {strength!r}."
        )
    candidates: list[dict[str, Any]] = []
    n_failing: list[int] = []
    for size in range(1, strength + 1):
        for columns in itertools.combinations(design.columns, size):
            held = list(zip(*(design[column] for column in columns), strict=True))
            in_passing = {combination for combination, ok in zip(held, outcome, strict=True) if ok}
            failing = Counter(combination for combination, ok in zip(held, outcome, strict=True) if not ok)
            for combination, count in failing.items():
                candidate = dict(zip(columns, combination, strict=True))
                if combination not in in_passing and not any(c.items() <= candidate.items() for c in candidates):
                    candidates.append(candidate)
                    n_failing.append(count)
    found = pd.DataFrame(
        {"combination": candidates, "n_factors": [len(c) for c in candidates], "n_failing_runs": n_failing},
        columns=["combination", "n_factors", "n_failing_runs"],
    ).astype({"n_factors": int, "n_failing_runs": int})
    return found.sort_values(["n_factors", "n_failing_runs"], ascending=[True, False], kind="stable").reset_index(
        drop=True
    )


@dataclass
class _Coverage:
    """The combinations of ``strength`` levels to hold, each with a place in one flat array."""

    n_levels: np.ndarray
    #: The factors of each set of ``strength`` factors.
    columns: np.ndarray
    #: A combination's place is its set's offset plus the sum of its levels times the multipliers.
    multipliers: np.ndarray
    offsets: np.ndarray
    #: Whether an allowed run can hold each combination, as far as is known.
    required: np.ndarray
    #: The number of runs to hold each combination.
    need: np.ndarray
    #: The disallowed combinations: the factors of each, and their levels.
    disallowed: list[tuple[np.ndarray, np.ndarray]]
    #: The sets that share a factor with each set, kept once found.
    sharing: dict[int, np.ndarray] = field(default_factory=dict)
    #: The disallowed combinations as one row each: the level of each factor, or -2 for a factor not in it.
    patterns: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=int))

    @classmethod
    def of(
        cls,
        n_levels: np.ndarray,
        strength: int,
        disallowed: list[tuple[np.ndarray, np.ndarray]],
        stronger: Sequence[tuple[list[int], int]] = (),
    ) -> _Coverage:
        """Return the combinations of the factors' levels, less those that hold a disallowed one.

        ``stronger`` adds, for each set of factors, the combinations of any of its factors at a higher strength.
        """
        groups = [(list(range(len(n_levels))), strength), *stronger]
        if sum(math.comb(len(f), t) * int(n_levels[f].min()) ** t for f, t in groups) > _MAX_COMBINATIONS:
            raise ValueError(
                f"There are more than {_MAX_COMBINATIONS:,} combinations of levels to cover. Lower strength or leave "
                "out factors."
            )
        sets = list(dict.fromkeys(itertools.chain.from_iterable(itertools.combinations(f, t) for f, t in groups)))
        width = max(len(factors) for factors in sets)
        # A set of fewer factors than the widest repeats its last factor with a multiplier of 0, so that every set
        # has one row of the same width and adds nothing for the repeats.
        columns = np.array([[*factors, *[factors[-1]] * (width - len(factors))] for factors in sets])
        repeats = np.arange(width) >= np.array([len(factors) for factors in sets])[:, None]
        sizes = np.where(repeats, 1, n_levels[columns])
        multipliers = np.concatenate(
            [np.cumprod(sizes[:, :0:-1], axis=1)[:, ::-1], np.ones((len(sets), 1), dtype=int)], axis=1
        )
        multipliers[repeats] = 0
        totals = sizes.prod(axis=1)
        if totals.sum() > _MAX_COMBINATIONS:
            raise ValueError(
                f"There are {totals.sum():,} combinations of levels to cover, more than "
                f"{_MAX_COMBINATIONS:,}. Lower strength or leave out factors."
            )
        coverage = cls(
            n_levels,
            columns,
            multipliers,
            np.concatenate([[0], np.cumsum(totals)]),
            np.ones(totals.sum(), bool),
            np.ones(totals.sum(), int),
            disallowed,
        )
        for factors, held in disallowed:
            for index in np.flatnonzero((columns[:, :, None] == factors).any(axis=1).all(axis=1)):
                combinations = np.array(np.unravel_index(np.arange(totals[index]), sizes[index])).T
                inside = np.searchsorted(columns[index], factors)
                coverage.required[
                    coverage.offsets[index] + np.flatnonzero((combinations[:, inside] == held).all(axis=1))
                ] = False
        return coverage

    def indices(self, runs: np.ndarray, sets: np.ndarray | slice = slice(None)) -> np.ndarray:
        """Return the place of the combination that each run holds of each set of factors."""
        return (runs[:, self.columns[sets]] * self.multipliers[sets]).sum(axis=2) + self.offsets[:-1][sets]

    def sets_sharing(self, index: int) -> np.ndarray:
        """Return the sets with a factor of the combination at a place: those a change to it can alter."""
        which = int(np.searchsorted(self.offsets, index, side="right")) - 1
        if which not in self.sharing:
            self.sharing[which] = np.flatnonzero(np.isin(self.columns, self.columns[which]).any(axis=1))
        return self.sharing[which]

    def counts(self, runs: np.ndarray) -> np.ndarray:
        """Return the number of runs that hold each combination."""
        return np.bincount(self.indices(runs).ravel(), minlength=len(self.required))

    def combination(self, index: int) -> dict[int, int]:
        """Return the factors and the levels of the combination at a place."""
        which = int(np.searchsorted(self.offsets, index, side="right")) - 1
        own = self.multipliers[which] > 0
        factors, multipliers = self.columns[which][own], self.multipliers[which][own]
        held = (index - self.offsets[which]) // multipliers % self.n_levels[factors]
        return dict(zip(factors.tolist(), held.tolist(), strict=True))

    def allowed(self, run: np.ndarray) -> bool:
        """Return whether a run, complete or not, holds no disallowed combination."""
        if not self.disallowed:
            return True
        if len(self.patterns) != len(self.disallowed):
            self.patterns = np.full((len(self.disallowed), len(self.n_levels)), -2)
            for row, (factors, held) in enumerate(self.disallowed):
                self.patterns[row, factors] = held
        return not ((self.patterns == run) | (self.patterns == -2)).all(axis=1).any()

    def completed(self, fixed: Mapping[int, int], rng: np.random.Generator) -> np.ndarray | None:
        """Return an allowed run with the fixed levels and random others, or None if there is none.

        The other factors take their levels in a random order. A factor with no level that is allowed sends
        the search back to the factor before it, so None says that no allowed run holds the fixed levels.
        The factors of a disallowed combination go first: the others always have a level, so the search
        never goes back through them (#1553). A None is kept as a disallowed combination, which it is.

        Raises
        ------
        ValueError
            When the search tries more than ``_MAX_SEARCH_TRIES`` levels.
        """
        run = np.full(len(self.n_levels), -1)
        run[list(fixed)] = list(fixed.values())
        if not self.allowed(run):
            return None
        constrained = set().union(*(factors.tolist() for factors, _ in self.disallowed))
        order = rng.permutation(len(run))
        free = [int(c) for c in order if c in constrained and c not in fixed]
        free += [int(c) for c in order if c not in constrained and c not in fixed]
        untried: list[list[int]] = [rng.permutation(self.n_levels[column]).tolist() for column in free]
        position, tries = 0, 0
        while 0 <= position < len(free):
            column = free[position]
            run[column] = -1
            while untried[position]:
                run[column] = untried[position].pop()
                tries += 1
                if self.allowed(run):
                    break
                run[column] = -1
            if tries > _MAX_SEARCH_TRIES:
                held = {int(factor): int(level) for factor, level in fixed.items()}
                raise ValueError(
                    f"The search for an allowed run that holds the levels {held} (by factor number) tried more than "
                    f"{_MAX_SEARCH_TRIES:,} levels. The disallowed combinations are too entangled: remove some."
                )
            if run[column] < 0:
                untried[position] = rng.permutation(self.n_levels[column]).tolist()
                position -= 1
            else:
                position += 1
        if position == len(free):
            return run
        factors = np.array(sorted(fixed))
        self.disallowed.append((factors, np.array([fixed[int(factor)] for factor in factors])))
        return None

    def lower_bound(self) -> int:
        """Return the most runs that one set of factors needs: each of its combinations, as often as it is needed."""
        return int(np.add.reduceat(np.where(self.required, self.need, 0), self.offsets[:-1]).max())

    def short(self, counts: np.ndarray) -> np.ndarray:
        """Return whether each combination is held in fewer runs than it needs."""
        return self.required & (counts < self.need)


def _factors(levels: object, at_least: int = 2) -> tuple[list[str], list[list[Hashable]], np.ndarray]:
    """Check the factors' levels; return the names, each factor's levels, and their numbers."""
    if not isinstance(levels, Mapping) or not levels:
        raise ValueError("levels is a mapping from each factor's name to its levels.")
    names = [str(name) for name in levels]
    values = []
    for name, column in levels.items():
        if (
            isinstance(column, str)
            or not isinstance(column, Sequence)
            or len(set(column)) != len(column)
            or len(column) < at_least
        ):
            raise ValueError(
                f"The factor {name!r} needs a list of at least {at_least} levels, each different. Got {column!r}."
            )
        values.append(list(column))
    if len(set(names)) != len(names):
        raise ValueError("Every factor needs a different name.")
    return names, values, np.array([len(column) for column in values])


def _stronger(higher_strength: object, names: list[str], strength: int) -> list[tuple[list[int], int]]:
    """Check ``higher_strength``; return each set's factors, as their numbers in order, and its strength."""
    if higher_strength is None:
        return []
    if isinstance(higher_strength, Mapping | str) or not isinstance(higher_strength, Sequence):
        raise TypeError(f"higher_strength must be a list of (factors, strength) pairs. Got {higher_strength!r}.")
    found = []
    for entry in higher_strength:
        if isinstance(entry, Mapping | str) or not isinstance(entry, Sequence) or len(entry) != 2:
            raise ValueError(f"Each entry of higher_strength is a pair (factors, strength). Got {entry!r}.")
        factors, higher = entry
        if (
            isinstance(factors, Mapping | str)
            or not isinstance(factors, Sequence)
            or any(str(factor) not in names for factor in factors)
            or len({str(factor) for factor in factors}) != len(factors)
        ):
            raise ValueError(f"higher_strength names {factors!r}: give a list of different factors of levels.")
        if isinstance(higher, bool) or not isinstance(higher, int) or not strength < higher <= len(factors):
            raise ValueError(
                f"The strength of {list(factors)} must be a whole number above strength, {strength}, and at most its "
                f"number of factors, {len(factors)}. Got {higher!r}."
            )
        found.append((sorted(names.index(str(factor)) for factor in factors), higher))
    return found


def _coded(disallowed: object, names: list[str], values: list[list[Hashable]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Check the disallowed combinations and rules; return the factors and the levels of each as numbers."""
    if disallowed is None:
        return []
    if isinstance(disallowed, Mapping | str) or not isinstance(disallowed, Sequence):
        raise TypeError("disallowed is a list of combinations, each a mapping from factor to level or a rule.")
    coded = []
    for combination in disallowed:
        if isinstance(combination, str):
            coded += _ruled(combination, names, values)
            continue
        if not isinstance(combination, Mapping) or not combination:
            raise ValueError(
                f"Each disallowed combination is a mapping from factor to level, or a rule. Got {combination!r}."
            )
        for name, level in combination.items():
            if name not in names or _place(values[names.index(name)], level) is None:
                raise ValueError(
                    f"The disallowed combination {dict(combination)!r} holds {name!r}: {level!r}, which is not a "
                    "level in levels."
                )
        factors = sorted(names.index(name) for name in combination)
        coded.append(
            (np.array(factors), np.array([_place(values[column], combination[names[column]]) for column in factors]))
        )
    return coded


def _ruled(rule: str, names: list[str], values: list[list[Hashable]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the combinations a rule disallows: those of the levels of the factors it names, where it holds.

    Each is cut to the fewest factors: a factor is left out where the rule holds at each of its levels, so
    ``"a == 1 or b == 2"`` gives ``{a: 1}`` and ``{b: 2}``, which hold for any level of the other factor.
    """
    # The workbench's expression language is walked, never run as Python; imported here, as its package is large.
    from process_improve.workbench._expressions import Expression  # noqa: PLC0415

    try:
        expression = Expression(rule, None)
    except ValueError as err:
        raise ValueError(f"The disallowed rule {rule!r} cannot be read: {err} {_RULE_LANGUAGE}") from None
    unknown = [name for name in expression.columns if name not in names]
    if unknown:
        raise ValueError(f"The disallowed rule {rule!r} names {unknown[0]!r}, which is not a factor.")
    if not expression.columns:
        raise ValueError(f"The disallowed rule {rule!r} names no factor.")
    if any(isinstance(part, ast.Pow) for part in ast.walk(expression._tree)):
        raise ValueError(f"The disallowed rule {rule!r} raises to a power (**), which a rule cannot.")
    factors = sorted({names.index(name) for name in expression.columns})
    _check_condition(
        expression._tree, rule, {name: values[names.index(name)] for name in expression.columns}, expression._names
    )
    sizes = [len(values[column]) for column in factors]
    if math.prod(sizes) > _MAX_RULE_COMBINATIONS:
        raise ValueError(
            f"The disallowed rule {rule!r} names factors with {math.prod(sizes):,} combinations of levels, more "
            f"than the {_MAX_RULE_COMBINATIONS:,} it can be checked on. Split it into rules that name fewer factors."
        )
    table = pd.DataFrame(
        list(itertools.product(*(values[column] for column in factors))), columns=[names[c] for c in factors]
    )
    # A narrower integer type wraps sooner, and the refusal below speaks of 64 bits.
    table = table.astype({name: np.int64 for name in table if table[name].dtype.kind == "i"})
    try:
        holds = expression.evaluate(table)
    except (TypeError, ValueError, ArithmeticError) as err:
        raise ValueError(f"The disallowed rule {rule!r} cannot be worked out on the levels: {err}.") from None
    if _wraps(expression, table, holds):
        raise ValueError(
            f"The disallowed rule {rule!r} cannot be worked out exactly on the levels: its arithmetic goes past what "
            "64-bit numbers hold. Write the levels in smaller units."
        )
    grid = holds.to_numpy(dtype=bool).reshape(sizes)
    if not grid.any() or grid.all():
        raise ValueError(
            f"The disallowed rule {rule!r} holds for {'every' if grid.all() else 'no'} combination of the levels of "
            f"{', '.join(names[column] for column in factors)}. Check the levels it names."
        )
    return _fewest_factors(grid, factors)


def _wraps(expression: Any, table: pd.DataFrame, holds: pd.Series) -> bool:  # noqa: ANN401 - the workbench's Expression
    """Return whether a rule's integer arithmetic wrapped: worked exactly, it holds on other combinations.

    pandas works integer levels in 64 bits, and a sum or product past 2**63 wraps round without an error. Python's
    integers do not wrap; floats stand in for them where a function (``exp``, ``log``) does not take them, and
    then a level past 2**53 is rounded.
    """
    integers = {name for name in table if pd.api.types.is_integer_dtype(table[name])}
    if not integers or _bitwise_on_integers(expression, integers):
        # shortcut: pandas reads & | ~ on Python integers as and, or and not, and floats do not take them, so such a
        # rule is not checked; #1842 checks each step of the arithmetic instead.
        return False
    with np.errstate(all="ignore"):
        try:
            worked = expression.evaluate(table.astype(dict.fromkeys(integers, object)))
        except (TypeError, ValueError, ArithmeticError, AttributeError):  # a function (log) or a division by 0
            worked = expression.evaluate(table.astype(dict.fromkeys(integers, float)))
    return not np.array_equal(holds.to_numpy(dtype=bool), worked.to_numpy(dtype=bool))


def _bitwise_on_integers(expression: Any, integers: set[Hashable]) -> bool:  # noqa: ANN401 - the workbench's Expression
    """Return whether ``&``, ``|`` or ``~`` takes a number, not a condition, in a rule over integer levels."""

    def number(side: ast.expr) -> bool:
        if isinstance(side, ast.Name):
            return expression._names[side.id] in integers
        if isinstance(side, ast.Constant):
            return not isinstance(side.value, bool)
        if isinstance(side, ast.BinOp):
            return not isinstance(side.op, ast.BitAnd | ast.BitOr)  # a bitwise one is checked on its own sides
        if isinstance(side, ast.UnaryOp):
            return isinstance(side.op, ast.USub | ast.UAdd)
        return isinstance(side, ast.Call)

    for node in ast.walk(expression._tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd | ast.BitOr):
            if number(node.left) or number(node.right):
                return True
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert) and number(node.operand):
            return True
    return False


def _check_condition(node: ast.expr, rule: str, levels: dict[str, list[Hashable]], names: dict[str, str]) -> None:
    """Refuse a part of a rule that is not a condition, or a comparison with a level the factor lacks."""
    if isinstance(node, ast.BoolOp) or (isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd | ast.BitOr)):
        for part in node.values if isinstance(node, ast.BoolOp) else (node.left, node.right):
            _check_condition(part, rule, levels, names)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not | ast.Invert):
        _check_condition(node.operand, rule, levels, names)
    elif isinstance(node, ast.Compare):
        _check_levels(node, rule, levels, names)
    elif not (isinstance(node, ast.Name) and all(isinstance(x, bool | np.bool_) for x in levels[names[node.id]])):
        raise ValueError(f"The disallowed rule {rule!r} joins a part that is not a comparison. {_RULE_LANGUAGE}")


def _check_levels(node: ast.Compare, rule: str, levels: dict[str, list[Hashable]], names: dict[str, str]) -> None:
    """Refuse ``factor == level`` or ``factor != level`` where the level is not one of the factor's.

    A level is matched as a mapping's is (``_place``), so a misspelt level in one part of a rule is refused, not
    read as a comparison that never holds.
    """
    if not isinstance(node.ops[0], ast.Eq | ast.NotEq):
        return
    sides = (node.left, node.comparators[0])
    for factor, level in (sides, sides[::-1]):
        if isinstance(factor, ast.Name) and isinstance(level, ast.Constant):
            name = names[factor.id]
            if _place(levels[name], level.value) is None:
                raise ValueError(
                    f"The disallowed rule {rule!r} compares {name!r} with {level.value!r}, which is not one of its "
                    f"levels {levels[name]}."
                )


def _fewest_factors(grid: np.ndarray, factors: list[int]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return combinations that hold every place where ``grid`` is True, and no other, each with the fewest factors.

    A combination starts as one place and leaves out each factor in turn where ``grid`` holds at all its levels.
    """
    combinations = set()
    for place in np.argwhere(grid):
        index: list[int | slice] = list(place)
        for position in range(len(factors)):
            wider = [*index[:position], slice(None), *index[position + 1 :]]
            if grid[tuple(wider)].all():
                index = wider
        combinations.add(tuple((factors[i], int(at)) for i, at in enumerate(index) if not isinstance(at, slice)))
    return [(np.array([f for f, _ in held]), np.array([at for _, at in held])) for held in sorted(combinations)]


def _place(column: list[Hashable], level: object) -> int | None:
    """Return the place of a level among a factor's levels, or None. A bool matches only a bool: True is not 1."""
    flag = isinstance(level, bool | np.bool_)
    return next((i for i, x in enumerate(column) if isinstance(x, bool | np.bool_) == flag and x == level), None)


def _numbered(runs: pd.DataFrame, names: list[str], values: list[list[Hashable]], label: str) -> np.ndarray:
    """Return each run's level of each factor as its place among the factor's levels."""
    numbered = []
    for name, column in zip(names, values, strict=True):
        places = []
        for level in runs[name]:
            place = None if pd.isna(level) else _place(column, level)
            if place is None:
                raise ValueError(f"The factor {name!r} has the level {level!r} in {label}, which is not in levels.")
            places.append(place)
        numbered.append(places)
    return np.array(numbered, dtype=int).T.reshape(len(runs), len(names))


def _made(existing_runs: object, names: list[str], values: list[list[Hashable]], coverage: _Coverage) -> np.ndarray:
    """Check the runs already made; return their levels as numbers, with no rows when there are none."""
    if existing_runs is None:
        return np.zeros((0, len(names)), dtype=int)
    if not isinstance(existing_runs, pd.DataFrame) or sorted(map(str, existing_runs.columns)) != sorted(names):
        raise ValueError(f"existing_runs must be a DataFrame with one column per factor: {', '.join(names)}.")
    made = _numbered(
        existing_runs.set_axis(list(map(str, existing_runs.columns)), axis=1), names, values, "existing_runs"
    )
    for row, run in enumerate(made):
        if not coverage.allowed(run):
            raise ValueError(f"Run {row} of existing_runs holds a disallowed combination.")
    return made


def _greedy(coverage: _Coverage, rng: np.random.Generator) -> np.ndarray:
    """Return runs that hold every combination an allowed run can hold, built one run at a time."""
    counts = np.zeros(len(coverage.required), dtype=int)
    runs: list[np.ndarray] = []

    def gains(candidates: np.ndarray) -> np.ndarray:
        places = coverage.indices(candidates)
        return (coverage.required[places] & (counts[places] < coverage.need[places])).sum(axis=1)

    while True:
        missing = np.flatnonzero(coverage.short(counts))
        if not len(missing):
            return np.array(runs, dtype=int).reshape(len(runs), len(coverage.n_levels))
        fixed = coverage.combination(int(missing[0]))
        first = coverage.completed(fixed, rng)
        if first is None:
            # No allowed run holds this combination, so it is not one to cover.
            coverage.required[missing[0]] = False
            continue
        completions = np.array([first, *(coverage.completed(fixed, rng) for _ in range(_N_COMPLETIONS - 1))])
        run = completions[int(np.argmax(gains(completions)))]
        for column in rng.permutation([column for column in range(len(run)) if column not in fixed]):
            changed = np.repeat(run[None, :], coverage.n_levels[column], axis=0)
            changed[:, column] = np.arange(coverage.n_levels[column])
            value = np.where([coverage.allowed(candidate) for candidate in changed], gains(changed), -1)
            if value.max() > value[run[column]]:
                run = changed[int(np.argmax(value))]
        runs.append(run)
        counts[coverage.indices(run[None, :])[0]] += 1


def _two_level_pairs(n_levels: np.ndarray, strength: int) -> np.ndarray | None:
    """Return the smallest array that holds every pair of levels of two-level factors, or None for other factors."""
    if strength != 2 or (n_levels != 2).any():
        return None
    n_runs = 4
    while math.comb(n_runs - 1, math.ceil(n_runs / 2)) < len(n_levels):
        n_runs += 1
    array = np.zeros((n_runs, len(n_levels)), dtype=int)
    subsets = itertools.combinations(range(1, n_runs), math.ceil(n_runs / 2))
    for column, subset in zip(range(len(n_levels)), subsets, strict=False):
        array[list(subset), column] = 1
    return array


def _bush(n_levels: np.ndarray, strength: int) -> np.ndarray | None:
    """Return Bush's orthogonal array with its levels folded onto the factors', or None if it is too large."""
    order = int(n_levels.max())
    while prime_power(order) is None:
        order += 1
    if len(n_levels) > order + 1 or order**strength > _MAX_ORTHOGONAL_RUNS:
        return None
    multiply, subtract = _field_tables(order)
    add = subtract[:, subtract[0]]
    coefficients = np.array(list(itertools.product(range(order), repeat=strength)))
    columns = []
    for element in range(order):
        value = coefficients[:, -1]
        for power in range(strength - 2, -1, -1):
            value = add[multiply[value, element], coefficients[:, power]]
        columns.append(value)
    columns.append(coefficients[:, -1])
    return np.column_stack(columns)[:, : len(n_levels)] % n_levels


def _reduced(coverage: _Coverage, runs: np.ndarray, lower_bound: int, rng: np.random.Generator) -> np.ndarray:
    """Return a covering array with as few runs as the annealing reaches, from one that covers."""
    budget = _MAX_TOTAL_MOVES
    while len(runs) > lower_bound and budget > 0:
        fewer, used = _one_run_fewer(coverage, runs, rng, min(_MAX_MOVES, _MOVES_PER_CELL * runs.size, budget))
        if fewer is None:
            break
        runs, budget = fewer, budget - used
    return runs


def _one_run_fewer(
    coverage: _Coverage, runs: np.ndarray, rng: np.random.Generator, n_moves: int
) -> tuple[np.ndarray | None, int]:
    """Return a covering array with one run fewer, or None if the annealing does not find one; and the moves used."""
    places, counts = coverage.indices(runs), coverage.counts(runs)
    # The combinations each run holds that would then be in too few runs.
    alone = (coverage.required[places] & (counts[places] <= coverage.need[places])).sum(axis=1)
    drop = int(np.argmin(alone))
    counts[places[drop]] -= 1
    runs, places = np.delete(runs, drop, axis=0), np.delete(places, drop, axis=0)
    missing = set(np.flatnonzero(coverage.short(counts)).tolist())
    for move in range(n_moves):
        if not missing:
            return runs, move
        ordered = sorted(missing)
        target = ordered[int(rng.integers(len(ordered)))]
        fixed = coverage.combination(target)
        row = int(rng.integers(len(runs)))
        changed = runs[row].copy()
        changed[list(fixed)] = list(fixed.values())
        if not coverage.allowed(changed):
            continue
        sets = coverage.sets_sharing(target)
        before, after = places[row, sets], coverage.indices(changed[None, :], sets)[0]
        differ = before != after
        lost, won = before[differ], after[differ]
        lost = lost[coverage.required[lost] & (counts[lost] <= coverage.need[lost])]
        won = won[coverage.required[won] & (counts[won] < coverage.need[won])]
        rise = len(lost) - len(won)
        if rise <= 0 or rng.random() < math.exp(-rise / (_HOT * (_COLD / _HOT) ** (move / n_moves))):
            counts[before] -= 1
            counts[after] += 1
            runs[row], places[row, sets] = changed, after
            missing.difference_update(won[counts[won] >= coverage.need[won]].tolist())
            missing.update(lost.tolist())
    return (None if missing else runs), n_moves
