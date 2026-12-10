"""Main-effects plans for factors of any level counts: an orthogonal array, or the nearest to one.

A design is orthogonal for main effects when every two of its factors show each combination of
their levels equally often (an orthogonal array of strength 2). Then no main effect biases
another, and each is estimated with the least variance the runs allow. For factors of several
level counts such an array often exists at a size no standard array has: one 4-level, one 6-level
and eleven 2-level factors fit an orthogonal array of 24 runs.

The measure
-----------
Pearson's chi-square statistic of independence between two columns is zero exactly when the two
are orthogonal, and :func:`pairwise_chi_square` gives it for every pair. The search works on the
sum over the pairs, in a form of the J2 of Xu (2002): with ``delta_ij`` the sum, over the factors on
which runs ``i`` and ``j`` agree, of the factor's weight at their level,

    J2 = sum over every two runs, each run with itself too, of delta_ij^2.

A factor's weight at a level is ``n`` over the number of runs at that level: its level count, as in
Xu (2002), when it uses its levels equally often. J2 is then a constant plus ``2 n`` times the sum of
the chi-squares, so the design of least J2 is the design of least total chi-square, and the constant
is reached exactly when every two factors are orthogonal. With levels used equally often every
quantity is a whole number, and the search compares exactly; otherwise a change in J2 below
``_TOLERANCE`` is taken as none.

Two factors of ``s`` and ``t`` levels cannot be orthogonal when the number of runs is no multiple
of ``s t``. :func:`least_chi_square` gives a lower bound on the total chi-square that the number of
runs allows when each factor uses its levels as equally often as it can (the first levels one run
more than the others when the number of runs is no multiple of its level count). A design that
reaches it is the nearest to orthogonal of the designs of its size that use their levels so, and the
search stops there. A design that uses its levels unequally, in proportion across factors, can have a
smaller total, and is not searched.

The search
----------
The columns are built one at a time, those of most levels first. A new column starts as a random
column that uses its levels as equally often as the runs allow, and the levels of two of its runs
are interchanged while that lowers J2 (the interchange that lowers it most each time); the best of
several starts is kept. Then each column in turn is improved against all the others, until a pass
over the columns changes nothing. The whole is repeated from new random columns, and the best design
is returned.

Nothing is searched when the package holds an orthogonal array of the size asked for: a stored
array with a column for every factor (the arrays of the ``"taguchi"`` design); for factors of two
levels each, a Hadamard matrix (the ``"plackett_burman"`` design); or an array built from a
difference scheme or a stored array, with columns replaced by small arrays and levels merged
(``_mixed_arrays``), such as one 12-level and twelve 3-level factors in 36 runs.

References
----------
Xu, H. (2002). An algorithm for constructing orthogonal and nearly-orthogonal arrays with mixed
levels and small runs. *Technometrics*, 44(4), 356-368.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import math
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from process_improve._random import check_random_state
from process_improve.experiments._finite_fields import hadamard_matrix
from process_improve.experiments._mixed_arrays import constructed_array
from process_improve.experiments._orthogonal_arrays import ORTHOGONAL_ARRAY_NAMES
from process_improve.experiments.designs_screening import _taguchi_codes, dispatch_plackett_burman, dispatch_taguchi

if TYPE_CHECKING:
    from process_improve.experiments.factor import Factor

#: Random starts for one column while the design is built, and while it is improved afterwards.
_COLUMN_STARTS = 10
_COLUMN_STARTS_AFTER = 5

#: Whole-design restarts: ``_SEARCH_WORK // (runs^2 x factors)``, within these limits.
_SEARCH_WORK = 5_000_000
_FEWEST_RESTARTS, _MOST_RESTARTS = 5, 500

#: A change in J2 smaller than this is taken as none: weights that are not whole numbers are rounded.
_TOLERANCE = 1e-9

#: Most runs the search takes: its time grows with the cube of the runs, and is a minute at 200. A stored,
#: Hadamard or built array of more runs is used.
_MOST_RUNS = 100

#: Most runs of any plan: those of the largest Plackett-Burman design, whose columns are chosen by search.
_MOST_PLAN_RUNS = 256


def pairwise_chi_square(design: np.ndarray) -> np.ndarray:
    """Return Pearson's chi-square statistic of independence between every two columns of a design.

    For columns ``a`` and ``b`` with ``n_uv`` runs at level ``u`` of ``a`` and level ``v`` of ``b``,
    the statistic is the sum over ``u`` and ``v`` of ``(n_uv - e_uv)^2 / e_uv``, where
    ``e_uv = n_u n_v / n`` is the count the two columns' own level counts would give if the columns
    were independent. It is zero exactly when the two columns are orthogonal: the main effects of
    the two factors are then estimated independently of each other.

    Parameters
    ----------
    design : np.ndarray
        One row per run and one column per factor. The entries of a column are its levels, of any
        type that can be compared for equality.

    Returns
    -------
    np.ndarray
        Symmetric array with one row and one column per factor, zero on the diagonal.

    Raises
    ------
    ValueError
        If ``design`` is not a two-dimensional array with at least one run.
    """
    design = np.asarray(design)
    if design.ndim != 2 or len(design) == 0:
        raise ValueError("design must be a two-dimensional array with at least one run.")
    n, k = design.shape
    coded = [np.unique(design[:, j], return_inverse=True)[1] for j in range(k)]
    chi_square = np.zeros((k, k))
    for a, b in itertools.combinations(range(k), 2):
        counts = np.zeros((coded[a].max() + 1, coded[b].max() + 1))
        np.add.at(counts, (coded[a], coded[b]), 1)
        expected = np.outer(counts.sum(axis=1), counts.sum(axis=0)) / n
        chi_square[a, b] = chi_square[b, a] = ((counts - expected) ** 2 / expected).sum()
    return chi_square


def least_runs(n_levels: list[int]) -> int:
    """Return the fewest runs in which factors of these level counts can be orthogonal for main effects.

    Two factors of ``s`` and ``t`` levels show each combination equally often only when the number of
    runs is a multiple of ``s t``, and the main effects take ``1 + sum(s - 1)`` parameters. The result
    is the smallest number of runs that meets both. An orthogonal array of that size need not exist.

    Parameters
    ----------
    n_levels : list[int]
        The number of levels of each factor, each 2 or more.

    Returns
    -------
    int
        The number of runs.
    """
    step = math.lcm(*n_levels, *(s * t for s, t in itertools.combinations(n_levels, 2)))
    return step * math.ceil((1 + sum(s - 1 for s in n_levels)) / step)


def _runs_at_each_level(n: int, n_levels: int) -> np.ndarray:
    """Return how many of ``n`` runs a column puts at each level: as equal as can be, the first levels the more."""
    return n // n_levels + (np.arange(n_levels) < n % n_levels)


def _least_sum(at: int, sizes: np.ndarray) -> Fraction:
    """Return the least sum of ``x_v^2 / sizes[v]`` over whole numbers ``x_v`` that add up to ``at``.

    The sum is convex in each ``x_v``, so adding the ``at`` units one at a time where each adds least
    (``(2 x_v + 1) / sizes[v]``) gives the least. Every unit that adds less than the last one added is
    in the least, which puts each ``x_v`` within ``(m + 1) / 2`` of ``at sizes[v] / S``, its least when it
    need not be whole (``m`` sizes adding up to ``S``). The units start that far below it, so only a few
    are added one at a time.
    """
    whole = [int(size) for size in sizes]
    total = sum(whole)
    counts = [max(0, (2 * at * size - (len(whole) + 1) * total) // (2 * total)) for size in whole]
    for _ in range(at - sum(counts)):
        v = min(range(len(whole)), key=lambda v: Fraction(2 * counts[v] + 1, whole[v]))
        counts[v] += 1
    return sum((Fraction(x * x, size) for x, size in zip(counts, whole, strict=True)), Fraction(0))


@functools.cache
def _least_excess(n: int, s: int, t: int) -> Fraction:
    """Return a lower bound on ``n`` times the chi-square of two columns of ``s`` and ``t`` levels in ``n`` runs.

    With ``n_uv`` runs at level ``u`` of the one column, of ``f_u`` runs, and level ``v`` of the other, of
    ``g_v``, ``n`` times the chi-square is ``n^2`` times the sum of ``n_uv^2 / (f_u g_v)``, less ``n^2``.
    Leaving out that the ``n_uv`` must add up to ``g_v`` over ``u`` gives a sum for each ``u`` alone, whose
    least :func:`_least_sum` finds; the bound is the larger of that and the same with the columns in turn.
    When each column uses its levels equally often, it is the least there is: the counts as equal as whole
    numbers can be, ``r (s t - r)`` with ``r`` the remainder of ``n`` divided by ``s t``, and 0 when ``n``
    is a multiple of ``s t``.
    """
    rows, columns = _runs_at_each_level(n, min(s, n)), _runs_at_each_level(n, min(t, n))
    bounds = [
        sum((_least_sum(int(at), sizes) / int(at) for at in by), Fraction(0))
        for by, sizes in ((rows, columns), (columns, rows))
    ]
    return n * n * (max(bounds) - 1)


def least_chi_square(n_runs: int, n_levels: list[int]) -> float:
    """Return a lower bound on the total chi-square of ``n_runs`` runs of factors with these level counts.

    The sum, over the pairs of factors, of a bound on the least chi-square the pair can have in ``n_runs``
    runs, each factor using its levels as equally often as the runs allow: 0 for a pair of ``s`` and ``t``
    levels when ``n_runs`` is a multiple of ``s t``, and above 0 otherwise (the counts of the ``s t``
    combinations cannot then be in proportion). No design of that size whose factors use their levels so
    has a smaller total, so such a design that reaches the bound is the nearest to orthogonal of them. The
    bound need not be reached: when it is 0, it is reached only by an orthogonal array. When ``n_runs`` is a
    multiple of every level count, it is the least each pair can have. A level count above ``n_runs`` counts
    as ``n_runs``, the levels that can have a run.

    Parameters
    ----------
    n_runs : int
        The number of runs.
    n_levels : list[int]
        The number of levels of each factor.

    Returns
    -------
    float
        The bound on the sum over the pairs of factors of :func:`pairwise_chi_square`.
    """
    return float(sum(_least_excess(n_runs, s, t) for s, t in itertools.combinations(n_levels, 2)) / n_runs)


def _agreement(column: np.ndarray, n_levels: int) -> np.ndarray:
    """Return, for every two runs with the same level of ``column`` (a run and itself too), the weight of that level.

    The weight is ``n`` over the number of runs at the level: the level count when the levels are used
    equally often. Two runs at different levels get 0.
    """
    weight = len(column) / np.bincount(column, minlength=n_levels)
    return np.where(column[:, None] == column[None, :], weight[column][:, None], 0.0)


def _j2_excess(delta: np.ndarray, n_levels: list[int]) -> float:
    """Return J2 less its lower bound, halved: ``n`` times the total chi-square, and 0 for an orthogonal array.

    ``delta`` is the runs-by-runs sum over the columns of :func:`_agreement`. Each column adds ``n^2``
    times its level count to J2, and each two columns twice ``n^2`` plus ``n`` times their chi-square.
    """
    n, m = len(delta), len(n_levels)
    return float((delta**2).sum() - n * n * (sum(n_levels) + m * (m - 1))) / 2


def _interchanged(delta: np.ndarray, column: np.ndarray, n_levels: int) -> tuple[np.ndarray, float]:
    """Interchange the levels of two runs of ``column`` while that lowers J2; return the column and its cost.

    The cost is the sum, over the pairs of runs with the same level of the column (each run with itself,
    and every other pair twice), of the weight of that level times their agreement ``delta`` on the other
    columns. The J2 the column adds is twice the cost, plus a constant. With ``G[i, u]`` the sum of ``delta``
    between run ``i`` and the runs at level ``u``, and ``w_i`` the weight of run ``i``'s level, interchanging
    the levels of runs ``a`` and ``b`` changes the cost by ``2 (w_b G[a, b's level] + w_a G[b, a's level] -
    w_a G[a, a's level] - w_b G[b, b's level] - (w_a + w_b) delta[a, b]) + (w_a + w_b) (delta[a, a] +
    delta[b, b])``. The interchange that lowers it most is made each time; it keeps the runs at each level,
    so the weights stay as they are.
    """
    column = column.copy()
    runs = np.arange(len(column))
    weight = len(column) / np.bincount(column, minlength=n_levels)
    diagonal = np.diag(delta)
    itself = diagonal[:, None] + diagonal[None, :]
    # With its levels used equally often a column has one weight w, the usual case: the change is then 2 w times
    # a sum whose last terms do not change from one interchange to the next. The weighted sum takes twice as long.
    equal = bool(np.all(weight == weight[0]))
    fixed, scale = (itself - 2 * delta, 2 * weight[0]) if equal else (None, 1.0)
    while True:
        to_level = delta @ (column[:, None] == np.arange(n_levels))
        own = to_level[runs, column]
        other = to_level[:, column]
        if fixed is not None:
            away = other - own[:, None]  # G[a, b's level] - G[a, a's level]
            change = away + away.T + fixed
        else:
            w = weight[column]
            own, other, both = w * own, other * w[None, :], w[:, None] + w[None, :]
            change = 2 * (other + other.T - own[:, None] - own[None, :] - both * delta) + both * itself
        change[column[:, None] == column[None, :]] = 0
        a, b = np.unravel_index(np.argmin(change), change.shape)
        if change[a, b] * scale >= -_TOLERANCE:
            return column, float(own.sum() * scale / 2 if equal else own.sum())
        column[[a, b]] = column[[b, a]]


def _best_column(delta: np.ndarray, starts: list[np.ndarray], n_levels: int, target: float) -> tuple[np.ndarray, float]:
    """Return the best of the columns that :func:`_interchanged` makes of ``starts``, and its cost.

    ``target`` is the least cost a column can have (:func:`_least_cost`); the first start to reach it
    is returned.
    """
    best, best_cost = starts[0], math.inf
    for start in starts:
        column, cost = _interchanged(delta, start, n_levels)
        if cost < best_cost:
            best, best_cost = column, cost
        if best_cost <= target + _TOLERANCE:
            break
    return best, best_cost


def _slack(n: int, m: int) -> float:
    """Return the change in J2 taken as none: J2 is a difference of two sums of order ``n^2 m^2``."""
    return _TOLERANCE * n * n * m * m


def _random_columns(n: int, n_levels: int, count: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Return ``count`` random columns of ``n`` runs that use their levels as equally often as ``n`` allows."""
    balanced = np.sort(np.arange(n) % n_levels)
    return [rng.permutation(balanced) for _ in range(count)]


def _least_cost(n: int, n_levels: list[int], column: int) -> float:
    """Return a lower bound on the cost (see :func:`_interchanged`) of a column beside the other columns.

    The cost is ``n`` times the sum of the column's chi-squares with the others, plus ``n^2`` for each
    other column, and :func:`_least_excess` bounds each chi-square.
    """
    levels = n_levels[column]
    others = n_levels[:column] + n_levels[column + 1 :]
    return float(n * n * len(others) + sum(_least_excess(n, levels, other) for other in others))


def _one_search(n: int, n_levels: list[int], least: float, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Build a design column by column, then improve each column against the others; return it and its J2 excess.

    The columns are improved, in a random order, until a pass over them lowers nothing or the excess
    is at ``least``, the least it can be.
    """
    design = np.empty((n, 0), dtype=np.int64)
    delta = np.zeros((n, n))
    for j, levels in enumerate(n_levels):
        target = _least_cost(n, n_levels[: j + 1], j)
        column, _ = _best_column(delta, _random_columns(n, levels, _COLUMN_STARTS, rng), levels, target)
        design = np.column_stack([design, column])
        delta += _agreement(column, levels)

    # A pass can only lower the excess: each column's current levels are among its starts.
    slack = _slack(n, len(n_levels))
    before, excess = math.inf, _j2_excess(delta, n_levels)
    while least + slack < excess < before - slack:
        for j in rng.permutation(len(n_levels)):
            levels = n_levels[j]
            others = delta - _agreement(design[:, j], levels)
            starts = [design[:, j], *_random_columns(n, levels, _COLUMN_STARTS_AFTER, rng)]
            column, _ = _best_column(others, starts, levels, _least_cost(n, n_levels, j))
            design[:, j] = column
            delta = others + _agreement(column, levels)
        before, excess = excess, _j2_excess(delta, n_levels)
    return design, excess


def _estimates_every_main_effect(design: np.ndarray, n_levels: list[int]) -> bool:
    """Whether the main-effects model, an intercept and each factor's levels, has full rank in these runs."""
    columns = [np.ones((len(design), 1))]
    columns += [design[:, [j]] == np.arange(1, levels) for j, levels in enumerate(n_levels)]
    model = np.hstack(columns).astype(float)
    return int(np.linalg.matrix_rank(model)) == model.shape[1]


def _search(n: int, n_levels: list[int], rng: np.random.Generator) -> np.ndarray:
    """Return the design of least J2 found in which every main effect can be estimated.

    The search starts again from new random columns until a design is at the least J2 that ``n`` runs
    allow (:func:`least_chi_square`), or the restarts are used up.

    Raises
    ------
    ValueError
        If no search ends in a design that estimates every main effect.
    """
    least = float(sum(_least_excess(n, s, t) for s, t in itertools.combinations(n_levels, 2)))
    n_restarts = int(np.clip(_SEARCH_WORK // (n * n * len(n_levels)), _FEWEST_RESTARTS, _MOST_RESTARTS))
    best, best_excess = None, math.inf
    for _ in range(n_restarts):
        design, excess = _one_search(n, n_levels, least, rng)
        if excess < best_excess and _estimates_every_main_effect(design, n_levels):
            best, best_excess = design, excess
        if best_excess <= least + _slack(n, len(n_levels)):
            break
    if best is None:
        raise ValueError(
            f"No design of {n} runs was found in which every main effect of these factors can be estimated. "
            "Ask for more runs, or use design_type='d_optimal' with model_type='main_effects'."
        )
    return best


def _stored_design(factors: list[Factor], n: int) -> tuple[np.ndarray, dict] | None:
    """Return the factors in a stored orthogonal array of ``n`` runs, as the Taguchi design does, or None."""
    for name in ORTHOGONAL_ARRAY_NAMES:
        if int(name[1 : name.index("(")]) == n:
            with contextlib.suppress(ValueError):  # this array has no column for one of the factors
                return dispatch_taguchi(factors, name)
    return None


def _levels_and_metadata(
    factors: list[Factor], n: int, random_state: int | np.random.Generator | None
) -> tuple[np.ndarray, dict]:
    """Return each run's level of each factor, from 0, and what is known of where the design came from.

    Two-level factors in a multiple of 4 runs take the columns of a Hadamard matrix, as the
    Plackett-Burman design does, or in one run fewer those columns less their last run; other factors
    take an array built by :func:`constructed_array` when one fits; any other factors are searched.

    Raises
    ------
    ValueError
        If the factors are to be searched in more than ``_MOST_RUNS`` runs.
    """
    n_levels = [len(f.levels) if f.levels else 2 for f in factors]
    # A Hadamard design less one run puts every pair of columns as near equal as 4m - 1 runs can, so it is at the
    # bound; any 4m - 1 columns of a Hadamard matrix less a row are independent, as every cofactor is +-det / 4m.
    for runs in (n, n + 1):
        if set(n_levels) == {2} and runs % 4 == 0 and hadamard_matrix(runs) is not None:
            signs, metadata = dispatch_plackett_burman(factors, runs)
            return (signs[:n] > 0).astype(np.int64), {key: metadata[key] for key in ("construction", "columns")}
    if (built := constructed_array(n, n_levels)) is not None:
        return built[0], {"construction": built[1]}
    if n > _MOST_RUNS:
        raise ValueError(
            f"No orthogonal array of {n} runs for these factors is stored or built here, and the search is made "
            f"for up to {_MOST_RUNS} runs. Ask for fewer runs, or use design_type='d_optimal' with "
            "model_type='main_effects'."
        )
    # The columns of most levels first: they leave the least freedom, and the rest fit around them.
    order = sorted(range(len(n_levels)), key=lambda i: -n_levels[i])
    found = _search(n, [n_levels[i] for i in order], check_random_state(random_state))
    return found[:, np.argsort(order)], {}


def _checked_runs(n_levels: list[int], n_runs: int | None) -> int:
    """Return the number of runs to build: ``n_runs``, checked, or :func:`least_runs` of the factors.

    Raises
    ------
    ValueError
        If ``n_runs`` is not a whole number, is fewer than the main effects need, or is more than
        ``_MOST_PLAN_RUNS``.
    """
    needed = 1 + sum(levels - 1 for levels in n_levels)
    asked = n_runs is not None
    if n_runs is None:
        n_runs = least_runs(n_levels)
    elif isinstance(n_runs, bool) or not math.isfinite(n_runs) or int(n_runs) != n_runs:
        raise ValueError(f"The number of runs must be a whole number; got {n_runs!r}.")
    if n_runs < needed:
        raise ValueError(
            f"A main-effects plan of these factors takes at least {needed} runs, one for each parameter of the "
            f"main-effects model; got {n_runs}. The fewest in which they can be orthogonal are {least_runs(n_levels)}."
        )
    if n_runs > _MOST_PLAN_RUNS:
        raise ValueError(
            f"A main-effects plan is made for up to {_MOST_PLAN_RUNS} runs; {n_runs} "
            f"{'were asked for' if asked else 'are the fewest in which these factors can be orthogonal'}. "
            "Use design_type='d_optimal' with model_type='main_effects'."
        )
    return int(n_runs)


def main_effects_plan(
    factors: list[Factor],
    n_runs: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate a design that is orthogonal for main effects, or as near to it as the search finds.

    Parameters
    ----------
    factors : list[Factor]
        Categorical factors (their ``levels``) and continuous factors: two levels, the low and the
        high, or the values in ``levels``.
    n_runs : int or None
        The number of runs: at least the number of parameters of the main-effects model. ``None``
        takes :func:`least_runs`, the fewest runs in which the factors can be orthogonal. When it is
        no multiple of a factor's level count, the factor's first levels each get one run more than
        the others.
    random_state : int, np.random.Generator or None
        Seed or generator for the search. A stored, constructed or Hadamard array uses none.

    Returns
    -------
    tuple[np.ndarray, dict]
        The coded design matrix (-1 / +1 for two levels, equally spaced codes otherwise, a
        continuous factor's own ``levels`` coded to [-1, 1]), and metadata:

        - ``orthogonal``: whether every two factors are orthogonal.
        - ``chi_square``: the sum over the pairs of factors of :func:`pairwise_chi_square`; 0 when
          orthogonal.
        - ``chi_square_lower_bound``: :func:`least_chi_square` for this number of runs. When
          ``chi_square`` equals it, no design of this size whose factors use their levels as
          equally often as they can is nearer to orthogonal.
        - ``pairs_not_orthogonal``: ``(factor, factor, chi-square)`` for each pair that is not,
          the largest first.
        - ``orthogonal_array`` and ``columns`` when a stored array is used (as the Taguchi design);
          ``construction`` and ``columns`` when a Hadamard matrix is (as the Plackett-Burman design);
          ``construction`` alone when an array is built from a difference scheme or a stored array.

    Raises
    ------
    ValueError
        If a factor is a mixture component, ``n_runs`` cannot be used (see above), no array of that
        size is stored or built and it is more than the search takes (100 runs), or no design is found
        in which every main effect can be estimated.
    """
    mixture = [f.name for f in factors if f.type.value == "mixture"]
    if mixture:
        raise ValueError(f"A main-effects plan takes no mixture components; {mixture} are.")
    n_levels = [len(f.levels) if f.levels else 2 for f in factors]
    n = _checked_runs(n_levels, n_runs)

    stored = _stored_design(factors, n)
    if stored is not None:
        coded, metadata = stored
    else:
        levels, metadata = _levels_and_metadata(factors, n, random_state)
        coded = np.column_stack([_taguchi_codes(f, n_levels[i])[levels[:, i]] for i, f in enumerate(factors)])
        coded = coded.astype(float)

    chi_square = pairwise_chi_square(coded)
    pairs = [
        (factors[a].name, factors[b].name, float(chi_square[a, b]))
        for a, b in itertools.combinations(range(len(factors)), 2)
        if chi_square[a, b] > 0
    ]
    metadata.update(
        orthogonal=not pairs,
        chi_square=float(sum(value for _, _, value in pairs)),
        chi_square_lower_bound=least_chi_square(n, n_levels),
        pairs_not_orthogonal=sorted(pairs, key=lambda pair: -pair[2]),
    )
    return coded, metadata
