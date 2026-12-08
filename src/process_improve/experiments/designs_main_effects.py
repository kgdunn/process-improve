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
sum over the pairs, in the form of Xu (2002): with ``delta_ij`` the sum, over the factors on which
runs ``i`` and ``j`` agree, of the factor's level count,

    J2 = sum over pairs of runs of delta_ij^2.

For columns that use each of their levels equally often, J2 is its lower bound plus ``n`` times
the sum of the chi-squares, so the design of least J2 is the design of least total chi-square, and
the bound is reached exactly by an orthogonal array. Every quantity is a whole number, so the
search compares exactly.

Two factors of ``s`` and ``t`` levels cannot be orthogonal when the number of runs is no multiple
of ``s t``. :func:`least_chi_square` gives the least total chi-square that the number of runs
allows; a design that reaches it is the nearest to orthogonal of its size, and the search stops
there.

The search
----------
The columns are built one at a time, those of most levels first. A new column starts as a random
balanced column, and the levels of two of its runs are interchanged while that lowers J2 (the
interchange that lowers it most each time); the best of several starts is kept. Then each column
in turn is improved against all the others, until a pass over the columns changes nothing. The
whole is repeated from new random columns, and the best design is returned.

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
import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

from process_improve._random import check_random_state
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

#: Most runs the search takes: its time grows with the cube of the runs, and is a minute at 200. A stored,
#: Hadamard or built array of more runs is used.
_MOST_RUNS = 100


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


def _least_excess(n: int, s: int, t: int) -> int:
    """Return ``n`` times the least chi-square that two columns of ``s`` and ``t`` levels can have in ``n`` runs.

    The chi-square is a convex function of the ``s t`` counts of the combinations of levels, which add
    up to ``n``, so it is least when the counts are as equal as whole numbers can be. With ``r`` the
    remainder of ``n`` divided by ``s t``, that is ``r`` counts one above the others, and ``n`` times
    the chi-square is then ``r (s t - r)``: 0 when ``n`` is a multiple of ``s t``.
    """
    remainder = n % (s * t)
    return remainder * (s * t - remainder)


def least_chi_square(n_runs: int, n_levels: list[int]) -> float:
    """Return a lower bound on the total chi-square of ``n_runs`` runs of factors with these level counts.

    The sum, over the pairs of factors, of the least chi-square the pair can have in ``n_runs`` runs:
    0 for a pair of ``s`` and ``t`` levels when ``n_runs`` is a multiple of ``s t``, and above 0
    otherwise (the counts of the ``s t`` combinations cannot then be equal). No design of that
    size has a smaller total, so a design that reaches the bound is the nearest to orthogonal.
    The bound need not be reached: when it is 0, it is reached only by an orthogonal array.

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
    return sum(_least_excess(n_runs, s, t) for s, t in itertools.combinations(n_levels, 2)) / n_runs


def _agreement(column: np.ndarray) -> np.ndarray:
    """Return 1 where two different runs have the same level of ``column``, else 0."""
    same = (column[:, None] == column[None, :]).astype(np.int64)
    np.fill_diagonal(same, 0)
    return same


def _j2_excess(delta: np.ndarray, n_levels: list[int]) -> int:
    """Return J2 less its lower bound: ``n`` times the total chi-square, and 0 for an orthogonal array.

    ``delta`` is the runs-by-runs table of weighted agreements, zero on its diagonal. The bound is
    that of Xu (2002, Lemma 1) with each factor's weight equal to its level count.
    """
    n, m, total = len(delta), len(n_levels), sum(n_levels)
    twice_bound = m * m * n * n + n * n * (total - m) - n * total * total
    return int((delta**2).sum() - twice_bound) // 2


def _interchanged(delta: np.ndarray, column: np.ndarray, n_levels: int) -> tuple[np.ndarray, int]:
    """Interchange the levels of two runs of ``column`` while that lowers J2; return the column and its cost.

    The cost is the sum, over the pairs of runs with the same level of the column, of their agreement
    ``delta`` on the other columns (each pair counted twice). The J2 the column adds is that cost times
    the column's level count, plus a constant. Interchanging the levels of runs ``a`` and ``b`` changes
    the cost by twice ``g[a, level of b] + g[b, level of a] - g[a, level of a] - g[b, level of b] -
    2 delta[a, b]``, with ``g[i, u]`` the sum of ``delta`` between run ``i`` and the runs at level ``u``
    (the last term takes ``a`` and ``b`` themselves out of the first two); the interchange that lowers
    it most is made each time.
    """
    column = column.copy()
    runs = np.arange(len(column))
    while True:
        to_level = delta @ (column[:, None] == np.arange(n_levels)).astype(np.int64)
        own = to_level[runs, column]
        other = to_level[:, column]
        change = other + other.T - own[:, None] - own[None, :] - 2 * delta
        change[column[:, None] == column[None, :]] = 0
        a, b = np.unravel_index(np.argmin(change), change.shape)
        if change[a, b] >= 0:
            return column, int(own.sum())
        column[[a, b]] = column[[b, a]]


def _best_column(delta: np.ndarray, starts: list[np.ndarray], n_levels: int, target: int) -> tuple[np.ndarray, int]:
    """Return the best of the columns that :func:`_interchanged` makes of ``starts``, and its cost.

    ``target`` is the least cost a column can have (:func:`_least_cost`); the first start to reach it
    is returned.
    """
    best, best_cost = starts[0], -1
    for start in starts:
        column, cost = _interchanged(delta, start, n_levels)
        if best_cost < 0 or cost < best_cost:
            best, best_cost = column, cost
        if best_cost == target:
            break
    return best, best_cost


def _random_columns(n: int, n_levels: int, count: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Return ``count`` random columns of ``n`` runs that use each of ``n_levels`` levels equally often."""
    balanced = np.repeat(np.arange(n_levels), n // n_levels)
    return [rng.permutation(balanced) for _ in range(count)]


def _least_cost(n: int, n_levels: list[int], column: int) -> int:
    """Return the least cost (see :func:`_interchanged`) a column can have beside the other columns.

    A column of ``s`` levels orthogonal to every other column costs ``n^2 / s`` for each other column,
    less ``n`` times the other columns' level counts. Each chi-square with another column adds ``n / s``
    times itself, and :func:`_least_excess` gives the least that can be.
    """
    levels = n_levels[column]
    others = n_levels[:column] + n_levels[column + 1 :]
    orthogonal = n * n * len(others) // levels - n * sum(others)
    return orthogonal + sum(_least_excess(n, levels, other) for other in others) // levels


def _one_search(n: int, n_levels: list[int], least: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Build a design column by column, then improve each column against the others; return it and its J2 excess.

    The columns are improved, in a random order, until a pass over them lowers nothing or the excess
    is at ``least``, the least it can be.
    """
    design = np.empty((n, 0), dtype=np.int64)
    delta = np.zeros((n, n), dtype=np.int64)
    for j, levels in enumerate(n_levels):
        target = _least_cost(n, n_levels[: j + 1], j)
        column, _ = _best_column(delta, _random_columns(n, levels, _COLUMN_STARTS, rng), levels, target)
        design = np.column_stack([design, column])
        delta += levels * _agreement(column)

    before, excess = -1, _j2_excess(delta, n_levels)
    while excess not in (least, before):
        for j in rng.permutation(len(n_levels)):
            levels = n_levels[j]
            others = delta - levels * _agreement(design[:, j])
            starts = [design[:, j], *_random_columns(n, levels, _COLUMN_STARTS_AFTER, rng)]
            column, _ = _best_column(others, starts, levels, _least_cost(n, n_levels, j))
            design[:, j] = column
            delta = others + levels * _agreement(column)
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
    least = sum(_least_excess(n, s, t) for s, t in itertools.combinations(n_levels, 2))
    n_restarts = int(np.clip(_SEARCH_WORK // (n * n * len(n_levels)), _FEWEST_RESTARTS, _MOST_RESTARTS))
    best, best_excess = None, -1
    for _ in range(n_restarts):
        design, excess = _one_search(n, n_levels, least, rng)
        if (best is None or excess < best_excess) and _estimates_every_main_effect(design, n_levels):
            best, best_excess = design, excess
        if best_excess == least:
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
    Plackett-Burman design does, and other factors an array built by :func:`constructed_array` when
    one fits; any other factors are searched.

    Raises
    ------
    ValueError
        If the factors are to be searched in more than ``_MOST_RUNS`` runs.
    """
    n_levels = [len(f.levels) if f.levels else 2 for f in factors]
    if set(n_levels) == {2} and n % 4 == 0:
        signs, metadata = dispatch_plackett_burman(factors, n)
        return (signs > 0).astype(np.int64), {key: metadata[key] for key in ("construction", "columns")}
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
        If ``n_runs`` is not a whole number, is fewer than the main effects need, or is not a multiple
        of every factor's level count.
    """
    needed = 1 + sum(levels - 1 for levels in n_levels)
    step = math.lcm(*n_levels)
    if n_runs is None:
        n_runs = least_runs(n_levels)
    elif isinstance(n_runs, bool) or int(n_runs) != n_runs:
        raise ValueError(f"The number of runs must be a whole number; got {n_runs!r}.")
    n_runs = int(n_runs)
    if n_runs < needed or n_runs % step:
        fewest = step * math.ceil(needed / step)
        nearest = sorted({max(fewest, step * (n_runs // step)), max(fewest, step * math.ceil(n_runs / step))})
        raise ValueError(
            f"A main-effects plan of these factors takes a multiple of {step} runs, so that each "
            f"factor uses its levels equally often, and at least {needed} runs, one for each parameter of the "
            f"main-effects model. Got {n_runs}; the nearest it can be is {' or '.join(map(str, nearest))}. For any "
            "other number of runs use design_type='d_optimal' with model_type='main_effects'."
        )
    return n_runs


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
        The number of runs: a multiple of every factor's level count, and at least the number of
        parameters of the main-effects model. ``None`` takes :func:`least_runs`, the fewest runs
        in which the factors can be orthogonal.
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
          ``chi_square`` equals it, no design of this size is nearer to orthogonal.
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
