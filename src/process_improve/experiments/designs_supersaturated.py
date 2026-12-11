# (c) Kevin Dunn, 2010-2026. MIT License.

"""Supersaturated two-level designs: more factors than runs.

A supersaturated design screens ``k`` factors in ``n < k + 1`` runs. The columns
cannot all be orthogonal, so the design is chosen to keep them as close to orthogonal
as possible, measured by ``E(s^2)``: the average of ``s_ij^2`` over all pairs of
columns, with ``s_ij = x_i' x_j``. It only works under effect sparsity, when a few of
the many factors are active, and the analysis has to search for them (stepwise
selection, the lasso, or the Dantzig selector), not fit them all at once.

Construction (Lin 1993): take a normalized Hadamard matrix of order ``N`` (first
column all +1), pick one of its other columns as the *branching column*, and keep the
``N / 2`` rows where it is +1. The remaining ``N - 2`` columns are balanced (half +1,
half -1) in those rows, and nearly orthogonal. Each choice of branching column gives
a different design, so all are tried and the one with the fewest fully aliased pairs of
columns (``|s_ij| = N / 2``), then the smallest ``E(s^2)``, then the smallest
``max |s_ij|``, is kept. When fewer than ``N - 2`` factors are needed, the
columns that contribute most to ``E(s^2)`` are dropped one at a time.

Hadamard matrices come from Paley's construction ``H = I + C`` (``C`` the skew
conference matrix, for ``N - 1`` a prime power congruent to 3 mod 4), the classical
Plackett-Burman construction, and the other constructions in
:mod:`process_improve.experiments._finite_fields`; every multiple of 4 up to 232 is
covered.

A group-orthogonal supersaturated design (GO-SSD; Jones, Lekivetz, Majumdar, Nachtsheim
and Stallrich 2020) is the Kronecker product ``X = H (x) T``: ``H`` a Hadamard matrix of
order ``m`` and ``T`` the first ``w`` rows of a Hadamard matrix of order ``q``, both with a
first row and a first column of +1. ``X`` has ``n = m w`` runs and ``m q`` columns in ``m``
groups of ``q``, and ``X'X`` is block diagonal: a column is orthogonal to every column of
another group, and the columns of a group span ``w`` dimensions. The first group holds the
intercept and ``q - 1`` fake factors, which estimate the error variance; the factors go in
the other ``m - 1`` groups, whose columns are balanced. :func:`dispatch_go_ssd` builds it,
and :func:`~process_improve.experiments.go_ssd.analyze_go_ssd` analyses it group by group.
"""

from __future__ import annotations

import bisect
import contextlib
import functools
import math
import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.linalg import hadamard as sylvester_hadamard

from process_improve._warnings import user_stacklevel
from process_improve.experiments._classical import pbdesign
from process_improve.experiments._finite_fields import hadamard_matrix, paley_conference_matrix, prime_power
from process_improve.experiments.factor import FactorType

if TYPE_CHECKING:
    from process_improve.experiments.factor import Factor

#: Largest Hadamard order searched when no run budget is given, and the largest a GO-SSD is built from.
_MAX_ORDER = 200


def hadamard(order: int) -> np.ndarray | None:
    """Return a normalized Hadamard matrix of ``order`` (first column all +1), or ``None`` if none is built here.

    Paley's type I matrix comes first where it exists: its cyclic structure gives
    half-fractions without identical columns, where the Sylvester-type matrices for 16,
    24 and 32 always have some. The classical Plackett-Burman matrices come next, then the
    other constructions (Paley II, doubling and Goethals-Seidel) for the remaining orders.
    """
    candidates = []
    q = order - 1
    if q >= 3 and q % 4 == 3 and prime_power(q) is not None:
        candidates.append(np.eye(order) + paley_conference_matrix(q))
    with contextlib.suppress(ValueError):  # no 1-, 12- or 20-run core for this order
        candidates.append(np.column_stack([np.ones(order), pbdesign(order - 1)]))
    if (built := hadamard_matrix(order)) is not None:
        candidates.append(built[0])
    for h in candidates:
        if h.shape == (order, order) and np.array_equal(h.T @ h, order * np.eye(order)):
            return h * h[:, [0]]  # multiply rows so the first column is all +1
    return None


def e_s2(design: np.ndarray) -> float:
    """``E(s^2)``: the mean of ``(x_i' x_j)^2`` over all pairs of distinct columns."""
    s = design.T @ design
    upper = s[np.triu_indices_from(s, k=1)]
    return float(np.mean(upper**2))


def e_s2_lower_bound(n_runs: int, n_factors: int) -> float:
    """Return a lower bound on ``E(s^2)`` for balanced two-level designs with ``n_factors >= n_runs``.

    The bound is Nguyen's (1996) and Tang and Wu's (1997)
    ``n^2 (m - n + 1) / ((m - 1)(n - 1))`` for ``m`` factors in ``n`` runs, raised to 4
    when ``n = 2 mod 4``: two balanced columns then have ``s_ij = 2 mod 4``, so every
    ``|s_ij| >= 2``, a floor the general bound falls below for small ``m``. The sharper
    bounds of Bulutoglu and Cheng (2004) are not used, so a design can be E(s^2)-optimal
    with an efficiency below 1. For ``m < n`` (not supersaturated) the bound is 0.
    """
    bound = max(0.0, n_runs**2 * (n_factors - n_runs + 1) / ((n_factors - 1) * (n_runs - 1)))
    return max(bound, 4.0) if n_runs % 4 == 2 and n_factors >= n_runs else bound


def n_fully_aliased(design: np.ndarray) -> int:
    """Count column pairs that are identical or opposite (``|s_ij| = n``): their effects cannot be told apart."""
    s = np.abs(design.T @ design)
    return int((s[np.triu_indices_from(s, k=1)] == design.shape[0]).sum())


def _drop_worst_columns(columns: np.ndarray, k: int) -> np.ndarray:
    """Remove columns until ``k`` remain: fully aliased ones first, then the one with the largest summed ``s^2``."""
    n = columns.shape[0]
    keep = list(range(columns.shape[1]))
    while len(keep) > k:
        s = columns[:, keep].T @ columns[:, keep]
        np.fill_diagonal(s, 0)
        aliased = (np.abs(s) == n).sum(axis=0)
        keep.pop(int(np.lexsort(((s**2).sum(axis=0), aliased))[-1]))
    return columns[:, keep]


def _lin_half_fraction(h: np.ndarray, k: int) -> np.ndarray:
    """Best Lin half-fraction of ``h`` with ``k`` columns, over every choice of branching column."""
    order = h.shape[0]

    def branched(branch: int) -> np.ndarray:
        others = [c for c in range(1, order) if c != branch]
        return _drop_worst_columns(h[h[:, branch] > 0][:, others], k)

    def key(design: np.ndarray) -> tuple[int, float, float]:
        s = design.T @ design
        return n_fully_aliased(design), e_s2(design), float(np.abs(s[np.triu_indices_from(s, k=1)]).max())

    return min((branched(b) for b in range(1, order)), key=key)  # the first branch of the best key, as before


def _smallest_unaliased(k: int) -> np.ndarray | None:
    """Lin design for ``k`` factors from the smallest Hadamard order without fully aliased pairs, or ``None``.

    Only orders ``N`` with ``N / 2 <= k`` are tried, since ``N / 2`` runs must stay below
    ``k + 1`` for the design to be supersaturated. ``None`` means no such design exists
    here: always for 3 to 5 factors, whose 2- and 4-run half-fractions have too few
    distinct balanced columns.
    """
    for order in range(4, min(_MAX_ORDER, 2 * k) + 1, 4):
        if order - 2 < k or (h := hadamard(order)) is None:
            continue
        design = _lin_half_fraction(h, k)
        if not n_fully_aliased(design):
            return design
    return None


def supersaturated_runs(k: int, budget: float) -> int | None:
    """Return the largest run count up to ``budget`` with an unaliased supersaturated design for ``k`` factors.

    The run count is even, at most ``k`` (fewer than ``k + 1`` runs), ``2 * n`` is a
    Hadamard order built here, and Lin's half-fraction has no fully aliased pair of
    factors. ``None`` when there is no such count, or when ``budget`` reaches ``k + 1``
    and so is not supersaturated.
    """
    if k < 3 or not budget < k + 1:
        return None
    for n in range(min(int(budget), k) // 2 * 2, 1, -2):
        if 2 * n - 2 < k:
            break
        if (h := hadamard(2 * n)) is not None and n_fully_aliased(_lin_half_fraction(h, k)) == 0:
            return n
    return None


def supersaturated_available(k: int, budget: float) -> bool:
    """Whether an unaliased supersaturated design for ``k`` factors fits in ``budget`` runs.

    Automatic design selection asks this before choosing a supersaturated design,
    so a budget with no such design falls through to the other families instead of
    raising. The budget is a ceiling: :func:`supersaturated_runs` gives the run count
    used.
    """
    return supersaturated_runs(k, budget) is not None


def _whole_run_count(budget: float) -> int:
    """Return ``budget`` as an int, refusing a fractional one."""
    if isinstance(budget, bool) or not float(budget).is_integer():
        raise ValueError(f"budget must be a whole number of runs; got {budget!r}.")
    return int(budget)


def dispatch_supersaturated(factors: list[Factor], budget: int | None = None) -> tuple[np.ndarray, dict]:
    """Generate a supersaturated design: ``k`` two-level factors in fewer than ``k + 1`` runs.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors, run at their low and high levels (coded -1 / +1).
    budget : int or None
        Number of runs. It must be even, below ``k + 1``, and ``2 * budget`` must be a
        Hadamard order built here (every multiple of 4 up to 232). ``None`` picks the
        smallest order ``N`` with ``N - 2 >= k`` and ``N / 2 <= k`` whose half-fraction
        has no fully aliased pair of factors,
        giving ``N / 2`` runs. A budget that forces fully aliased pairs is honored,
        with a ``UserWarning`` naming the run count that avoids them.

    Returns
    -------
    tuple[np.ndarray, dict]
        The coded design and metadata: ``e_s2``, its lower bound (see
        :func:`e_s2_lower_bound`) and their ratio ``e_s2_efficiency`` (1 means the design
        attains the bound, so nothing balanced can do better), ``max_abs_s``, and the
        Hadamard order used. The bound is not attainable at every size, so an efficiency
        below 1 does not by itself mean a better balanced design exists: 15 factors in
        12 runs report about 0.63.

    Raises
    ------
    ValueError
        For non-continuous factors, fewer than 3 factors, a fractional budget, a budget
        that is not supersaturated (``budget >= k + 1``: use ``"plackett_burman"``), a
        budget with no Hadamard matrix of order ``2 * budget``, or no budget when no
        unaliased design exists (3 to 5 factors).
    """
    if any(f.type != FactorType.continuous for f in factors):
        raise ValueError("Supersaturated designs are for continuous factors run at two levels.")
    k = len(factors)
    if k < 3:
        raise ValueError("A supersaturated design needs at least 3 factors.")

    if budget is not None:
        budget = _whole_run_count(budget)
        if budget >= k + 1:
            raise ValueError(
                f"{budget} runs can estimate all {k} main effects; a supersaturated design is for fewer than "
                f"{k + 1} runs. Use design_type='plackett_burman' instead."
            )
        h = hadamard(2 * budget) if budget % 2 == 0 else None
        if h is None or 2 * budget - 2 < k:
            feasible = [n // 2 for n in range(4, 2 * k + 1, 4) if n - 2 >= k and hadamard(n) is not None]
            raise ValueError(
                f"No supersaturated design with {budget} runs for {k} factors here; the run counts available are "
                f"{feasible or 'none below k + 1'}."
            )
        design = _lin_half_fraction(h, k)
    else:
        found = _smallest_unaliased(k)
        if found is None:
            accept = f", or give an even budget below {k + 1} to accept aliased pairs" if k >= 4 else ""
            raise ValueError(
                f"No supersaturated design for {k} factors (fewer than {k + 1} runs) avoids fully aliased pairs of "
                f"factors. Use design_type='plackett_burman'{accept}."
            )
        design = found

    if n_fully_aliased(design):
        clean = _smallest_unaliased(k)
        remedy = (
            f"{clean.shape[0]} runs avoid that"
            if clean is not None
            else f"no supersaturated design avoids that for {k} factors; design_type='plackett_burman' does"
        )
        warnings.warn(
            f"{n_fully_aliased(design)} pair(s) of factors are fully aliased in {design.shape[0]} runs; {remedy}.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    n_runs = design.shape[0]
    s = design.T @ design
    value, bound = e_s2(design), e_s2_lower_bound(n_runs, k)
    meta = {
        "method": "lin_half_fraction",
        "hadamard_order": 2 * n_runs,
        "e_s2": value,
        "e_s2_lower_bound": bound,
        "e_s2_efficiency": bound / value if value > 0 else 1.0,
        "max_abs_s": int(np.abs(s[np.triu_indices_from(s, k=1)]).max()),
        "n_fully_aliased_pairs": n_fully_aliased(design),
        "n_column_pairs": math.comb(k, 2),
        "note": (
            f"{k} factors in {n_runs} runs: main effects are partially aliased. Analyze with a selection "
            "method (stepwise, lasso) under effect sparsity, not by fitting every factor."
        ),
    }
    return design, meta


def _normalized_hadamard(order: int) -> np.ndarray | None:
    """Return a Hadamard matrix of ``order`` whose first row and first column are all +1, or ``None``.

    For a power of two it is Sylvester's, whose orders 4 are the H and T of Jones et al.'s (2020)
    Table 1; for other orders it is :func:`hadamard`, its columns multiplied so the first row is +1.
    """
    if order & (order - 1) == 0:
        return sylvester_hadamard(order)
    h = hadamard(order)
    return None if h is None else h * h[0]


@functools.cache
def _has_hadamard(order: int) -> bool:
    """Whether a GO-SSD is built from a Hadamard matrix of ``order``: 2, and the multiples of 4 up to ``_MAX_ORDER``."""
    return order == 2 or (order % 4 == 0 and order <= _MAX_ORDER and _normalized_hadamard(order) is not None)


def go_ssd_size(k: int, n_runs: int, n_groups: int | None = None) -> tuple[int, int, int] | None:
    """Return ``(n_groups, group_size, group_rank)`` of the GO-SSD of ``n_runs`` runs for ``k`` factors, or ``None``.

    The design has ``n_groups`` groups of ``group_size`` columns, each group of rank
    ``group_rank``, with ``n_runs = n_groups * group_rank``. The first group holds the
    intercept and the fake factors, so the factors need ``(n_groups - 1) * group_size >= k``.
    The rank is more than half the group size, so that no two columns of a group are the same
    or opposite, and less than it, so that the design is supersaturated. Of the sizes that
    fit, the one with the most groups is taken (Jones et al. 2020 recommend more groups), then
    the smallest groups; ``n_groups`` asks for a number of groups instead. Without
    ``n_groups``, no more groups are taken than the factors fill, one factor each. Both orders
    are at most ``_MAX_ORDER``.
    """
    orders = [
        m
        for m in (2, *range(4, min(n_runs // 3, _MAX_ORDER) + 1, 4))
        if n_runs % m == 0 and _has_hadamard(m) and (m == n_groups if n_groups is not None else m - 1 <= k)
    ]
    for m in sorted(orders, reverse=True):
        rank = n_runs // m
        least = max(rank + 1, -(-k // (m - 1)), 4)
        for size in range(-(-least // 4) * 4, min(2 * rank, _MAX_ORDER + 1), 4):
            if _has_hadamard(size):
                return m, size, rank
    return None


def _go_ssd_run_counts(k: int, n_groups: int | None) -> list[int]:
    """Return, in order, every run count that has a GO-SSD for ``k`` factors, in ``n_groups`` groups if given.

    They are the ``m * w`` of the sizes :func:`go_ssd_size` accepts: ``m`` groups of ``q``
    columns that hold the factors, and a rank ``w`` with ``q / 2 < w < q``.
    """
    sizes = [q for q in range(4, _MAX_ORDER + 1, 4) if _has_hadamard(q)]
    groups = [n_groups] if n_groups is not None else [m for m in (2, *sizes) if m - 1 <= k]
    return sorted({m * w for m in groups for q in sizes if (m - 1) * q >= k for w in range(q // 2 + 1, q)})


def _block_e_s2(n_groups: int, gram: np.ndarray, counts: list[int]) -> float:
    """``E(s^2)`` of the columns of ``H (x) T`` that take the first ``counts[g]`` columns of each group ``g``.

    ``X'X = n_groups * I (x) T'T`` for ``gram = T'T``: a column is orthogonal to every column of
    another group, and two of one group have ``s_ij = n_groups * gram_ij``. So ``X`` itself, which
    is ``n_groups * group_size`` columns wide, need not be built.
    """
    total = sum(float(np.sum(np.triu(gram[:count, :count], 1) ** 2)) for count in counts)
    return n_groups**2 * total / math.comb(sum(counts), 2)


def dispatch_go_ssd(
    factors: list[Factor], budget: int | None = None, n_groups: int | None = None
) -> tuple[np.ndarray, dict]:
    """Generate a group-orthogonal supersaturated design (GO-SSD; Jones et al. 2020).

    The design is ``X = H (x) T``: ``H`` a Hadamard matrix of order ``n_groups`` and ``T``
    the first ``group_rank`` rows of a Hadamard matrix of order ``group_size``, both with a
    first row and column of +1 (Sylvester's for a power of two). Its first group of columns,
    the intercept and ``group_size - 1`` fake factors, is not run: it estimates the error
    variance. The factors take the columns of the other groups, as evenly as they go, the
    first factors in the first of them and each group's columns in order. A factor is then
    orthogonal to every factor of another group, and correlated with those of its own.

    Parameters
    ----------
    factors : list[Factor]
        At least two continuous factors, run at their low and high levels (coded -1 / +1).
    budget : int or None
        Number of runs. It must be ``n_groups * group_rank`` for a size that holds the
        factors (see :func:`go_ssd_size`); the ``ValueError`` names the run counts that do.
        ``None`` gives the fewest runs.
    n_groups : int or None
        Number of groups, the first included: 2, or a multiple of 4 up to 200 (``_MAX_ORDER``).
        ``None`` takes the most groups the run count allows, but no more groups than the factors
        fill.

    Returns
    -------
    tuple[np.ndarray, dict]
        The coded design and metadata: ``n_groups``, ``group_size``, ``group_rank``,
        ``n_columns`` (``n_groups * group_size``, the intercept and fake factors included),
        ``factor_groups`` (the factors of the second group, the third, and so on, each group that
        holds a factor; pass it to :func:`~process_improve.experiments.go_ssd.analyze_go_ssd`),
        ``fake_factors``,
        ``error_df`` (what a main-effects model of the factors leaves for error:
        ``group_rank - 1`` from the fake factors, and the rank of the columns a group leaves
        unused), ``e_s2`` (over the factors' columns, as for :func:`dispatch_supersaturated`)
        and ``ue_s2``, the mean of ``s_ij^2`` over every pair of the ``n_columns`` columns of
        ``X``, intercept included. Jones et al. (2020, Proposition 1) show that it attains its
        lower bound, ``n (n_columns - n) / (n_columns - 1)`` for ``n`` runs.

    Raises
    ------
    ValueError
        For fewer than two factors, an ``n_groups`` that is not the order of a Hadamard
        matrix built here, or a ``budget`` with no GO-SSD for the factors: the message names
        the nearest run counts that have one, or the most runs there are.

    References
    ----------
    Jones, B., Lekivetz, R., Majumdar, D., Nachtsheim, C. J. and Stallrich, J. W. (2020),
    "Construction, properties, and analysis of group-orthogonal supersaturated designs",
    Technometrics 62(3), 403-414.
    """
    k = len(factors)
    if k < 2:  # E(s^2) needs a pair of columns
        raise ValueError("A group-orthogonal supersaturated design needs at least 2 factors.")
    whole = isinstance(n_groups, (int, np.integer)) and not isinstance(n_groups, bool)
    if n_groups is not None and not (whole and n_groups >= 2 and (n_groups == 2 or n_groups % 4 == 0)):
        raise ValueError(
            f"n_groups={n_groups!r} is not the order of a Hadamard matrix; use 2, or a multiple of 4 (4, 8, 12, ...)."
        )
    if n_groups is not None and not _has_hadamard(int(n_groups)):
        reason = (
            f"a GO-SSD is built here from Hadamard matrices of order up to {_MAX_ORDER}"
            if n_groups > _MAX_ORDER
            else f"the library has no Hadamard matrix of order {n_groups}"
        )
        raise ValueError(f"n_groups={n_groups}: {reason}.")
    possible = _go_ssd_run_counts(k, n_groups)
    groups = "" if n_groups is None else f" in {n_groups} groups"
    if not possible:
        raise ValueError(
            f"No group-orthogonal supersaturated design holds {k} factors{groups}: its groups would need more "
            f"columns than a Hadamard matrix of order {_MAX_ORDER}, the largest built here."
        )
    n_runs = possible[0] if budget is None else _whole_run_count(budget)
    if n_runs > possible[-1]:
        raise ValueError(
            f"A group-orthogonal supersaturated design for {k} factors{groups} has at most {possible[-1]} runs here, "
            f"its groups built from Hadamard matrices of order up to {_MAX_ORDER}; got budget={n_runs}."
        )
    size = go_ssd_size(k, n_runs, n_groups)
    if size is None:
        near = bisect.bisect_left(possible, n_runs)
        raise ValueError(
            f"No group-orthogonal supersaturated design has {n_runs} runs for {k} factors{groups}; the nearest run "
            f"counts that have one are {possible[max(near - 4, 0) : near + 4]}."
        )
    m, q, w = size
    h = cast("np.ndarray", _normalized_hadamard(m))  # go_ssd_size took orders _has_hadamard builds
    t = cast("np.ndarray", _normalized_hadamard(q))[:w]
    counts = [count for part in np.array_split(np.arange(k), m - 1) if (count := len(part))]
    # The factors take the first columns of groups 2, 3, ...: column c of group g of X is h_g (x) t_c.
    design = np.hstack([np.kron(h[:, [g]], t[:, :count]) for g, count in enumerate(counts, start=1)]).astype(float)
    names = iter(f.name for f in factors)
    meta = {
        "method": "go_ssd_kronecker",
        "n_groups": m,
        "group_size": q,
        "group_rank": w,
        "n_columns": m * q,
        "factor_groups": [[next(names) for _ in range(count)] for count in counts],
        "fake_factors": q - 1,
        # A column h_g (x) t_c of a group has the rank of the columns t_c it takes from T.
        "error_df": n_runs - 1 - sum(int(np.linalg.matrix_rank(t[:, :count])) for count in counts),
        "e_s2": e_s2(design),
        "ue_s2": _block_e_s2(m, t.T @ t, [q] * m),
        "note": (
            f"{k} factors in {'one group' if len(counts) == 1 else f'{len(counts)} orthogonal groups'}, {n_runs} runs: "
            "a factor is correlated only with the factors of its own group. Analyze group by group with "
            "analyze_go_ssd, the error estimated from the fake factors."
        ),
    }
    return design, meta
