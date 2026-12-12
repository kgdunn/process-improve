"""Alias-optimal designs: least aliasing of the terms left out of the model, at a D-efficiency floor.

A term that is active but not in the model biases the estimates of the terms that are.
For a design with model matrix ``X1`` and the left-out terms' columns ``X2``, the bias of
the coefficients is ``A`` times the left-out coefficients, where ``A = (X1'X1)^-1 X1'X2``
is the alias matrix. Jones and Nachtsheim (2011) choose the runs that minimize the sum of
squares of ``A``, which is ``tr(A'A)``, among the designs whose D-efficiency for the
model is at least a given fraction of the D-optimal design's.

References
----------
Jones, B. and Nachtsheim, C. J. (2011). Efficient designs with minimal aliasing.
*Technometrics*, 53(1), 62-71.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from process_improve._random import check_random_state
from process_improve.experiments._finite_fields import hadamard_matrix
from process_improve.experiments.designs_constrained import (
    _FEASIBILITY_TOL,
    _MOST_ORTHOGONAL_RUNS,
    CandidatePool,
    ConstrainedOptions,
    Criterion,
    _adjusted_for_blocks,
    _assemble_design,
    _blocked_search,
    _candidate_pool,
    _candidate_rows,
    _check_candidates_support_model,
    _check_factors_and_model,
    _climbed_starts,
    _fixed_rows,
    _fixed_run_metadata,
    _spread_over_blocks,
    extra_term_names,
    grown_model_type,
    model_matrix,
    refuse_budget_short_of_fixed_runs,
    region_with_rules,
    selection_counts,
    split_extra_columns,
)
from process_improve.experiments.designs_utils import refuse_budget_below_model

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from process_improve.experiments.designs_constrained import _Region
    from process_improve.experiments.factor import Constraint, Factor

#: Two designs whose measures differ by less than this are taken as equal.
_TOL = 1e-9


@dataclass
class AliasOptions:
    """What an alias-optimal design is asked for, beside its factors, runs and constraints.

    Attributes
    ----------
    model_type : str
        The model the runs must estimate: ``"main_effects"`` or ``"interactions"``.
    alias_terms : str, sequence of str or None
        The terms left out of the model whose aliasing is made small: a larger model type,
        for all of its terms that ``model_type`` lacks, or the terms by name, an interaction
        as ``"A:B"`` and a square as ``"A^2"``. ``None`` is the next larger model type: the
        interactions beside a main-effects model, the squares beside an interactions model.
    min_d_efficiency : float
        The least D-efficiency the design may have, as a fraction of the D-optimal
        design's for ``model_type`` in the same number of runs from the same candidates:
        ``(det(X1'X1) / det of the D-optimal design) ** (1 / p)`` for ``p`` coefficients.
        On a grid too large to list, the D-optimal design is the most efficient the search
        finds, from a sample of the grid, the orthogonal designs of two-level factors and the
        points its runs move to: a heuristic, exact when an orthogonal design of that many runs exists.
    candidates : pandas.DataFrame or None
        The settings the runs are chosen from, in place of the generated grid.
    fixed_runs : pandas.DataFrame or None
        Runs already made, in the coding of the returned design, kept as the design's first
        rows. They count towards the budget, the search never exchanges them, and the D-optimal
        design the floor is set from holds them too.
    n_blocks : int or None
        Blocks the design is run in. The block effects join the model, a run is exchanged for
        a candidate of its own block or trades blocks with another run, and both measures are
        for the model's terms adjusted for the blocks: their aliasing with the blocks does not
        bias the factor effects. The intercept counted is the average of the block intercepts
        (block effects that sum to zero), so with blocks of unequal sizes a small block weighs
        in it as much as a large one. The fixed runs, already made, are a block of their own.
    """

    model_type: str = "main_effects"
    alias_terms: str | Sequence[str] | None = None
    min_d_efficiency: float = 0.9
    candidates: pd.DataFrame | None = None
    fixed_runs: pd.DataFrame | None = None
    n_blocks: int | None = None


class _Blocks(NamedTuple):
    """A design run in blocks: the block of each candidate row, and the primary columns before the block columns."""

    segment: np.ndarray
    n_counted: int


def alias_measures(primary: np.ndarray, alias: np.ndarray, n_counted: int | None = None) -> tuple[float, float]:
    """Return ``log det(X1'X1)`` and ``tr(A'A)`` for a design's primary rows ``X1`` and alias rows ``X2``.

    Only the first ``n_counted`` rows of ``A`` count towards ``tr(A'A)`` (all, if None): the
    block effects' columns come after the model's, and their aliasing biases no factor effect.
    A design that cannot estimate the primary model has the measures ``(-inf, inf)``.
    """
    info = primary.T @ primary
    sign, log_det = np.linalg.slogdet(info)
    if sign <= 0 or not np.isfinite(log_det) or np.linalg.matrix_rank(primary) < primary.shape[1]:
        return -np.inf, np.inf
    return float(log_det), float((np.linalg.solve(info, primary.T @ alias)[:n_counted] ** 2).sum())


def _log_dets(info: np.ndarray) -> np.ndarray:
    """Return the ``log det`` of each information matrix in *info*, or ``-inf`` where it cannot estimate the model.

    The sign of ``slogdet`` does not tell: a matrix singular in exact arithmetic can come out with a sign of 1 and a
    log det near -35, which a low floor lets through, and ``solve`` then gives a meaningless alias matrix.
    """
    sign, log_dets = np.linalg.slogdet(info)
    estimable = (sign > 0) & (np.linalg.matrix_rank(info, hermitian=True) == info.shape[-1])
    return np.where(estimable, log_dets, -np.inf)


def _swap_measures(
    design: tuple[np.ndarray, np.ndarray],
    run: int,
    candidates: tuple[np.ndarray, np.ndarray],
    floor: float,
    n_counted: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the measures of the design with ``run`` replaced by each candidate in turn.

    A replacement that leaves ``log det(X1'X1)`` under ``floor`` has ``tr(A'A)`` infinite, and
    ``tr(A'A)`` sums the first ``n_counted`` rows of ``A`` (see :func:`alias_measures`).

    With the run taken out, the other runs have the information ``M``, its inverse ``N`` and
    the alias matrix ``A``. Adding a candidate with primary row ``f`` and alias row ``g``
    multiplies ``det M`` by ``1 + f'Nf`` and changes the alias matrix to
    ``A + N f (g - A'f)' / (1 + f'Nf)``, so every candidate is scored without a new
    factorization. When the other runs cannot estimate the model alone there is no ``N``,
    and :func:`_refactored_swap_measures` scores the candidates one factorization each.
    """
    rest1, rest2 = (np.delete(rows, run, axis=0) for rows in design)
    c1, c2 = candidates
    if np.linalg.matrix_rank(rest1) < c1.shape[1]:
        return _refactored_swap_measures((rest1, rest2), candidates, floor, n_counted)
    info = rest1.T @ rest1
    inverse = np.linalg.inv(info)
    aliases = inverse @ rest1.T @ rest2
    moved = c1 @ inverse
    gain = 1 + np.einsum("cp,cp->c", moved, c1)
    unexplained = c2 - c1 @ aliases
    aliases, moved = aliases[:n_counted], moved[:, :n_counted]  # the counted rows of A, and of N f
    cross = np.einsum("cq,cq->c", moved @ aliases, unexplained)
    sums = (aliases**2).sum() + 2 * cross / gain + (moved**2).sum(axis=1) * (unexplained**2).sum(axis=1) / gain**2
    log_det = np.linalg.slogdet(info)[1] + np.log(gain)
    return log_det, np.where(log_det >= floor, sums, np.inf)


def _refactored_swap_measures(
    rest: tuple[np.ndarray, np.ndarray],
    candidates: tuple[np.ndarray, np.ndarray],
    floor: float,
    n_counted: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the measures of the runs ``rest`` with each candidate added in turn, each from its own factorization."""
    (x1, x2), (c1, c2) = rest, candidates
    info = x1.T @ x1 + c1[:, :, None] * c1[:, None, :]
    cross = x1.T @ x2 + c1[:, :, None] * c2[:, None, :]
    log_det = _log_dets(info)
    allowed = np.isfinite(log_det) & (log_det >= floor)
    sums = np.full(len(c1), np.inf)
    sums[allowed] = (np.linalg.solve(info[allowed], cross[allowed])[:, :n_counted] ** 2).sum(axis=(1, 2))
    return log_det, sums


def _neighbours(settings: np.ndarray) -> list[np.ndarray]:
    """Return, for each candidate, the candidates whose settings differ from its own in one factor only."""
    pairs = [np.empty((0, 2), dtype=int)]
    for factor in range(settings.shape[1]):
        _, group = np.unique(np.delete(settings, factor, axis=1), axis=0, return_inverse=True)
        order = np.argsort(group.ravel(), kind="stable")
        ordered = group.ravel()[order]
        # the members of a group lie next to each other in ``order``; a group holds one candidate per level
        for gap in range(1, len(order)):
            same = ordered[gap:] == ordered[:-gap]
            if not same.any():
                break
            ahead, behind = order[gap:][same], order[:-gap][same]
            pairs += [np.c_[ahead, behind], np.c_[behind, ahead]]
    found = np.vstack(pairs)
    found = found[np.lexsort((found[:, 1], found[:, 0]))]
    return np.split(found[:, 1], np.searchsorted(found[:, 0], np.arange(1, len(settings))))


#: A grid too large to list holds room for this many times the points sampled, or for this many bytes of model rows,
#: whichever is more. A coordinate exchange of 17 two-level factors in 26 runs makes about 55,000 points.
_LATTICE_ROOM, _LATTICE_BYTES = 8, 2**29


class _Lattice:
    """The points of a grid too large to list, added to the candidates as a coordinate exchange reaches them.

    The candidates sampled from the grid come first, then the points of the orthogonal designs
    of ``budget`` runs, which a sample can miss (:func:`_orthogonal_columns`). The first time a
    run at a point looks for a move, the points that differ from it in one factor's setting are
    made, those the region does not allow are dropped, and the rest are added after the
    candidates held. A coordinate exchange scores a run's neighbours only, so it needs no list
    of the whole grid (#1653).
    """

    def __init__(
        self,
        region: _Region,
        model_type: str,
        points: tuple[np.ndarray, np.ndarray],
        rows: tuple[np.ndarray, np.ndarray],
        budget: int,
    ) -> None:
        """Hold the sampled ``points`` (coded, categorical) and their model ``rows`` (all, which are alias terms)."""
        (coded, cats), (f_cand, self.extra) = points, rows
        self.region, self.model_type, self.n = region, model_type, len(coded)
        # np.zeros pages in only the rows written, so the room held costs no memory until points are made
        capacity = max(_LATTICE_ROOM * self.n, _LATTICE_BYTES // (8 * f_cand.shape[1]))
        self.coded, self.cats = _grown(coded, capacity), _grown(cats, capacity)
        self.rows = (_grown(f_cand[:, ~self.extra], capacity), _grown(f_cand[:, self.extra], capacity))
        settings = np.c_[coded, cats] + 0.0  # + 0.0: a -0.0 is the 0.0 level
        # a setting of the sample is one of the grid's levels, and each level is in a sample this large
        self.levels = [np.unique(column) for column in settings.T]
        self.index = {point.tobytes(): row for row, point in enumerate(settings)}
        self.found: dict[int, np.ndarray] = {}
        if not cats.shape[1] and all(np.array_equal(levels, [-1.0, 1.0]) for levels in self.levels):
            for columns in _orthogonal_columns(coded.shape[1], budget):
                self.hold(columns)

    @property
    def held(self) -> tuple[np.ndarray, np.ndarray]:
        """The primary and the alias rows of the candidates held."""
        return self.rows[0][: self.n], self.rows[1][: self.n]

    def reported(self, counts: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Return the coded and the categorical settings of the candidates held, and ``counts`` with their number."""
        return self.coded[: self.n], self.cats[: self.n], {**counts, "n_candidates": self.n}

    @property
    def n_moves(self) -> int:
        """How many neighbours a point has: the other levels of every factor."""
        return sum(len(levels) - 1 for levels in self.levels)

    def hold(self, settings: np.ndarray) -> bool:
        """Add the points of ``settings`` the region allows and the candidates lack, or none if they do not all fit.

        Returns
        -------
        bool
            False when the room is full and nothing was added.
        """
        new = settings[[each.tobytes() not in self.index for each in settings]]
        k_cont = self.coded.shape[1]
        new = new[self.region.slack(new[:, :k_cont], new[:, k_cont:].astype(int)) <= _FEASIBILITY_TOL]
        if len(new) > len(self.coded) - self.n:
            return False
        if len(new):
            f_new = model_matrix(self.region, new[:, :k_cont], new[:, k_cont:].astype(int), self.model_type)
            added = slice(self.n, self.n + len(new))
            self.coded[added], self.cats[added] = new[:, :k_cont], new[:, k_cont:]
            self.rows[0][added], self.rows[1][added] = f_new[:, ~self.extra], f_new[:, self.extra]
            self.index.update({each.tobytes(): self.n + at for at, each in enumerate(new)})
            self.n += len(new)
        return True

    def __getitem__(self, row: int) -> np.ndarray:
        """Return the candidates whose settings differ from those of candidate ``row`` in one factor only."""
        if row in self.found:
            return self.found[row]
        point = np.r_[self.coded[row], self.cats[row]] + 0.0
        near = np.repeat(point[None, :], self.n_moves, axis=0)
        moved = [
            (factor, level) for factor, levels in enumerate(self.levels) for level in levels if level != point[factor]
        ]
        for move, (factor, level) in enumerate(moved):
            near[move, factor] = level
        held = self.hold(near)
        found = np.array([self.index[each.tobytes()] for each in near if each.tobytes() in self.index], dtype=int)
        if held:  # with the room full a run moves among the points held, and looks again on its next move
            self.found[row] = found
        return found


def _grown(held: np.ndarray, capacity: int) -> np.ndarray:
    """Return ``held`` in an array of ``capacity`` rows, the rows after it zero until points are made."""
    out = np.zeros((capacity, *held.shape[1:]), dtype=held.dtype)
    out[: len(held)] = held
    return out


def _exchange_grid(
    region: _Region,
    model_type: str,
    points: tuple[np.ndarray, np.ndarray],
    rows: tuple[np.ndarray, np.ndarray],
    sampled: bool,
    blocked: bool,
    budget: int,
) -> np.ndarray | _Lattice | None:
    """Return the grid whose points are the candidates: listed, made as the exchanges reach them, or none.

    A grid too large to list is sampled; out of blocks its other points are made as a coordinate exchange
    reaches them (:class:`_Lattice`), and in blocks the row exchange keeps to the sample.
    """
    if not sampled:
        return np.c_[points]
    return None if blocked else _Lattice(region, model_type, points, rows, budget)


def _with_fixed(
    fixed: tuple[np.ndarray, np.ndarray], candidates: tuple[np.ndarray, np.ndarray], rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the primary and alias rows of the fixed runs, then of the candidates at ``rows``."""
    return np.vstack([fixed[0], candidates[0][rows]]), np.vstack([fixed[1], candidates[1][rows]])


def _pool(row: int, n_points: int, neighbours: list[np.ndarray] | _Lattice | None) -> np.ndarray:
    """Return the candidates a run at candidate ``row`` may be exchanged for: its block's, or its neighbours."""
    if neighbours is not None:
        return np.r_[row, neighbours[row]]
    first = row // n_points * n_points
    return np.arange(first, first + n_points)


def _least_aliased(
    rows: np.ndarray,
    candidates: tuple[np.ndarray, np.ndarray],
    floor: float,
    neighbours: list[np.ndarray] | _Lattice | None = None,
    fixed: tuple[np.ndarray, np.ndarray] | None = None,
    blocks: _Blocks | None = None,
) -> tuple[np.ndarray, float, float]:
    """Exchange runs for candidates while ``tr(A'A)`` falls, never taking ``log det(X1'X1)`` under ``floor``.

    A run is exchanged for any candidate, or with ``neighbours`` only for those that differ
    from it in one factor's setting: a coordinate exchange, which scores a few candidates per
    run where the row exchange scores all of them. With ``blocks`` a run is exchanged only for
    a candidate of its own block, so the block sizes stay as they started.

    Between replacements with the same ``tr(A'A)`` the one with the larger determinant is
    taken, so the design returned is the most efficient of the least aliased ones it reaches.
    The ``fixed`` runs' primary and alias rows are in every design measured and never exchanged.

    Returns
    -------
    tuple
        The candidate indices of the runs, ``log det(X1'X1)`` and ``tr(A'A)``.
    """
    c1, c2 = candidates
    fixed = fixed if fixed is not None else (c1[:0], c2[:0])
    counted = None if blocks is None else blocks.n_counted
    # a blocked pool holds one copy of the candidates per block, end to end
    n_points = len(c1) if blocks is None else len(c1) // len(np.unique(blocks.segment))
    rows = rows.copy()
    log_det, total = alias_measures(*_with_fixed(fixed, candidates, rows), counted)
    improved = True
    while improved:
        improved = False
        for run in range(len(rows)):
            pool = _pool(rows[run], n_points, neighbours)
            design = _with_fixed(fixed, candidates, rows)
            log_dets, sums = _swap_measures(design, len(fixed[0]) + run, (c1[pool], c2[pool]), floor, counted)
            least = sums.min()
            best = int(np.argmax(np.where(sums <= least + _TOL, log_dets, -np.inf)))
            if least < total - _TOL or (least <= total + _TOL and log_dets[best] > log_det + _TOL):
                rows[run], log_det, total, improved = pool[best], float(log_dets[best]), float(least), True
        if not improved and blocks is not None and (traded := _traded(rows, candidates, floor, fixed, blocks)):
            rows, log_det, total, improved = *traded, True
    return rows, log_det, total


def _traded(
    rows: np.ndarray,
    candidates: tuple[np.ndarray, np.ndarray],
    floor: float,
    fixed: tuple[np.ndarray, np.ndarray],
    blocks: _Blocks,
) -> tuple[np.ndarray, float, float] | None:
    """Return the design after the best trade of two runs' blocks, and its measures, or None if no trade gains.

    The exchange swaps a run only for a candidate of its own block, so it can stop where two
    runs, each moved to the other's block, would make the design less aliased or, as aliased,
    more efficient: the interchange step of Cook and Nachtsheim (1989). A trade keeps the block sizes.
    """
    n_points = len(candidates[0]) // len(np.unique(blocks.segment))
    copy, point = np.divmod(rows, n_points)
    log_det, total = alias_measures(*_with_fixed(fixed, candidates, rows), blocks.n_counted)
    best = None
    for i, k in zip(*np.nonzero(copy[:, None] < copy[None, :]), strict=True):
        trial = rows.copy()
        trial[[i, k]] = point[[i, k]] + n_points * copy[[k, i]]
        trial_log_det, trial_total = alias_measures(*_with_fixed(fixed, candidates, trial), blocks.n_counted)
        gains = trial_total < total - _TOL or (trial_total <= total + _TOL and trial_log_det > log_det + _TOL)
        if gains and trial_log_det >= floor:
            best, log_det, total = trial, trial_log_det, trial_total
    return None if best is None else (best, log_det, total)


def _pair_exchanged(
    rows: np.ndarray,
    candidates: tuple[np.ndarray, np.ndarray],
    floor: float,
    fixed: tuple[np.ndarray, np.ndarray],
    blocks: _Blocks | None,
) -> tuple[np.ndarray, float, float] | None:
    """Return the design after the best exchange of two runs at once, and its measures, or None if none gains.

    :func:`_least_aliased` moves one run at a time, and on a small grid it can stop where only
    two runs moved together keep the design over the floor and make it less aliased (#1653).
    Every pair of runs is scored with every pair of candidates their pools hold, each pair one
    factorization.
    """
    c1, c2 = candidates
    counted = None if blocks is None else blocks.n_counted
    n_points = len(c1) if blocks is None else len(c1) // len(np.unique(blocks.segment))
    design = _with_fixed(fixed, candidates, rows)
    log_det, total = alias_measures(*design, counted)
    best = None
    n_fixed = len(fixed[0])
    for i, k in itertools.combinations(range(len(rows)), 2):
        rest1, rest2 = (np.delete(part, [n_fixed + i, n_fixed + k], axis=0) for part in design)
        pair = np.stack(np.meshgrid(_pool(rows[i], n_points, None), _pool(rows[k], n_points, None)), axis=-1)
        pair = pair.reshape(-1, 2)  # the candidates for runs i and k, every combination
        info = rest1.T @ rest1 + np.einsum("nrp,nrq->npq", c1[pair], c1[pair])
        cross = rest1.T @ rest2 + np.einsum("nrp,nrq->npq", c1[pair], c2[pair])
        log_dets = _log_dets(info)
        allowed = np.isfinite(log_dets) & (log_dets >= floor)
        if not allowed.any():
            continue
        sums = np.full(len(pair), np.inf)
        sums[allowed] = (np.linalg.solve(info[allowed], cross[allowed])[:, :counted] ** 2).sum(axis=(1, 2))
        pick = int(np.argmax(np.where(sums <= sums.min() + _TOL, log_dets, -np.inf)))
        if sums[pick] < total - _TOL or (sums[pick] <= total + _TOL and log_dets[pick] > log_det + _TOL):
            best = rows.copy()
            best[[i, k]] = pair[pick]
            log_det, total = float(log_dets[pick]), float(sums[pick])
    return None if best is None else (best, log_det, total)


def _polished(
    rows: np.ndarray,
    candidates: tuple[np.ndarray, np.ndarray],
    floor: float,
    fixed: tuple[np.ndarray, np.ndarray],
    blocks: _Blocks | None,
) -> tuple[np.ndarray, float, float]:
    """Return a design exchanged one run and two runs at a time until neither makes it less aliased."""
    found = _least_aliased(rows, candidates, floor, None, fixed, blocks)
    while (paired := _pair_exchanged(found[0], candidates, floor, fixed, blocks)) is not None:
        found = _least_aliased(paired[0], candidates, floor, None, fixed, blocks)
    return found


def _raised(
    rows: np.ndarray,
    candidates: tuple[np.ndarray, np.ndarray],
    floor: float,
    neighbours: list[np.ndarray] | _Lattice | None,
    fixed: tuple[np.ndarray, np.ndarray],
    blocks: _Blocks | None,
) -> np.ndarray | None:
    """Return a design under the floor exchanged, one run at a time, until it meets it, or None if it cannot.

    Each step takes the least aliased exchange that meets the floor, if there is one, and
    otherwise the exchange that raises ``log det(X1'X1)`` most. The candidates a run may be
    exchanged for are those of :func:`_least_aliased`.
    """
    c1, c2 = candidates
    counted = None if blocks is None else blocks.n_counted
    n_points = len(c1) if blocks is None else len(c1) // len(np.unique(blocks.segment))
    rows = rows.copy()
    log_det = alias_measures(*_with_fixed(fixed, candidates, rows), counted)[0]
    while log_det < floor:
        design = _with_fixed(fixed, candidates, rows)
        moves = []
        for run in range(len(rows)):
            pool = _pool(rows[run], n_points, neighbours)
            log_dets, sums = _swap_measures(design, len(fixed[0]) + run, (c1[pool], c2[pool]), floor, counted)
            pick = int(np.argmin(sums)) if np.isfinite(sums).any() else int(np.argmax(log_dets))
            moves.append((np.isfinite(sums[pick]), -sums[pick], log_dets[pick], run, pool[pick]))
        meets, _, gained, run, point = max(moves)
        if not meets and gained <= log_det + _TOL:
            return None
        rows[run], log_det = point, gained
    return rows


#: The search starts from this many locally D-optimal designs and as many random ones: more for a small
#: problem, so long as their total work (runs x candidates x model terms x alias terms) stays near ``_START_WORK``.
_MIN_STARTS, _MAX_STARTS, _START_WORK = 5, 40, 200_000_000

#: The search also runs with the floor lowered by these factors, keeping what still meets the floor asked for.
_LOOSER_FLOORS = (1.0, 0.9, 0.75, 0.5)

#: On a grid small enough that the pair exchanges of that many designs stay under ``_PAIR_WORK`` (pairs of runs
#: x pairs of candidates x the work of one factorization and solve, model terms squared x all terms), this many
#: of the least aliased designs found are also exchanged two runs at a time (#1653).
_N_POLISHED, _PAIR_WORK = 10, 30_000_000


def _orthogonal_columns(n_columns: int, budget: int) -> list[np.ndarray]:
    """Return ``n_columns`` columns of +1 and -1 of each orthogonal design of ``budget`` runs this module builds.

    The first takes the columns of a Hadamard matrix. The second folds over a Hadamard matrix
    of half the runs, its last column the fold: no main effect is aliased with a two-factor
    interaction, which a Hadamard matrix of the full size need not give (six factors in 24 runs, #1653).
    """
    if not n_columns < budget <= _MOST_ORTHOGONAL_RUNS:
        return []
    targets = []
    if (found := hadamard_matrix(budget)) is not None:
        targets.append(found[0][:, 1 : n_columns + 1])
    half = budget // 2
    if budget % 2 == 0 and n_columns <= half and (found := hadamard_matrix(half)) is not None:
        columns = found[0][:, 1:n_columns]
        targets.append(np.c_[np.r_[columns, -columns], np.repeat([1.0, -1.0], half)])
    return targets


def _orthogonal_starts(primary: np.ndarray, budget: int) -> list[np.ndarray]:
    """Return the candidates' rows that make an orthogonal two-level design of ``budget`` runs, for each one they hold.

    Its X'X is ``budget`` times the identity, so no design is more D-efficient, and the locally
    D-optimal starts can miss it: the floor would then be set from a less efficient design (#1652).
    A model matrix of +1 and -1 with one column of ones takes the columns of :func:`_orthogonal_columns`.
    With two blocks the fold is the block column.
    """
    ones = np.all(primary == 1, axis=0)
    if ones.sum() != 1 or not np.all(np.abs(primary) == 1):
        return []
    index = {row.tobytes(): i for i, row in enumerate(primary.astype(float))}
    starts = []
    for columns in _orthogonal_columns(primary.shape[1] - 1, budget):
        target = np.ones((budget, primary.shape[1]))
        target[:, ~ones] = columns
        rows = [index.get(row.tobytes()) for row in target]
        if None not in rows:
            starts.append(np.array(rows))
    return starts


#: Every design of the candidates is scored when that work (designs x model terms x all terms x (runs + model terms))
#: stays under this: 27 candidates in five runs, which the exchanges can miss (#1653), take about a second.
_EVERY_DESIGN_WORK = 50_000_000


def _every_design(
    candidates: tuple[np.ndarray, np.ndarray],
    budget: int,
    min_d_efficiency: float,
    fixed: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, dict[str, float]] | None:
    """Return the least aliased of every design of ``budget`` candidates, repeats allowed, or None if they are too many.

    The exchanges can miss a least aliased design that few designs share: three factors on
    three levels in five runs at a floor of 0.5 reach ``tr(A'A) = 0`` in 6 designs of 169,911,
    and 7 seeds of 10 stopped at 0.47 (#1653). Of the designs that meet the floor, the least
    aliased is returned, the most efficient of those that tie; the D-optimal design's
    ``tr(A'A)`` is the least of the designs that tie for the most efficient.
    """
    primary, alias = candidates
    n_terms = primary.shape[1]
    n_designs = math.comb(len(primary) + budget - 1, budget)
    if n_designs * n_terms * (n_terms + alias.shape[1]) * (budget + n_terms) > _EVERY_DESIGN_WORK:
        return None
    every = itertools.chain.from_iterable(itertools.combinations_with_replacement(range(len(primary)), budget))
    rows = np.fromiter(every, dtype=np.intp, count=n_designs * budget).reshape(n_designs, budget)
    info = np.broadcast_to(fixed[0].T @ fixed[0], (n_designs, n_terms, n_terms)).copy()
    cross = np.broadcast_to(fixed[0].T @ fixed[1], (n_designs, n_terms, alias.shape[1])).copy()
    for run in rows.T:  # a run at a time, so no array holds every run of every design
        info += primary[run, :, None] * primary[run, None, :]
        cross += primary[run, :, None] * alias[run, None, :]
    log_dets = _log_dets(info)
    most = log_dets.max()
    allowed = log_dets >= most + n_terms * np.log(min_d_efficiency) - _TOL
    totals = np.full(n_designs, np.inf)
    totals[allowed] = (np.linalg.solve(info[allowed], cross[allowed]) ** 2).sum(axis=(1, 2))
    pick = np.lexsort((-log_dets, np.round(totals / _TOL)))[0]
    return rows[pick], {
        "alias_sum_of_squares": max(float(totals[pick]), 0.0),
        "d_efficiency_relative_to_d_optimal": float(np.exp((log_dets[pick] - most) / n_terms)),
        "log_det_information": float(log_dets[pick]),
        "alias_sum_of_squares_of_d_optimal": float(totals[log_dets >= most - _TOL].min()),
    }


def _moves(
    grid: np.ndarray | _Lattice | None, candidates: tuple[np.ndarray, np.ndarray], budget: int, n_points: int
) -> tuple[list[np.ndarray] | _Lattice | None, tuple[np.ndarray, np.ndarray], int]:
    """Return the moves of the exchanges (none: any candidate of the block), the candidates they index, and the work.

    The work is that of one exchange of every run: runs x candidates scored x model terms x
    alias terms. On a grid whose row exchange would leave fewer than ``_MIN_STARTS`` starts a
    run moves along one factor at a time, and on a grid too large to list once one row exchange
    costs more than ``_MIN_STARTS`` times the work allowed; ``n_points`` is the number of points
    in a block.
    """
    primary, alias = candidates
    work = budget * n_points * primary.shape[1] * alias.shape[1]
    if grid is None or work * _MIN_STARTS <= _START_WORK:
        return None, candidates, work
    if isinstance(grid, _Lattice):
        # The row exchange over the sample reaches less aliased designs while its fewest starts cost up to
        # _MIN_STARTS times the work allowed (ten factors at three levels in 60 runs, interactions: tr(A'A) 8.49
        # against 9.24); past it the runs move one factor at a time (17 to 24 two-level factors, #1653).
        # shortcut: the point is set from these cases, none between ratios 1.3 and 9.6; upgrade with one there.
        if work <= _MIN_STARTS * _START_WORK:
            return None, candidates, work
        # its points are made as the exchanges reach them, in arrays that begin with the candidates held
        return grid, grid.rows, budget * (1 + grid.n_moves) * primary.shape[1] * alias.shape[1]
    neighbours = _neighbours(grid)
    work = int(work * (1 + np.mean([len(near) for near in neighbours])) // n_points)
    # ``grid`` holds the points once; in block b's copy they are offset by b times their number
    neighbours = [near + n_points * copy for copy in range(len(primary) // n_points) for near in neighbours]
    return neighbours, candidates, work


def _search(
    candidates: tuple[np.ndarray, np.ndarray],
    budget: int,
    min_d_efficiency: float,
    rng: np.random.Generator,
    grid: np.ndarray | _Lattice | None = None,
    fixed: tuple[np.ndarray, np.ndarray] | None = None,
    blocks: _Blocks | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return the least aliased ``budget`` runs found, and their measures beside the D-optimal design's.

    The starts are locally D-optimal designs, the best of which is the D-optimal design the
    floor is set from, and as many random designs, which reach the least aliased designs
    when the floor is far below the D-optimal design. :func:`_least_aliased` changes one
    run at a time, and the way from one efficient design to a less aliased one can pass
    through designs under the floor, so each start is also exchanged under looser floors
    (``_LOOSER_FLOORS``). A design those reach under the floor asked for is raised back to it
    (:func:`_raised`) and exchanged again: the least aliased designs can lie past the floor
    from where the exchange under it stops (#1653). On a small grid the ``_N_POLISHED`` least
    aliased designs that meet the floor are then exchanged two runs at a time as well
    (:func:`_polished`). Of all the designs reached, the least aliased one that meets the floor
    asked for is returned. When an exchange comes upon a design more efficient than
    the D-optimal search found, the floor is set from that design and the search repeated.

    When every candidate is a point of a full grid (``grid`` holds their settings) and the
    work would leave the row exchange fewer than ``_MIN_STARTS`` starts, the exchanges are
    coordinate exchanges: a run moves along one factor at a time, and the work saved buys
    more starts (#1653). Short of that the row exchange is kept: near the switch the
    coordinate exchange saves no time and reaches more aliased designs. On a grid too large
    to list (``grid`` a :class:`_Lattice`), the coordinate exchange waits until one row
    exchange over the sample would cost ``_MIN_STARTS`` times what all the starts are allowed,
    as it reaches more aliased designs (ten three-level factors in 60 runs); it then starts from the points
    held and makes the points it moves to, so the runs are not held to the sample.

    The ``fixed`` runs (primary and alias rows) are in every design, the D-optimal one included,
    beside the ``budget`` runs chosen. With ``blocks`` every start deals its runs out to the
    blocks in near-equal parts, so all designs compared have the same block sizes, and the
    D-efficiency is that of the model's terms adjusted for the blocks.
    """
    primary, alias = candidates
    fixed = fixed if fixed is not None else (primary[:0], alias[:0])
    # on a small grid, not in blocks, every design is scored instead (:func:`_every_design`)
    if blocks is None and (exact := _every_design(candidates, budget, min_d_efficiency, fixed)) is not None:
        return exact
    n_coefficients = primary.shape[1] if blocks is None else blocks.n_counted
    criterion = Criterion.d()
    if blocks is not None:
        criterion = criterion.blocked(primary.shape[1] - n_coefficients, blocks.segment)

    def measured_with_fixed(rows: np.ndarray) -> tuple[float, float]:
        return alias_measures(*_with_fixed(fixed, candidates, rows), None if blocks is None else n_coefficients)

    climbed = list(_climbed_starts(primary, budget, fixed[0], rng, criterion))
    climbed += _orthogonal_starts(primary, budget)  # beside fixed runs too, it can be the most efficient start
    climbed = list({np.sort(rows).tobytes(): rows for rows in climbed}.values())  # in few runs the two can be one
    # by D-efficiency to within _TOL (np.round keeps a singular start's -inf), in their order where they tie (#1169)
    climbed.sort(key=lambda rows: -np.round(measured_with_fixed(rows)[0] / _TOL))
    # an exchange scores the candidates of one block only: a blocked pool holds one copy per block
    n_points = len(primary) if blocks is None else len(primary) // len(np.unique(blocks.segment))
    neighbours, candidates, work = _moves(grid, candidates, budget, n_points)
    n_starts = int(np.clip(_START_WORK // work, _MIN_STARTS, _MAX_STARTS))
    random_starts = list(rng.integers(len(primary), size=(n_starts, budget)))
    if blocks is not None:
        random_starts = [_spread_over_blocks(rows, blocks.segment) for rows in random_starts]
    starts = climbed[:n_starts] + random_starts
    measured = [measured_with_fixed(rows) for rows in starts]
    d_optimal = measured[0]
    while True:
        floor = d_optimal[0] + n_coefficients * np.log(min_d_efficiency) - _TOL
        found = [(rows, *measures) for rows, measures in zip(starts, measured, strict=True)]
        for looser in _LOOSER_FLOORS:
            lowered = floor + n_coefficients * np.log(looser)
            found += [
                _least_aliased(rows, candidates, lowered, neighbours, fixed, blocks)
                for rows, (log_det, _) in zip(starts, measured, strict=True)
                if log_det >= lowered
            ]
        # the designs the looser floors reached under the floor asked for, each once
        below = {np.sort(rows).tobytes(): rows for rows, log_det, _ in found[len(starts) :] if log_det < floor}
        raised = (_raised(rows, candidates, floor, neighbours, fixed, blocks) for rows in below.values())
        found += [_least_aliased(up, candidates, floor, neighbours, fixed, blocks) for up in raised if up is not None]
        n_terms = primary.shape[1]
        pair_work = budget * (budget - 1) // 2 * n_points**2 * n_terms**2 * (n_terms + alias.shape[1])
        if neighbours is None and pair_work * _N_POLISHED <= _PAIR_WORK:
            least = sorted(
                {np.sort(rows).tobytes(): (total, rows) for rows, log_det, total in found if log_det >= floor}.values(),
                key=lambda pair: pair[0],
            )
            found += [_polished(rows, candidates, floor, fixed, blocks) for _, rows in least[:_N_POLISHED]]
        most_efficient = max(found, key=lambda design: np.round(design[1] / _TOL))
        if most_efficient[1] <= d_optimal[0] + _TOL:
            break
        # an exchange came upon a more efficient design than the D-optimal search had: set the floor from it
        d_optimal = most_efficient[1:]
    allowed = [design for design in found if design[1] >= floor]
    rows, log_det, total = min(allowed, key=lambda design: (round(design[2] / _TOL), -np.round(design[1] / _TOL)))
    # a D-optimal design is seldom unique: the least aliased of those found, as :func:`_every_design` reports
    of_d_optimal = min(design[2] for design in found if design[1] >= d_optimal[0] - _TOL)
    return rows, {
        "alias_sum_of_squares": max(total, 0.0),
        "d_efficiency_relative_to_d_optimal": float(np.exp((log_det - d_optimal[0]) / n_coefficients)),
        "log_det_information": log_det,
        "alias_sum_of_squares_of_d_optimal": of_d_optimal,
    }


def _in_blocks(
    pool: CandidatePool, alias: np.ndarray, fixed: tuple[np.ndarray, np.ndarray], n_blocks: int, budget: int
) -> tuple[CandidatePool, np.ndarray, tuple[np.ndarray, np.ndarray], _Blocks]:
    """Return the pool, alias rows, fixed rows and blocks of a search for ``n_blocks`` blocks.

    The pool holds a copy of the candidates for each block the new runs fill, with the
    block effects' columns after the model's (:func:`_blocked_search`, which refuses a
    budget too small for them); the fixed runs are the first block.
    """
    no_prior = np.empty((0, pool.rows.shape[1]))
    blocked, fixed_primary, criterion, _ = _blocked_search(pool, fixed[0], no_prior, Criterion.d(), n_blocks, budget)
    copies = len(blocked.rows) // len(pool.rows)
    blocks = _Blocks(np.asarray(criterion.segment), pool.rows.shape[1])
    return blocked, np.tile(alias, (copies, 1)), (fixed_primary, fixed[1]), blocks


def alias_optimal_design(
    factors: list[Factor],
    budget: int,
    constraints: list[Constraint] | None = None,
    options: AliasOptions | None = None,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate the design of ``budget`` runs that aliases the left-out terms least, at a D-efficiency floor.

    Parameters
    ----------
    factors : list[Factor]
        Continuous and categorical factors.
    budget : int
        The number of runs, the fixed runs among them, at least the number of the model's
        coefficients.
    constraints : list[Constraint] or None
        Constraints every run satisfies.
    options : AliasOptions or None
        The model, the alias terms, the D-efficiency floor, any candidate set and any fixed runs.
    random_state : int, numpy.random.Generator or None
        Seeds the search's starts.

    Returns
    -------
    tuple[np.ndarray, dict]
        The coded design and its metadata. ``metadata["alias_sum_of_squares"]`` is
        ``tr(A'A)`` and ``metadata["d_efficiency_relative_to_d_optimal"]`` the D-efficiency
        as a fraction of the D-optimal design's. ``metadata["alias_sum_of_squares_of_d_optimal"]``
        is the least ``tr(A'A)`` of the D-optimal designs found, as a D-optimal design is seldom
        unique. With ``n_blocks``, ``metadata["block_labels"]`` holds each run's block, numbered
        from 1, the fixed runs in block 1.

    Raises
    ------
    ValueError
        If ``min_d_efficiency`` is not in (0, 1], the alias terms are not terms beyond the
        model, or the budget or the candidates cannot estimate the model, with the block
        effects when there are blocks.

    Notes
    -----
    When neither the model nor the alias terms hold a square, a generated grid holds the corners of the
    region only. Supply ``candidates`` with a middle setting to let a run use it.

    When every design of the candidates can be scored in about a second (27 candidates in
    five runs), and the design is not in blocks, every design is: the least aliased design is
    then exact, and ``random_state`` does not change it. Otherwise the search is a row exchange
    from many starts, a heuristic on large problems, where two seeds can give designs whose
    ``tr(A'A)`` differ by a few percent. On a grid too large for the row exchange it is a
    coordinate exchange, which moves a run along one factor at a time and so scores a run's
    neighbours at each exchange, not every point of the grid: fourteen two-level factors in
    20 runs take seconds, not a minute, and about twice as long in two blocks. A grid too
    large to list (past 100,000 points) is sampled, and out of blocks the coordinate exchange
    makes the other points as its runs reach them: 17 two-level factors in 24 runs take about
    20 seconds.
    """
    rng = check_random_state(random_state)
    opts = options if options is not None else AliasOptions()
    constraints = constraints or []
    _check_factors_and_model(factors, opts.model_type)
    floor = opts.min_d_efficiency
    if isinstance(floor, bool) or not isinstance(floor, Real) or not 0 < floor <= 1:
        raise ValueError(f"min_d_efficiency must be a fraction above 0 and at most 1; got {floor!r}.")
    alias_terms = opts.alias_terms
    if alias_terms is None:
        alias_terms = "interactions" if opts.model_type == "main_effects" else "quadratic"
    grown = grown_model_type(opts.model_type, alias_terms, "alias_terms")

    region = region_with_rules(factors, constraints)
    pool = ConstrainedOptions(model_type=grown, candidates=opts.candidates)
    coded, cats, counts, labels, _ = _candidate_pool(region, pool, rng)
    f_cand, inestimable = _candidate_rows(region, coded, cats, grown)
    f_cand, extra = split_extra_columns(region, f_cand, (opts.model_type, grown), alias_terms, "alias_terms")
    primary, alias = f_cand[:, ~extra], f_cand[:, extra]
    # built after split_extra_columns, which keeps on the region the columns that f_cand has
    f_fixed = _fixed_rows(region, opts.fixed_runs, grown, f_cand.shape[1])
    fixed = (f_fixed[:, ~extra], f_fixed[:, extra])
    _check_candidates_support_model(counts, fixed[0], primary, opts.model_type)
    refuse_budget_below_model(budget, primary.shape[1], opts.model_type)
    if len(f_fixed) >= budget:
        raise ValueError(
            f"fixed_runs has {len(f_fixed)} runs but budget is {budget}; budget must exceed the number of fixed "
            "runs so at least one run is chosen."
        )
    refuse_budget_short_of_fixed_runs(fixed[0], primary.shape[1], budget)

    # a constraint removes points of the grid, which can leave a run no neighbour to move to
    on_grid = labels is None and not constraints and not (counts["n_boundary_points"] or counts["n_vertex_points"])
    grid = (
        _exchange_grid(
            region,
            grown,
            (coded, cats),
            (f_cand, extra),
            counts["grid_sampled"],
            int(opts.n_blocks or 1) > 1,
            budget - len(f_fixed),
        )
        if on_grid
        else None
    )
    # the sample, then the points of the orthogonal designs
    primary, alias = grid.held if isinstance(grid, _Lattice) else (primary, alias)
    n_points, blocks = len(primary), None
    if (n_blocks := int(opts.n_blocks or 1)) > 1:
        pool, alias, fixed, blocks = _in_blocks(
            CandidatePool(coded, cats, primary, None), alias, fixed, n_blocks, budget
        )
        coded, cats, primary = pool.coded, pool.cats, pool.rows
    rows, measures = _search((primary, alias), budget - len(f_fixed), float(floor), rng, grid, fixed, blocks)
    coded, cats, counts = grid.reported(counts) if isinstance(grid, _Lattice) else (coded, cats, counts)
    meta = {
        "backend": "candidate_exchange",
        "optimality_criterion": "alias_optimal",
        "model_type": opts.model_type,
        "alias_terms": extra_term_names(region, grown, extra),
        "min_d_efficiency": float(floor),
        **measures,
        **counts,
    }
    if constraints:
        meta["constraints"] = [c.expression for c in constraints]
        meta["constraints_enforced"] = True
    if inestimable:
        meta["inestimable_columns"] = inestimable
    if opts.fixed_runs is not None:
        meta.update(_fixed_run_metadata(region, opts.fixed_runs))
    if blocks is not None:
        block_labels = np.concatenate([np.zeros(len(f_fixed), dtype=int), cats[rows, -1]])
        meta["log_det_information"] = _adjusted_for_blocks(
            Criterion.d(), meta["log_det_information"], block_labels, n_blocks
        )
        meta["block_labels"] = (block_labels + 1).tolist()
        cats = cats[:, :-1]
    if labels is not None:
        meta["candidate_source"] = "user"
        meta["selected_candidates"] = selection_counts(labels, rows % n_points)
    return _assemble_design(region, factors, coded[rows], cats[rows], opts.fixed_runs), meta
