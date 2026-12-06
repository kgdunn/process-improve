# (c) Kevin Dunn, 2010-2026. MIT License.

"""Space-filling designs: points spread evenly through the region, for any model.

Model-based designs place runs where a chosen polynomial is best estimated. A
space-filling design assumes no model: it spreads the runs out, which suits computer
experiments, Gaussian-process or machine-learning surrogates, and exploratory work
where the shape of the response is unknown.

Nine methods, in two groups:

- **On the factor box only** (projections onto each factor are what they control):

  - ``"latin_hypercube"``: each factor's range is cut into ``n`` equal slices, and
    each slice is used exactly once (McKay, Beckman and Conover 1979).
  - ``"maximin_lhs"``: a Latin hypercube, with each run at the center of its slices,
    whose smallest distance between two runs is made large by swapping values within a
    column while the Morris-Mitchell criterion improves.
  - ``"uniform"``: a Latin hypercube on the slice centers (a U-type design) with low
    centered L2 discrepancy, the criterion of uniform designs (Fang and Wang).

- **On any region**, including constrained boxes and constrained mixtures:

  - ``"sobol"`` and ``"halton"``: scrambled low-discrepancy sequences. In a
    constrained region the sequence is mapped to the region (onto the simplex for a
    mixture) and its infeasible points are skipped, keeping the order of the rest.
  - ``"maximin"``: runs chosen from a dense uniform sample of the region, plus its
    boundary points, by a farthest-point build followed by exchanges that raise the
    smallest distance between runs.
  - ``"minimum_potential"``: the runs repel each other like charges, and the design
    has the least potential energy, the sum over pairs of runs of ``1 / distance^2``
    (Audze and Eglais 1977). Every pair counts, not only the closest one as in
    ``"maximin"``, so the runs are evenly spread through the region and not only far
    apart. Runs chosen from a sample of the region by exchange; on the plain box a
    bounded continuous search follows.
  - ``"maxpro"``: maximum projection designs (Joseph, Gul and Ba 2015), which keep the
    runs apart in every projection onto a subset of the factors, not only in the full
    space. On the box: the best of several Latin hypercubes, improved by swapping
    values within a column and then by a bounded continuous search. In a constrained
    or mixture region: runs chosen from a uniform sample of the region by exchange.
  - ``"fast_flexible_filling"``: a uniform sample of the region is cut into ``n``
    clusters by Ward's method, and one sample point is taken from each cluster, the
    set that does best on the maximum projection criterion (Lekivetz and Jones 2015).
    Quick for many runs, and the one method that takes categorical factors: a pair of
    runs then counts by whether its levels differ (Joseph, Gul and Ba 2020).

Distances are measured in design units: coded ``[-1, 1]`` for a box, proportions for
a mixture.

:func:`space_filling_runs` places new runs beside runs already made, which stay where
they are: by ``"maximin"`` or by ``"maxpro"``, with the criterion taken over the pairs
of runs that hold a new one.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import logsumexp
from scipy.stats import qmc

from process_improve._random import check_random_state
from process_improve.experiments.designs_utils import categorical_codes
from process_improve.experiments.factor import FactorType
from process_improve.experiments.region import DesignRegion

if TYPE_CHECKING:
    from collections.abc import Sequence

    from process_improve.experiments.factor import Constraint, Factor

#: Methods that work only on the plain factor box.
BOX_ONLY = ("latin_hypercube", "maximin_lhs", "uniform")
#: Methods that also work in constrained and mixture regions.
ANY_REGION = ("sobol", "halton", "maximin", "minimum_potential", "maxpro", "fast_flexible_filling")
SPACE_FILLING_METHODS = BOX_ONLY + ANY_REGION
#: Methods that place new runs beside runs already made.
AUGMENT_METHODS = ("maximin", "maxpro")
#: Methods that place categorical factors.
WITH_CATEGORICAL = ("fast_flexible_filling",)

_MORRIS_MITCHELL_P = 15
_LHS_STARTS = 20
#: Upper limit on the maximin Latin hypercube's swap attempts, per cell of the n-by-k design.
_MAX_SWAPS_PER_CELL = 50
_EXCHANGE_PASSES = 10
#: Most Sobol or Halton points drawn while looking for feasible ones (memory stays below ~0.5 GB).
_MAX_SEQUENCE_DRAWS = 2**22


# ---------------------------------------------------------------------------
# Box-only methods, on the unit cube
# ---------------------------------------------------------------------------


def _phi_p(points: np.ndarray) -> float:
    """Morris-Mitchell criterion: a smooth stand-in for the smallest distance (lower is better)."""
    return float(np.sum(pdist(points) ** -_MORRIS_MITCHELL_P) ** (1.0 / _MORRIS_MITCHELL_P))


def _maximin_lhs(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Latin hypercube with a large smallest distance: best of several starts, then in-column swaps.

    The runs sit at the centers of their slices, as in Morris and Mitchell's (1995)
    maximin Latin hypercubes: a random offset inside each slice could only bring two
    runs closer. Swapping two values within one column keeps every slice of every
    factor used exactly once, so the design stays a Latin hypercube while ``phi_p``
    falls. Swaps continue until ``3 * n * k`` attempts in a row have failed, or
    ``_MAX_SWAPS_PER_CELL * n * k`` attempts in all; each is scored in ``O(n)`` from the
    pairs it changes.
    """
    starts = [qmc.LatinHypercube(d=k, scramble=False, rng=rng).random(n) for _ in range(_LHS_STARTS)]
    design = min(starts, key=_phi_p)
    half_p = _MORRIS_MITCHELL_P / 2.0
    sq = ((design[:, None, :] - design[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(sq, np.inf)
    terms = sq**-half_p  # each pair's fraction of phi_p ** p; zero on the diagonal
    others = np.ones(n, dtype=bool)
    failures = 0
    for _ in range(_MAX_SWAPS_PER_CELL * n * k):
        if failures >= 3 * n * k:
            break
        column, (i, j) = rng.integers(k), rng.choice(n, 2, replace=False)
        values = design[:, column]
        change = (values[j] - values) ** 2 - (values[i] - values) ** 2  # for row i; row j gets the opposite
        others[[i, j]] = False
        new_i, new_j = sq[i, others] + change[others], sq[j, others] - change[others]
        delta = np.sum(new_i**-half_p) + np.sum(new_j**-half_p) - terms[i, others].sum() - terms[j, others].sum()
        if delta < -1e-12 * terms.sum():
            design[[i, j], column] = design[[j, i], column]
            sq[i, others], sq[j, others] = new_i, new_j
            sq[others, i], sq[others, j] = new_i, new_j
            terms[i, others], terms[j, others] = new_i**-half_p, new_j**-half_p
            terms[others, i], terms[others, j] = terms[i, others], terms[j, others]
            failures = 0
        else:
            failures += 1
        others[[i, j]] = True
    return design


def _unit_cube_design(method: str, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Return ``n`` points in ``[0, 1]^k`` for one of the box-only methods."""
    if method == "latin_hypercube":
        return qmc.LatinHypercube(d=k, rng=rng).random(n)
    if method == "uniform":
        # A U-type design: runs at the slice centers (2i - 1) / 2n, as in Fang's uniform designs;
        # a random offset inside each slice would raise the discrepancy the search lowers.
        return qmc.LatinHypercube(d=k, scramble=False, optimization="random-cd", rng=rng).random(n)
    return _maximin_lhs(n, k, rng)


# ---------------------------------------------------------------------------
# Methods for any region
# ---------------------------------------------------------------------------


def _to_simplex(u: np.ndarray) -> np.ndarray:
    """Map ``(n, q - 1)`` points of the unit cube to the simplex: the gaps between sorted coordinates.

    The map carries the uniform distribution to the uniform distribution, so a
    low-discrepancy sequence on the cube stays well spread on the simplex.
    """
    edges = np.sort(np.column_stack([np.zeros(len(u)), u, np.ones(len(u))]), axis=1)
    return np.diff(edges, axis=1)


def _sequence_in_region(region: DesignRegion, n: int, method: str, rng: np.random.Generator) -> np.ndarray:
    """Return the first ``n`` feasible points of a scrambled Sobol or Halton sequence mapped onto the region.

    Sobol points are drawn in powers of two (doubling each time), which keeps the
    sequence's balance properties and avoids scipy's warning.
    """
    k = len(region.names)
    dim = k - 1 if region.kind == "mixture" else k
    engine = (qmc.Sobol if method == "sobol" else qmc.Halton)(d=dim, rng=rng)
    low = np.array([b[0] for b in region.bounds])
    kept: list[np.ndarray] = []
    size = int(2 ** np.ceil(np.log2(max(n, 64))))
    while (found := sum(len(p) for p in kept)) < n:
        if engine.num_generated + size > _MAX_SEQUENCE_DRAWS:
            raise ValueError(
                f"Only {found} of the first {engine.num_generated} {method} points fall inside the region, "
                f"short of the {n} runs asked for: the region is too small a part of the factor space for a "
                "sequence. Use method='maximin', which samples the region directly."
            )
        u = engine.random_base2(int(np.log2(size))) if method == "sobol" else engine.random(size)
        points = low + (1.0 - low.sum()) * _to_simplex(u) if region.kind == "mixture" else 2.0 * u - 1.0
        kept.append(points[region.feasible(points)])
        size = engine.num_generated  # double the total each round
    return np.vstack(kept)[:n]


def smallest_distance(new: np.ndarray, fixed: np.ndarray) -> float:
    """Return the smallest distance from a run of ``new`` to any other run, of ``new`` or of ``fixed``.

    The distances between two runs of ``fixed`` do not count: no choice of the new runs changes them.
    """
    found = [float(pdist(new).min())] if len(new) > 1 else []
    found += [float(cdist(new, fixed).min())] if len(new) and len(fixed) else []
    return min(found, default=np.inf)


def _maximin_in_region(
    region: DesignRegion, n: int, rng: np.random.Generator, fixed: np.ndarray | None = None
) -> np.ndarray:
    """``n`` points from a dense sample of the region, chosen to make the smallest distance large.

    Farthest-point build: start from a random point, or with runs ``fixed`` from the pool
    point farthest from them, then repeatedly add the pool point farthest from the runs so
    far. Then exchange: replace a run by a pool point whenever that raises the smallest
    distance from a chosen run to any other run (:func:`smallest_distance`). The ``fixed``
    runs stay as they are.
    """
    pool = region.sample(max(4000, 100 * n), rng)
    with contextlib.suppress(ValueError):  # a box too large for a boundary grid: the uniform sample alone
        pool = np.vstack([pool, region.support_points()])
    fixed = pool[:0] if fixed is None else fixed
    if len(fixed):
        chosen: list[int] = []
        nearest = cdist(pool, fixed).min(axis=1)
    else:
        chosen = [int(rng.integers(len(pool)))]
        nearest = cdist(pool, pool[chosen]).ravel()
    while len(chosen) < n:
        chosen.append(int(np.argmax(nearest)))
        nearest = np.minimum(nearest, cdist(pool, pool[[chosen[-1]]]).ravel())

    rows = np.array(chosen)
    for _ in range(_EXCHANGE_PASSES):
        improved = False
        for i in range(n):
            others = np.delete(rows, i)
            current = smallest_distance(pool[rows], fixed)
            # each pool point's distance to the other runs
            gap = cdist(pool, np.vstack([fixed, pool[others]])).min(axis=1)
            candidate = int(np.argmax(gap))
            if min(gap[candidate], smallest_distance(pool[others], fixed)) > current + 1e-12:
                rows[i], improved = candidate, True
        if not improved:
            break
    return pool[rows]


# ---------------------------------------------------------------------------
# Minimum potential designs
# ---------------------------------------------------------------------------

#: Floor on a squared distance, so two runs at one point give a large finite energy.
_POTENTIAL_FLOOR = 1e-12
#: The minimum potential search starts from a greedy build and from this many random sets of runs.
_POTENTIAL_RANDOM_STARTS = 9


def potential_energy(points: np.ndarray) -> float:
    """Audze and Eglais's (1977) potential energy of a design (lower is better).

    ``U(D) = sum_{i<j} 1 / d_ij^2``, with ``d_ij`` the distance between runs ``i`` and
    ``j``: the energy of equal charges that repel each other with a force that falls with
    the square of the distance. Two runs close together make it large, so a small value
    means no pair of runs is close. Unlike the smallest distance, it counts every pair.
    """
    return float((1.0 / np.maximum(pdist(points, "sqeuclidean"), _POTENTIAL_FLOOR)).sum())


def _potential_and_gradient(flat: np.ndarray, n: int, k: int) -> tuple[float, np.ndarray]:
    """Return the potential energy of ``n`` runs in ``k`` factors and its gradient, for a continuous search."""
    x = flat.reshape(n, k)
    difference = x[:, None, :] - x[None, :, :]
    squared = np.maximum((difference**2).sum(axis=2), _POTENTIAL_FLOOR)
    np.fill_diagonal(squared, np.inf)
    gradient = (-2.0 * difference / squared[:, :, None] ** 2).sum(axis=1)
    return float((1.0 / squared).sum() / 2.0), gradient.ravel()


def _minimum_potential(region: DesignRegion, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` runs of least potential energy: exchanges over a sample of the region, then a search on the plain box.

    The sample is that of the ``"maximin"`` design: uniform points and the region's
    boundary points. The first start is a greedy build, each run the sample point with the
    least energy against the runs so far; the others are random sample points. From each
    start, a run is replaced by the sample point that lowers the energy most, every sample
    point being scored, until no replacement lowers it. On the plain box a bounded
    continuous search (L-BFGS-B) then moves the runs off the sample's points. The best of
    the starts is returned.
    """
    pool = region.sample(max(4000, 100 * n), rng)
    with contextlib.suppress(ValueError):  # a box too large for a boundary grid: the uniform sample alone
        pool = np.vstack([pool, region.support_points()])
    on_box = region.kind == "box" and not region.is_constrained

    def repulsion(rows: np.ndarray | list[int]) -> np.ndarray:
        """Return each sample point's energy against each of the sample points ``rows``."""
        return 1.0 / np.maximum(cdist(pool, pool[rows], "sqeuclidean"), _POTENTIAL_FLOOR)

    def exchanged(rows: np.ndarray) -> np.ndarray:
        """Return the runs reached from the sample points ``rows`` by exchanges, and on the plain box a search."""
        energy = repulsion(rows).sum(axis=1)  # of each sample point against all the runs
        for _ in range(_EXCHANGE_PASSES):
            improved = False
            for i in range(n):
                without = energy - repulsion([rows[i]]).ravel()
                candidate = int(np.argmin(without))
                if without[candidate] < without[rows[i]] - 1e-12:
                    rows[i], improved = candidate, True
                    energy = without + repulsion([candidate]).ravel()
            if not improved:
                break
        new = pool[rows]
        if not on_box:
            # shortcut: in a constrained or mixture region the runs stay on the sample's points; add a
            # constrained continuous search if the sample's spacing is seen to limit the energy.
            return new
        result = minimize(
            _potential_and_gradient,
            new.ravel(),
            args=new.shape,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * new.size,
        )
        refined = np.clip(result.x.reshape(new.shape), -1.0, 1.0)
        return refined if potential_energy(refined) < potential_energy(new) else new

    greedy = [int(rng.integers(len(pool)))]
    energy = repulsion(greedy).ravel()
    while len(greedy) < n:
        greedy.append(int(np.argmin(energy)))
        energy = energy + repulsion([greedy[-1]]).ravel()
    starts = [np.array(greedy), *rng.integers(len(pool), size=(_POTENTIAL_RANDOM_STARTS, n))]
    return min((exchanged(rows) for rows in starts), key=potential_energy)


# ---------------------------------------------------------------------------
# Maximum projection designs
# ---------------------------------------------------------------------------

#: Floor on a squared coordinate difference, so coincident projections give a large finite criterion.
_MAXPRO_FLOOR = 1e-12


def _pairs_with_a_new_run(n_runs: int, n_fixed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the pairs ``i < j`` of ``n_runs`` runs, less those between two of the first ``n_fixed`` runs."""
    i, j = np.triu_indices(n_runs, 1)
    return i[j >= n_fixed], j[j >= n_fixed]


def _log_pair_terms(difference: np.ndarray, n_levels: np.ndarray | None) -> np.ndarray:
    """Return the log of each pair's term in the MaxPro sum, from the pair's differences along the last axis.

    ``n_levels`` holds, per factor, 0 for a continuous factor and the number of levels of a
    categorical one, whose column holds a code per level; ``None`` is every factor continuous.
    """
    if n_levels is None:
        return -np.log(np.maximum(difference**2, _MAXPRO_FLOOR)).sum(axis=-1)
    continuous = n_levels == 0
    terms = -np.log(np.maximum(difference[..., continuous] ** 2, _MAXPRO_FLOOR)).sum(axis=-1)
    for column in np.flatnonzero(~continuous):
        terms -= 2.0 * np.log((difference[..., column] != 0) + 1.0 / n_levels[column])
    return terms


def maxpro_criterion(points: np.ndarray, n_fixed: int = 0, n_levels: Sequence[int] | np.ndarray | None = None) -> float:
    """Joseph, Gul and Ba's (2015) maximum projection criterion (lower is better).

    ``psi(D) = [ (1 / C(n, 2)) * sum_{i<j} 1 / prod_l (x_il - x_jl)^2 ]^(1/k)``. A pair of
    runs that nearly coincide in any one factor makes its term large, so a small value
    means the runs are spread in every projection. Computed in log space.

    With ``n_fixed`` above 0 the first ``n_fixed`` runs were made before the others were
    chosen, and the sum and its count leave out the pairs between two of them: no choice of
    the new runs changes those, and two runs of a factorial share a level, which would make
    the sum infinite.

    With categorical factors the criterion is that of Joseph, Gul and Ba (2020, equation 9).
    ``n_levels`` gives, per column, 0 for a continuous factor and the number of levels ``L``
    of a categorical one, whose column holds a code per level. A categorical factor puts
    ``(1 + 1/L)^2`` in a pair's product when the two runs differ in its level and
    ``(1/L)^2`` when they share it, so two runs at one level count ``(L + 1)^2`` times as
    much as two at different levels, and the runs at one level are kept apart most. The
    power is 1 over the number of factors of both kinds. The paper scales a continuous
    factor to ``[0, 1]``; here it is in design units, which multiplies the criterion by a
    constant and leaves the order of any two designs as it is.
    """
    n, k = points.shape
    n_pairs = n * (n - 1) // 2 - n_fixed * (n_fixed - 1) // 2
    levels = None if n_levels is None else np.asarray(n_levels)
    return float(np.exp((_log_maxpro_sum(points, n_fixed, levels) - np.log(n_pairs)) / k))


def _log_maxpro_sum(points: np.ndarray, n_fixed: int = 0, n_levels: np.ndarray | None = None) -> float:
    """Return the log of the sum in :func:`maxpro_criterion`, over the pairs that hold a run past the fixed ones."""
    i, j = _pairs_with_a_new_run(len(points), n_fixed)
    return float(logsumexp(_log_pair_terms(points[i] - points[j], n_levels)))


def _log_maxpro_and_gradient(
    flat: np.ndarray, n: int, k: int, fixed: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    """``log`` of the sum in the MaxPro criterion and its gradient, for a continuous search on a box.

    ``flat`` holds the ``n`` runs being placed. Runs ``fixed`` count in the sum through
    their pairs with those ``n`` runs, and have no gradient.
    """
    n_fixed = 0 if fixed is None else len(fixed)
    x = flat.reshape(n, k) if fixed is None else np.vstack([fixed, flat.reshape(n, k)])
    i, j = _pairs_with_a_new_run(n_fixed + n, n_fixed)
    diff = x[i] - x[j]
    sq = np.maximum(diff**2, _MAXPRO_FLOOR)
    log_terms = -np.log(sq).sum(axis=1)
    total = logsumexp(log_terms)
    weight = np.exp(log_terms - total)  # each pair's fraction of the sum
    pair_grad = weight[:, None] * (-2.0 / np.where(np.abs(diff) > 1e-6, diff, 1e-6))
    grad = np.zeros_like(x)
    np.add.at(grad, i, pair_grad)
    np.add.at(grad, j, -pair_grad)
    return float(total), grad[n_fixed:].ravel()


def _maxpro_box(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """MaxPro design on the unit cube: best Latin hypercube, in-column swaps, then a bounded continuous search."""
    starts = [qmc.LatinHypercube(d=k, rng=rng).random(n) for _ in range(_LHS_STARTS)]
    design = min(starts, key=maxpro_criterion)
    current = maxpro_criterion(design)
    for _ in range(50 * n * k):
        column, (i, j) = rng.integers(k), rng.choice(n, 2, replace=False)
        design[[i, j], column] = design[[j, i], column]
        trial = maxpro_criterion(design)
        if trial < current:
            current = trial
        else:
            design[[i, j], column] = design[[j, i], column]  # undo
    result = minimize(
        _log_maxpro_and_gradient,
        design.ravel(),
        args=(n, k),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)] * (n * k),
    )
    refined = np.clip(result.x.reshape(n, k), 0.0, 1.0)
    return refined if maxpro_criterion(refined) < current else design


def _maxpro_in_region(region: DesignRegion, n: int, rng: np.random.Generator) -> np.ndarray:
    """MaxPro design from a uniform sample of a constrained or mixture region, by greedy build and exchange."""
    pool = region.sample(max(2000, 50 * n), rng)
    chosen = [int(rng.integers(len(pool)))]
    for _ in range(n - 1):
        # Add the point whose worst projection onto any chosen run is widest.
        gaps = np.log(np.maximum((pool[:, None, :] - pool[chosen][None, :, :]) ** 2, _MAXPRO_FLOOR)).sum(axis=2)
        chosen.append(int(np.argmax(-logsumexp(-gaps, axis=1))))
    rows = np.array(chosen)
    current = maxpro_criterion(pool[rows])
    for _ in range(_EXCHANGE_PASSES):
        improved = False
        for i in range(n):
            for candidate in rng.choice(len(pool), size=min(200, len(pool)), replace=False):
                trial_rows = rows.copy()
                trial_rows[i] = candidate
                trial = maxpro_criterion(pool[trial_rows])
                if trial < current:
                    rows, current, improved = trial_rows, trial, True
        if not improved:
            break
    return pool[rows]


#: The MaxPro search beside fixed runs starts from the greedy build and from this many random sets of runs.
_MAXPRO_RANDOM_STARTS = 9


def _maxpro_beside(region: DesignRegion, n: int, rng: np.random.Generator, fixed: np.ndarray) -> np.ndarray:
    """``n`` MaxPro runs beside the runs ``fixed``: exchanges over a sample of the region, then a search.

    The first start is a greedy build, each run the pool point with the smallest sum of
    ``1 / prod (difference squared)`` against the runs so far; the others are random pool
    points. From each start an exchange replaces a run by the pool point that lowers the
    criterion most, every pool point being scored, until no replacement lowers it. On the
    plain box a bounded continuous search (L-BFGS-B) then moves the new runs off the pool's
    points. The best of the starts is returned: one start alone can stop well short of it,
    as the greedy build's first run is the center beside a factorial.
    """
    pool = region.sample(max(2000, 50 * n), rng)
    on_box = region.kind == "box" and not region.is_constrained

    def log_terms(points: np.ndarray) -> np.ndarray:
        """Return, for each pool point and each of ``points``, the log of their pair's term in the sum."""
        return -np.log(np.maximum((pool[:, None, :] - points[None, :, :]) ** 2, _MAXPRO_FLOOR)).sum(axis=2)

    def log_sum(new: np.ndarray) -> float:
        """Return the log of the criterion's sum for the runs ``new`` beside the fixed runs (lower is better)."""
        return _log_maxpro_sum(np.vstack([fixed, new]), len(fixed))

    def exchanged(rows: np.ndarray) -> np.ndarray:
        """Return the runs reached from the pool rows ``rows`` by exchanges, and on the plain box a search."""
        current, k = log_sum(pool[rows]), pool.shape[1]
        for _ in range(_EXCHANGE_PASSES):
            improved = False
            for i in range(n):
                kept = pool[np.delete(rows, i)]
                rest = log_sum(kept) if n > 1 else -np.inf  # the pairs that do not hold run i
                trial = np.logaddexp(rest, logsumexp(log_terms(np.vstack([fixed, kept])), axis=1))
                candidate = int(np.argmin(trial))
                if trial[candidate] < current - 1e-12:
                    rows[i], current, improved = candidate, float(trial[candidate]), True
            if not improved:
                break
        new = pool[rows]
        if not on_box:
            # shortcut: in a constrained or mixture region the runs stay on the sample's points; add a
            # constrained continuous search if the sample's spacing is seen to limit the criterion.
            return new
        result = minimize(
            _log_maxpro_and_gradient,
            new.ravel(),
            args=(n, k, fixed),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * (n * k),
        )
        refined = np.clip(result.x.reshape(n, k), -1.0, 1.0)
        return refined if log_sum(refined) < log_sum(new) else new

    terms = log_terms(fixed)
    greedy: list[int] = []
    for _ in range(n):
        greedy.append(int(np.argmin(logsumexp(terms, axis=1))))
        terms = np.hstack([terms, log_terms(pool[[greedy[-1]]])])
    starts = [np.array(greedy), *rng.integers(len(pool), size=(_MAXPRO_RANDOM_STARTS, n))]
    return min((exchanged(rows) for rows in starts), key=log_sum)


#: Fast flexible filling clusters a uniform sample of the region of this many points: the least and the most.
_FFF_SAMPLE = (2000, 5000)
#: The most runs fast flexible filling places: a cluster then holds 5 sample points on average.
_FFF_MAX_RUNS = _FFF_SAMPLE[1] // 5
#: Sample points times runs that the random sets of fast flexible filling may cost in all, which sets their number.
_FFF_START_WORK = 2_000_000
#: The most random sets fast flexible filling starts from.
_FFF_MOST_STARTS = 40


def _fast_flexible_filling(region: DesignRegion, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``n`` runs, one from each of ``n`` clusters of a uniform sample of the region (Lekivetz and Jones 2015).

    The sample holds 50 points per run, 2000 at least and 5000 at most. Ward's method cuts it
    into ``n`` clusters by the settings of the continuous factors (or the proportions of the
    components): the levels of the categorical factors play no part, as a level has no
    distance. One sample point is then taken from each cluster. The first set is the point
    nearest each cluster's mean, the others are random points; from each set, a cluster's
    point is replaced by the one of its points that lowers the maximum projection criterion
    most, cluster after cluster, until no replacement lowers it. The best of the sets is
    returned: one set alone stops 5% to 10% above the best of twenty. There are 40 random
    sets up to 25 runs and fewer beyond, one at least, to keep the method quick.

    Every run is a sample point, so it lies in the region, and its levels are a combination
    the constraints allow.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The runs, a column per factor in the factors' order (a categorical factor's column
        holds its level codes), and per factor 0 or its number of levels.

    Raises
    ------
    ValueError
        For more runs than a fifth of the largest sample.
    """
    least, most = _FFF_SAMPLE
    if n > _FFF_MAX_RUNS:
        raise ValueError(
            f"'fast_flexible_filling' places {_FFF_MAX_RUNS} runs at most, each from its own cluster of a sample "
            f"of {most} points; got {n}. 'sobol' and 'halton' place any number."
        )
    # shortcut: Ward's method takes memory with the square of the sample's size, so the sample is capped; cluster
    # by a method that scales (k-means on the same sum of squares) if designs beyond _FFF_MAX_RUNS runs are wanted.
    frame = region.sample_frame(min(max(least, 50 * n), most), rng)
    n_levels = np.array([len(f.levels or []) if f.type == FactorType.categorical else 0 for f in region.factors])
    pool = np.empty(frame.shape)
    for column, (factor, levels) in enumerate(zip(region.factors, n_levels, strict=True)):
        values = frame[factor.name]
        if levels:
            position = {level: i for i, level in enumerate(factor.levels or [])}
            pool[:, column] = categorical_codes(levels)[[position[v] for v in values]]
        else:
            pool[:, column] = values.to_numpy(dtype=float)

    settings = pool[:, n_levels == 0]
    cluster = cut_tree(linkage(settings, "ward"), n_clusters=n).ravel()
    members = [np.flatnonzero(cluster == c) for c in range(n)]

    def exchanged(rows: np.ndarray) -> np.ndarray:
        """Return the pool rows reached from ``rows``, one per cluster, by replacing a cluster's point at a time."""
        for _ in range(_EXCHANGE_PASSES):
            improved = False
            for c, own in enumerate(members):
                others = pool[np.delete(rows, c)]
                # The pairs between the other runs do not change, so the best point has the least sum against them.
                score = logsumexp(_log_pair_terms(pool[own][:, None, :] - others[None, :, :], n_levels), axis=1)
                best = int(np.argmin(score))
                if score[best] < score[int(np.flatnonzero(own == rows[c])[0])] - 1e-12:
                    rows[c], improved = own[best], True
            if not improved:
                break
        return rows

    means = [settings[own].mean(axis=0) for own in members]
    nearest = [
        own[np.argmin(((settings[own] - mean) ** 2).sum(axis=1))] for own, mean in zip(members, means, strict=True)
    ]
    n_random = int(np.clip(_FFF_START_WORK // (len(pool) * n), 1, _FFF_MOST_STARTS))
    starts = [np.array(nearest), *(np.array([rng.choice(own) for own in members]) for _ in range(n_random))]
    best = min((exchanged(rows) for rows in starts), key=lambda rows: _log_maxpro_sum(pool[rows], 0, n_levels))
    return pool[best], n_levels


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def space_filling_runs(
    region: DesignRegion,
    existing: np.ndarray,
    n_runs: int,
    method: str = "maximin",
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """Return ``n_runs`` new runs that fill the gaps the ``existing`` runs leave in the region.

    The existing runs stay where they are, and count as runs the new ones keep away from.

    Parameters
    ----------
    region : DesignRegion
        The region the new runs lie in: a box of continuous factors, with or without
        constraints, or a mixture simplex.
    existing : np.ndarray
        The runs already made, one row each, in design units: coded ``[-1, 1]`` for a box,
        proportions for a mixture. They may lie outside the region.
    n_runs : int
        The number of new runs, 1 or more.
    method : str
        ``"maximin"`` makes the smallest distance from a new run to any other run as large
        as it can (Johnson, Moore and Ylvisaker 1990). ``"maxpro"`` minimizes the maximum
        projection criterion over the pairs of runs that hold a new one (Joseph, Gul and Ba
        2015), which keeps the new runs away from the existing runs' levels in every factor.
    random_state : int, numpy.random.Generator or None
        Seeds the sample of the region the runs are chosen from.

    Returns
    -------
    tuple[np.ndarray, dict]
        The new runs, in design units, and metadata: ``method``, ``min_distance`` (the
        smallest distance from a new run to any other run) and, for ``"maxpro"``,
        ``maxpro_criterion`` (:func:`maxpro_criterion` with the existing runs fixed).

    Raises
    ------
    ValueError
        For a method other than the two, a categorical factor or mixture components beside
        process factors, no existing run, existing runs whose columns are not the region's
        factors, or fewer than 1 new run.
    """
    if method not in AUGMENT_METHODS:
        raise ValueError(
            f"New runs beside existing ones are placed by {' or '.join(map(repr, AUGMENT_METHODS))}; got {method!r}."
        )
    _refuse_unfillable(region.factors)
    fixed = np.asarray(existing, dtype=float)
    if fixed.ndim != 2 or len(fixed) < 1 or fixed.shape[1] != len(region.names):
        raise ValueError(
            f"The existing runs must be one row or more of the region's {len(region.names)} factor(s), in "
            f"their order; got an array of shape {fixed.shape}."
        )
    if isinstance(n_runs, bool) or not float(n_runs).is_integer() or n_runs < 1:
        raise ValueError(f"The number of new runs must be a whole number, 1 or more; got {n_runs!r}.")
    n, rng = int(n_runs), check_random_state(random_state)
    place = _maximin_in_region if method == "maximin" else _maxpro_beside
    new = place(region, n, rng, fixed)
    meta: dict = {"method": method, "min_distance": smallest_distance(new, fixed)}
    if method == "maxpro":
        meta["maxpro_criterion"] = maxpro_criterion(np.vstack([fixed, new]), len(fixed))
    return new, meta


#: The methods that choose the runs from a sample of the region by one criterion over all the factors.
_FROM_A_SAMPLE = {"maximin": _maximin_in_region, "minimum_potential": _minimum_potential}


def _own_criterion(method: str, points: np.ndarray, n_levels: np.ndarray | None) -> dict[str, float]:
    """Return the value of the criterion ``method`` makes small, for the design's metadata; none for most methods."""
    if method in ("maxpro", "fast_flexible_filling"):
        return {"maxpro_criterion": maxpro_criterion(points, n_levels=n_levels)}
    if method == "minimum_potential":
        return {"potential_energy": potential_energy(points)}
    return {}


def _run_count(n_runs: float | None, default: int) -> int:
    """Return ``n_runs`` (``default`` when None) as an int, refusing fewer than 2 runs or a fractional count."""
    n = default if n_runs is None else n_runs
    if isinstance(n, bool) or not float(n).is_integer() or n < 2:
        raise ValueError(f"A space-filling design needs a whole number of runs, at least 2; got {n_runs!r}.")
    return int(n)


def _refuse_unfillable(factors: list[Factor], method: str | None = None) -> None:
    """Raise for factors ``method`` cannot fill: a categorical factor (but for one method), or components beside others.

    Raises
    ------
    ValueError
        For a categorical factor and a method not in :data:`WITH_CATEGORICAL`, for categorical
        factors only, and for mixture components beside other factors.
    """
    categorical = [f.type == FactorType.categorical for f in factors]
    if any(categorical) and method not in WITH_CATEGORICAL:
        raise ValueError(
            "Space-filling designs need continuous or mixture factors; a categorical level has no distance. "
            "'fast_flexible_filling' places categorical factors beside continuous ones."
        )
    if factors and all(categorical):
        raise ValueError(
            f"{method!r} spreads the runs over the settings of the continuous factors, and all {len(factors)} "
            "factor(s) here are categorical. A 'full_factorial' design lists every combination of their levels."
        )
    is_mixture = [f.type == FactorType.mixture for f in factors]
    if any(is_mixture) and not all(is_mixture):
        raise ValueError(
            "Space-filling designs fill a box or a simplex, not both: give mixture components only, or process "
            "factors only. An optimal design ('d_optimal', 'i_optimal') places mixture components and process "
            "factors together."
        )


def space_filling_design(
    factors: list[Factor],
    n_runs: int | None,
    method: str,
    constraints: list[Constraint] | None = None,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate a space-filling design.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors, or mixture components. ``"fast_flexible_filling"`` also takes
        categorical factors beside continuous ones; the other methods refuse them, as
        distance between levels has no meaning.
    n_runs : int or None
        Number of runs. ``None`` uses ``10 * k``, the usual starting size for fitting a
        Gaussian-process surrogate (Loeppky, Sacks and Welch 2009).
        ``"fast_flexible_filling"`` places 1000 runs at most.
    method : str
        One of :data:`SPACE_FILLING_METHODS`; see the module docstring.
    constraints : list[Constraint] or None
        Inequalities in actual units (proportions for a mixture). Only the
        ``"sobol"``, ``"halton"``, ``"maximin"``, ``"minimum_potential"``, ``"maxpro"``
        and ``"fast_flexible_filling"`` methods accept them. With categorical factors a
        constraint may name their levels, as in ``"not (catalyst == 'B' and T > 180)"``.
    random_state : int, numpy.random.Generator or None
        Seed for the scrambling, the sampling and the swaps.

    Returns
    -------
    tuple[np.ndarray, dict]
        Coded points (proportions for a mixture) and metadata: the smallest and the
        mean nearest-neighbor distance between runs, and on the plain box
        ``centered_l2_discrepancy``, Hickernell's *squared* centered L2 discrepancy
        ``CD^2`` of the points mapped to ``[0, 1]^k`` (lower is more uniform), as
        :func:`scipy.stats.qmc.discrepancy` computes it. ``"maxpro"`` and
        ``"fast_flexible_filling"`` add ``maxpro_criterion``, and ``"minimum_potential"``
        adds ``potential_energy``. A categorical factor's
        column holds its level codes
        (:func:`~process_improve.experiments.designs_utils.categorical_codes`); the
        distances are then over the continuous factors only, and there is no discrepancy.

    Raises
    ------
    ValueError
        For an unknown method, a categorical factor (but for
        ``"fast_flexible_filling"``, which refuses categorical factors alone and more
        than 1000 runs), fewer than 2 runs or a fractional run count, a box-only method
        asked for a constrained or mixture region, or a ``"sobol"`` / ``"halton"``
        request in a region too thin to fill from the first ``2**22`` points of the
        sequence.

    Notes
    -----
    On the plain box ``"maximin"`` pushes the runs to the faces and corners, as the
    maximin criterion does: in 8 or more factors every run sits on the 3-level grid
    ``{-1, 0, 1}``, so many runs coincide when projected onto a few factors. When the
    projections matter (a surrogate in which only some factors are active), use
    ``"maximin_lhs"``, whose runs take ``n`` distinct values in every factor.
    """
    if method not in SPACE_FILLING_METHODS:
        raise ValueError(f"Unknown space-filling method {method!r}; choose from {', '.join(SPACE_FILLING_METHODS)}.")
    _refuse_unfillable(factors, method)
    rng = check_random_state(random_state)
    region = DesignRegion(factors, constraints)
    n_levels = None
    on_box = region.kind == "box" and not region.is_constrained and len(region.names) == len(factors)
    if method in BOX_ONLY and not on_box:
        raise ValueError(
            f"{method!r} works on the plain factor box only; for a constrained or mixture region use "
            "'maximin', 'sobol' or 'halton'."
        )
    k = len(region.names)
    n = _run_count(n_runs, 10 * len(factors))

    if method in BOX_ONLY:
        points = 2.0 * _unit_cube_design(method, n, k, rng) - 1.0
    elif method in _FROM_A_SAMPLE:
        points = _FROM_A_SAMPLE[method](region, n, rng)
    elif method == "maxpro":
        points = 2.0 * _maxpro_box(n, k, rng) - 1.0 if on_box else _maxpro_in_region(region, n, rng)
    elif method == "fast_flexible_filling":
        points, n_levels = _fast_flexible_filling(region, n, rng)
    else:
        points = _sequence_in_region(region, n, method, rng)

    settings = points if n_levels is None else points[:, n_levels == 0]
    distances = cdist(settings, settings) + np.diag(np.full(n, np.inf))
    meta: dict = {
        "method": method,
        "min_distance": float(distances.min()),
        "mean_nearest_neighbour_distance": float(distances.min(axis=1).mean()),
    }
    if on_box:
        meta["centered_l2_discrepancy"] = float(qmc.discrepancy((points + 1.0) / 2.0, method="CD"))
    meta.update(_own_criterion(method, points, n_levels))
    if constraints:
        meta["constraints"] = [c.expression for c in constraints]
        meta["constraints_enforced"] = True
    return points, meta
