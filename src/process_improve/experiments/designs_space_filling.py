# (c) Kevin Dunn, 2010-2026. MIT License.

"""Space-filling designs: points spread evenly through the region, for any model.

Model-based designs place runs where a chosen polynomial is best estimated. A
space-filling design assumes no model: it spreads the runs out, which suits computer
experiments, Gaussian-process or machine-learning surrogates, and exploratory work
where the shape of the response is unknown.

Eleven methods, in two groups:

- **On the factor box only**. The first three are Latin hypercubes, which control the
  projections onto each factor:

  - ``"latin_hypercube"``: each factor's range is cut into ``n`` equal slices, and
    each slice is used exactly once (McKay, Beckman and Conover 1979).
  - ``"maximin_lhs"``: a Latin hypercube, with each run at the center of its slices,
    whose smallest distance between two runs is made large by swapping values within a
    column while the Morris-Mitchell criterion improves.
  - ``"uniform"``: a Latin hypercube on the slice centers (a U-type design) with low
    centered L2 discrepancy, the criterion of uniform designs (Fang and Wang).
  - ``"imse"``: the design from which a Gaussian-process model with correlation
    ``exp(-sum_k theta_k (difference in factor k)^2)`` predicts the response over the box
    with the least integrated mean squared error (Sacks, Welch, Mitchell and Wynn 1989).
    The integral over the box is exact, and the runs are moved by a bounded continuous
    search from several Latin hypercubes. Its runs stay off the faces of the box: a run
    there spends half of what it tells on points outside.

- **On any region**, including constrained boxes and constrained mixtures:

  - ``"sobol"`` and ``"halton"``: scrambled low-discrepancy sequences. In a
    constrained region the sequence is mapped to the region (onto the simplex for a
    mixture) and its infeasible points, and any it repeats, are skipped, keeping the order
    of the rest. In a box, a factor with a ``min_when_used``, or one a ``count_nonzero``
    limit counts, is left out for the lower half of its axis, so in about half the runs
    before the constraints act. In a plain box a Sobol design is balanced when the number
    of runs is a power of two: with 8, 16, 32 or 64 runs, each factor's range cut into as
    many equal slices has one run in each. With any other number the runs are the first
    ones of a longer sequence: some slices hold two or three and others none, and with
    few runs the design can be less uniform than a Latin hypercube. A limit on the region
    ends the balance too.
  - ``"maximin"``: runs chosen from a dense uniform sample of the region, plus its
    boundary points, by a farthest-point build followed by exchanges that raise the
    smallest distance between runs; a continuous search within the region follows.
  - ``"audze_eglais"``: the runs repel each other like charges, and the design
    has the least potential energy, the sum over pairs of runs of ``1 / distance^2``
    (Audze and Eglais 1977). Every pair counts, not only the closest one as in
    ``"maximin"``, so the runs are evenly spread through the region and not only far
    apart. Runs chosen from a sample of the region by exchange; a continuous search
    within the region follows.
  - ``"maximum_entropy"``: the design whose responses, under a Gaussian-process model
    with correlation ``exp(-sum_k theta_k (difference in factor k)^2)`` between two
    runs, are the least predictable from each other: the determinant of the runs'
    correlation matrix is as large as it can be (Shewry and Wynn 1987). ``theta`` says
    over what distance the response changes, so the design is made for a surrogate with
    that correlation; as ``theta`` grows it tends to a ``"maximin"`` design (Johnson,
    Moore and Ylvisaker 1990). Runs chosen from a sample of the region by exchange; a
    continuous search within the region follows.
  - ``"maxpro"``: maximum projection designs (Joseph, Gul and Ba 2015), which keep the
    runs apart in every projection onto a subset of the factors, not only in the full
    space. On the box: the best of several Latin hypercubes, improved by swapping
    values within a column and then by a bounded continuous search. In a constrained
    or mixture region: runs chosen from a uniform sample of the region by exchange; a
    continuous search within the region follows.
  - ``"clustered_maxpro"``: a uniform sample of the region is cut into ``n``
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
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.linalg.blas import dger
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import erf, logsumexp
from scipy.stats import qmc

from process_improve._linalg import one_blas_thread
from process_improve._random import check_random_state
from process_improve.experiments._count_rules import is_count_rule
from process_improve.experiments.designs_utils import categorical_codes
from process_improve.experiments.factor import FactorType
from process_improve.experiments.region import DesignRegion

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from process_improve.experiments.factor import Constraint, Factor

#: Latin hypercubes: each factor's range is cut into as many slices as runs, one run in each.
LATIN_HYPERCUBES = ("latin_hypercube", "maximin_lhs", "uniform")
#: Methods that work only on the plain factor box.
BOX_ONLY = (*LATIN_HYPERCUBES, "imse")
#: Methods that also work in constrained and mixture regions.
ANY_REGION = (
    "sobol",
    "halton",
    "maximin",
    "audze_eglais",
    "maximum_entropy",
    "maxpro",
    "clustered_maxpro",
)
SPACE_FILLING_METHODS = BOX_ONLY + ANY_REGION
#: Methods that place new runs beside runs already made.
AUGMENT_METHODS = ("maximin", "maxpro")
#: Methods made for a Gaussian-process model, which take its correlation parameters ``theta``.
WITH_THETA = ("maximum_entropy", "imse")
#: Methods that place categorical factors.
WITH_CATEGORICAL = ("clustered_maxpro",)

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
    total = anchor = terms.sum()  # kept up to date: summing the n-by-n terms at every attempt made the search O(n^3)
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
        if delta < -1e-12 * total:
            design[[i, j], column] = design[[j, i], column]
            sq[i, others], sq[j, others] = new_i, new_j
            sq[others, i], sq[others, j] = new_i, new_j
            terms[i, others], terms[j, others] = new_i**-half_p, new_j**-half_p
            terms[others, i], terms[others, j] = terms[i, others], terms[j, others]
            total += 2 * delta  # each pair is in terms twice
            if total < anchor / 2:  # the updates' error is relative to the total they began from: sum again
                total = anchor = terms.sum()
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


def _to_box(u: np.ndarray, region: DesignRegion) -> np.ndarray:
    """Map points of the unit cube to coded units, a factor that can be left out at -1 for the lower half of its axis.

    The upper half spreads that factor from its minimum to its high end, so it is left out
    as often as it is used, the measure :meth:`DesignRegion.sample` draws from. Mapped
    straight, no point sat at 0 and the design never left a factor out (#1259).
    """
    x = 2.0 * u - 1.0
    for j, minimum in region.gaps if region.kind == "box" else []:
        x[:, j] = np.where(x[:, j] > 0.0, minimum + (1.0 - minimum) * x[:, j], -1.0)
    return x


def _sequence_in_region(region: DesignRegion, n: int, method: str, rng: np.random.Generator) -> np.ndarray:
    """Return the first ``n`` feasible points of a scrambled Sobol or Halton sequence mapped onto the region.

    Sobol points are drawn in powers of two (doubling each time), as scipy asks. The points returned
    are balanced only when all of such a draw are, or its first ``2**m``: in a plain box with ``n`` a
    power of two. For another ``n``, or once infeasible points are left out, they are not.
    """
    k = len(region.names)
    dim = k - 1 if region.kind == "mixture" else k
    engine = (qmc.Sobol if method == "sobol" else qmc.Halton)(d=dim, rng=rng)
    low = np.array([b[0] for b in region.bounds])
    points = np.empty((0, k))
    size = int(2 ** np.ceil(np.log2(max(n, 64))))
    while len(points) < n:
        if engine.num_generated + size > _MAX_SEQUENCE_DRAWS:
            raise ValueError(
                f"Only {len(points)} different runs of the first {engine.num_generated} {method} points fall inside "
                f"the region, short of the {n} runs asked for: the region is too small a part of the factor space "
                "for a sequence. Use method='maximin', which samples the region directly."
            )
        u = engine.random_base2(int(np.log2(size))) if method == "sobol" else engine.random(size)
        drawn = low + (1.0 - low.sum()) * _to_simplex(u) if region.kind == "mixture" else _to_box(u, region)
        # A gap sends a lump of the sequence to the corner where every factor is left out. A run repeated
        # adds nothing to a design that fills the space, so only the first of each is kept.
        points = np.vstack([points, drawn[region.feasible(drawn)]])
        points = points[np.sort(np.unique(points, axis=0, return_index=True)[1])]
        size = engine.num_generated  # double the total each round
    return points[:n]


def _on_plain_box(region: DesignRegion) -> bool:
    """Return True for the factor box with no constraint and no ``min_when_used``, where a search may go anywhere.

    A factor with a ``min_when_used`` is 0 or at least its minimum, so a run moved freely
    along its axis can land between the two.
    """
    return region.kind == "box" and not region.is_constrained and not region.gaps


def smallest_distance(new: np.ndarray, fixed: np.ndarray) -> float:
    """Return the smallest distance from a run of ``new`` to any other run, of ``new`` or of ``fixed``.

    The distances between two runs of ``fixed`` do not count: no choice of the new runs changes them.
    """
    found = [float(pdist(new).min())] if len(new) > 1 else []
    found += [float(cdist(new, fixed).min())] if len(new) and len(fixed) else []
    return min(found, default=np.inf)


#: Most coordinates (runs times factors) a search moves in a region with limits or a mixture. shortcut: SLSQP solves a
#: dense problem in all of them at each step, whose time grows with their cube, so a larger design keeps the sample's
#: points there; a solver that uses the limits' sparsity (each limit holds one run) would raise it.
_MOST_SEARCHED = 200
#: Step, in design units, of the finite differences that give a limit's gradient on each run.
_LIMIT_STEP = 1e-7
#: The value given to a limit that is infinite at a run: far inside, or far outside.
_FAR = 1e6
#: How near its zero a factor with a ``min_when_used`` is taken as left out.
_LEFT_OUT = 1e-9
#: Halvings of a run's step that find where it crosses the region's edge: to a billionth of the step.
_EDGE_HALVINGS = 30


def _search_keywords(region: DesignRegion, runs: np.ndarray) -> dict[str, Any] | None:
    """Return the keywords of a continuous search (:func:`scipy.optimize.minimize`) that keeps ``runs`` in the region.

    On a box without limits it is L-BFGS-B within each run's bounds. Otherwise it is SLSQP, with every limit of the
    region on every run and, in a mixture, each run's proportions adding to 1. A factor with a ``min_when_used`` keeps
    each run on its side of the gap, held at its zero or at its minimum or above. None in a region with a count rule,
    and in a region with limits or a mixture when the runs have more than :data:`_MOST_SEARCHED` coordinates.
    """
    # shortcut: a count rule is discrete, and the search could bring a factor a run uses down to a trace (5e-9) that
    # still counts as used; the runs keep the sample's points until a floor on a used amount is chosen.
    if any(is_count_rule(constraint.expression) for constraint in region.constraints):
        return None
    n, k = runs.shape
    low, high = (np.tile(side, (n, 1)) for side in np.array(region.bounds, dtype=float).T)
    for column, minimum in region.gaps:
        left_out = runs[:, column] <= low[:, column] + _LEFT_OUT
        high[left_out, column] = low[left_out, column]
        low[~left_out, column] = minimum
    keywords: dict[str, Any] = {"bounds": list(zip(low.ravel(), high.ravel(), strict=True))}
    mixture = [region.names.index(name) for name in region.mixture_names]
    if not region.inequalities and not mixture:
        return {**keywords, "method": "L-BFGS-B"}
    if runs.size > _MOST_SEARCHED:
        return None
    fun, jac = _limits_on_runs(region, high)  # a mixture's region holds its bounds as limits, so it has some
    constraints = [{"type": "ineq", "fun": fun, "jac": jac}]
    if mixture:
        adds = np.zeros((n, n * k))
        for i in range(n):
            adds[i, i * k + np.array(mixture)] = 1.0
        constraints.append({"type": "eq", "fun": lambda flat: adds @ flat - 1.0, "jac": lambda _flat: adds})
    return {**keywords, "method": "SLSQP", "constraints": constraints}


def _limits_on_runs(region: DesignRegion, high: np.ndarray) -> tuple[Callable, Callable]:
    """Return the region's limits on runs as SLSQP takes them, at least zero inside, and their gradient.

    A limit's value on a run depends on that run alone, so moving one factor of every run at once gives that
    factor's column of the gradient for all of them: ``k`` evaluations, not one per coordinate. The step is back
    from a run's upper bound (``high``, one row per run), past which a limit may be undefined (a root of a
    negative). A limit that is undefined counts as broken, and one that is infinite (a log of zero) as far from 0.
    """
    limits = region.inequalities
    n, k = high.shape

    def values(flat: np.ndarray) -> np.ndarray:
        x = flat.reshape(n, k)
        with np.errstate(all="ignore"):
            found = -np.concatenate([np.asarray(g(x), dtype=float) for g in limits])
        return np.nan_to_num(found, nan=-1.0, posinf=_FAR, neginf=-_FAR)

    def gradient(flat: np.ndarray) -> np.ndarray:
        x, at = flat.reshape(n, k), values(flat)
        rows, columns = np.arange(at.size), np.tile(np.arange(n) * k, len(limits))
        jacobian = np.zeros((at.size, n * k))
        for j in range(k):
            step = np.where(x[:, j] + _LIMIT_STEP <= high[:, j], _LIMIT_STEP, -_LIMIT_STEP)
            moved = x.copy()
            moved[:, j] += step
            jacobian[rows, columns + j] = (values(moved.ravel()) - at) / np.tile(step, len(limits))
        return jacobian

    return values, gradient


def _minimize_within(
    region: DesignRegion,
    criterion: Callable[..., tuple[float, np.ndarray]],
    start: np.ndarray,
    args: tuple = (),
    keywords: dict[str, Any] | None = None,
    options: dict[str, float] | None = None,
) -> np.ndarray:
    """Return the runs ``start`` moved within the region to lower ``criterion``, which gives a value and its gradient.

    The search is :func:`_search_keywords`'s, or that of ``keywords``. SLSQP stops when the criterion changes by
    less than a fixed amount, which for a criterion of hundreds (a potential energy) takes its whole budget of steps,
    so there the criterion is divided by its size at the start, when that is above 1. The runs are ``start`` when
    no search is made; a run the search leaves outside the region is drawn back to it (:func:`_kept_inside`).
    """
    keywords = keywords or _search_keywords(region, start)
    if keywords is None:
        return start
    scale = max(abs(criterion(start.ravel(), *args)[0]), 1.0) if keywords["method"] == "SLSQP" else 1.0

    def scaled(flat: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = criterion(flat, *args)
        return value / scale, gradient / scale

    # One BLAS thread: SLSQP's small dense steps were 25 times slower with the pool's threads contending.
    # A limit undefined or infinite at a bound warns at each step; it is treated in _limits_on_runs.
    with one_blas_thread(), np.errstate(all="ignore"):
        result = minimize(scaled, start.ravel(), jac=True, options=options, **keywords)
        return _kept_inside(region, keywords, result.x, start)


def _searched_once(region: DesignRegion) -> bool:
    """Return True where the search is SLSQP's (limits or a mixture): made once, on the best runs, not from each start.

    Each SLSQP step is dense in every coordinate, so a search from each start and pass took minutes (410 s against
    0.5 s for 50 blends of 8 components); L-BFGS-B's steps are cheap enough to search from each.
    """
    return bool(region.inequalities or region.mixture_names)


def _kept_inside(region: DesignRegion, keywords: dict[str, Any], moved: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Return ``moved`` within each run's bounds, each run that is outside the region drawn back towards its start.

    SLSQP meets a limit only to within its own tolerance, so a run it puts on a curved edge can lie outside it by
    more than the region allows (by 1e-7 where 1e-9 is allowed). Such a run is moved back along the line to its
    start, which is inside, as far as the edge, found by halving the step :data:`_EDGE_HALVINGS` times.
    """
    low, high = np.array(keywords["bounds"], dtype=float).T.reshape(2, *start.shape)
    moved = np.clip(moved.reshape(start.shape), low, high)
    mixture = [region.names.index(name) for name in region.mixture_names]
    if mixture:  # SLSQP holds each sum to 1 to its tolerance only: off by 5e-7 in a thin mixture
        moved[:, mixture] /= moved[:, mixture].sum(axis=1, keepdims=True)
    near = region.feasible(moved).astype(float)  # the fraction of each run's step known to stay inside
    if near.all():
        return moved
    step, far = moved - start, np.ones(len(start))
    for _ in range(_EDGE_HALVINGS):
        middle = (near + far) / 2
        inside = region.feasible(start + middle[:, None] * step)
        near, far = np.where(inside, middle, near), np.where(inside, far, middle)
    return start + near[:, None] * step


#: Sample points whose distances to every run are worked out at once: 4,000 points by 500 runs is 16 MB.
_DISTANCE_BLOCK = 4000


class _NearestRuns:
    """The runs of a design chosen from a sample, and each sample point's distances to its two nearest runs.

    The runs are the sample points ``rows``, one per slot, and the runs ``fixed``, which no
    exchange moves. A point's distance to the runs without the one in a slot is its distance
    to its nearest run, or to its second nearest when the slot holds the nearest: the
    exchange reads it for every sample point at the cost of the sample's size, where working
    out every distance again took the sample's size times the runs (over 2 minutes at 500
    runs). A run put in is compared with each point's two nearest; the points whose two
    nearest held the run taken out, few, are worked out again.
    """

    def __init__(self, pool: np.ndarray, fixed: np.ndarray, rows: np.ndarray) -> None:
        self.pool, self.fixed, self.rows = pool, fixed, rows
        self.nearest, self.second = np.empty(len(pool)), np.empty(len(pool))
        self.nearest_slot, self.second_slot = np.empty(len(pool), dtype=int), np.empty(len(pool), dtype=int)
        self._work_out(np.arange(len(pool)))

    def _work_out(self, points: np.ndarray) -> None:
        """Find the two nearest runs of the sample ``points`` among all the runs; a fixed run's slot is -1."""
        runs = np.vstack([self.pool[self.rows], self.fixed])
        slots = np.concatenate([np.arange(len(self.rows)), np.full(len(self.fixed), -1)])
        for start in range(0, len(points), _DISTANCE_BLOCK):
            block = points[start : start + _DISTANCE_BLOCK]
            distance = cdist(self.pool[block], runs)
            two = np.argpartition(distance, 1, axis=1)[:, :2]  # the nearest, then the second nearest
            self.nearest[block], self.second[block] = np.take_along_axis(distance, two, 1).T
            self.nearest_slot[block], self.second_slot[block] = slots[two].T

    def distance_without(self, slot: int) -> np.ndarray:
        """Return each sample point's distance to the runs, the one in ``slot`` left out."""
        return np.where(self.nearest_slot == slot, self.second, self.nearest)

    def replace(self, slot: int, row: int) -> None:
        """Put the sample point ``row`` in ``slot`` in place of its run."""
        stale = (self.nearest_slot == slot) | (self.second_slot == slot)
        self.rows[slot] = row
        distance = cdist(self.pool, self.pool[[row]]).ravel()
        nearer = ~stale & (distance < self.nearest)
        between = ~stale & ~nearer & (distance < self.second)
        self.second[nearer], self.second_slot[nearer] = self.nearest[nearer], self.nearest_slot[nearer]
        self.nearest[nearer], self.nearest_slot[nearer] = distance[nearer], slot
        self.second[between], self.second_slot[between] = distance[between], slot
        self._work_out(np.flatnonzero(stale))


def _maximin_in_region(
    region: DesignRegion, n: int, rng: np.random.Generator, fixed: np.ndarray | None = None
) -> np.ndarray:
    """``n`` points from a dense sample of the region, chosen to make the smallest distance large.

    Farthest-point build: start from a random point, or with runs ``fixed`` from the pool
    point farthest from them, then repeatedly add the pool point farthest from the runs so
    far. Then exchange: replace a run by a pool point whenever that raises the smallest
    distance from a chosen run to any other run (:func:`smallest_distance`). A continuous
    search within the region follows (:func:`_maximin_search`), so the runs are not held
    to the sample's points. The ``fixed`` runs stay as they are.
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

    runs = _NearestRuns(pool, fixed, np.array(chosen))
    rows = runs.rows
    for _ in range(_EXCHANGE_PASSES):
        improved = False
        for i in range(n):
            others = np.delete(rows, i)
            current = smallest_distance(pool[rows], fixed)
            gap = runs.distance_without(i)
            candidate = int(np.argmax(gap))
            if min(gap[candidate], smallest_distance(pool[others], fixed)) > current + 1e-12:
                runs.replace(i, candidate)
                improved = True
        if not improved:
            break
    keywords = _search_keywords(region, pool[rows])
    if keywords is None:
        return pool[rows]
    # One BLAS thread, as for the other searches: on these small matrices the pool's threads contend with
    # the optimiser, and the search was 10 to 40 times slower with them. The runs are the same either way.
    with one_blas_thread():
        return _maximin_search(region, keywords, pool[rows], fixed, rng)


#: Exponents of Morris and Mitchell's criterion, raised in turn so that it approaches the smallest distance.
_MAXIMIN_EXPONENTS = (20.0, 60.0, 200.0)
#: Searches that start from the exchanged runs moved at random, beside the one from the runs as exchanged: as
#: many as this much work (new runs, times all runs, times factors: the size of one gradient) allows.
_MAXIMIN_SEARCH_WORK = 200_000
_MAXIMIN_MOST_JITTERS = 8


def _log_phi_and_gradient(
    flat: np.ndarray, n: int, k: int, exponent: float, fixed: np.ndarray
) -> tuple[float, np.ndarray]:
    """Return the log of Morris and Mitchell's criterion for ``n`` new runs in ``k`` factors, and its gradient.

    ``phi = (sum d^-exponent)^(1/exponent)`` over the pairs of runs that hold a new one,
    ``d`` the pair's distance; it tends to one over the smallest distance as the exponent
    grows. The log is taken with ``logsumexp``, so a large exponent does not overflow.
    """
    new = flat.reshape(n, k)
    difference = new[:, None, :] - np.vstack([new, fixed])[None, :, :]
    squared = np.maximum((difference**2).sum(axis=2), _POTENTIAL_FLOOR)
    pairs = np.ones(squared.shape, dtype=bool)
    pairs[:, :n] = np.triu(pairs[:, :n], 1)  # each pair of new runs once
    log_distance = 0.5 * np.log(squared[pairs])
    total = logsumexp(-exponent * log_distance)
    weight = np.zeros(squared.shape)
    weight[pairs] = np.exp(-exponent * log_distance - total)
    weight[:, :n] = weight[:, :n] + weight[:, :n].T  # a pair of new runs moves both of them
    gradient = (-(weight / squared)[:, :, None] * difference).sum(axis=1)
    return float(total / exponent), gradient.ravel()


def _maximin_search(
    region: DesignRegion, keywords: dict[str, Any], new: np.ndarray, fixed: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return the runs ``new`` moved off the sample's points, when that raises the smallest distance.

    Each search minimizes Morris and Mitchell's criterion, the runs kept in the region
    (:func:`_search_keywords`), with its exponent raised in turn. One starts from the runs as exchanged, the others
    from those runs moved at random by about a tenth of the smallest distance, as many as
    :data:`_MAXIMIN_SEARCH_WORK` allows. The ``fixed`` runs stay as they are. The runs of
    largest smallest distance are returned.
    """
    best, best_distance = new, smallest_distance(new, fixed)  # finite: two runs or more, fixed runs counted
    work = new.size * (len(new) + len(fixed))
    jitters = min(_MAXIMIN_MOST_JITTERS, max(_MAXIMIN_SEARCH_WORK // work - 1, 0))
    jitters = 0 if _searched_once(region) else jitters
    low, high = np.array(keywords["bounds"], dtype=float).T.reshape(2, *new.shape)
    moved = [np.clip(new + rng.normal(0.0, 0.1 * best_distance, new.shape), low, high) for _ in range(jitters)]
    moved = [np.where(region.feasible(runs)[:, None], runs, new) for runs in moved]  # a run moved outside stays
    for runs in [new, *moved]:
        for exponent in _MAXIMIN_EXPONENTS:
            args = (*new.shape, exponent, fixed)
            runs = _minimize_within(region, _log_phi_and_gradient, runs, args, keywords)  # noqa: PLW2901
            if (distance := smallest_distance(runs, fixed)) > best_distance:
                best, best_distance = runs, distance
    return best


# ---------------------------------------------------------------------------
# Audze-Eglais designs: the runs of least potential energy
# ---------------------------------------------------------------------------

#: Floor on a squared distance, so two runs at one point give a large finite energy.
_POTENTIAL_FLOOR = 1e-12
#: The search for the least potential energy starts from a greedy build and from this many random sets of runs.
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
    squared = np.maximum(cdist(x, x, "sqeuclidean"), _POTENTIAL_FLOOR)
    np.fill_diagonal(squared, np.inf)
    fourth = squared**2
    # A factor at a time, not an n-by-n-by-k array of differences: five times faster at 500 runs, where the search
    # took two thirds of a design's time. Row j of each table is run j's term for every run, summed over j in order.
    gradient = np.column_stack([(-2.0 * (x[None, :, c] - x[:, None, c]) / fourth).sum(axis=0) for c in range(k)])
    return float((1.0 / squared).sum() / 2.0), gradient.ravel()


def _repulsion(columns: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Return the energy of each sample point, held a factor to a row in ``columns``, against ``point``.

    The squared distance is summed a factor at a time, in cdist's order: three times faster than cdist for one
    point, and made twice at each exchange.
    """
    squared = (columns[0] - point[0]) ** 2
    for column, setting in zip(columns[1:], point[1:], strict=True):
        squared += (column - setting) ** 2
    return 1.0 / np.maximum(squared, _POTENTIAL_FLOOR)


def _energy_against(pool: np.ndarray, runs: np.ndarray) -> np.ndarray:
    """Return each sample point's energy against all the ``runs``, a block of the sample at a time.

    Each point's sum is that of its whole row, so the blocks change no bit; the sample-by-runs table at once
    was 200 MB at 500 runs, and three times that at its peak.
    """
    blocks = [pool[start : start + _DISTANCE_BLOCK] for start in range(0, len(pool), _DISTANCE_BLOCK)]
    return np.concatenate(
        [(1.0 / np.maximum(cdist(block, runs, "sqeuclidean"), _POTENTIAL_FLOOR)).sum(axis=1) for block in blocks]
    )


def _audze_eglais(region: DesignRegion, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` runs of least potential energy: exchanges over a sample of the region, then a continuous search.

    The sample is that of the ``"maximin"`` design: uniform points and the region's
    boundary points. The first start is a greedy build, each run the sample point with the
    least energy against the runs so far; the others are random sample points. From each
    start, a run is replaced by the sample point that lowers the energy most, every sample
    point being scored, until no replacement lowers it. A continuous search within the
    region (:func:`_search_keywords`) then moves the runs off the sample's points: from each
    start on a box, from the best start alone in a region with limits or a mixture
    (:func:`_searched_once`). The best of the starts is returned.
    """
    pool = region.sample(max(4000, 100 * n), rng)
    with contextlib.suppress(ValueError):  # a box too large for a boundary grid: the uniform sample alone
        pool = np.vstack([pool, region.support_points()])
    columns = np.ascontiguousarray(pool.T)  # a factor to a row, so that each factor's settings are read in one run

    def repulsion(row: int) -> np.ndarray:
        """Return each sample point's energy against the sample point ``row``."""
        return _repulsion(columns, pool[row])

    def exchanged(rows: np.ndarray) -> np.ndarray:
        """Return the runs reached from the sample points ``rows`` by exchanges, then a continuous search."""
        energy = _energy_against(pool, pool[rows])
        for _ in range(_EXCHANGE_PASSES):
            improved = False
            for i in range(n):
                without = energy - repulsion(rows[i])
                candidate = int(np.argmin(without))
                if without[candidate] < without[rows[i]] - 1e-12:
                    rows[i], improved = candidate, True
                    energy = without + repulsion(candidate)
            if not improved:
                break
        return pool[rows]

    def searched(new: np.ndarray) -> np.ndarray:
        refined = _minimize_within(region, _potential_and_gradient, new, new.shape)
        return refined if potential_energy(refined) < potential_energy(new) else new

    greedy = [int(rng.integers(len(pool)))]
    energy = repulsion(greedy[0])
    while len(greedy) < n:
        greedy.append(int(np.argmin(energy)))
        energy = energy + repulsion(greedy[-1])
    starts = [np.array(greedy), *rng.integers(len(pool), size=(_POTENTIAL_RANDOM_STARTS, n))]
    if _searched_once(region):
        return searched(min((exchanged(rows) for rows in starts), key=potential_energy))
    return min((searched(exchanged(rows)) for rows in starts), key=potential_energy)


# ---------------------------------------------------------------------------
# Maximum entropy designs
# ---------------------------------------------------------------------------

#: Added to the diagonal of the runs' correlation matrix, so that it inverts when two runs all but coincide.
_ENTROPY_JITTER = 1e-12
#: A correlation matrix with a smaller eigenvalue is singular to working precision.
_ENTROPY_LEAST_EIGENVALUE = 1e-9
#: When no two runs are correlated more than this, what one run tells about another is lost in rounding.
_ENTROPY_LEAST_CORRELATION = 1e-5
#: Random starts beside the greedy one: as many as this much work (sample points times runs squared) allows.
_ENTROPY_START_WORK = 120_000_000
_ENTROPY_MOST_STARTS = 30


def _gaussian_correlation(a: np.ndarray, b: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Return ``exp(-sum_k theta_k (a_ik - b_jk)^2)`` for every row of ``a`` and every row of ``b``.

    The correlation of ``gaussian_process._correlation``, without that function's array of every
    pair's squared difference in every factor: here ``a`` is a sample of thousands of points, and
    the search calls this for every run it moves.
    """
    root = np.sqrt(theta)
    return np.exp(-cdist(a * root, b * root, "sqeuclidean"))


def log_det_correlation(points: np.ndarray, theta: float | Sequence[float] | np.ndarray = 1.0) -> float:
    r"""Return the log determinant of the runs' Gaussian correlation matrix, which a maximum entropy design makes large.

    The matrix is :math:`R_{ij} = \exp(-\sum_k \theta_k (x_{ik} - x_{jk})^2)`, the
    correlation between the responses at runs :math:`i` and :math:`j` under a
    Gaussian-process model. The entropy of the responses at the runs is
    :math:`\tfrac{1}{2} \log\det R` plus a constant, so the design of largest
    determinant is the one whose responses are the least predictable from each other
    (Shewry and Wynn 1987). The value is 0 for uncorrelated runs and negative otherwise.

    Parameters
    ----------
    points : numpy.ndarray
        The design, one row per run.
    theta : float or sequence of float
        The correlation parameter of each column, in the units of ``points`` squared; one
        value serves every column.

    Returns
    -------
    float
        :math:`\log\det R`; ``-inf`` when two runs coincide.

    Raises
    ------
    ValueError
        For a ``theta`` that is not positive and finite, or not one value per column.
    """
    points = np.asarray(points, dtype=float)
    theta = np.broadcast_to(np.asarray(theta, dtype=float), (points.shape[1],))
    if not (np.isfinite(theta).all() and (theta > 0).all()):
        raise ValueError(f"theta must be positive and finite; got {theta.tolist()}.")
    sign, value = np.linalg.slogdet(_gaussian_correlation(points, points, theta))
    return float(value) if sign > 0 else -np.inf


def _entropy_and_gradient(
    flat: np.ndarray, n: int, k: int, theta: np.ndarray, scale: float = 1.0
) -> tuple[float, np.ndarray]:
    """Return minus the log determinant of the correlation matrix of the runs ``flat``, and its gradient.

    With ``W = R^-1 * R`` elementwise, the gradient of ``log det R`` in ``x_ik`` is
    ``-4 theta_k sum_j W_ij (x_ik - x_jk)``. Both are divided by ``scale``.
    """
    x = flat.reshape(n, k)
    correlation = _gaussian_correlation(x, x, theta) + _ENTROPY_JITTER * np.eye(n)
    weight = np.linalg.inv(correlation) * correlation
    difference = x[:, None, :] - x[None, :, :]
    gradient = 4.0 * theta * (weight[:, :, None] * difference).sum(axis=1)
    return -float(np.linalg.slogdet(correlation)[1]) / scale, gradient.ravel() / scale


def _add_outer(matrix: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return ``matrix + outer(left, right)``, worked in ``matrix``'s own memory by BLAS's rank-one update.

    ``matrix`` is overwritten when it is a C-ordered array of floats, as the weights are; any other is
    copied first. ``matrix += np.outer(left, right)`` first writes the outer product to a temporary the
    size of ``matrix``: 200 MB at 500 runs, and five times the time of the update. BLAS may round the
    last bit of a sum otherwise than numpy does.
    """
    return dger(1.0, right, left, a=matrix.T, overwrite_a=True).T


class _RunsInASample:
    """The runs of a design, and what each point of a sample has to gain by becoming one of them.

    Under the Gaussian-process model a sample point's response has a variance given the
    responses at the runs, between 0 (at a run) and 1 (uncorrelated with them all). The
    determinant of the runs' correlation matrix is the product of each run's variance
    given the runs before it, so replacing a run by the sample point of largest variance
    given the other runs is the exchange that raises the determinant most.

    Kept up to date, at a cost of the sample's size times the number of runs for a run
    taken out or put in: ``inverse``, the inverse of the runs' correlation matrix;
    ``weights``, each sample point's correlations with the runs times ``inverse``; and
    ``variance``, each sample point's variance given the runs. A slot without a run has
    zero rows and columns.
    """

    def __init__(self, pool: np.ndarray, theta: np.ndarray, n: int) -> None:
        self.pool, self.theta = pool, theta
        self.runs = np.zeros((n, pool.shape[1]))
        self.inverse = np.zeros((n, n))
        self.weights = np.zeros((len(pool), n))
        self.variance = np.ones(len(pool))

    def fill(self, runs: np.ndarray) -> None:
        """Put ``runs`` in the slots, all at once: the same state as putting them in one by one, in less time."""
        cross = _gaussian_correlation(self.pool, runs, self.theta)
        self.runs = runs.copy()
        self.inverse = np.linalg.inv(
            _gaussian_correlation(runs, runs, self.theta) + _ENTROPY_JITTER * np.eye(len(runs))
        )
        self.weights = cross @ self.inverse
        self.variance = 1.0 - np.einsum("ij,ij->i", self.weights, cross)

    def variance_without(self, slot: int) -> np.ndarray:
        """Return each sample point's variance given the runs but the one in ``slot``."""
        return self.variance + self.weights[:, slot] ** 2 / self.inverse[slot, slot]

    def take_out(self, slot: int) -> None:
        """Empty ``slot``."""
        row = self.inverse[slot] / self.inverse[slot, slot]
        self.variance = self.variance_without(slot)
        self.weights = _add_outer(self.weights, -self.weights[:, slot], row)
        self.inverse -= np.outer(self.inverse[slot], row)

    def put_in(self, slot: int, point: np.ndarray) -> None:
        """Put the run ``point`` in the empty ``slot``."""
        to_runs = _gaussian_correlation(self.runs, point[None, :], self.theta).ravel()
        solved = self.inverse @ to_runs
        own = 1.0 + _ENTROPY_JITTER - to_runs @ solved  # the point's variance given the runs
        to_sample = _gaussian_correlation(self.pool, point[None, :], self.theta).ravel() - self.weights @ to_runs
        direction = -solved
        direction[slot] = 1.0
        self.variance -= to_sample**2 / own
        self.weights = _add_outer(self.weights, to_sample, direction / own)
        self.inverse += np.outer(direction, direction / own)
        self.runs[slot] = point


def _entropy_log_det(runs: np.ndarray, theta: np.ndarray) -> float:
    """Return the log determinant the search compares: that of the runs' correlation matrix, with the jitter."""
    correlation = _gaussian_correlation(runs, runs, theta) + _ENTROPY_JITTER * np.eye(len(runs))
    return float(np.linalg.slogdet(correlation)[1])


def _entropy_search(runs: np.ndarray, theta: np.ndarray, region: DesignRegion) -> np.ndarray:
    """Return ``runs`` moved within the region by a continuous search, when that raises the determinant.

    The log determinant is near 0 for weakly correlated runs, where the search's stopping
    rules, relative to a value of 1, would stop it at once: it is divided by its size at
    the start.
    """
    keywords = _search_keywords(region, runs)
    if keywords is None:
        return runs
    args = (*runs.shape, theta, max(-_entropy_log_det(runs, theta), 1e-30))
    tolerances = {"ftol": 1e-13, "gtol": 1e-9} if keywords["method"] == "L-BFGS-B" else {"ftol": 1e-13}
    refined = _minimize_within(region, _entropy_and_gradient, runs, args, keywords, tolerances)
    return refined if _entropy_log_det(refined, theta) > _entropy_log_det(runs, theta) else runs


def _entropy_exchanges(runs: np.ndarray, pool: np.ndarray, theta: np.ndarray, region: DesignRegion) -> np.ndarray:
    """Return the runs reached from ``runs`` by exchanges with the sample ``pool``, and continuous searches.

    A run is replaced by the sample point of largest variance given the other runs, when
    that is larger than the run's own. After a pass over the runs, a continuous search
    within the region moves them off the sample's points. The passes stop when one
    replaces no run.

    "Larger" is by more than a billionth of the run's variance or of what the other runs
    explain of it, whichever is smaller: strongly correlated runs have variances near 0
    and weakly correlated ones near 1, and the gain to detect is small beside either.
    """
    for _ in range(_EXCHANGE_PASSES):
        state = _RunsInASample(pool, theta, len(runs))  # rebuilt each pass, so rounding does not build up
        state.fill(runs)
        replaced = False
        for slot in range(len(runs)):
            without = state.variance_without(slot)
            candidate = int(np.argmax(without))
            own = 1.0 / state.inverse[slot, slot] - _ENTROPY_JITTER  # the run's variance given the others
            if without[candidate] > own + 1e-9 * min(own, 1.0 - own) + 1e-14:
                state.take_out(slot)
                state.put_in(slot, pool[candidate])
                replaced = True
        runs = state.runs if _searched_once(region) else _entropy_search(state.runs, theta, region)
        if not replaced:
            break
    return runs


def _refuse_unrankable(
    runs: np.ndarray,
    theta: np.ndarray,
    method: str = "maximum_entropy",
    least_eigenvalue: float = _ENTROPY_LEAST_EIGENVALUE,
) -> None:
    """Raise when the criterion of ``method`` cannot rank designs like ``runs`` at this ``theta``.

    Raises
    ------
    ValueError
        When the least eigenvalue of the runs' correlation matrix is under
        ``least_eigenvalue`` (``theta`` too small for this many runs), and when no two runs
        are correlated (``theta`` too large).
    """
    n = len(runs)
    correlation = _gaussian_correlation(runs, runs, theta)
    least = float(np.linalg.eigvalsh(correlation)[0])
    if least < least_eigenvalue:
        raise ValueError(
            f"With this theta the {n} runs are too strongly correlated for {method!r}: the least eigenvalue of "
            f"their correlation matrix is {least:.1e}, and under {least_eigenvalue:.0e} rounding leaves the "
            "criterion too few correct digits to rank designs. Give a larger theta (4 times as large halves the "
            "distance over which two runs are correlated), or ask for fewer runs."
        )
    largest = float((correlation - np.eye(n)).max())
    if largest < _ENTROPY_LEAST_CORRELATION:
        raise ValueError(
            f"With this theta no two of the {n} runs are correlated for {method!r}: the largest correlation is "
            f"{largest:.1e}, so the criterion cannot tell apart the designs that keep the runs apart. Give a "
            "smaller theta or ask for more runs, or use 'maximin', which needs no theta."
        )


def _maximum_entropy(region: DesignRegion, n: int, rng: np.random.Generator, theta: np.ndarray) -> np.ndarray:
    """``n`` runs whose Gaussian correlation matrix has the largest determinant found.

    The sample is that of the ``"maximin"`` design: uniform points and the region's
    boundary points. The first start is a greedy build, each run the sample point of
    largest variance given the runs so far; the others are sets of random sample points,
    fewer for a large design. Each start is improved by :func:`_entropy_exchanges`, and
    the best is returned; in a region with limits or a mixture the continuous search is
    made once, on the best start (:func:`_searched_once`).

    Raises
    ------
    ValueError
        When the determinant cannot rank designs at this ``theta``
        (:func:`_refuse_unrankable`).
    """
    pool = region.sample(max(4000, 100 * n), rng)
    with contextlib.suppress(ValueError):  # a box too large for a boundary grid: the uniform sample alone
        pool = np.vstack([pool, region.support_points()])

    greedy = _RunsInASample(pool, theta, n)
    greedy.put_in(0, pool[rng.integers(len(pool))])
    for slot in range(1, n):
        greedy.put_in(slot, pool[int(np.argmax(greedy.variance))])
    n_random = int(np.clip(_ENTROPY_START_WORK // (len(pool) * n * n), 1, _ENTROPY_MOST_STARTS))
    starts = [greedy.runs, *(pool[rng.choice(len(pool), size=n, replace=False)] for _ in range(n_random))]
    # One BLAS thread: its pool and the optimiser's contend on these small matrices, and the search
    # was 12 times slower with them at 120 runs in 12 factors. The design is the same either way.
    with one_blas_thread():
        best = max(
            (_entropy_exchanges(runs, pool, theta, region) for runs in starts),
            key=lambda runs: _entropy_log_det(runs, theta),
        )
        best = _entropy_search(best, theta, region) if _searched_once(region) else best
    _refuse_unrankable(best, theta)
    return best


# ---------------------------------------------------------------------------
# Designs of least integrated mean squared prediction error
# ---------------------------------------------------------------------------

#: With a smaller eigenvalue of the runs' correlation matrix, rounding leaves the criterion under 6 correct digits.
_IMSE_LEAST_EIGENVALUE = 1e-5
#: Searches, each from a Latin hypercube: as many as this much work (runs squared times factors) allows.
_IMSE_START_WORK = 400_000
_IMSE_MOST_STARTS = 8
#: Steps of one search. Runs that tell little about the box (many factors, a large theta) gain a millionth a step.
_IMSE_MOST_ITERATIONS = 500


def _average_correlation(at: np.ndarray, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the average over ``t`` in ``[-1, 1]`` of ``exp(-theta (t - at)^2)``, and its derivative in ``at``."""
    root = np.sqrt(theta)
    value = np.sqrt(np.pi) / (4.0 * root) * (erf(root * (1.0 - at)) + erf(root * (1.0 + at)))
    slope = 0.5 * (np.exp(-theta * (1.0 + at) ** 2) - np.exp(-theta * (1.0 - at) ** 2))
    return value, slope


def _imse_and_gradient(flat: np.ndarray, n: int, k: int, theta: np.ndarray) -> tuple[float, np.ndarray]:
    r"""Return the integrated mean squared prediction error of the runs ``flat`` over the coded box, and its gradient.

    With :math:`r(x)` the correlations of the response at :math:`x` with those at the
    runs, the prediction's error variance, as a fraction of the process variance, is

    .. math:: 1 - r^T R^{-1} r + (1 - 1^T R^{-1} r)^2 / (1^T R^{-1} 1).

    Its average over the box needs only :math:`m = E[r]` and :math:`M = E[r r^T]`, each a
    product over the factors of a one-factor integral that has a closed form:

    .. math:: 1 - \operatorname{tr}(R^{-1} M) + (1 - 2 \cdot 1^T R^{-1} m + 1^T R^{-1} M R^{-1} 1) / (1^T R^{-1} 1).
    """
    x = flat.reshape(n, k)
    difference = x[:, None, :] - x[None, :, :]
    correlation = _gaussian_correlation(x, x, theta) + _ENTROPY_JITTER * np.eye(n)
    mean, second = np.ones(n), np.ones((n, n))
    log_slope_mean, log_slope_second = np.empty((n, k)), np.empty((n, n, k))
    for f in range(k):
        value, slope = _average_correlation(x[:, f], theta[f])
        mean *= value
        log_slope_mean[:, f] = slope / value
        # exp(-theta (t - a)^2) exp(-theta (t - b)^2) = exp(-theta (a - b)^2 / 2) exp(-2 theta (t - (a + b) / 2)^2)
        value, slope = _average_correlation((x[:, None, f] + x[None, :, f]) / 2.0, 2.0 * theta[f])
        second *= np.exp(-theta[f] * difference[:, :, f] ** 2 / 2.0) * value
        log_slope_second[:, :, f] = -theta[f] * difference[:, :, f] + 0.5 * slope / value

    inverse = np.linalg.inv(correlation)
    row_sums = inverse.sum(axis=1)
    total = row_sums.sum()
    inverse_second = inverse @ second
    mean_term = 1.0 - 2.0 * row_sums @ mean + row_sums @ second @ row_sums
    value = 1.0 - np.trace(inverse_second) + mean_term / total

    by_correlation = (
        inverse_second @ inverse
        + 2.0 * np.outer(row_sums, inverse @ mean - inverse_second @ row_sums) / total
        + mean_term * np.outer(row_sums, row_sums) / total**2
    )
    by_second = -inverse + np.outer(row_sums, row_sums) / total
    gradient = np.empty((n, k))
    for f in range(k):
        slope_correlation = -2.0 * theta[f] * difference[:, :, f] * correlation
        gradient[:, f] = (
            ((by_correlation + by_correlation.T) * slope_correlation).sum(axis=1)
            + (2.0 * by_second * second * log_slope_second[:, :, f]).sum(axis=1)
            - 2.0 * row_sums / total * mean * log_slope_mean[:, f]
        )
    return float(value), gradient.ravel()


def integrated_mse(points: np.ndarray, theta: float | Sequence[float] | np.ndarray = 1.0) -> float:
    r"""Return the integrated mean squared prediction error over the coded box, which an ``"imse"`` design makes small.

    A Gaussian-process model with a constant unknown mean and correlation
    :math:`\exp(-\sum_k \theta_k (x_{ik} - x_{jk})^2)` between the responses at two points
    predicts the response at a point :math:`x` from the runs with error variance
    :math:`\sigma^2 [1 - r^T R^{-1} r + (1 - 1^T R^{-1} r)^2 / (1^T R^{-1} 1)]`, where
    :math:`R` holds the correlations between the runs and :math:`r` those between
    :math:`x` and the runs (Sacks, Welch, Mitchell and Wynn 1989). The value returned is
    the average of the bracket over the box :math:`[-1, 1]^k`: the average squared error of
    prediction as a fraction of the process variance. It is the square of the
    ``std_error`` that :meth:`GaussianProcessFit.predict
    <process_improve.experiments.gaussian_process.GaussianProcessFit.predict>` reports,
    averaged over the box and divided by ``sigma2``. The integral is exact: each factor's
    part has a closed form in the error function.

    The value is 0 when the runs predict every point exactly, and ``1 + 1 / n`` for ``n``
    runs that tell nothing about the rest of the box: 1 for the process, and ``1 / n`` for
    its mean, known only from the runs.

    Parameters
    ----------
    points : numpy.ndarray
        The design in coded units, one row per run. A run made twice counts once: without
        noise the second tells nothing more.
    theta : float or sequence of float
        The correlation parameter of each column, in coded units; one value serves every
        column.

    Returns
    -------
    float
        The integrated mean squared error, as a fraction of the process variance.

    Raises
    ------
    ValueError
        For a ``theta`` that is not positive and finite, or not one value per column, and
        for runs so strongly correlated that rounding leaves the value too few correct
        digits.
    """
    points = np.unique(np.asarray(points, dtype=float), axis=0)
    theta = np.broadcast_to(np.asarray(theta, dtype=float), (points.shape[1],))
    if not (np.isfinite(theta).all() and (theta > 0).all()):
        raise ValueError(f"theta must be positive and finite; got {theta.tolist()}.")
    least = float(np.linalg.eigvalsh(_gaussian_correlation(points, points, theta))[0])
    if least < _IMSE_LEAST_EIGENVALUE:
        raise ValueError(
            f"The runs are too strongly correlated at this theta to compute the integrated error: the least "
            f"eigenvalue of their correlation matrix is {least:.1e}, and under {_IMSE_LEAST_EIGENVALUE:.0e} rounding "
            "leaves the value too few correct digits. Give a larger theta, or fewer runs."
        )
    return _imse_and_gradient(points.ravel(), len(points), points.shape[1], theta)[0]


def _imse_search(runs: np.ndarray, theta: np.ndarray, tolerance: float) -> np.ndarray:
    """Return ``runs`` moved within the coded box by a bounded continuous search that lowers the integrated error.

    The search works on what the runs take off ``1 + 1 / n``, the error of runs that tell
    nothing about the box, as a fraction of what the starting runs take off: its stopping
    rules are relative to a value of 1.
    """
    n, k = runs.shape
    ceiling = 1.0 + 1.0 / n
    scale = max(ceiling - _imse_and_gradient(runs.ravel(), n, k, theta)[0], 1e-30)

    def scaled(flat: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = _imse_and_gradient(flat, n, k, theta)
        return (value - ceiling) / scale, gradient / scale

    result = minimize(
        scaled,
        runs.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-1.0, 1.0)] * runs.size,
        options={"ftol": tolerance, "gtol": 1e-9, "maxiter": _IMSE_MOST_ITERATIONS},
    )
    return np.clip(result.x.reshape(n, k), -1.0, 1.0)


def _least_imse(n: int, k: int, rng: np.random.Generator, theta: np.ndarray) -> np.ndarray:
    """``n`` runs in the coded box of ``k`` factors with the least integrated mean squared error found.

    A bounded continuous search from each of several Latin hypercubes, fewer for a large
    design, the criterion having many local optima; the best is searched again to a
    tighter tolerance. A start that ends at runs too strongly correlated for the criterion
    to be computed is set aside while another start does not.

    Raises
    ------
    ValueError
        When the criterion cannot rank designs at this ``theta``
        (:func:`_refuse_unrankable`).
    """

    def least_eigenvalue(runs: np.ndarray) -> float:
        return float(np.linalg.eigvalsh(_gaussian_correlation(runs, runs, theta))[0])

    n_starts = int(np.clip(_IMSE_START_WORK // (n * n * k), 1, _IMSE_MOST_STARTS))
    starts = [2.0 * qmc.LatinHypercube(d=k, rng=rng).random(n) - 1.0 for _ in range(n_starts)]
    # One thread: these matrices are small, and numpy's threads and the search's get in each other's way
    # (5 times slower for 120 runs in 12 factors).
    with one_blas_thread():
        found = [_imse_search(start, theta, 1e-9) for start in starts]
        computable = [runs for runs in found if least_eigenvalue(runs) >= _IMSE_LEAST_EIGENVALUE] or found
        best = min(computable, key=lambda runs: _imse_and_gradient(runs.ravel(), n, k, theta)[0])
        best = _imse_search(best, theta, 1e-13)
    _refuse_unrankable(best, theta, "imse", _IMSE_LEAST_EIGENVALUE)
    return best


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


def _swap_lowers_maxpro(design: np.ndarray, column: int, pair: np.ndarray) -> bool:
    """Return whether swapping the two runs ``pair``'s values of ``column`` lowers the MaxPro sum of ``design``.

    The pair's own term and the terms between other runs do not change, so the terms of the two runs with the
    others decide it, scaled by the largest of them so that none overflows. Each run's terms are summed first:
    in one factor a swap only reorders the runs, and the two sums are then the same numbers added in another
    order, which rounding must not take as a gain.
    """
    others = np.ones(len(design), dtype=bool)
    others[pair] = False
    if not others.any():  # two runs: a swap changes only the sign of their difference
        return False
    runs = design[pair]
    swapped = runs.copy()
    swapped[:, column] = runs[::-1, column]
    terms = _log_pair_terms(np.stack([runs, swapped])[:, :, None, :] - design[others], None)
    (first, second), (first_swapped, second_swapped) = np.exp(terms - terms.max()).sum(axis=2)
    return bool(first_swapped + second_swapped < first + second)


def _log_maxpro_and_gradient(
    flat: np.ndarray, n: int, k: int, fixed: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    """``log`` of the sum in the MaxPro criterion and its gradient, for a continuous search on a box.

    ``flat`` holds the ``n`` runs being placed. Runs ``fixed`` count in the sum through
    their pairs with those ``n`` runs, and have no gradient.

    shortcut: where two runs are within 1e-6 of each other in a factor, the sum is held at a floor and is flat in that
    difference, but the gradient returned there is that of a difference of +1e-6, whichever run is the higher. The
    search's first steps put runs on one face of the box, so a slope of 0 there, which is the function's own, changes
    the designs a seed returns, most in the fifth decimal and a few by 0.04 or more in coded units; upgrade when a
    release may change them.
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
    # Each run's sum, in np.add.at's order over both ends of the pairs so that it is the same to the last bit; bincount
    # does it in half the time (np.add.at took 40% of a search at 500 runs).
    ends, signed = np.concatenate([i, j]), np.concatenate([pair_grad, -pair_grad])
    grad = np.stack([np.bincount(ends, column, len(x)) for column in signed.T], axis=1).astype(float)  # int if no pair
    return float(total), grad[n_fixed:].ravel()


def _maxpro_box(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """MaxPro design on the unit cube: best Latin hypercube, in-column swaps, then a bounded continuous search."""
    starts = [qmc.LatinHypercube(d=k, rng=rng).random(n) for _ in range(_LHS_STARTS)]
    design = min(starts, key=maxpro_criterion)
    # A swap changes only the pairs of the two runs with the others, so comparing those decides it: the sum over every
    # pair at each swap made the search cubic in the runs (over 2 minutes at 500 runs).
    for _ in range(50 * n * k):
        column, pair = int(rng.integers(k)), rng.choice(n, 2, replace=False)
        if _swap_lowers_maxpro(design, column, pair):
            design[pair, column] = design[pair[::-1], column]
    current = maxpro_criterion(design)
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
    """MaxPro design from a uniform sample of a constrained or mixture region: greedy build, exchange, then a search."""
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
    refined = _minimize_within(region, _log_maxpro_and_gradient, pool[rows], (n, pool.shape[1], pool[:0]))
    return refined if maxpro_criterion(refined) < current else pool[rows]


#: The MaxPro search beside fixed runs starts from the greedy build and from this many random sets of runs.
_MAXPRO_RANDOM_STARTS = 9


def _maxpro_beside(region: DesignRegion, n: int, rng: np.random.Generator, fixed: np.ndarray) -> np.ndarray:
    """``n`` MaxPro runs beside the runs ``fixed``: exchanges over a sample of the region, then a search.

    The first start is a greedy build, each run the pool point with the smallest sum of
    ``1 / prod (difference squared)`` against the runs so far; the others are random pool
    points. From each start an exchange replaces a run by the pool point that lowers the
    criterion most, every pool point being scored, until no replacement lowers it. A
    continuous search within the region (:func:`_search_keywords`) then moves the new runs
    off the pool's points. The best of the starts is returned: one start alone can stop well short of it,
    as the greedy build's first run is the center beside a factorial.
    """
    pool = region.sample(max(2000, 50 * n), rng)

    def log_terms(points: np.ndarray) -> np.ndarray:
        """Return, for each pool point and each of ``points``, the log of their pair's term in the sum."""
        return -np.log(np.maximum((pool[:, None, :] - points[None, :, :]) ** 2, _MAXPRO_FLOOR)).sum(axis=2)

    def log_sum(new: np.ndarray) -> float:
        """Return the log of the criterion's sum for the runs ``new`` beside the fixed runs (lower is better)."""
        return _log_maxpro_sum(np.vstack([fixed, new]), len(fixed))

    def exchanged(rows: np.ndarray) -> np.ndarray:
        """Return the runs reached from the pool rows ``rows`` by exchanges, then a continuous search."""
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
        refined = _minimize_within(region, _log_maxpro_and_gradient, new, (n, k, fixed))
        return refined if log_sum(refined) < log_sum(new) else new

    terms = log_terms(fixed)
    greedy: list[int] = []
    for _ in range(n):
        greedy.append(int(np.argmin(logsumexp(terms, axis=1))))
        terms = np.hstack([terms, log_terms(pool[[greedy[-1]]])])
    starts = [np.array(greedy), *rng.integers(len(pool), size=(_MAXPRO_RANDOM_STARTS, n))]
    return min((exchanged(rows) for rows in starts), key=log_sum)


#: Clustered MaxPro cuts up a uniform sample of the region of this many points: the least and the most.
_CLUSTERED_SAMPLE = (2000, 5000)
#: The most runs clustered MaxPro places: a cluster then holds 5 sample points on average.
_CLUSTERED_MAX_RUNS = _CLUSTERED_SAMPLE[1] // 5
#: Sample points times runs that the random sets of clustered MaxPro may cost in all, which sets their number.
_CLUSTERED_START_WORK = 2_000_000
#: The most random sets clustered MaxPro starts from.
_CLUSTERED_MOST_STARTS = 40


def _clustered_maxpro(region: DesignRegion, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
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
    least, most = _CLUSTERED_SAMPLE
    if n > _CLUSTERED_MAX_RUNS:
        raise ValueError(
            f"'clustered_maxpro' places {_CLUSTERED_MAX_RUNS} runs at most, each from its own cluster of a sample "
            f"of {most} points; got {n}. 'sobol' and 'halton' place any number."
        )
    # shortcut: Ward's method takes memory with the square of the sample's size, so the sample is capped; cluster
    # by a method that scales (k-means on the same sum of squares) if more than _CLUSTERED_MAX_RUNS runs are wanted.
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
    n_random = int(np.clip(_CLUSTERED_START_WORK // (len(pool) * n), 1, _CLUSTERED_MOST_STARTS))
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
_FROM_A_SAMPLE = {"maximin": _maximin_in_region, "audze_eglais": _audze_eglais}


def _own_criterion(
    method: str, points: np.ndarray, n_levels: np.ndarray | None, theta: np.ndarray | None
) -> dict[str, float]:
    """Return the value of the criterion ``method`` searches on, for the design's metadata; none for most methods."""
    if method in ("maxpro", "clustered_maxpro"):
        return {"maxpro_criterion": maxpro_criterion(points, n_levels=n_levels)}
    if method == "audze_eglais":
        return {"potential_energy": potential_energy(points)}
    if theta is None:
        return {}
    if method == "imse":
        return {"integrated_mse": integrated_mse(points, theta)}
    return {"log_det_correlation": log_det_correlation(points, theta)}


def _column_scale(factors: list[Factor]) -> np.ndarray:
    """Return the size, in each factor's own units, of one unit of its column: half the range, or 1 for a component."""
    return np.array(
        [1.0 if f.type == FactorType.mixture else (float(f.high) - float(f.low)) / 2.0 for f in factors]  # type: ignore[arg-type]
    )


def _theta_of_points(factors: list[Factor], theta: Mapping[str, float] | None, method: str) -> np.ndarray | None:
    """Return ``theta`` per column of the design's points, from ``theta`` per factor in the factor's own units.

    A box factor's column is coded, ``(setting - middle) / half-range``, so its ``theta`` is
    multiplied by the half-range squared; a mixture component's column holds proportions
    as given.

    Without ``theta``, ``"maximum_entropy"`` gives each of the ``k`` factors
    ``4 / (k range^2)``, which is ``1 / k`` in coded units: the same correlation between two
    runs half a range apart in every factor, whatever the number of factors. A fixed value
    per factor would leave no two runs correlated in many factors, where the determinant
    cannot rank designs. ``"imse"`` gives each factor ``4 / range^2``, which is 1 in coded
    units, whatever the number of factors: with a value that shrinks as ``1 / k`` its design
    of ``10 k`` runs gathers at the center of the box from 10 factors on.

    Raises
    ------
    ValueError
        For ``theta`` with a method not in :data:`WITH_THETA`, for names that are not the
        factors', and for a value that is not positive and finite.
    TypeError
        For a ``theta`` that is not a mapping.
    """
    if method not in WITH_THETA:
        if theta is not None:
            raise ValueError(
                f"theta is the correlation parameter of 'maximum_entropy' and 'imse'; {method!r} has no "
                "correlation to set."
            )
        return None
    scale = _column_scale(factors)
    if theta is None:
        widths = np.array([float(f.high) - float(f.low) for f in factors])  # type: ignore[arg-type]
        return 4.0 / ((1 if method == "imse" else len(factors)) * widths**2) * scale**2
    if isinstance(theta, (int, float, str)) or not hasattr(theta, "keys"):
        raise TypeError(
            "theta must give one value per factor by name, as {'T': 0.002, 'P': 1.5}, each in 1 / (that factor's "
            f"units squared); got {type(theta).__name__}."
        )
    names = [f.name for f in factors]
    if set(theta) != set(names):
        raise ValueError(f"theta must name every factor once: the factors are {names}, and theta names {list(theta)}.")
    values = np.array([float(theta[name]) for name in names])
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError(f"Every theta must be positive and finite; got {dict(theta)}.")
    return values * scale**2


def _points_of(
    method: str, region: DesignRegion, n: int, rng: np.random.Generator, theta: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the ``n`` runs ``method`` places in ``region``, and the level counts of any categorical factors."""
    k = len(region.names)
    if method in LATIN_HYPERCUBES:
        return 2.0 * _unit_cube_design(method, n, k, rng) - 1.0, None
    if method in _FROM_A_SAMPLE:
        return _FROM_A_SAMPLE[method](region, n, rng), None
    if theta is not None:  # the methods of WITH_THETA
        return (_least_imse(n, k, rng, theta) if method == "imse" else _maximum_entropy(region, n, rng, theta)), None
    if method == "maxpro":
        on_box = _on_plain_box(region)
        return (2.0 * _maxpro_box(n, k, rng) - 1.0 if on_box else _maxpro_in_region(region, n, rng)), None
    if method == "clustered_maxpro":
        return _clustered_maxpro(region, n, rng)
    return _sequence_in_region(region, n, method, rng), None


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
            "'clustered_maxpro' places categorical factors beside continuous ones."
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
    theta: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate a space-filling design.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors, or mixture components. ``"clustered_maxpro"`` also takes
        categorical factors beside continuous ones; the other methods refuse them, as
        distance between levels has no meaning.
    n_runs : int or None
        Number of runs. ``None`` uses ``10 * k``, the usual starting size for fitting a
        Gaussian-process surrogate (Loeppky, Sacks and Welch 2009).
        ``"clustered_maxpro"`` places 1000 runs at most.
    method : str
        One of :data:`SPACE_FILLING_METHODS`; see the module docstring.
    constraints : list[Constraint] or None
        Inequalities in actual units (proportions for a mixture). Only the
        ``"sobol"``, ``"halton"``, ``"maximin"``, ``"audze_eglais"``,
        ``"maximum_entropy"``, ``"maxpro"`` and ``"clustered_maxpro"`` methods accept
        them. With categorical factors a constraint may name their levels, as in
        ``"not (catalyst == 'B' and T > 180)"``.
    random_state : int, numpy.random.Generator or None
        Seed for the scrambling, the sampling and the swaps.
    theta : mapping of str to float, or None
        For ``"maximum_entropy"`` and ``"imse"``: the correlation parameter of each factor, by
        name, in 1 / (the factor's units squared). Two runs that differ by ``d`` in that factor
        alone have responses with correlation ``exp(-theta * d^2)``, so a larger ``theta``
        says the response changes over a shorter distance. They are the values
        :func:`~process_improve.experiments.gaussian_process.fit_gaussian_process`
        estimates: ``dict(zip(fit.inputs, fit.theta))`` makes the design for a surrogate
        fitted to earlier runs. ``None`` uses, for ``"maximum_entropy"``, ``4 / (k range^2)``
        for each of the ``k`` factors: a correlation of ``exp(-1) = 0.37`` between two runs
        half a range apart in every factor. For ``"imse"`` it uses ``4 / range^2``: that
        correlation between two runs half a range apart in one factor.

    Returns
    -------
    tuple[np.ndarray, dict]
        Coded points (proportions for a mixture) and metadata: the smallest and the
        mean nearest-neighbor distance between runs, and on the plain box
        ``centered_l2_discrepancy``, Hickernell's *squared* centered L2 discrepancy
        ``CD^2`` of the points mapped to ``[0, 1]^k`` (lower is more uniform), as
        :func:`scipy.stats.qmc.discrepancy` computes it. ``"maxpro"`` and
        ``"clustered_maxpro"`` add ``maxpro_criterion``, and ``"audze_eglais"``
        adds ``potential_energy``. ``"maximum_entropy"`` adds ``log_det_correlation``
        (:func:`log_det_correlation`), ``"imse"`` adds ``integrated_mse``
        (:func:`integrated_mse`), and both add ``theta``, the values used, by factor. A
        categorical factor's column holds its level codes
        (:func:`~process_improve.experiments.designs_utils.categorical_codes`); the
        distances are then over the continuous factors only, and there is no discrepancy.

    Raises
    ------
    ValueError
        For an unknown method, a categorical factor (but for
        ``"clustered_maxpro"``, which refuses categorical factors alone and more
        than 1000 runs), fewer than 2 runs or a fractional run count, a box-only method
        asked for a constrained or mixture region or a factor with a ``min_when_used``, or a
        ``"sobol"`` / ``"halton"`` request in a region too thin to fill from the first ``2**22`` points of the
        sequence. For ``theta`` with a method not in :data:`WITH_THETA`, with names that are
        not the factors' or a value that is not positive, and for a ``theta`` at which the
        runs are too strongly correlated for the method's criterion to be computed, or no
        two runs are correlated.
    TypeError
        For a ``theta`` that is not a mapping.

    Notes
    -----
    On the plain box ``"maximin"`` pushes the runs to the faces and corners, as the
    maximin criterion does: in 8 or more factors most runs sit on the 3-level grid
    ``{-1, 0, 1}``, so many runs coincide when projected onto a few factors. When the
    projections matter (a surrogate in which only some factors are active), use
    ``"maximin_lhs"``, whose runs take ``n`` distinct values in every factor.
    """
    if method not in SPACE_FILLING_METHODS:
        raise ValueError(f"Unknown space-filling method {method!r}; choose from {', '.join(SPACE_FILLING_METHODS)}.")
    _refuse_unfillable(factors, method)
    theta_of_points = _theta_of_points(factors, theta, method)
    rng = check_random_state(random_state)
    region = DesignRegion(factors, constraints)
    on_box = region.kind == "box" and not region.is_constrained and len(region.names) == len(factors)
    if method in BOX_ONLY and not (on_box and _on_plain_box(region)):
        raise ValueError(
            f"{method!r} works on the plain factor box only; for a constrained or mixture region, or a factor "
            f"with a min_when_used, use one of {', '.join(repr(name) for name in ANY_REGION)}."
        )
    n = _run_count(n_runs, 10 * len(factors))
    points, n_levels = _points_of(method, region, n, rng, theta_of_points)

    settings = points if n_levels is None else points[:, n_levels == 0]
    distances = cdist(settings, settings) + np.diag(np.full(n, np.inf))
    meta: dict = {
        "method": method,
        "min_distance": float(distances.min()),
        "mean_nearest_neighbour_distance": float(distances.min(axis=1).mean()),
    }
    if on_box:
        meta["centered_l2_discrepancy"] = float(qmc.discrepancy((points + 1.0) / 2.0, method="CD"))
    meta.update(_own_criterion(method, points, n_levels, theta_of_points))
    if theta_of_points is not None:
        meta["theta"] = dict(zip(region.names, (theta_of_points / _column_scale(factors) ** 2).tolist(), strict=True))
    if constraints:
        meta["constraints"] = [c.expression for c in constraints]
        meta["constraints_enforced"] = True
    return points, meta
