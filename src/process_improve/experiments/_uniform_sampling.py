# (c) Kevin Dunn, 2010-2026. MIT License.

"""Uniform sampling of a region given by bounds and inequalities, however thin it is.

Kept free of other ``process_improve.experiments`` imports so that both the region
(:mod:`~process_improve.experiments.region`) and the design engines that need
uniform samples can use it without importing each other.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

_TOL = 1e-9
#: Draws rejection sampling may spend before handing over to hit-and-run.
_REJECTION_DRAWS = 2_000_000
#: Parallel hit-and-run chains, and the shrinkage attempts per step.
_CHAINS = 1000
_SHRINK_STEPS = 60
#: A unit direction along which a limit's left side changes by less than this fraction of its gradient's
#: length runs along the limit, which then does not cut the chord; so does one whose step in a
#: coordinate is below this for that coordinate's bounds.
_ALONG = 1e-12
#: Extra points on which a fitted affine form must reproduce a constraint, and the
#: largest dimension whose box corners are all checked as well.
_AFFINE_CHECKS = 1024
_CORNER_DIMENSIONS = 10

_Inequality = Callable[[np.ndarray], np.ndarray]


def _linear_row(a: np.ndarray, b: float) -> _Inequality:
    """Return ``g(x) = x @ a - b``, feasible where ``<= 0``."""
    return lambda x: np.atleast_2d(x) @ a - b


def _probe_points(low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points to fit an affine form on, and more points to check it on, spread through the box ``[low, high]``.

    The fit uses the center of the box, a step of a quarter of the range from it along
    each axis, and the first point of the unscrambled Halton sequence: ``k + 2`` points
    of which the first ``k + 1`` are affinely independent, so an affine form is always
    recovered exactly. (The first ``k + 2`` Halton points alone are not: in a base larger
    than ``k + 2`` the coordinates are ``i / p``, so from 6 factors several columns are
    proportional and every linear constraint failed the test.) The check adds the box
    corners (up to ``2**_CORNER_DIMENSIONS`` of them) and ``_AFFINE_CHECKS`` pseudo-random
    points from a fixed seed, so the probes reach every part of the box, its edges
    included. Nothing depends on the caller's random generator.

    Returns the fit points, the pseudo-random checks and the corners, in that order.
    """
    k = len(low)
    span = np.where(np.isfinite(high - low), high - low, 1.0)
    base = np.where(np.isfinite(low), low, 0.0)
    steps = np.vstack([np.full((1, k), 0.5), 0.5 + 0.25 * np.eye(k), qmc.Halton(d=k, scramble=False).random(2)[1:]])
    # Fixed sample: points that check a fitted affine form; any points do, and the check must not vary by call.
    randoms = np.random.default_rng(0).random((_AFFINE_CHECKS, k))
    corners = np.empty((0, k))
    if k <= _CORNER_DIMENSIONS:
        corners = np.array(list(itertools.product((0.0, 1.0), repeat=k))).reshape(2**k, k)  # one corner when k is 0
    return base + span * steps, base + span * randoms, base + span * corners


def _affine_form(
    g: _Inequality, low: np.ndarray, high: np.ndarray, offsets: np.ndarray | None = None
) -> tuple[np.ndarray, float] | None:
    """Return ``(a, b)`` with ``g(x) = a @ x - b`` for every ``x``, or ``None`` when ``g`` is not affine.

    The form is fitted on ``k + 2`` points and must then reproduce ``g`` on the box
    corners and on many more points spread through the box (see :func:`_probe_points`).
    This is a numerical test, not a proof: a piecewise-linear constraint whose kink lies
    in a sliver that no probe reaches would pass it. The corners catch the common case,
    a kink near a face of the box (``abs(a - 0.95) >= 0.01``). Misclassifying a
    constraint never yields an infeasible point, only a part of the region the
    hit-and-run chains do not visit.

    The fit may miss ``g`` by ``1e-9`` of the largest value ``g`` takes, or by the
    rounding of the terms ``g`` adds up, ``1e-13`` of their size, whichever is more: so
    the test does not depend on the units of ``g``. (The ``1e-9`` used to be added in the
    limit's own units, so a curved limit whose values stay below ``1e-9``, as on a factor
    whose range is ``1e-9`` of its units, passed for straight.) ``offsets`` says where the
    values behind each coordinate sit, as ``centre / half-range`` of a factor that ``g``
    reads in coded units, where its terms can be far larger than its values: ``t``
    near ``1.7e9`` with a range of an hour carries a rounding of ``5e-7``. None means
    the coordinates themselves.

    A constraint that cannot be evaluated somewhere in the box (``sqrt`` or ``log`` of
    a negative number, a division by zero) is not affine there: any probe value that is
    not finite, and any fitted coefficient that overflows, gives ``None``. (Before this
    was checked, an infinite value made the tolerance infinite and a NaN made the test
    false, so such a limit passed and its secant plane stood in for it.)
    """
    k = len(low)
    fit, randoms, corners = _probe_points(low, high)
    points = np.vstack([fit, randoms, corners])
    with np.errstate(all="ignore"):
        values = np.broadcast_to(np.asarray(g(points), dtype=float), (len(points),))
    if not np.all(np.isfinite(values)):
        return None
    design = np.column_stack([points, np.ones(len(points))])
    coef = np.linalg.lstsq(design[: len(fit)], values[: len(fit)], rcond=None)[0]
    shift = np.zeros(k) if offsets is None else np.asarray(offsets, dtype=float)
    with np.errstate(all="ignore"):
        error = float(np.max(np.abs(design @ coef - values)))
        # The terms in the values behind the coordinates: a @ (x + shift) and the constant left over.
        terms = float(np.max(np.abs((points + shift) * coef[:k]).sum(axis=1))) + abs(coef[k] - coef[:k] @ shift)
        tolerance = max(1e-9 * float(np.max(np.abs(values))), 1e-13 * terms)
    if not error <= tolerance:  # written so that a NaN fails the test too, as from a coefficient that overflowed
        return None
    return coef[:k], -float(coef[k])


def _compares_numbers_only(a: np.ndarray, b: float) -> bool:
    """Say whether the straight limit ``a @ x <= b`` compares numbers only: its gradient is below 1e-9 of ``b``.

    The gradient and the constant are in the limit's own units, so the test does not depend
    on them: ``X <= 0.5e-9`` on a range of ``1e-9`` is a limit, though its gradient is
    ``5e-10``. (Compared with ``1e-9`` itself, it was taken for one that holds everywhere.)
    """
    return math.hypot(*a) <= 1e-9 * abs(b)


def _spread(g: _Inequality, low: np.ndarray, high: np.ndarray) -> float:
    """Return the largest finite ``|g|`` at the corners of the box and at its fit points, or 1 when that is 0.

    A curved limit's tolerance is ``_TOL`` times this, ``1e-9`` of the values it takes over
    the box, whatever its units; a straight limit's is a distance (see ``tolerances`` in
    :class:`UniformSampler`). The corners are left out above ``_CORNER_DIMENSIONS`` factors.
    """
    fit, _, corners = _probe_points(low, high)
    points = np.vstack([fit, corners])
    with np.errstate(all="ignore"):
        values = np.abs(np.broadcast_to(np.asarray(g(points), dtype=float), (len(points),)))
    largest = float(values[np.isfinite(values)].max(initial=0.0))
    return largest if largest > 0 else 1.0


def _symmetric_root(points: np.ndarray) -> np.ndarray:
    """Return the symmetric square root of the points' scatter about their mean: their spread, as a shape.

    From the singular values of the centred points: forming the covariance first would lose a
    thickness below ``1e-8`` of the length.
    """
    _, lengths, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    return (axes.T * lengths) @ axes


def _box_chord(x: np.ndarray, d: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row, the range of ``t`` for which ``x + t d`` stays inside the bounds ``[low, high]``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (low - x) / d, (high - x) / d
    moving = np.abs(d) > _ALONG
    return (
        np.where(moving, np.minimum(t1, t2), -np.inf).max(axis=1),
        np.where(moving, np.maximum(t1, t2), np.inf).min(axis=1),
    )


@dataclass
class UniformSampler:
    """Uniform sampling of a region, however small a part of its bounding set it is.

    Rejection from ``propose`` (uniform on a set that holds the region) is exact and
    fast while the region is a sizeable part of that set. When it is too thin, the
    points found so far, plus ``seeds()``, start parallel hit-and-run chains, whose
    cost does not depend on how thin the region is.

    Each hit-and-run step picks a random direction, drawn from the shape of the points
    known to lie in the region, and a uniform point on the chord through the current
    point. The steps take turns between two such shapes, so that a region that is thin,
    or flat (``A + B >= 0.3`` with ``A + B <= 0.3``), is covered as well: see
    :meth:`_direction_shapes`. The chord is cut exactly by the bounds and by every
    affine constraint (``a @ x <= b`` limits ``t`` in closed form); only non-linear
    constraints are handled by shrinking the interval after a miss, as in Neal's
    slice sampler, which keeps the uniform distribution invariant even on a
    non-convex region.

    Parameters
    ----------
    inequalities : list of callables
        ``g(x)`` of ``(m, k)`` points; a point is in the region where every ``g <= 0``.
    bounds : tuple[np.ndarray, np.ndarray]
        Per-column lower and upper limits that hold the region.
    propose : callable
        ``propose(m)`` returns ``m`` points uniform on a set holding the region.
    seeds : callable or None
        Returns known feasible points (a candidate grid, extreme vertices), used to
        start the chains when rejection finds none.
    on_simplex : bool
        The points are proportions summing to 1; directions keep that sum.
    tolerances : np.ndarray or None
        Per inequality, what the tolerance ``_TOL`` on its value is multiplied by, so a
        point passes here as it passes the caller's own test: the length of a straight
        limit's gradient makes the tolerance a distance, whatever the limit's units. None
        keeps ``_TOL`` in each limit's own units.
    gaps : list[tuple[int, float]] or None
        ``(column, minimum)`` for each coordinate that is left out or used at no less than a
        minimum: it sits at its lower bound, or between ``minimum`` and its upper bound,
        and nowhere between the two. See below for what "uniform" then means.
    allowed : callable or None
        ``allowed(x)`` of ``(m, k)`` points says which of them use a set of the coordinates
        with a gap that may be used together (a limit on how many are in use). A point it
        refuses is outside the region; a chain keeps its set, or changes it to one that is
        allowed.

    Notes
    -----
    A region with ``gaps`` is made of pieces of different dimensions, one for each set of
    the coordinates in use, and no single volume measures them all. The sampler draws from
    the measure under which a coordinate with a gap is left out as often as it is used,
    before the constraints are applied, and is uniform between its minimum and its upper
    bound when it is used. The constraints then condition that measure: a set of
    coordinates the constraints rule out is never drawn, and one they squeeze is drawn
    less often.

    Rejection draws from that measure directly. A chain alternates two moves that each
    keep it: a hit-and-run step over the coordinates in use, which stays on the piece,
    and a draw of one coordinate with a gap given all the others, which can leave the
    coordinate out or bring it back in. A region whose pieces are not joined by leaving
    out or bringing in one coordinate at a time (each of two ingredients excludes the
    other, and one of them is required) is covered through the points the chains start
    from, not by the moves.
    """

    inequalities: list[_Inequality]
    bounds: tuple[np.ndarray, np.ndarray]
    propose: Callable[[int], np.ndarray]
    seeds: Callable[[], np.ndarray] | None = None
    on_simplex: bool = False
    tolerances: np.ndarray | None = None
    gaps: list[tuple[int, float]] | None = None
    allowed: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self) -> None:
        """Split the constraints into affine rows ``a @ x <= b`` and the rest."""
        forms = [_affine_form(g, *self.bounds) for g in self.inequalities]
        rows = [f for f in forms if f is not None]
        k = len(self.bounds[0])
        self._a = np.array([a for a, _ in rows]).reshape(len(rows), k)
        self._b = np.array([b for _, b in rows])
        self._along = _ALONG * np.linalg.norm(self._a, axis=1)
        widen = np.ones(len(self.inequalities)) if self.tolerances is None else np.asarray(self.tolerances, dtype=float)
        self._reach = _TOL * widen.reshape(len(self.inequalities))
        self._nonlinear = [
            (g, reach) for g, f, reach in zip(self.inequalities, forms, self._reach, strict=True) if f is None
        ]
        self._gap_columns = np.array([j for j, _ in self.gaps or []], dtype=int)
        self._gap_minimums = np.array([minimum for _, minimum in self.gaps or []], dtype=float)

    def feasible(self, x: np.ndarray) -> np.ndarray:
        """Boolean per row: inside the bounds, on the simplex if one, out of every gap, and meeting every constraint."""
        low, high = self.bounds
        ok = np.all((x >= low - _TOL) & (x <= high + _TOL), axis=1)
        if self.on_simplex:
            ok &= np.abs(x.sum(axis=1) - 1.0) <= 1e-6
        for g, reach in zip(self.inequalities, self._reach, strict=True):
            ok &= np.asarray(g(x)) <= reach
        if len(self._gap_columns):
            mine = x[:, self._gap_columns]
            ok &= ~np.any((mine > low[self._gap_columns] + _TOL) & (mine < self._gap_minimums - _TOL), axis=1)
        if self.allowed is not None:
            ok &= self.allowed(x)
        return ok

    def _left_out(self, x: np.ndarray) -> np.ndarray:
        """Boolean ``(n, k)``: the coordinates with a gap that sit at their lower bound, so are left out."""
        out = np.zeros(x.shape, dtype=bool)
        out[:, self._gap_columns] = x[:, self._gap_columns] <= self.bounds[0][self._gap_columns] + _TOL
        return out

    def _settle(self, points: np.ndarray) -> np.ndarray:
        """Map points uniform on the bounds to the sampler's measure: each coordinate with a gap out half the time.

        The lower half of such a coordinate's range goes to its lower bound, and the upper
        half is stretched over the range from its minimum to its upper bound.
        """
        if not len(self._gap_columns):
            return points
        low, high = self.bounds[0][self._gap_columns], self.bounds[1][self._gap_columns]
        fraction = (points[:, self._gap_columns] - low) / (high - low)
        used = self._gap_minimums + (high - self._gap_minimums) * (2.0 * fraction - 1.0)
        points = points.copy()
        points[:, self._gap_columns] = np.where(fraction < 0.5, low, used)
        return points

    def draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Return ``n`` points, ``(n, k)``.

        From hit-and-run the points are dependent along each chain but uniform in
        distribution, which is what averages over the region need.

        Raises
        ------
        ValueError
            If no feasible point is found at all.
        """
        found, enough = self._rejection(n)
        if enough:
            return found[:n]
        points = self._known_points(found)
        x = self._starts(found, points, rng, min(_CHAINS, n))
        reaching, spread = self._direction_shapes(points)
        shapes = itertools.cycle([(reaching, []), (spread, self._piece_shapes(points))])
        for _ in range(20 * x.shape[1] + 100):  # burn-in, away from the seeds
            x = self._step(x, rng, *next(shapes))
        collected: list[np.ndarray] = []
        while sum(len(c) for c in collected) < n:
            for _ in range(x.shape[1]):  # thin by the dimension
                x = self._step(x, rng, *next(shapes))
            collected.append(x.copy())
        return np.vstack(collected)[:n]

    def _rejection(self, n: int) -> tuple[np.ndarray, bool]:
        """Draw by rejection until ``n`` points are kept, or until that is projected to exceed the draw budget."""
        batch = min(max(n, 10_000), _REJECTION_DRAWS)
        kept, drawn, accepted = [], 0, 0
        while accepted < n:
            points = self._settle(self.propose(batch))
            kept.append(points[self.feasible(points)])
            drawn, accepted = drawn + batch, accepted + len(kept[-1])
            if n * drawn / max(accepted, 1) > _REJECTION_DRAWS:  # projected total draws
                break
        return np.vstack(kept), accepted >= n

    def _known_points(self, found: np.ndarray) -> np.ndarray:
        """Return the rejection hits and the feasible ``seeds()``: every point known to lie in the region."""
        points = found
        if self.seeds is not None and (extra := np.atleast_2d(self.seeds())).size:
            points = np.vstack([points, extra[self.feasible(extra)]])
        if not len(points):
            raise ValueError("No point inside the region was found; the constraints may leave no feasible settings.")
        return points

    def _starts(self, found: np.ndarray, points: np.ndarray, rng: np.random.Generator, n_chains: int) -> np.ndarray:
        """Chain starts: rejection hits when there are any, else random convex combinations of the known points.

        Rejection hits are uniform on the region, and hit-and-run keeps the uniform
        distribution, so chains started from them are uniform at every step, however
        slowly they mix; on a region made of separate pieces the chains are then shared
        between the pieces in proportion to their size. Seeds sit on the boundary
        (vertices, edges), where most directions have a chord of length zero, so without
        hits a random weighting of all the known points is used: it lies inside a convex
        region, and where it does not (a non-convex region), the chain starts at one of
        the points instead.
        """
        if len(found):
            return found[rng.integers(len(found), size=n_chains)]
        mixed = rng.dirichlet(np.ones(len(points)), size=n_chains) @ points
        picked = points[rng.integers(len(points), size=n_chains)]
        return np.where(self.feasible(mixed)[:, None], mixed, picked)

    def _direction_shapes(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return two square roots of a covariance the step directions are drawn with, used in turn.

        Isotropic directions mix very slowly in a long, thin region, since almost every
        chord is short. Drawing them from the region's own shape (here, the covariance
        of the points known to lie in it) rounds the region, so most chords run along
        it. Any fixed direction distribution that gives ``d`` and ``-d`` the same weight
        leaves the uniform distribution invariant, and so does taking turns between two.

        The first shape adds a small isotropic part to the covariance, which keeps every
        direction possible: the known points may not span the region. Its steps cross a
        thin region, but hardly move along one thinner than about 3% of its length, and
        not at all in a flat one, where a direction that leaves the plane has a chord of
        length zero. (With this shape alone the chains stayed at their starts there, which
        are not uniform: on four components with ``A + B`` held at 0.3, the mean of
        ``A**2`` was 0.024 where the uniform distribution has 0.030.)

        The second shape is the known points' spread alone, so its directions are as thin
        as the region is, however thin, and lie in a flat region's plane. A flat region is
        covered as far as the known points span it; the region's extreme vertices do.

        The first square root is the Cholesky factor, and the second is the symmetric
        square root (:func:`_symmetric_root`). Both are unique, so the chains
        do not depend on the signs an eigensolver happens to return. (Eigenvectors' signs
        differed between native LAPACK and Pyodide, and averages over the samples differed
        in the third or fourth figure.) The chains still magnify differences in the last bit
        of the platforms' linear algebra: in 6 or more factors their points drift apart, by
        up to about 0.002 in coded units over thousands of steps, and averages over them
        agree to about 7 to 11 figures.
        """
        k = points.shape[1]
        cov = np.cov(points, rowvar=False).reshape(k, k) if len(points) > 1 else np.zeros((k, k))
        scale = float(np.trace(cov)) / k
        if not np.isfinite(scale) or scale <= 0:
            return np.eye(k), np.eye(k)
        return np.linalg.cholesky(cov + 1e-3 * scale * np.eye(k)), _symmetric_root(points)

    def _piece_shapes(self, points: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return, for each set of coordinates left out among the known points, that set and its points' spread.

        A region with ``gaps`` is made of pieces, and a piece can be flat where the region as
        a whole is not: with ``T + U + 0.1 W`` held at 1 and ``W`` left out, ``T + U`` is held
        at 1. A direction from the spread of all the known points, with its step in ``W`` set
        to 0, leaves that line. So a chain's second shape is the spread of the known points
        of the piece it is on. A piece without known points keeps the shape of them all.
        """
        if not len(self._gap_columns):
            return []
        out = self._left_out(points)
        patterns = np.unique(out, axis=0)
        return [(pattern, _symmetric_root(points[np.all(out == pattern, axis=1)])) for pattern in patterns]

    def _chord(self, x: np.ndarray, d: np.ndarray, low: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Range of ``t`` keeping ``x + t d`` inside the bounds and every affine constraint.

        ``low`` replaces the lower bounds, per chain: a coordinate in use stays at or above its minimum.
        ``d`` has length 1. A limit that ``d`` runs along (see ``_ALONG``) does not cut the chord: in a
        flat region the limits that make it flat have no slack, and the rounding of a direction in
        their plane would otherwise cut every chord to nothing.
        """
        t_lo, t_hi = _box_chord(x, d, self.bounds[0] if low is None else low, self.bounds[1])
        if len(self._b):
            rate = d @ self._a.T  # how fast each constraint's left side grows along d
            slack = np.maximum(self._b - x @ self._a.T, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                limit = slack / rate
            t_hi = np.minimum(t_hi, np.where(rate > self._along, limit, np.inf).min(axis=1))
            t_lo = np.maximum(t_lo, np.where(rate < -self._along, limit, -np.inf).max(axis=1))
        return np.minimum(t_lo, 0.0), np.maximum(t_hi, 0.0)

    def _step(
        self, x: np.ndarray, rng: np.random.Generator, shape: np.ndarray, pieces: list[tuple[np.ndarray, np.ndarray]]
    ) -> np.ndarray:
        """Move every chain once: a random direction, a uniform point on its chord, shrinking on a miss.

        Directions are Gaussian with covariance ``shape @ shape.T`` (see :meth:`_direction_shapes`),
        or with the shape in ``pieces`` for the set of coordinates the chain leaves out (see
        :meth:`_piece_shapes`). A step keeps that set, so a move and its reverse are as likely.
        """
        draws = rng.standard_normal(x.shape)
        d = draws @ shape.T
        if pieces:
            out = self._left_out(x)
            for pattern, mine in pieces:
                rows = np.all(out == pattern, axis=1)
                d[rows] = draws[rows] @ mine.T
        if self.on_simplex:
            d -= d.mean(axis=1, keepdims=True)  # stay on the plane where the proportions sum to 1
        low = self.bounds[0]
        if len(self._gap_columns):
            # A coordinate that is left out does not move here, and one in use stays at or above its minimum.
            d[self._left_out(x)] = 0.0
            low = np.tile(low, (len(x), 1))
            low[:, self._gap_columns] = self._gap_minimums
        length = np.linalg.norm(d, axis=1)
        d /= np.where(length > 0, length, 1.0)[:, None]
        t_lo, t_hi = self._chord(x, d, low)
        t_lo[length == 0], t_hi[length == 0] = 0.0, 0.0  # every coordinate left out: no direction to move in
        x = self._move(x, d, t_lo, t_hi, rng)
        return self._switch(x, rng) if len(self._gap_columns) else x

    def _move(
        self, x: np.ndarray, d: np.ndarray, t_lo: np.ndarray, t_hi: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Move each chain to a uniform point of its chord ``x + t d``, shrinking the chord after a miss."""
        pending = np.arange(len(x))
        for _ in range(_SHRINK_STEPS):
            t = rng.uniform(t_lo[pending], t_hi[pending])
            trial = x[pending] + t[:, None] * d[pending]
            ok = np.ones(len(trial), dtype=bool)
            for g, reach in self._nonlinear:
                ok &= np.asarray(g(trial)) <= reach
            x[pending[ok]] = trial[ok]
            t, pending = t[~ok], pending[~ok]
            t_lo[pending] = np.where(t < 0, t, t_lo[pending])  # shrink towards the current point (t = 0)
            t_hi[pending] = np.where(t >= 0, t, t_hi[pending])
            if not len(pending):
                break
        return x

    def _switch(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Redraw one coordinate with a gap in each chain, given the others: left out, or anywhere it may be used.

        Along the coordinate's axis the bounds and the affine constraints leave an
        interval. The coordinate may be left out when the interval reaches its lower
        bound, and may be used over the part of the interval at or above its minimum.
        Being left out weighs as much as the whole range from the minimum to the upper
        bound, so the two are as likely when nothing limits the coordinate. A draw that
        breaks a non-linear constraint, or leaves a set of coordinates in use that is not
        allowed, is not taken, which keeps the measure invariant.
        """
        rows = np.arange(len(x))
        pick = rng.integers(len(self._gap_columns), size=len(x))
        columns, minimums = self._gap_columns[pick], self._gap_minimums[pick]
        bottom, top = self.bounds[0][columns], self.bounds[1][columns]
        axis = np.zeros(x.shape)
        axis[rows, columns] = 1.0
        t_lo, t_hi = self._chord(x, axis)
        current = x[rows, columns]
        may_leave_out = current + t_lo <= bottom + _TOL
        start = np.maximum(current + t_lo, minimums)
        span = np.maximum(current + t_hi - start, 0.0)
        weight_out = np.where(may_leave_out, top - minimums, 0.0)
        total = weight_out + span
        draw = rng.uniform(size=len(x)) * np.where(total > 0, total, 1.0)
        value = np.where(draw < weight_out, bottom, start + (draw - weight_out))
        trial = x.copy()
        trial[rows, columns] = np.where(total > 0, value, current)
        ok = np.ones(len(x), dtype=bool) if self.allowed is None else self.allowed(trial)
        for g, reach in self._nonlinear:
            ok &= np.asarray(g(trial)) <= reach
        x[ok] = trial[ok]
        return x
