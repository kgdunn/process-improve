# (c) Kevin Dunn, 2010-2026. MIT License.

"""Exact geometry of the coded box ``[-1, 1]^k`` cut by linear inequalities.

The helpers here work in coded units on rows ``a @ x <= b`` whose ``a`` has unit length,
so one tolerance (a distance) serves every row. They are kept free of other
``process_improve.experiments`` imports, and use only numpy and ``scipy.spatial``, so
they run unchanged under Pyodide.

- :func:`box_vertices`: every vertex of the cut box, by the double-description method;
- :func:`box_fraction`: the fraction of the box the rows leave, exactly, when it can be had fast;
- :func:`clip_square`: the square ``[-1, 1]^2`` clipped by half-planes (Sutherland-Hodgman);
- :func:`convex_polygon`: the counter-clockwise hull of points in the plane, or the one
  or two points a degenerate hull reduces to;
- :func:`points_inside`: fixed points spread through the hull of given vertices;
- :func:`round_significant`: numbers rounded to a number of significant figures, so the
  last-digit noise of floating point does not reach the reader.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.stats import qmc

#: Distance (coded units) within which a point counts as on a boundary.
TOL = 1e-9
#: Most vertices the double-description method keeps before it gives up.
MAX_VERTICES = 2**16
#: Pairs of vertices tested for adjacency at once (bounds the memory of the test).
_PAIR_CHUNK = 512
#: Above this many (vertices x pairs) in a cut, degenerate vertices are joined by the rank of the boundaries they
#: share, not by a search for a third vertex on them (about 1.5 s here at this size).
_THIRD_VERTEX_CELLS = 2**28
#: Singular values of the shared boundaries' normals above this are clearly not zero, and below the next clearly
#: zero; between the two, the rank is left to the combinatorial test.
_CLEAR_SINGULAR = 1e-3
_NO_SINGULAR = 1e-10
#: Entries of the (kept x removed) count of shared boundaries computed at once: 32 MB of float64.
_PRODUCT_CELLS = 2**22
#: The square ``[-1, 1]^2``, counter-clockwise from its lower-left corner.
_SQUARE = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
#: The largest power of ten that a double holds exactly, ``10.0**22``.
_EXACT_POWER = 22


def round_significant(values: np.ndarray, digits: int | np.ndarray = 12) -> np.ndarray:
    """Round every value to ``digits`` significant figures.

    Each value comes back as the double nearest its rounded decimal, at every magnitude
    a double can hold.

    Parameters
    ----------
    values : np.ndarray
        Numbers. Zeros, infinities and NaN are returned as they are.
    digits : int or np.ndarray
        Significant figures to keep: one number for every value, or whole numbers that
        broadcast against ``values``, one for each value.

    Returns
    -------
    np.ndarray
        The rounded values, as floats.

    Examples
    --------
    >>> round_significant(np.array([250.00000000000009, 1.65e-14, -0.30000000000000004])).tolist()
    [250.0, 1.65e-14, -0.3]
    >>> round_significant(np.array([1e-300, 2e-12, 1e40])).tolist()
    [1e-300, 2e-12, 1e+40]
    """
    v = np.asarray(values, dtype=float)
    figures = np.broadcast_to(np.asarray(digits), v.shape)
    finite = np.isfinite(v) & (v != 0)
    magnitude = np.floor(np.log10(np.abs(np.where(finite, v, 1.0))))
    exponent = figures - 1 - magnitude
    # Multiplying or dividing by an exact power of ten, rounding to a whole number and undoing the scaling
    # rounds once, so the result is the double nearest the rounded decimal (multiplying by 10**-n would not
    # be: 10**-n is inexact). Only powers up to 10**22 are exact doubles, and beyond 10**308 the power
    # overflows, so a value further from 1 than that has its decimal text rounded instead (below 1e-11 or
    # from 1e34 at 12 figures).
    exact = finite & (np.abs(exponent) <= _EXACT_POWER)
    power = 10.0 ** np.where(exact, np.abs(exponent), 0.0)
    out = np.where(exact, np.where(exponent >= 0, np.round(v * power) / power, np.round(v / power) * power), v)
    flat, values_flat, figures_flat = out.reshape(-1), v.reshape(-1), figures.reshape(-1)
    for i in np.flatnonzero(finite & ~exact):
        flat[i] = float(f"{values_flat[i]:.{int(figures_flat[i]) - 1}e}")
    return out


def box_vertices(a: np.ndarray, b: np.ndarray, max_vertices: int | None = None) -> np.ndarray:
    """Vertices of ``{x in [-1, 1]^k : a @ x <= b}``, by the double-description method.

    The box's ``2**k`` corners are cut by one row at a time. A cut keeps the vertices on
    its side and adds the point where it crosses each edge joining a kept vertex to a
    removed one. Two vertices are joined by an edge when no third vertex lies on every
    boundary the two share (the combinatorial test of Fukuda and Prodon 1996), or, where
    that search would take long, when the boundaries the two share have rank ``k - 1``
    (their algebraic test). Both hold at degenerate vertices, where more than ``k``
    boundaries meet, and when a cut leaves a region of lower dimension. The work grows with
    the number of vertices, not with the number of ways to choose ``k`` boundaries.

    Parameters
    ----------
    a : np.ndarray
        Rows ``(m, k)`` of unit length (a zero row with ``b = -1`` stands for a row that
        no point meets).
    b : np.ndarray
        Right-hand sides ``(m,)``.
    max_vertices : int or None
        Most vertices the cut box may have, or have on the way; ``None`` for
        ``MAX_VERTICES``.

    Returns
    -------
    np.ndarray
        Vertices ``(n, k)`` in coded units, without duplicates, sorted row by row; no rows
        when the region is empty.

    Raises
    ------
    ValueError
        When the box has more than ``max_vertices`` corners, or a cut would leave more
        than that many vertices.

    References
    ----------
    Fukuda, K. and Prodon, A. (1996) Double description method revisited. In
    *Combinatorics and Computer Science*, LNCS 1120, 91-111.
    """
    m, k = a.shape
    max_vertices = MAX_VERTICES if max_vertices is None else max_vertices
    if 2**k > max_vertices:
        raise ValueError(f"A box in {k} factors has {2**k} corners; vertices are listed for up to {max_vertices}.")
    vertices = np.array(list(itertools.product((-1.0, 1.0), repeat=k)), dtype=float).reshape(2**k, k)
    # Which boundary each vertex lies on: the k upper faces, the k lower faces, then the m rows.
    active = np.hstack([vertices == 1.0, vertices == -1.0, np.zeros((len(vertices), m), dtype=bool)])
    for row in range(m):
        vertices, active = _cut(vertices, active, a, float(b[row]), row, max_vertices)
        if not len(vertices):
            break
        if len(vertices) > max_vertices:
            raise ValueError(f"The region has more than {max_vertices} vertices; they are not listed.")
    vertices = np.where(np.abs(np.abs(vertices) - 1.0) <= 1e-12, np.sign(vertices), vertices)
    vertices = np.where(np.abs(vertices) <= 1e-12, 0.0, vertices)
    return np.unique(vertices.round(12), axis=0)


def _cut(
    vertices: np.ndarray, active: np.ndarray, a: np.ndarray, b_val: float, row: int, max_vertices: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cut the polytope by ``a[row] @ x <= b_val`` (one step of :func:`box_vertices`).

    Raises ``ValueError`` as soon as the pairs tested so far show that the cut leaves more than ``max_vertices``
    vertices; :func:`box_vertices` checks the count the whole cut leaves.
    """
    k = vertices.shape[1]
    column = 2 * k + row
    slack = vertices @ a[row] - b_val
    outside, inside = slack > TOL, slack < -TOL
    active[~outside & ~inside, column] = True
    if not outside.any():
        return vertices, active
    keep = ~outside
    inner, outer = np.flatnonzero(inside), np.flatnonzero(outside)
    weights = active.astype(float)
    boundaries = active.sum(axis=1)
    if k < 2 or active.shape[1] > 64 or len(inner) * len(outer) <= _PRODUCT_CELLS:
        u, w = _sharing(weights, inner, outer, k)
    else:
        # A simple vertex (on exactly k boundaries) is joined to a simple one when the two share k - 1
        # boundaries, so those pairs are found from each vertex's k sets of k - 1 without testing every pair:
        # from 15 factors a cut can leave tens of thousands of vertices on each side. A pair with an end on more
        # boundaries is still tested.
        simple = boundaries == k
        found = [
            _simple_pairs(active, inner[simple[inner]], outer[simple[outer]], k),
            _sharing(weights, inner[~simple[inner]], outer, k),
            _sharing(weights, inner[simple[inner]], outer[~simple[outer]], k),
        ]
        u, w = np.concatenate([pair[0] for pair in found]), np.concatenate([pair[1] for pair in found])
    common = active[u] & active[w]
    # A vertex on exactly k boundaries (a simple vertex) shares k - 1 independent ones with any vertex it is
    # joined to, and those k - 1 cut out a line holding just the two: the test is needed only when both ends of
    # the pair are degenerate.
    on_more = boundaries > k
    check = np.flatnonzero(on_more[u] & on_more[w])
    joined = np.ones(len(u), dtype=bool)
    # shortcut: where rows are nearly parallel or nearly concurrent, a pair the rank joins can pass over a vertex a
    # few 1e-5 away, so the cut adds a point on the region's boundary that is not a vertex. The test for a third
    # vertex has no such slip, but its work is (vertices x pairs), so it decides only where that is small; upgrade
    # to exact arithmetic for the rank if such a point matters in a region of many vertices.
    by_rank = len(vertices) * len(check) > _THIRD_VERTEX_CELLS
    # The vertices the cut leaves, counting a pair still to test as not joined: past the limit, the rest is moot.
    leaves = int(keep.sum()) + len(u) - len(check)
    for start in range(0, len(check) + 1, _PAIR_CHUNK):
        if leaves > max_vertices:
            raise ValueError(f"The region has more than {max_vertices} vertices; they are not listed.")
        rows = check[start : start + _PAIR_CHUNK]
        joined[rows] = _joined(weights, a, common[rows]) if by_rank else _no_third_vertex(weights, common[rows])
        leaves += int(joined[rows].sum())
    u, w, common = u[joined], w[joined], common[joined]
    t = slack[u] / (slack[u] - slack[w])
    crossings = vertices[u] + t[:, None] * (vertices[w] - vertices[u])
    common[:, column] = True
    return np.vstack([vertices[keep], crossings]), np.vstack([active[keep], common])


def _sharing(weights: np.ndarray, inner: np.ndarray, outer: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the (kept, removed) pairs of vertices that share at least ``k - 1`` boundaries.

    The count is a product of the boundary marks, a block of kept vertices at a time: the whole (kept x removed)
    matrix would take gigabytes when both sides are large.
    """
    if not len(inner) or not len(outer):
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    rows_per_block = max(1, _PRODUCT_CELLS // len(outer))
    removed = weights[outer].T
    u_parts, w_parts = [np.zeros(0, dtype=int)], [np.zeros(0, dtype=int)]
    for start in range(0, len(inner), rows_per_block):
        block = inner[start : start + rows_per_block]
        i, j = np.nonzero(weights[block] @ removed >= k - 1)
        u_parts.append(block[i])
        w_parts.append(outer[j])
    return np.concatenate(u_parts), np.concatenate(w_parts)


def _simple_pairs(active: np.ndarray, inner: np.ndarray, outer: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the (kept, removed) pairs of simple vertices that share ``k - 1`` boundaries: the edges between them.

    Each simple vertex has ``k`` boundaries, so ``k`` sets of ``k - 1``, one for each edge it ends; two vertices
    are joined when they have one of those sets in common. A set is the bits of its boundaries in one integer, so
    the sets are matched by sorting, not pair by pair: hence at most 64 boundaries.
    """
    bit = np.left_shift(np.uint64(1), np.arange(active.shape[1], dtype=np.uint64))

    def edges(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        on = active[rows]
        whole = np.where(on, bit, np.uint64(0)).sum(axis=1, dtype=np.uint64)
        each = np.nonzero(on)[1].reshape(len(rows), k)
        return (whole[:, None] ^ bit[each]).ravel(), np.repeat(rows, k)

    kept, kept_at = edges(inner)
    removed, removed_at = edges(outer)
    order = np.argsort(kept)
    kept, kept_at = kept[order], kept_at[order]
    first, last = np.searchsorted(kept, removed, "left"), np.searchsorted(kept, removed, "right")
    # A set of k - 1 boundaries of a simple vertex is a line, which holds two vertices of the polytope: the
    # removed vertex, and one kept vertex. Every match is taken all the same: rows a few 1e-7 radians apart can
    # leave two kept vertices on what rounding takes for the same k - 1 boundaries.
    count = last - first
    hit = np.flatnonzero(count)
    starts = np.repeat(first[hit] - np.cumsum(count[hit]) + count[hit], count[hit])
    return kept_at[starts + np.arange(len(starts))], np.repeat(removed_at[hit], count[hit])


def _joined(weights: np.ndarray, a: np.ndarray, common: np.ndarray) -> np.ndarray:
    """Return, for each pair of degenerate vertices, whether the two are joined by an edge.

    They are when their shared boundaries have normals of rank ``k - 1``: those boundaries cut out a line, and the
    face of the polytope on it is a segment, whose only vertices are its ends (the algebraic test of Fukuda and
    Prodon 1996). Its work does not grow with the number of vertices, which a cut through many corners makes
    large. A shared face of the box fixes one factor, so the rank is the number of shared faces plus that of the
    shared rows of ``a`` over the other factors. Where that rank is not clear from the singular values, as for
    rows a few 1e-7 radians apart, the combinatorial test decides: no third vertex lies on every boundary the
    two share.
    """
    k = a.shape[1]
    faces = common[:, :k] | common[:, k : 2 * k]
    rows = common[:, 2 * k :, None] * a[None] * ~faces[:, None, :]
    values = np.linalg.svd(rows, compute_uv=False)
    # The rank the rows must add, and the singular values either side of it: past the last, zero.
    need = k - 1 - faces.sum(axis=1)
    padded = np.hstack([np.full((len(rows), 1), np.inf), values, np.zeros((len(rows), k + 1))])
    at = np.clip(need, 0, None)[:, None] + [0, 1]
    above, below = np.take_along_axis(padded, at, axis=1).T
    line = (need >= 0) & (above > _CLEAR_SINGULAR) & (below < _NO_SINGULAR)
    unclear = ~line & ((need < 0) | (above >= _NO_SINGULAR))
    joined = line.copy()
    if unclear.any():
        joined[unclear] = _no_third_vertex(weights, common[unclear])
    return joined


def _no_third_vertex(weights: np.ndarray, common: np.ndarray) -> np.ndarray:
    """Return, for each pair's shared boundaries, whether only the pair's own two vertices lie on all of them."""
    need = common.sum(axis=1)
    holders = (weights @ common.T.astype(float)) >= need  # (vertices, pairs)
    return holders.sum(axis=0) == 2


#: Up to this many factors, a group of factors that several rows tie together has its fraction from the
#: volume of the convex hull of its vertices; from six, the hull takes from tenths of a second to many.
HULL_FACTORS = 5

#: Up to this many factors, a group under one row (or two parallel ones) has its fraction in closed form,
#: a sum of ``2**k`` terms.
CLOSED_FORM_FACTORS = 12


def box_fraction(a: np.ndarray, b: np.ndarray) -> float | None:
    """Return the fraction of the box ``[-1, 1]^k`` where ``a @ x <= b``, exactly, or None when it is not had fast.

    The factors are split into the groups the rows tie together: a factor no row names
    keeps its whole range, and the fraction is the product of the groups' fractions. A group
    under one row, or two parallel ones (a chained limit such as ``400 <= 3*T + 5*D <=
    600``), has its fraction in closed form: the volume of a box cut by a half-space (Barrow
    and Smith 1979), summed in exact rational arithmetic so that no term cancels another's
    digits. A group of at most :data:`HULL_FACTORS` factors under several rows has the
    volume of the convex hull of its vertices (see :func:`box_vertices`). Any other group
    (more factors under several rows, or more than :data:`CLOSED_FORM_FACTORS` under one)
    has no fraction here, and the caller samples the box instead.

    Parameters
    ----------
    a : np.ndarray
        Rows ``(m, k)`` of unit length (a zero row with ``b = -1`` stands for a row that
        no point meets).
    b : np.ndarray
        Right-hand sides ``(m,)``.

    Returns
    -------
    float or None
        The fraction of the box's volume, between 0 and 1, rounded to 12 significant figures
        so that the floating-point residue of the rows does not show (0.875, not
        0.8749999999999998); None when no exact fraction is had.
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.asarray(b, dtype=float).reshape(-1)
    named = a.any(axis=1)
    if np.any(~named & (b < 0)):  # a row no point meets
        return 0.0
    a, b = a[named], b[named]
    fraction = 1.0
    for columns, rows in _groups(a):
        part = _group_fraction(a[np.ix_(rows, columns)], b[rows])
        if part is None:
            return None
        fraction *= part
    return float(round_significant(np.array([fraction]))[0])


def simplex_fraction(vertices: np.ndarray, whole: np.ndarray) -> float:
    """Return the volume of the hull of ``vertices`` over that of ``whole``: blends on the plane where they sum to 1.

    Each is a convex polytope of mixtures, given by its vertices (one blend a row). Dropping the
    last proportion maps the plane onto the first ``q - 1`` proportions, which scales every volume
    alike, so the ratio is that of the hulls there. A polytope with no volume (empty, or flat)
    has a fraction of 0.

    Raises
    ------
    ValueError
        If ``whole`` has no volume, so no fraction of it can be taken.
    """
    total = _blend_volume(whole)
    if total <= 0:
        raise ValueError("The components' ranges leave the mixtures no volume, so no fraction of them can be taken.")
    return min(1.0, _blend_volume(vertices) / total)


def _blend_volume(vertices: np.ndarray) -> float:
    """Return the volume of the hull of blends, in their first ``q - 1`` proportions; 0 when empty or flat."""
    if len(vertices) == 0:
        return 0.0
    flat = np.asarray(vertices, dtype=float)[:, :-1]
    d = flat.shape[1]
    if d == 0:
        return 1.0  # one component: the single blend
    if len(flat) <= d or np.linalg.matrix_rank(flat - flat[0], tol=1e-9) < d:
        return 0.0
    return float(flat.max() - flat.min()) if d == 1 else float(ConvexHull(flat).volume)


def _groups(a: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the groups of columns that rows tie together, each with its rows; a column no row names is in none."""
    parent = list(range(a.shape[1]))

    def root(j: int) -> int:
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j

    for row in a:
        named = np.flatnonzero(row)
        for j in named[1:]:
            parent[root(int(j))] = root(int(named[0]))
    rows: dict[int, list[int]] = {}
    for r, row in enumerate(a):
        rows.setdefault(root(int(np.flatnonzero(row)[0])), []).append(r)
    return [(np.flatnonzero(a[members].any(axis=0)), np.array(members)) for members in rows.values()]


def _group_fraction(a: np.ndarray, b: np.ndarray) -> float | None:
    """Return the fraction of ``[-1, 1]^d`` where one group's rows hold over its ``d`` columns; None if not had fast."""
    d = a.shape[1]
    normal = a[0]
    sides = [
        1
        if np.allclose(row, normal, rtol=0, atol=1e-12)
        else -1
        if np.allclose(row, -normal, rtol=0, atol=1e-12)
        else 0
        for row in a
    ]
    if all(sides) and d <= CLOSED_FORM_FACTORS:
        return _band_fraction(normal, b, sides)
    if d > HULL_FACTORS:
        return None
    try:
        vertices = box_vertices(a, b)
    except ValueError:  # too many vertices to list
        return None
    if len(vertices) <= d or np.linalg.matrix_rank(vertices - vertices[0], tol=1e-9) < d:
        return 0.0  # empty, or flat: no volume
    try:
        return min(1.0, float(ConvexHull(vertices).volume) / 2.0**d)
    except QhullError:  # a precision failure the rank test did not foresee
        return None


def _band_fraction(normal: np.ndarray, b: np.ndarray, sides: list[int]) -> float:
    """Return the fraction of ``[-1, 1]^d`` between parallel rows, each along ``normal`` (side 1) or against it (-1)."""
    # The first row is the normal, so there is always a high side; a low one only from an opposite row.
    high = min(bi for bi, side in zip(b, sides, strict=True) if side > 0)
    lows = [-bi for bi, side in zip(b, sides, strict=True) if side < 0]
    if lows and max(lows) >= high:
        return 0.0
    return _below(normal, high) - (_below(normal, max(lows)) if lows else 0.0)


def _below(normal: np.ndarray, level: float) -> float:
    """Return the fraction of ``[-1, 1]^d`` where ``normal @ x <= level``: the box cut by one half-space.

    With ``x = 2u - 1``, and ``u_i`` turned into ``1 - u_i`` where the normal is negative,
    the half-space is ``w @ u <= t`` with ``w = |normal| > 0`` over the unit cube, whose
    volume is ``sum over subsets S of (-1)**|S| max(0, t - w(S))**m / (m! prod w)`` (Barrow
    and Smith 1979). The sum is taken in fractions, which hold the float inputs exactly.
    """
    weights = [Fraction(abs(float(w))) for w in normal if w != 0]
    t = (Fraction(float(level)) + sum(weights, Fraction(0))) / 2
    if t <= 0:
        return 0.0
    if t >= sum(weights, Fraction(0)):
        return 1.0
    sums: list[tuple[Fraction, int]] = [(Fraction(0), 1)]
    for w in weights:
        sums += [(s + w, -sign) for s, sign in sums]
    m = len(weights)
    total = sum((sign * (t - s) ** m for s, sign in sums if s < t), Fraction(0))
    return float(min(Fraction(1), max(Fraction(0), total / (math.factorial(m) * math.prod(weights)))))


def clip_square(rows: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Clip the square ``[-1, 1]^2`` by each half-plane ``c @ p <= d`` in turn (Sutherland-Hodgman).

    Parameters
    ----------
    rows : list[tuple[np.ndarray, float]]
        Half-planes, each ``(c, d)`` with ``c`` of unit length.

    Returns
    -------
    np.ndarray
        The corners ``(n, 2)`` of what is left, counter-clockwise, possibly with repeated
        points where the region has shrunk to a segment or a point; no rows when nothing
        is left. Pass it through :func:`convex_polygon` for a clean outline.
    """
    polygon = _SQUARE
    for c, d in rows:
        slack = polygon @ c - d
        nxt = np.roll(np.arange(len(polygon)), -1)
        kept: list[np.ndarray] = []
        for here, there in zip(range(len(polygon)), nxt, strict=True):
            if slack[here] <= TOL:
                kept.append(polygon[here])
            if (slack[here] < -TOL and slack[there] > TOL) or (slack[here] > TOL and slack[there] < -TOL):
                t = slack[here] / (slack[here] - slack[there])
                kept.append(polygon[here] + t * (polygon[there] - polygon[here]))
        polygon = np.array(kept).reshape(-1, 2)
        if not len(polygon):
            break
    return polygon


def convex_polygon(points: np.ndarray) -> np.ndarray:
    """Return the convex hull of points in the plane, counter-clockwise, or the segment or point it reduces to.

    Parameters
    ----------
    points : np.ndarray
        Points ``(n, 2)``, in units where the region spans about 1 (coded units).

    Returns
    -------
    np.ndarray
        ``(m, 2)``: the hull's corners counter-clockwise starting from the one with the
        smallest first coordinate (then second); the two ends of a segment, in the same
        order, when every point lies on one line; the single point when all coincide;
        no rows for no points.
    """
    if not len(points):
        return np.empty((0, 2))
    unique = np.unique(np.asarray(points, dtype=float).round(12), axis=0)
    if len(unique) == 1:
        return unique
    centred = unique - unique.mean(axis=0)
    _, spread, axes = np.linalg.svd(centred, full_matrices=False)
    if spread[1] <= 1e-9 * spread[0]:
        return _segment(unique, axes[0])
    try:
        ring = unique[ConvexHull(unique).vertices]  # counter-clockwise in two dimensions
    except QhullError:  # flatter than the test above could tell
        return _segment(unique, axes[0])
    ring = _without_straight_corners(ring)
    first = np.lexsort((ring[:, 1], ring[:, 0]))[0]
    return np.roll(ring, -first, axis=0)


def cells_meeting(corners: np.ndarray, n_cells: int) -> np.ndarray:
    """Return which cells of an ``n_cells`` by ``n_cells`` grid on ``[-1, 1]^2`` a convex polygon meets.

    A cell holds its lower edges and not its upper ones (the last cell holds its upper edge too), as
    a point falls in one cell only; the polygon holds its edges, and may be a segment or a point. By the
    separating axis theorem the two meet unless they lie apart along an axis or along the normal of
    one of the polygon's edges.

    Parameters
    ----------
    corners : np.ndarray
        The polygon ``(m, 2)``, as :func:`convex_polygon` returns it.
    n_cells : int
        Cells along each axis.

    Returns
    -------
    np.ndarray
        Booleans ``(n_cells, n_cells)``, ``[i, j]`` for the ``i``-th cell along the second axis and the
        ``j``-th along the first; all False for no corners.
    """
    if not len(corners):
        return np.zeros((n_cells, n_cells), dtype=bool)
    edges = np.linspace(-1.0, 1.0, n_cells + 1)
    # Each cell, closed, moved down by TOL: it holds its lower edges and not its upper ones (the last its upper too).
    low, high = edges[:-1] - TOL, np.append(edges[1:-1] - TOL, 1.0 + TOL)
    x, y = corners[:, 0], corners[:, 1]
    meets = ((y.max() >= low) & (y.min() <= high))[:, None] & ((x.max() >= low) & (x.min() <= high))[None, :]
    centres, halves = (low + high) / 2.0, (high - low) / 2.0
    for start, end in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        normal = np.array([end[1] - start[1], start[0] - end[0]])
        if not normal.any():
            continue
        values = corners @ normal
        at_centre = normal[0] * centres[None, :] + normal[1] * centres[:, None]
        reach = abs(normal[0]) * halves[None, :] + abs(normal[1]) * halves[:, None]
        meets &= (at_centre + reach >= values.min()) & (at_centre - reach <= values.max())
    return meets


def _without_straight_corners(ring: np.ndarray) -> np.ndarray:
    """Return a hull's corners without those where it turns by less than ``1e-9`` (a point on an edge).

    Coordinates rounded to 12 decimals, or computed with rounding error, can move a point
    of an edge off it by ``1e-13``, and the hull then lists it as a corner.
    """
    while len(ring) > 3:  # a triangle keeps its corners
        before, after = ring - np.roll(ring, 1, axis=0), np.roll(ring, -1, axis=0) - ring
        turn = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
        straight = np.abs(turn) <= 1e-9 * np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
        if not straight.any():
            break
        ring = np.delete(ring, int(np.argmax(straight)), axis=0)
    return ring


def _segment(points: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Return the two extreme points of ``points`` along ``direction``, the lexicographically smaller first."""
    along = points @ direction
    ends = points[[int(np.argmin(along)), int(np.argmax(along))]]
    return ends[np.lexsort((ends[:, 1], ends[:, 0]))]


def uniform_points_inside(vertices: np.ndarray, n_points: int) -> np.ndarray | None:
    """Return ``n_points`` fixed points uniform on the convex hull of ``vertices``; None when not had fast.

    The hull is cut into simplices, one from the vertices' centroid to each of its facets. A
    point picks a simplex in proportion to its volume, and lies in it with weights that are the
    gaps between sorted coordinates, which is uniform on a simplex. Every number is read off the
    unscrambled Sobol sequence, so the points are the same from run to run. Unlike
    :func:`points_inside`, they are uniform on the hull, so a fraction can be counted over them.

    Parameters
    ----------
    vertices : np.ndarray
        ``(n, k)`` points.
    n_points : int
        Number of points to return.

    Returns
    -------
    np.ndarray or None
        ``(n_points, k)`` points; None when the hull is flat, or has more than
        :data:`HULL_FACTORS` dimensions (cutting it into simplices takes seconds with eight).
    """
    count, k = vertices.shape
    if k > HULL_FACTORS or count <= k or np.linalg.matrix_rank(vertices - vertices[0], tol=1e-9) < k:
        return None
    power = max(0, int(np.ceil(np.log2(max(n_points, 1)))))
    unit = qmc.Sobol(d=k + 1, scramble=False).random_base2(power)[:n_points] + 0.5 / 2**power
    if k == 1:
        low, high = vertices.min(), vertices.max()
        return low + (high - low) * unit[:, 1:]
    try:
        facets = ConvexHull(vertices).simplices
    except QhullError:  # a precision failure the rank test did not foresee
        return None
    corners = np.stack([np.vstack([vertices.mean(axis=0), vertices[facet]]) for facet in facets])
    volumes = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1]))
    which = np.minimum(np.searchsorted(np.cumsum(volumes) / volumes.sum(), unit[:, 0]), len(corners) - 1)
    ends = np.ones((len(unit), 1))
    weights = np.diff(np.hstack([0 * ends, np.sort(unit[:, 1:], axis=1), ends]), axis=1)
    return np.einsum("nj,njk->nk", weights, corners[which])


def points_inside(vertices: np.ndarray, n_points: int) -> np.ndarray:
    """Return ``n_points`` fixed points spread through the convex hull of ``vertices``.

    Each point is uniform on a simplex of ``k + 1`` of the vertices (by Caratheodory's
    theorem every point of the hull lies in one), with the vertices and the weights read
    off the unscrambled Sobol sequence: no random generator and no transcendental
    function, so the points are the same on every platform. They are not uniform on the
    hull; they are for finding where a thin region is, not for averaging over it.

    Parameters
    ----------
    vertices : np.ndarray
        ``(n, k)`` points, at least one.
    n_points : int
        Number of points to return.

    Returns
    -------
    np.ndarray
        ``(n_points, k)`` points inside the hull.
    """
    count, k = vertices.shape
    m = min(k + 1, count)
    power = max(0, int(np.ceil(np.log2(max(n_points, 1)))))
    unit = qmc.Sobol(d=2 * m - 1, scramble=False).random_base2(power)[:n_points] + 0.5 / 2**power
    picks = np.minimum((unit[:, :m] * count).astype(int), count - 1)
    cuts = np.sort(unit[:, m:], axis=1)  # spacings of sorted uniforms are uniform on the simplex
    weights = np.diff(np.hstack([np.zeros((len(unit), 1)), cuts, np.ones((len(unit), 1))]), axis=1)
    return np.einsum("nm,nmk->nk", weights, vertices[picks])
