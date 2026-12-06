"""Quadrature that is exact for a polynomial over a convex polytope given by its vertices.

A mixture region is a polytope: the simplex, or what the components' bounds and the linear
constraints leave of it. So is a box cut by linear constraints. The average of a polynomial
over a polytope is had exactly in two steps:

1. Cut the polytope into simplices (a Delaunay triangulation of its vertices).
2. On each simplex use the rule of Grundmann and Moeller (1978), which integrates every
   polynomial up to a chosen odd degree exactly.

The result is a set of points and weights. The weights add up to 1, so the weighted sum of a
polynomial at the points is its average over the polytope, to rounding.

References
----------
Grundmann, A. and Moeller, H. M. (1978). Invariant integration formulas for the n-simplex by
combinatorial methods. *SIAM Journal on Numerical Analysis*, 15(2), 282-290.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError

#: Singular values under this fraction of the largest mark a direction the polytope does not span.
_FLAT = 1e-9
#: The simplices must fill the hull to this relative accuracy, or the triangulation is not used.
_VOLUME_AGREES = 1e-9
#: A simplex with less than this fraction of the volume is left out: a flat one, which a triangulation
#: of points on a common sphere or plane holds many of, would take a rule's points and add nothing.
_SLIVER = 1e-12
#: Most dimensions of a polytope that is cut into simplices: the count of simplices, and the time to
#: find them, grow steeply with the dimension (80 vertices in 7 dimensions: 15,000 simplices).
_MOST_DIMENSIONS = 6


def _compositions(total: int, parts: int) -> Iterator[list[int]]:
    """Yield every way to write ``total`` as an ordered sum of ``parts`` whole numbers, each 0 or more."""
    for cuts in itertools.combinations(range(total + parts - 1), parts - 1):
        yield [after - before - 1 for before, after in zip((-1, *cuts), (*cuts, total + parts - 1), strict=True)]


def grundmann_moeller(dimension: int, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the rule of Grundmann and Moeller on a simplex, exact for polynomials of degree ``2 index + 1``.

    Parameters
    ----------
    dimension : int
        The dimension ``n`` of the simplex: 1 for a line segment, 2 for a triangle.
    index : int
        The rule's index ``s``, 0 or more. Its degree is ``d = 2 s + 1``.

    Returns
    -------
    points : np.ndarray
        Barycentric coordinates ``(n_points, n + 1)``: each row is nonnegative and adds up to 1.
    weights : np.ndarray
        One weight per point. They add up to 1, and some are negative from index 1 on.

    Notes
    -----
    For ``i = 0, ..., s`` the rule takes every point ``(2 b + 1) / (d + n - 2 i)``, where ``b`` runs
    over the ``n + 1`` whole numbers that add up to ``s - i``, with the weight
    ``(-1)^i 2^(-2 s) (d + n - 2 i)^d n! / (i! (d + n - i)!)``.
    """
    degree = 2 * index + 1
    points, weights = [], []
    for i in range(index + 1):
        scale = degree + dimension - 2 * i
        weight = (-1) ** i * 2.0 ** (-2 * index) * scale**degree * math.factorial(dimension)
        weight /= math.factorial(i) * math.factorial(degree + dimension - i)
        for b in _compositions(index - i, dimension + 1):
            points.append([(2 * part + 1) / scale for part in b])
            weights.append(weight)
    return np.array(points), np.array(weights)


def _simplices(coordinates: np.ndarray, most: int) -> np.ndarray | None:
    """Return simplices (rows of vertex numbers) that fill the hull of full-dimensional points, or None.

    None when there would be more than ``most`` simplices, the polytope has more than
    ``_MOST_DIMENSIONS`` dimensions and is no simplex itself, the triangulation fails, or its
    simplices do not fill the hull: their volumes must add up to the hull's.
    """
    n_points, dimension = coordinates.shape
    if dimension == 1:
        return np.array([[int(coordinates[:, 0].argmin()), int(coordinates[:, 0].argmax())]])
    if n_points == dimension + 1:  # a simplex already
        return np.arange(n_points)[None, :]
    # A triangulation of points that span ``dimension`` dimensions has at least ``n_points - dimension`` simplices.
    if dimension > _MOST_DIMENSIONS or n_points - dimension > most:
        return None
    try:
        simplices = Delaunay(coordinates).simplices
        hull = float(ConvexHull(coordinates).volume)
    except QhullError:
        return None
    volumes = _volumes(coordinates[simplices])
    if abs(volumes.sum() - hull) > _VOLUME_AGREES * hull:
        return None
    return simplices[volumes > _SLIVER * volumes.sum()]


def _volumes(corners: np.ndarray) -> np.ndarray:
    """Return the volume of each simplex, from its corners ``(n_simplices, n + 1, n)``."""
    edges = corners[:, 1:, :] - corners[:, :1, :]
    return np.abs(np.linalg.det(edges)) / math.factorial(corners.shape[2])


def polytope_rule(vertices: np.ndarray, index: int, most_points: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Return points and weights that average a polynomial of degree up to ``2 index + 1`` over a polytope.

    Parameters
    ----------
    vertices : np.ndarray
        The polytope's vertices ``(n_vertices, k)``. They may lie in a plane of fewer than ``k``
        dimensions, as blends that add up to 1 do; the rule is then built in that plane.
    index : int
        The index of the rule of :func:`grundmann_moeller` used on each simplex.
    most_points : int
        The most points the rule may have.

    Returns
    -------
    tuple[np.ndarray, np.ndarray] or None
        The points ``(n_points, k)`` and their weights, which add up to 1. None when there is no
        vertex, the rule would have more than ``most_points`` points, or the polytope could not
        be cut into simplices that fill it.
    """
    vertices = np.asarray(vertices, dtype=float)
    if len(vertices) == 0:
        return None
    centre = vertices.mean(axis=0)
    _, singular, directions = np.linalg.svd(vertices - centre, full_matrices=False)
    spanned = int((singular > _FLAT * max(1.0, singular.max(initial=0.0))).sum())
    if spanned == 0:  # one point
        return centre[None, :], np.ones(1)
    # A polytope that spans every dimension keeps its own axes: turned ones cost the triangulation digits.
    basis = np.eye(vertices.shape[1]) if spanned == vertices.shape[1] else directions[:spanned]
    coordinates = (vertices - centre) @ basis.T
    barycentric, weights = grundmann_moeller(spanned, index)
    simplices = _simplices(coordinates, most_points // len(weights))
    if simplices is None or len(simplices) * len(weights) > most_points:
        return None
    corners = coordinates[simplices]
    volumes = _volumes(corners)
    points = np.einsum("pv,svk->spk", barycentric, corners).reshape(-1, spanned)
    weight = (volumes[:, None] * weights[None, :]).ravel() / volumes.sum()
    return centre + points @ basis, weight


def box_rule(dimension: int, index: int, most_points: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Return Gauss-Legendre points and weights that average a polynomial over ``[-1, 1]^dimension``.

    The tensor grid of ``index + 1`` points per factor: exact to degree ``2 index + 1`` in each
    factor. The weights add up to 1. None when the grid would have more than ``most_points`` points.
    """
    if (index + 1) ** dimension > most_points:
        return None
    nodes, weights = np.polynomial.legendre.leggauss(index + 1)
    points = np.array(list(itertools.product(nodes, repeat=dimension))).reshape((index + 1) ** dimension, dimension)
    weight = np.array([math.prod(w) for w in itertools.product(weights / 2.0, repeat=dimension)])
    return points, weight
