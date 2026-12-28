# (c) Kevin Dunn, 2010-2026. MIT License.
"""The average and the largest prediction variance over a region, for the report of a design a search returned.

The I- and G-optimal searches score a design over points drawn in the region. Such a score is close, and it
moves with the draw. What a design's metadata reports is a property of the design and the region, so here it is
worked without the draw where that is possible:

- the average (I-optimality) is ``trace(M^-1 W)``, ``W`` the region's moment matrix. A whole box has it in closed
  form, and a region with straight limits by its quadrature rule, which is exact for a model that is a polynomial
  (:meth:`~process_improve.experiments.region.DesignRegion.quadrature`);
- the largest value (G-optimality) is climbed to from the best of the points the search used, by a local search
  that keeps to the region's bounds and straight limits.

Neither changes which design a search returns. The region is a box, a mixture region or the two crossed, with
straight limits; over any other region both functions return None, and the search's own value stands.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import minimize

if TYPE_CHECKING:
    from process_improve.experiments.region import DesignRegion

#: The largest quadrature rule worked: its points, times the combinations of the categorical levels.
QUADRATURE_MOST_POINTS = 250_000
#: Points whose model rows are held at a time.
_POINTS_AT_A_TIME = 8192
#: Points the climb to the largest prediction variance starts from: the best of the candidates, and of the sample.
_CLIMBS_FROM_EACH = 8
#: Two of those points are at least this far apart in some factor, as a fraction of its range.
_APART = 0.25
#: Half the step of the central difference that gives the model rows' derivatives, as a fraction of a factor's range.
_HALF_STEP = 0.25
#: A climbed point may lie this fraction of a factor's range outside a limit.
_ROUNDING = 1e-12
#: Two limits as far apart as this or less, in design units, hold a total to one value.
_HELD = 1e-9


#: Points of a region, a column per factor.
Points = dict[str, np.ndarray]


@dataclass(frozen=True)
class ReportedModel:
    """A model over a region, as the report of a design needs it.

    Parameters
    ----------
    region : DesignRegion
        The region the criterion is over.
    levels : Mapping[str, np.ndarray]
        The levels of each categorical factor, written as ``rows`` reads them. Every combination of them is allowed.
    rows : Callable
        The model rows of points given as a column per factor: numbers in design units, and levels.
    degree : int
        The model's degree: in the factors of a region together, and in each part of a crossed region.
    moments : numpy.ndarray or None
        The region's moment matrix, the averages of the products of the model's columns, where it is known.
    """

    region: DesignRegion
    levels: Mapping[str, np.ndarray]
    rows: Callable[[Points], np.ndarray]
    degree: int
    moments: np.ndarray | None = None


def crossed_rule(
    names: list[str], points: np.ndarray, weights: np.ndarray, levels: Mapping[str, np.ndarray]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a quadrature rule's points at every combination of the categorical levels, and their weights.

    ``points`` hold the factors ``names`` and ``weights`` add up to 1. Each factor of ``levels`` takes each of its
    values, every combination weighted equally, so the weights returned add up to 1 too.
    """
    combinations = np.array(list(itertools.product(*(range(len(v)) for v in levels.values()))), dtype=int)
    frame = pd.DataFrame(np.repeat(points, len(combinations), axis=0), columns=names)
    for j, (name, values) in enumerate(levels.items()):
        frame[name] = np.tile(values[combinations[:, j]], len(points))
    return frame, np.repeat(weights, len(combinations)) / len(combinations)


def prediction_variance(rows: np.ndarray, design_rows: np.ndarray) -> np.ndarray:
    """Return ``f(x)' (X'X)^-1 f(x)`` for each model row ``f(x)`` of ``rows``, ``X`` being ``design_rows``.

    Worked on the triangular factor of ``X``, not on ``X'X``, whose condition number is the square of its own: in a
    narrow mixture region that square leaves few digits.
    """
    triangle = np.linalg.qr(design_rows, mode="r")
    return np.sum(solve_triangular(triangle, rows.T, trans="T") ** 2, axis=0)


def average_prediction_variance(model: ReportedModel, design_rows: np.ndarray) -> float | None:
    """Return the prediction variance averaged over the region, exact for the model, or None without such a rule."""
    if model.moments is not None:
        return float(np.trace(np.linalg.solve(design_rows.T @ design_rows, model.moments)))
    n_combinations = math.prod(len(v) for v in model.levels.values())
    rule = model.region.quadrature(model.degree, QUADRATURE_MOST_POINTS // n_combinations)
    if rule is None:
        return None
    frame, weights = crossed_rule(model.region.names, *rule, model.levels)
    points = {name: frame[name].to_numpy() for name in [*model.region.names, *model.levels]}
    return float(weights @ _variance_at(model, points, design_rows))


def _variance_at(model: ReportedModel, points: Points, design_rows: np.ndarray) -> np.ndarray:
    """Return the prediction variance at ``points``, whose model rows are held a part at a time."""
    n = len(next(iter(points.values())))
    parts = [slice(first, first + _POINTS_AT_A_TIME) for first in range(0, n, _POINTS_AT_A_TIME)]
    rows = (model.rows({name: column[part] for name, column in points.items()}) for part in parts)
    return np.concatenate([prediction_variance(each, design_rows) for each in rows])


def largest_prediction_variance(
    model: ReportedModel, design_rows: np.ndarray, starts: Sequence[Points]
) -> float | None:
    """Return the largest prediction variance found over the region by climbing from the best points of ``starts``.

    Each start keeps its categorical levels, and the starts should hold the region's vertices, as an exchange's
    candidates do: a climb ends at the top of its own hill, which may be a corner.
    None when the region has other than bounds and straight limits.
    """
    straight = model.region._straight_limits()
    if straight is None:
        return None
    limits, best = _limits_on_fractions(model, straight) if model.region.names else None, 0.0
    for points in starts:
        variance = _variance_at(model, points, design_rows)
        best = max(best, float(variance.max()))
        if limits is not None:  # levels alone have no more points than these
            climbs = [
                _climbed(model, design_rows, {name: column[[i]] for name, column in points.items()}, limits)
                for i in _best_apart(model, points, variance)
            ]
            best = max(best, *climbs)
    return best


def _best_apart(model: ReportedModel, points: Points, variance: np.ndarray) -> list[int]:
    """Return the points of largest variance that lie apart from each other: the best few alone can share one hill."""
    low, high = np.array(model.region.bounds, dtype=float).T
    place = (np.column_stack([points[name] for name in model.region.names]).astype(float) - low) / (high - low)
    level = [np.unique(points[name].astype(str), return_inverse=True)[1] for name in model.levels]
    place = np.column_stack([place, *level])  # two levels are at least 1 apart, more than two settings can be
    left = np.argsort(-variance, kind="stable")
    chosen: list[int] = []
    while len(left) and len(chosen) < _CLIMBS_FROM_EACH:
        chosen.append(int(left[0]))
        left = left[np.abs(place[left] - place[left[0]]).max(axis=1) > _APART]
    return chosen


def _limits_on_fractions(
    model: ReportedModel, limits: tuple[np.ndarray, np.ndarray, list[int]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the region's limits on the factors as fractions of their range, and the directions it extends in.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(slope, room, free)``: a point ``u`` of the region meets ``slope @ u <= room``, its bounds of 0 and 1
        included. ``free`` holds orthonormal columns: every step inside the region is a combination of them. A
        mixture's components sum to 1, and two limits that hold a total to one value leave a direction less too.
    """
    (a, b, blended), k = limits, len(model.region.names)
    low, high = np.array(model.region.bounds, dtype=float).T
    slope, room = (
        np.vstack([a * (high - low), np.eye(k), -np.eye(k)]),
        np.concatenate([b - a @ low, np.ones(k), low * 0]),
    )
    opposite = (np.abs(a[:, None] + a[None]).max(axis=2) <= _HELD) & (np.abs(b[:, None] + b[None]) <= _HELD)
    held = np.vstack([np.isin(range(k), blended) * (high - low), slope[: len(b)][opposite.any(axis=1)]])
    free = null_space(held)
    moves = np.abs(slope @ free).max(axis=1, initial=0.0) > _HELD  # no step gets nearer to the other limits
    return slope[moves], room[moves], free


def _climbed(model: ReportedModel, design_rows: np.ndarray, start: Points, limits: tuple) -> float:
    """Return the prediction variance at the local maximum above ``start``, one point, inside the region.

    ``limits`` are :func:`_limits_on_fractions`. The variables are steps along the region's free directions, in
    fractions of the factors' ranges, so a factor that moves over a hundredth of the blend has the scale of the
    others. Every model here is of degree two or less in each factor on its own, so the central difference of its
    rows is their derivative, whatever the step.
    """
    names, (slope, room, free) = model.region.names, limits
    low, high = np.array(model.region.bounds, dtype=float).T
    origin = (np.array([start[name][0] for name in names], dtype=float) - low) / (high - low)
    spare = np.maximum(room - slope @ origin, 0.0)  # the start is inside, to rounding
    triangle = np.linalg.qr(design_rows, mode="r")

    def whitened(u: np.ndarray) -> np.ndarray:
        points = low + u * (high - low)
        columns = {name: np.repeat(value, len(points)) for name, value in start.items()}
        columns |= {name: points[:, j] for j, name in enumerate(names)}
        return solve_triangular(triangle, model.rows(columns).T, trans="T")

    def negative_variance(steps: np.ndarray) -> tuple[float, np.ndarray]:
        u, half = origin + free @ steps, _HALF_STEP * np.eye(len(origin))
        rows = whitened(np.vstack([u, u + half, u - half]))
        here, ahead, behind = rows[:, 0], rows[:, 1 : len(u) + 1], rows[:, len(u) + 1 :]
        slopes = here @ (ahead - behind) / _HALF_STEP  # d(r'r) = 2 r'dr, over two half steps
        return -float(here @ here), -slopes @ free

    along = slope @ free
    inside = {"type": "ineq", "fun": lambda steps: spare - along @ steps, "jac": lambda _steps: -along}
    found = minimize(
        negative_variance,
        np.zeros(free.shape[1]),
        jac=True,
        method="SLSQP",
        constraints=[inside],
        options={"ftol": 1e-14, "maxiter": 200},
    )
    # The search meets a limit to its own tolerance: go back towards the start until every one holds to rounding.
    rise = along @ found.x
    beyond = rise > spare + _ROUNDING
    reach = min([1.0, *(spare[beyond] / rise[beyond])])
    return -negative_variance(reach * found.x)[0]
