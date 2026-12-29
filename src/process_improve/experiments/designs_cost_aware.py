# (c) Kevin Dunn, 2010-2026. MIT License.
r"""A design and its run order, chosen together within a budget for runs and for changes of costly factors.

Each run costs ``run_cost``, and each change of a costly factor's level, from one run to the next, costs that
factor's ``change_cost``. The total,

.. math::

    \text{run cost} \times N + \sum_f \text{change cost}_f \times (\text{changes of } f),

stays within the budget. The runs between two changes of a costly factor share its setting without a reset, and
so share an error (see :mod:`~process_improve.experiments.run_order`): each costly factor has its own stretches
of unchanged runs, :math:`V = \sigma^2 (I + \eta \sum_f Z_f Z_f^\top)`, and the stretches of two costly factors
cross when they change at different runs (a staggered-level design). A design and its order are judged together
on :math:`\log\lvert X^\top V^{-1} X\rvert`, which has no closed form for crossed stretches: a candidate that
moves the stretches is scored by a solve of the stretches' size, and one that leaves them as they are by a
rank-two update, with no solve.

The search is a coordinate exchange over the ordered runs, as for a split-plot design
(:mod:`~process_improve.experiments.designs_split_plot`): each stretch's setting of each costly factor, and each run's
setting of each factor, taken in a random order, is replaced by the level that adds the most information while the total
cost keeps the budget. A run's setting of a costly factor moves where that factor changes, so the stretches move during
the search. It starts from runs that go through the cheapest estimable settings of the costly factors once, twice or
more, back and forth, and it is repeated for a few numbers of runs between the fewest the model needs and the most the
budget pays for.
"""

from __future__ import annotations

import heapq
import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from process_improve._random import check_random_state
from process_improve.experiments.designs import generate_design
from process_improve.experiments.designs_split_plot import _build_model, _settings
from process_improve.experiments.factor import Factor, FactorType
from process_improve.experiments.run_order import (
    MAX_COSTED_RUNS,
    RUN_ORDER_MODELS,
    _change_cost,
    _checked_costs,
    _log_information,
    _number,
    _stretches,
    _within,
    model_columns,
    trend_robust_run_order,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from process_improve.experiments.designs_split_plot import _Model

#: Numbers of runs searched, at most, from the fewest the model needs to the most the budget pays for.
_RUN_COUNTS = 4

#: Starts of the search: runs that go through the cheapest settings of the costly factors 1 or more times.
_STARTS = 10

#: Starts for each number of runs when several are searched; the best number of runs takes the rest of the starts.
_FIRST_STARTS = 3

#: The most settings of the costly factors (2 levels each, 3 for a quadratic model) whose cheapest estimable path
#: is found exactly; above, the path is chosen one setting at a time.
_EXACT_GRID = 9

#: Most passes over the coordinates in one start.
_MAX_PASSES = 100

#: Ridge, per run, added to the information while searching, so a singular start has a finite score.
_RIDGE = 1e-9

#: A change is kept when it adds more than this fraction of the score's size.
_IMPROVEMENT = 1e-10


def cost_aware_design(  # noqa: PLR0913
    factors: list[Factor],
    change_cost: Mapping[str, float],
    budget: float,
    *,
    run_cost: float = 1.0,
    n_runs: int | None = None,
    model: str = "quadratic",
    variance_ratio: float = 1.0,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    """Search for a design and its run order of the most information whose runs and changes keep a budget.

    Each run costs ``run_cost`` and each change of a costly factor's level costs its ``change_cost``; the first
    run's settings cost nothing to set. The runs between two changes of a costly factor share an error, so the
    design is scored by the information of the model's terms under those shared errors (see the module's text),
    and the budget is a limit. With no costly factor the design is that of
    :func:`~process_improve.experiments.generate_design` (D-optimal, of as many runs as the budget pays for) in
    the order of :func:`~process_improve.experiments.trend_robust_run_order`. With one costly factor its stretches
    are the whole plots of a split-plot design, of sizes the search chooses.

    It is a heuristic: it does not prove that no better design exists. A search that reaches 64 runs with several
    costly factors takes tens of seconds, and with no costly factor, the trend-robust order of 64 runs as long.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors, coded from -1 to +1. A categorical factor of two levels is given as a continuous one.
    change_cost : mapping of str to float
        The cost of one change of each costly factor's level, by its name; a factor not named, or of cost 0, may
        change freely.
    budget : float
        The most that the runs and the changes may cost together. A cost within a relative 1e-9 of it keeps it, so
        that a budget equal to a cost summed in another order is not refused.
    run_cost : float
        The cost of one run, in the units of ``change_cost``; 0 when only the changes cost.
    n_runs : int or None
        The number of runs. None searches for the number that holds the most information within the budget, up to
        :data:`~process_improve.experiments.run_order.MAX_COSTED_RUNS`.
    model : {"main_effects", "interactions", "quadratic"}
        The model whose terms the design should estimate well.
    variance_ratio : float
        The ratio of a stretch's variance to a run's, the same for every costly factor, from above 0 to 1e6. The
        default here is 1.0 for a quadratic model; a split-plot design of ``generate_design`` takes 0.5 and an
        interactions model.
    random_state : int, numpy.random.Generator or None
        Seeds the starts and the sequence of exchanges; see :doc:`/development/reproducibility`.

    Returns
    -------
    dict[str, Any]
        ``design``, the runs in the order to make them, in coded units, with a column ``<factor>_stretch`` for each
        costly factor numbering its stretches of unchanged runs from 1, the column to analyse it with as a random
        effect; ``n_runs``; ``cost``, what the runs and the changes cost; ``changes``, how many times each costly
        factor changes; ``cheapest_cost``, the cost of the cheapest design, of ``n_runs`` runs when that is given,
        that estimates the model (the cheapest
        there is when the costly factors have no interaction or square among them, or up to 9 settings between
        them, and otherwise that of a path of settings chosen one at a time); and ``log_information``, the
        log-determinant of the information.

    Raises
    ------
    ValueError
        If a factor is not continuous or two share a name, a cost names no factor or is not a number of 0 or more,
        the budget, the run cost or the variance ratio is not a finite number in its range, the model has more terms
        than :data:`~process_improve.experiments.run_order.MAX_COSTED_RUNS`, ``n_runs`` is not a whole number from
        the model's terms to that number, the budget is below the cost of the
        cheapest design (the message gives that cost), or no design the search finds estimates the model.

    Examples
    --------
    >>> from process_improve.experiments import Factor, cost_aware_design
    >>> factors = [Factor(name=name, low=-1, high=1) for name in ("T", "P", "C")]
    >>> found = cost_aware_design(factors, {"T": 10.0}, budget=50.0, n_runs=12, model="main_effects", random_state=1)
    >>> found["cheapest_cost"], found["cost"] <= 50.0, found["n_runs"]
    (22.0, True, 12)
    """
    names = _check_factors(factors)
    costly = _checked_costs(names, change_cost, budget, variance_ratio, of="a factor")
    if not _number(run_cost) or run_cost < 0:
        raise ValueError(f"run_cost must be a finite number of 0 or more. Got {run_cost!r}.")
    if model not in RUN_ORDER_MODELS:
        raise ValueError(f"model must be one of {RUN_ORDER_MODELS}; got {model!r}.")
    terms = _build_model(factors, model)
    n_terms = _checked_terms(len(terms.parts), model, n_runs)
    rng = check_random_state(random_state)
    columns = [names.index(name) for name in costly]
    costs = np.array(list(costly.values()))
    path = _cheapest_settings(terms, columns, costs) if costly else np.zeros((1, 0), dtype=int)
    path_cost = _change_cost(path, costs) if costly else 0.0
    fewest = n_runs or max(n_terms, len(path))
    cheapest = run_cost * fewest + path_cost
    if not _within(cheapest, budget):
        of = f"of {n_runs} runs " if n_runs else ""
        raise ValueError(
            f"A budget of {budget:.12g} is below the cost of the cheapest design {of}that estimates the {model!r} "
            f"model, {cheapest:.12g}: give a budget of {cheapest:.12g} or more."
        )
    most = n_runs or _most_runs(budget - path_cost, run_cost)
    if not costly:
        return _without_costs(factors, most, run_cost, model, cheapest, rng)

    def score(levels: np.ndarray) -> float:
        return float(_log_information(terms.rows(levels), levels[:, columns], variance_ratio))

    def search(n: int, count: int) -> np.ndarray:
        spend = budget - run_cost * n
        starts = _starts(terms, path, n, int(spend // path_cost), columns, rng, count)
        return max((_climb(terms, start, columns, costs, spend, variance_ratio, rng) for start in starts), key=score)

    # A run that costs nothing adds information, so the most runs are best; otherwise a few numbers of runs are
    # searched from a few starts each, and the best of them from the rest of the starts.
    counts = [most] if run_cost == 0 else np.unique(np.linspace(fewest, most, _RUN_COUNTS).round().astype(int))
    found = {int(n): search(int(n), _FIRST_STARTS if len(counts) > 1 else _STARTS) for n in counts}
    best = max(found.values(), key=score)
    if len(counts) > 1:
        best = max(best, search(len(best), _STARTS - _FIRST_STARTS), key=score)
    model_columns = terms.rows(best)
    # By the rank: the log det of a singular information matrix is minus infinity or a finite number, as the BLAS rounds
    if np.linalg.matrix_rank(model_columns) < model_columns.shape[1]:
        raise ValueError(f"No design the search found within a budget of {budget:.12g} estimates the {model!r} model.")
    runs = pd.DataFrame(_settings(terms, best, factors), columns=names)
    stretches = _stretches(best[:, columns]) + 1
    return {
        "design": runs.assign(**{f"{name}_stretch": stretches[:, k] for k, name in enumerate(costly)}),
        "n_runs": len(best),
        "cost": run_cost * len(best) + _change_cost(best[:, columns], costs),
        "changes": {name: int(stretches[-1, k] - 1) for k, name in enumerate(costly)},
        "cheapest_cost": cheapest,
        "log_information": score(best),
    }


def _check_factors(factors: list[Factor]) -> list[str]:
    """Return the factors' names; refuse an empty list, a factor that is not continuous, or a name used twice."""
    if not isinstance(factors, list) or not factors or not all(isinstance(f, Factor) for f in factors):
        raise ValueError("factors must be a list of at least one Factor.")
    names = [f.name for f in factors]
    if len(set(names)) < len(names):
        raise ValueError("Every factor needs a name of its own.")
    if any(f.type != FactorType.continuous for f in factors):
        raise ValueError(
            "cost_aware_design takes continuous factors; give a categorical factor of two levels as a continuous one."
        )
    return names


def _checked_terms(n_terms: int, model: str, n_runs: int | None) -> int:
    """Return the number of the model's terms; refuse more than a design may have runs, or ``n_runs`` out of range."""
    if n_terms > MAX_COSTED_RUNS:
        raise ValueError(
            f"The {model!r} model of these factors has {n_terms} terms, more than the {MAX_COSTED_RUNS} runs a design "
            "may have here: use fewer factors or a smaller model."
        )
    whole = isinstance(n_runs, (int, np.integer)) and not isinstance(n_runs, bool)
    if n_runs is not None and not (whole and n_terms <= n_runs <= MAX_COSTED_RUNS):
        raise ValueError(
            f"n_runs must be a whole number from the model's {n_terms} terms to {MAX_COSTED_RUNS}. Got {n_runs!r}."
        )
    return n_terms


def _most_runs(spend: float, run_cost: float) -> int:
    """Return the most runs a budget pays for, to a tolerance relative to it, at most MAX_COSTED_RUNS."""
    if run_cost == 0:
        return MAX_COSTED_RUNS
    return min(MAX_COSTED_RUNS, int(np.floor(spend / run_cost * (1 + 1e-9) + 1e-9)))


def _without_costs(
    factors: list[Factor], n_runs: int, run_cost: float, model: str, cheapest: float, rng: np.random.Generator
) -> dict[str, Any]:
    """Return the D-optimal design of ``generate_design`` in the trend-robust order: no change costs anything."""
    names = [f.name for f in factors]
    result = generate_design(factors, design_type="d_optimal", budget=n_runs, model_type=model, random_state=rng)
    frame = pd.DataFrame(result.design[names]).astype(float).reset_index(drop=True)
    order = trend_robust_run_order(frame, model=model, degree=min(3, len(frame) - 1), random_state=rng)["order"]
    runs = frame.iloc[order].reset_index(drop=True)
    x = np.column_stack([np.ones(len(runs)), model_columns(runs, model)[2]])
    return {
        "design": runs,
        "n_runs": len(runs),
        "cost": run_cost * len(runs),
        "changes": {},
        "cheapest_cost": cheapest,
        "log_information": float(_log_information(x, np.zeros((len(runs), 0)), 1.0)),
    }


def _cheapest_settings(terms: _Model, columns: list[int], costs: np.ndarray) -> np.ndarray:
    """Return the path of the costly factors' settings (as level indices) of least change cost that estimates them.

    The terms of the costly factors alone need distinct settings of them that estimate those terms; the path goes
    through such settings once each. Two levels of each costly factor are enough for a model without squares, three with
    them, and which levels does not change the cost. With no interaction or square among the costly factors, each needs
    only to change once, so the path raises them one at a time. Otherwise, for up to :data:`_EXACT_GRID` settings, the
    cheapest path whose settings estimate the terms is found by Dijkstra's search over the settings visited so far;
    above, the path takes the settings one at a time (see :func:`_greedy_path`).
    """
    squares = bool((terms.parts[:, columns] == 2).any())
    levels = np.array([_levels_of(terms, j, (-1.0, 0.0, 1.0) if squares else (-1.0, 1.0)) for j in columns])
    if not squares and (terms.parts[:, columns] > 0).sum(axis=1).max() <= 1:  # no interaction among them
        raised = np.tri(len(columns) + 1, len(columns), k=-1, dtype=bool)  # row k raises the first k factors
        return np.where(raised, levels[:, -1], levels[:, 0])
    grid = np.array(list(itertools.product(*levels)))
    distance = ((grid[:, None, :] != grid[None, :, :]) * costs).sum(axis=2)
    own = np.flatnonzero((np.delete(terms.parts, columns, axis=1) == 0).all(axis=1))  # the costly factors' terms
    full = np.zeros((len(grid), len(terms.choices)), dtype=int)
    full[:, columns] = grid
    rows = terms.rows(full)[:, own]
    if len(grid) > _EXACT_GRID:
        return grid[_greedy_path(distance, rows)]
    return grid[_dijkstra(distance, lambda seen: np.linalg.matrix_rank(rows[seen]) == len(own))]


def _greedy_path(distance: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Return a path from the first point that goes each time to the cheapest point that adds to the rank of its rows.

    shortcut: not the cheapest path, only one that estimates the terms; an exact search above 9 settings would need
    a bound on the paths it keeps.
    """
    path = [0]
    while np.linalg.matrix_rank(rows[path]) < rows.shape[1]:
        rank = np.linalg.matrix_rank(rows[path])
        adding = [q for q in range(len(rows)) if np.linalg.matrix_rank(rows[[*path, q]]) > rank]
        path.append(min(adding, key=lambda q: distance[path[-1], q]))
    return np.array(path)


def _levels_of(terms: _Model, column: int, values: tuple[float, ...]) -> list[int]:
    """Return the indices of a continuous factor's levels that take the given coded values."""
    return [int(np.flatnonzero(np.isclose(terms.settings[column], value))[0]) for value in values]


def _dijkstra(distance: np.ndarray, done: Callable[[list[int]], bool]) -> np.ndarray:
    """Return the cheapest path through distinct points whose visited points satisfy ``done``, from any first one.

    ``done`` must hold for all the points together, so the search ends.
    """
    n = len(distance)
    heap = [(0.0, 1 << point, point) for point in range(n)]
    cost: dict[tuple[int, int], float] = {(seen, last): 0.0 for _, seen, last in heap}
    before: dict[tuple[int, int], tuple[int, int]] = {}
    while True:
        spent, seen, last = heapq.heappop(heap)
        if spent > cost[seen, last]:
            continue
        visited = [point for point in range(n) if seen >> point & 1]
        if done(visited):
            path, state = [last], (seen, last)
            while state in before:
                state = before[state]
                path.append(state[1])
            return np.array(path[::-1])
        for point in sorted(set(range(n)) - set(visited)):
            state, reached = (seen | 1 << point, point), spent + float(distance[last, point])
            if reached < cost.get(state, np.inf):
                cost[state], before[state] = reached, (seen, last)
                heapq.heappush(heap, (reached, *state))


def _starts(
    terms: _Model,
    path: np.ndarray,
    n_runs: int,
    affordable: int,
    columns: list[int],
    rng: np.random.Generator,
    count: int,
) -> list[np.ndarray]:
    """Return starts: runs that go along the path of costly settings 1 or more times, forth and back in turn.

    Each pass costs the path's changes, as a pass back starts where the one before ended, so the budget pays for
    ``affordable`` passes. The runs are dealt to the settings on the way in stretches of sizes that differ by at
    most one, and the other factors' levels are drawn at random.
    """
    most = max(1, min(affordable, n_runs // len(path)))
    starts = []
    for passes in np.linspace(1, most, count).round().astype(int):
        way = np.concatenate([path[:: 1 - 2 * (k % 2)] for k in range(passes)])
        way = way[np.r_[True, (way[1:] != way[:-1]).any(axis=1)]]  # a pass back starts where the last one ended
        sizes = np.full(len(way), n_runs // len(way))
        sizes[rng.choice(len(way), n_runs % len(way), replace=False)] += 1
        levels = np.column_stack([rng.integers(choices, size=n_runs) for choices in terms.choices])
        levels[:, columns] = np.repeat(way, sizes, axis=0)
        starts.append(levels)
    return starts


def _climb(
    terms: _Model,
    levels: np.ndarray,
    columns: list[int],
    costs: np.ndarray,
    spend: float,
    ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    r"""Exchange coordinates while one adds information and the changes keep within ``spend``; return the runs.

    The coordinates are each stretch's setting of each costly factor and each run's setting of each factor, taken in a
    random order on each pass. A change of a free factor's setting in one run leaves the stretches, and so :math:`W =
    V^{-1}`, as they are: with :math:`d` the change of the run's model row and :math:`a` the run's row of :math:`W X`,
    the information becomes :math:`M + a d^\top + d a^\top + W_{rr} d d^\top`, which scores its candidates without a
    solve.
    """
    ridge = _RIDGE * len(levels) * np.eye(len(terms.parts))
    free = [j for j in range(levels.shape[1]) if j not in columns]
    x, w = terms.rows(levels), _inverse_covariance(levels[:, columns], ratio)
    wx = w @ x
    information = x.T @ wx + ridge
    score = float(np.linalg.slogdet(information)[1])
    improved, passes = True, 0
    while improved and passes < _MAX_PASSES:
        improved, passes = False, passes + 1
        stretches = _stretches(levels[:, columns])
        moves = [
            (np.flatnonzero(stretches[:, k] == stretch), j)
            for k, j in enumerate(columns)
            for stretch in range(stretches[-1, k] + 1)
        ]
        moves += [(np.array([r]), j) for r in range(len(levels)) for j in range(levels.shape[1])]
        for move in rng.permutation(len(moves)):
            runs, j = moves[move]
            trial = np.repeat(levels[None], terms.choices[j], axis=0)
            trial[:, runs, j] = np.arange(terms.choices[j])[:, None]
            if j in free:
                r = runs[0]
                d, a = terms.rows(trial[:, r]) - x[r], wx[r]
                outer = a[:, None] * d[:, None, :]
                sign, log_det = np.linalg.slogdet(
                    information + outer + np.swapaxes(outer, -1, -2) + w[r, r] * d[:, :, None] * d[:, None, :]
                )
                scores = np.where(sign > 0, log_det, -np.inf)
            else:
                kept = _stretches(trial[..., columns])[:, -1] @ costs <= spend + 1e-9 * max(spend, 1.0)
                scores = np.full(len(trial), -np.inf)  # a candidate over the budget is not scored
                scores[kept] = _log_information(terms.rows(trial[kept]), trial[kept][..., columns], ratio, ridge[0, 0])
            best = int(np.argmax(scores))
            if scores[best] > score + _IMPROVEMENT * max(1.0, abs(score)):
                levels, score, improved = trial[best], float(scores[best]), True
                x = terms.rows(levels)
                if j not in free:
                    w = _inverse_covariance(levels[:, columns], ratio)
                wx = w @ x
                information = x.T @ wx + ridge
    return levels


def _inverse_covariance(levels: np.ndarray, ratio: float) -> np.ndarray:
    """Return :math:`V^{-1}` of runs with the costly factors' levels given, each factor's stretches sharing an error."""
    groups = _stretches(levels)
    shared = sum(group[:, None] == group[None, :] for group in groups.T)
    return np.linalg.inv(np.eye(len(levels)) + ratio * shared)
