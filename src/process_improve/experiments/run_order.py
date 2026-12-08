# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Run orders that are robust to a time trend: how far each effect is confounded with drift, and how to avoid it.

When the runs of an experiment are made one after another, a slow drift in the process (a
catalyst aging, a fouling heat exchanger, an instrument warming up) adds a smooth function of
time to every response. An effect whose column rises and falls with that function is biased by
it. A run order is *trend robust* when the model's columns are orthogonal to the time trends:
then the drift adds nothing to the estimated effects.

The trends are the orthogonal polynomials of the run index :math:`t = 1, \dots, N`: the linear
trend (the centered time count :math:`t - \bar t`), the quadratic trend, the cubic trend, each
orthogonal to the lower ones and to the intercept. A term's exposure to a trend :math:`z` is the
cosine of the angle between its model column :math:`x` and :math:`z`,

.. math::

    \cos\theta = \frac{x^\top z}{\lVert x \rVert \, \lVert z \rVert},

0 when the column is orthogonal to the trend (90 degrees) and 1 when it follows it exactly. This is
the "absolute correlation" Núñez Ares and Goos (2019) tabulate; for a column that does not average
zero, such as a quadratic term's, it is smaller than Pearson's correlation, which centers the column
first.

:func:`trend_robust_run_order` searches for an order of the runs that makes these cosines as
small as possible, the main effects against the linear trend first.

Some factors cost time or money each time their level changes: an oven's temperature, a lot of raw
material. :func:`cost_aware_run_order` keeps the cost of those changes within a budget. An order that
changes a factor rarely is cheap, and it costs information: the runs made between two changes of a
factor share its setting without a reset, so they share an error, and an effect is estimated poorly
from few such stretches. Each costly factor's stretches of unchanged runs are taken as a random effect,

.. math::

    V = \sigma^2 \Bigl(I + \eta \sum_f Z_f Z_f^\top\Bigr),

with :math:`Z_f` the indicator of factor :math:`f`'s stretches and :math:`\eta` the ratio of a
stretch's variance to a run's, and a search looks for the order of largest information
:math:`\log\lvert X^\top V^{-1} X\rvert` among the orders whose changes cost no more than the budget.

Examples
--------
>>> import numpy as np
>>> from process_improve.experiments.run_order import run_order_trends, trend_robust_run_order
>>> design = np.array([[a, b] for a in (-1, 1) for b in (-1, 1)] * 2)  # a 2^2 twice, in standard order
>>> run_order_trends(design, model="main_effects", degree=1)["summary"]["linear"]["main_effects"]["max_cosine"]
0.43643578047198456
>>> found = trend_robust_run_order(design, model="main_effects", degree=1, random_state=1)
>>> found["trends"]["summary"]["linear"]["main_effects"]["max_cosine"] < 1e-12
True
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from process_improve._random import check_random_state

#: The model shorthands, and the classes of term each holds.
RUN_ORDER_MODELS = ("main_effects", "interactions", "quadratic")
TREND_NAMES = ("linear", "quadratic", "cubic", "quartic")
_CLASSES = {"main_effect": "main_effects", "interaction": "interactions", "quadratic": "quadratics"}
_ZERO = 1e-12


def time_trends(n_runs: int, degree: int = 3) -> np.ndarray:
    r"""Return the orthogonal polynomial time trends of the run index, one column per degree, each of unit length.

    Parameters
    ----------
    n_runs : int
        The number of runs, :math:`N`.
    degree : int
        The highest degree, 1 (linear) to 4 (quartic), and at most :math:`N - 1`.

    Returns
    -------
    numpy.ndarray
        An :math:`N \times` ``degree`` array whose column k is the trend of degree k + 1: orthogonal
        to the intercept and to the trends of lower degree. Its sign makes it rise at the last run.
    """
    if not 1 <= degree <= min(len(TREND_NAMES), n_runs - 1):
        raise ValueError(f"degree must be 1 to {min(len(TREND_NAMES), n_runs - 1)} for {n_runs} runs; got {degree}.")
    t = np.arange(n_runs, dtype=float) - (n_runs - 1) / 2
    basis, _ = np.linalg.qr(np.vander(t, degree + 1, increasing=True))
    trends = basis[:, 1:]
    return trends * np.sign(trends[-1])


def _frame(design: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Return the factor columns as a frame of floats, named ``x1``, ``x2``, ... for an array."""
    frame = design if isinstance(design, pd.DataFrame) else pd.DataFrame(np.asarray(design, dtype=float))
    if not isinstance(design, pd.DataFrame):
        frame.columns = [f"x{j + 1}" for j in range(frame.shape[1])]
    return frame.astype(float)


def model_columns(frame: pd.DataFrame, model: str = "quadratic") -> tuple[list[str], list[str], np.ndarray]:
    """Return the model's terms, each one's class and their columns, without the intercept.

    ``"main_effects"`` holds the factors; ``"interactions"`` adds the products of two;
    ``"quadratic"`` adds the square of each factor with three or more levels.
    """
    if model not in RUN_ORDER_MODELS:
        raise ValueError(f"model must be one of {RUN_ORDER_MODELS}; got {model!r}.")
    names = list(frame.columns)
    values = frame.to_numpy(dtype=float)
    terms, kinds, columns = list(names), ["main_effect"] * len(names), [values[:, j] for j in range(len(names))]
    if model != "main_effects":
        for a, b in itertools.combinations(range(len(names)), 2):
            terms.append(f"{names[a]}:{names[b]}")
            kinds.append("interaction")
            columns.append(values[:, a] * values[:, b])
    if model == "quadratic":
        for j, name in enumerate(names):
            if frame[name].round(9).nunique() >= 3:  # a two-level factor has no curvature to estimate
                terms.append(f"I({name}**2)")
                kinds.append("quadratic")
                columns.append(values[:, j] ** 2)
    return terms, kinds, np.column_stack(columns)


def _cosines(columns: np.ndarray, trends: np.ndarray) -> np.ndarray:
    """Return the cosine between each model column (row) and each trend (column); 0 for a column of zeros."""
    lengths = np.linalg.norm(columns, axis=0)
    dots = columns.T @ trends
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(lengths[:, None] > _ZERO, dots / lengths[:, None], 0.0)


def run_order_trends(
    design: pd.DataFrame | np.ndarray,
    model: str = "quadratic",
    degree: int = 3,
    order: list[int] | None = None,
) -> dict[str, Any]:
    r"""Measure how far each term of a model is confounded with the time trends of a run order.

    Parameters
    ----------
    design : DataFrame or numpy.ndarray
        The runs in coded units, one row per run, in the order they are made: one column per
        factor (pass ``runs[["A", "B"]]`` for some columns of a larger frame).
    model : {"main_effects", "interactions", "quadratic"}
        The model whose terms are measured. Default ``"quadratic"``, the full second-order model.
    degree : int
        The highest degree of time trend: 1 (linear) to 4. Default 3, as Núñez Ares and Goos (2019).
    order : list[int] or None
        The order to make the runs in, as 0-based row positions of *design*; the rows' own order
        by default.

    Returns
    -------
    dict[str, Any]
        - ``trends``: the names of the trends measured, ``"linear"`` first;
        - ``terms``: each term with its ``kind`` (``"main_effect"``, ``"interaction"`` or
          ``"quadratic"``) and, by trend, its ``cosine`` with it (signed) and the ``angle``
          between them in degrees;
        - ``summary``: by trend and by class of term (``"main_effects"``, ``"interactions"``,
          ``"quadratics"``), the mean and largest absolute cosine, ``mean_cosine`` and
          ``max_cosine``, and the mean and largest deviation from orthogonality in degrees,
          ``mean_deviation`` and ``max_deviation``;
        - ``time_count_dot``: each term's dot product with the time count :math:`t - \bar t`,
          the linear trend in its natural units;
        - ``level_changes``: how often each factor changes level from one run to the next, and
          ``total_level_changes``, their sum: what the order costs to run.
    """
    frame = _frame(design)
    if order is not None:
        if sorted(order) != list(range(len(frame))):
            raise ValueError(f"order must hold each of the {len(frame)} row positions 0 to {len(frame) - 1} once.")
        frame = frame.iloc[list(order)].reset_index(drop=True)
    terms, kinds, columns = model_columns(frame, model)
    trends = time_trends(len(frame), degree)
    cosines = _cosines(columns, trends)
    angles = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
    names = list(TREND_NAMES[:degree])
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for k, trend in enumerate(names):
        summary[trend] = {}
        for kind, label in _CLASSES.items():
            picked = np.abs(cosines[[i for i, c in enumerate(kinds) if c == kind], k])
            if picked.size:
                deviation = np.degrees(np.arcsin(np.clip(picked, 0.0, 1.0)))
                summary[trend][label] = {
                    "mean_cosine": float(picked.mean()),
                    "max_cosine": float(picked.max()),
                    "mean_deviation": float(deviation.mean()),
                    "max_deviation": float(deviation.max()),
                }
    count = np.arange(len(frame), dtype=float) - (len(frame) - 1) / 2
    changes = {name: int(np.count_nonzero(np.diff(frame[name].to_numpy()) != 0)) for name in frame.columns}
    return {
        "trends": names,
        "terms": [
            {
                "term": term,
                "kind": kind,
                "cosine": dict(zip(names, map(float, cosines[i]), strict=True)),
                "angle": dict(zip(names, map(float, angles[i]), strict=True)),
            }
            for i, (term, kind) in enumerate(zip(terms, kinds, strict=True))
        ],
        "summary": summary,
        "time_count_dot": {term: float(columns[:, i] @ count) for i, term in enumerate(terms)},
        "level_changes": changes,
        "total_level_changes": int(sum(changes.values())),
    }


def _priorities(kinds: list[str], degree: int) -> list[np.ndarray]:
    """Return the (term, trend) cells of each priority: by trend degree, the main effects and then the rest."""
    main = np.array([k == "main_effect" for k in kinds])
    cells = []
    for k in range(degree):
        for rows in (main, ~main):
            mask = np.zeros((len(kinds), degree), dtype=bool)
            mask[rows, k] = True
            if mask.any():
                cells.append(mask)
    return cells


def _score(dots: np.ndarray, lengths: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    """Return the sum of squared cosines in each priority, the most important first."""
    squared = (dots / np.where(lengths > _ZERO, lengths, 1.0)[:, None]) ** 2
    return np.array([squared[mask].sum() for mask in masks])


def _better(a: np.ndarray, b: np.ndarray) -> bool:
    """Say whether score *a* beats *b*: smaller at the first priority where they differ by more than rounding."""
    for x, y in zip(a, b, strict=True):
        if abs(x - y) > 1e-10:
            return bool(x < y)
    return False


def _descend(columns: np.ndarray, trends: np.ndarray, start: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    """Improve an order by exchanging two runs at a time, taking the best exchange, until none helps."""
    order = start.copy()
    lengths = np.linalg.norm(columns, axis=0)
    rows = columns[order]
    dots = rows.T @ trends
    score = _score(dots, lengths, masks)
    while True:
        best, best_pair, best_dots = score, None, None
        for i in range(len(order) - 1):
            # Exchanging the runs at times i and j adds (x_i - x_j) (z_j - z_i)' to the dot products.
            step = rows[i] - rows[i + 1 :]
            gap = trends[i + 1 :] - trends[i]
            for offset in range(len(step)):
                if not step[offset].any():
                    continue
                trial = dots + np.outer(step[offset], gap[offset])
                trial_score = _score(trial, lengths, masks)
                if _better(trial_score, best):
                    best, best_pair, best_dots = trial_score, (i, i + 1 + offset), trial
        if best_pair is None:
            return order
        i, j = best_pair
        order[[i, j]] = order[[j, i]]
        rows[[i, j]] = rows[[j, i]]
        dots, score = best_dots, best


def trend_robust_run_order(
    design: pd.DataFrame | np.ndarray,
    model: str = "quadratic",
    degree: int = 3,
    search: tuple[int, int] = (5, 50),
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    """Search for an order of a design's runs that keeps the model's terms orthogonal to the time trends.

    The terms are taken in priority, a trend of lower degree first, since a slow drift is most
    often close to linear: the main effects against the linear trend, then the interactions and
    quadratic terms against it, then the main effects against the quadratic trend, and so on. An
    order is better than another when its sum of squared cosines is smaller at the first priority
    where the two differ.

    The search is an iterated local search. From each of several random orders, two runs at a
    time are exchanged, the best exchange first, until no exchange helps. The order found is then
    disturbed many times by a few random exchanges and improved again, and a disturbed order
    is kept when it is no worse. The best order found is returned. The search is a heuristic: it
    does not prove that a better order does not exist, as the integer program of Núñez Ares and
    Goos (2019) does, and it may stop short of an order that is orthogonal where one exists.

    Parameters
    ----------
    design : DataFrame or numpy.ndarray
        The runs in coded units, one row per run, in any order: one column per factor.
    model : {"main_effects", "interactions", "quadratic"}
        The model whose terms should be orthogonal to the trends.
    degree : int
        The highest degree of time trend to guard against, 1 (linear) to 4.
    search : tuple[int, int]
        The effort of the search: the number of random starting orders (default 5), and how many
        times each local optimum is disturbed and improved again (default 50).
    random_state : int, numpy.random.Generator or None
        Seeds the starting orders; see :doc:`/development/reproducibility`.

    Returns
    -------
    dict[str, Any]
        ``order``, the 0-based row positions of *design* in the order to run them; ``design``, the
        runs in that order (a frame); and ``trends``, :func:`run_order_trends` of that order.
    """
    rng = check_random_state(random_state)
    n_starts, n_kicks = search
    if n_starts < 1 or n_kicks < 0:
        raise ValueError(f"search needs at least 1 start and 0 or more kicks; got {search}.")
    frame = _frame(design)
    _, kinds, columns = model_columns(frame, model)
    trends = time_trends(len(frame), degree)
    masks = _priorities(kinds, degree)
    lengths = np.linalg.norm(columns, axis=0)

    def score_of(order: np.ndarray) -> np.ndarray:
        return _score(columns[order].T @ trends, lengths, masks)

    best_order, best_score = None, None
    for _ in range(n_starts):
        order = _descend(columns, trends, rng.permutation(len(frame)), masks)
        score = score_of(order)
        for _ in range(n_kicks):
            trial = order.copy()
            for _ in range(int(rng.integers(2, 5))):  # a few random exchanges, to leave the local optimum
                i, j = rng.choice(len(frame), size=2, replace=False)
                trial[[i, j]] = trial[[j, i]]
            trial = _descend(columns, trends, trial, masks)
            trial_score = score_of(trial)
            if not _better(score, trial_score):  # no worse: move on, across a plateau too
                order, score = trial, trial_score
        if best_score is None or _better(score, best_score):
            best_order, best_score = order, score
    assert best_order is not None  # n_starts >= 1 ran the loop
    chosen = [int(i) for i in best_order]
    return {
        "order": chosen,
        "design": frame.iloc[chosen].reset_index(drop=True),
        "trends": run_order_trends(frame, model=model, degree=degree, order=chosen),
    }


#: The most runs :func:`cost_aware_run_order` orders, and :func:`cost_aware_design` designs: each exchange scores the
#: information of the whole design anew. 64 runs take about a second to order with a budget of a few times the
#: cheapest order's cost, and up to 20 s with one that does not bind.
MAX_COSTED_RUNS = 64

#: Starts of the search: orders that go through the costly factors' settings a number of times, and random orders.
_COST_STARTS = 5

#: The most distinct settings of the costly factors whose cheapest order is found exactly.
_EXACT_SETTINGS = 15

#: The largest ratio of a stretch's variance to a run's that the costs take.
_LARGEST_RATIO = 1e6


def cost_aware_run_order(
    design: pd.DataFrame,
    change_cost: Mapping[str, float],
    budget: float,
    *,
    model: str = "quadratic",
    variance_ratio: float = 1.0,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    """Search for the order of a design's runs that holds the most information, its changes within a budget.

    Each change of a costly factor's level, from one run to the next, costs its ``change_cost``; the
    first run's settings cost nothing. The runs between two changes of a factor share its setting without
    a reset, and so share an error: the order is scored by the information of the model's terms under
    those shared errors (see the module's text), not by its cost, which is a limit. The cheapest order
    goes through the distinct settings of the costly factors once each, by the cheapest path between
    them, and leaves each costly factor's effect with few stretches to be judged against; a larger budget
    buys more stretches and more information.

    The search starts from orders that go through the settings on that path once, twice or more, back
    and forth, and from random orders within the budget, and exchanges two runs at a time while an
    exchange keeps the cost within the budget and adds information. It is a heuristic: it does not prove
    that no better order exists. With no costly factor every order holds the same information, and the
    order is that of :func:`trend_robust_run_order`.

    Parameters
    ----------
    design : DataFrame
        The runs in coded units, one row per run and one column per factor, in any order; at most
        :data:`MAX_COSTED_RUNS` runs.
    change_cost : mapping of str to float
        The cost of one change of each costly factor's level, by its column; a factor not named, or of
        cost 0, may change freely.
    budget : float
        The most that the changes may cost, in the units of ``change_cost``.
    model : {"main_effects", "interactions", "quadratic"}
        The model whose terms the order should estimate well, as for :func:`trend_robust_run_order`.
    variance_ratio : float
        The ratio of a stretch's variance to a run's (eta in the module's text), the same for every costly factor, from
        above 0 to 1e6.
    random_state : int, numpy.random.Generator or None
        Seeds the ties of the starting orders; see :doc:`/development/reproducibility`.

    Returns
    -------
    dict[str, Any]
        ``order``, the 0-based row positions of *design* in the order to run them; ``design``, the runs
        in that order, with a column ``<factor>_stretch`` for each costly factor numbering its stretches
        of unchanged runs from 1, the column to analyse it with as a random effect; ``cost``, what the
        changes cost; ``changes``, how many times each costly factor changes; ``cheapest_cost``, the cost
        of the cheapest order (the cheapest there is for up to 15 distinct settings of the costly factors,
        and otherwise the cheapest found); and ``log_information``, the log-determinant of the information.

    Raises
    ------
    ValueError
        If the design is not a frame of finite numbers with 2 to :data:`MAX_COSTED_RUNS` runs, a cost
        names no column or is not a number of 0 or more, the budget or the variance ratio is not a
        positive number (0 is a budget), the design cannot estimate the model, or the budget is below the
        cost of the cheapest order (the message gives that cost).

    Examples
    --------
    >>> import itertools
    >>> import pandas as pd
    >>> from process_improve.experiments import cost_aware_run_order
    >>> cube = pd.DataFrame(list(itertools.product((-1, 1), repeat=3)) * 2, columns=["T", "P", "C"])
    >>> found = cost_aware_run_order(cube, {"T": 10.0}, budget=30.0, model="interactions", random_state=1)
    >>> found["cheapest_cost"], found["cost"] <= 30.0, found["changes"]["T"] <= 3
    (10.0, True, True)
    """
    frame, costly = _costed(design, change_cost, budget, variance_ratio)
    _, _, columns = model_columns(frame, model)
    x = np.column_stack([np.ones(len(frame)), columns])
    rank = int(np.linalg.matrix_rank(x))
    if rank < x.shape[1]:
        raise ValueError(
            f"The design cannot estimate the {model!r} model: its {x.shape[1]} terms are aliased, with rank {rank}."
        )
    if not costly:
        robust = trend_robust_run_order(frame, model=model, degree=min(3, len(frame) - 1), random_state=random_state)
        return _ordered(frame, np.array(robust["order"]), x, {}, variance_ratio, cheapest_cost=0.0)
    rng = check_random_state(random_state)
    levels, costs = frame[list(costly)].to_numpy(), np.array(list(costly.values()))
    settings, setting_of_run = np.unique(levels, axis=0, return_inverse=True)
    path = _cheapest_path(settings, costs)
    cheapest = _change_cost(settings[path], costs)
    if not _within(cheapest, budget):
        raise ValueError(
            f"A budget of {budget:.12g} is below the cost of the cheapest order, {cheapest:.12g}: give a budget of "
            f"{cheapest:.12g} or more."
        )
    # More passes along the path give each costly factor more stretches; a loose budget also leaves room far
    # from them, which random orders reach.
    most = max(1, min(int(np.bincount(setting_of_run.ravel()).max()), int(budget // cheapest)))
    passes = np.unique(np.linspace(1, most, _COST_STARTS).round().astype(int))
    starts = [_passes(setting_of_run.ravel(), path, int(n), rng) for n in passes]
    starts += [rng.permutation(len(frame)) for _ in range(_COST_STARTS)]
    starts = [order for order in starts if _within(_change_cost(levels[order], costs), budget)]
    found = [_exchanged(order, x, levels, costs, budget, variance_ratio, rng) for order in starts]
    best = max(found, key=lambda order: float(_log_information(x[order], levels[order], variance_ratio)))
    return _ordered(frame, best, x, costly, variance_ratio, cheapest_cost=cheapest)


def _within(cost: float, budget: float) -> bool:
    """Return whether a cost keeps the budget, to a tolerance relative to the budget."""
    return cost <= budget + 1e-9 * max(budget, 1.0)


def _costed(
    design: pd.DataFrame, change_cost: Mapping[str, float], budget: float, variance_ratio: float
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Check the arguments; return the design as floats and the costly factors, the costliest first."""
    if not isinstance(design, pd.DataFrame) or not 2 <= len(design) <= MAX_COSTED_RUNS:
        raise ValueError(f"design must be a DataFrame of 2 to {MAX_COSTED_RUNS} runs.")
    if design.columns.duplicated().any():
        raise ValueError("Every column of design needs a name of its own.")
    frame = design.apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Every setting of the design must be a finite number, in coded units.")
    return frame, _checked_costs(list(frame.columns), change_cost, budget, variance_ratio, of="a column of the design")


def _number(value: object) -> bool:
    """Return whether a value is a finite real number, and not a bool."""
    return isinstance(value, Real) and not isinstance(value, bool) and bool(np.isfinite(float(value)))


def _checked_costs(
    names: list[str], change_cost: Mapping[str, float], budget: float, variance_ratio: float, *, of: str
) -> dict[str, float]:
    """Check the costs of changes, the budget and the variance ratio; return the costly factors, the costliest first.

    Factors of the same cost keep the order of ``names``.

    ``of`` says what a factor is to the caller (``"a column of the design"``), for the refusal of a cost.
    """
    if not isinstance(change_cost, Mapping) or not all(
        name in names and _number(cost) and cost >= 0 for name, cost in change_cost.items()
    ):
        raise ValueError(f"change_cost maps each costly factor, {of}, to a cost of 0 or more. Got {change_cost!r}.")
    if not _number(budget) or budget < 0:
        raise ValueError(f"budget must be a finite number of 0 or more. Got {budget!r}.")
    # Above a million, I + ratio * Z Z' is too ill-conditioned to invert reliably.
    if not _number(variance_ratio) or not 0 < variance_ratio <= _LARGEST_RATIO:
        raise ValueError(
            f"variance_ratio must be a number above 0 and at most {_LARGEST_RATIO:g}. Got {variance_ratio!r}."
        )
    # In the factors' order, with their names: tied costs, given in another order, give the same result.
    costly = {name: float(change_cost[name]) for name in names if name in change_cost and change_cost[name] > 0}
    taken = [f"{name}_stretch" for name in costly if f"{name}_stretch" in names]
    if taken:
        raise ValueError(f"{taken[0]!r} is the name of a stretch column in the result: rename the factor that has it.")
    return dict(sorted(costly.items(), key=lambda item: -item[1]))


def _stretches(levels: np.ndarray) -> np.ndarray:
    """Return, for each costly factor (last axis), the stretch of unchanged runs (next-to-last axis) each run is in.

    The stretches are numbered from 0; any leading axes are designs, numbered each on its own.
    """
    changed = levels[..., 1:, :] != levels[..., :-1, :]
    return np.cumsum(np.concatenate([np.zeros_like(changed[..., :1, :]), changed], axis=-2), axis=-2)


def _change_cost(levels: np.ndarray, costs: np.ndarray) -> float:
    """Return what the changes of the costly factors' levels cost, in run order."""
    return float(_stretches(levels)[-1] @ costs)


def _log_information(x: np.ndarray, levels: np.ndarray, variance_ratio: float, ridge: float = 0.0) -> np.ndarray:
    r"""Return log|X' V^-1 X| of the runs in order, each costly factor's stretches sharing an error.

    ``x`` holds the runs' model columns and ``levels`` their costly factors' levels; any leading axes are designs,
    scored together. With :math:`Z` every costly factor's stretch indicators side by side, :math:`V^{-1} = I - Z (I /
    \eta + Z^\top Z)^{-1} Z^\top` (Woodbury), so the solve is of the stretches' size when they are fewer than the runs,
    and of the runs' size, :math:`V = I + \eta Z Z^\top`, otherwise. ``ridge`` is added to the information's diagonal,
    so a design that cannot estimate the model still has a finite score to improve on; without it such a design scores
    minus infinity.
    """
    information = np.swapaxes(x, -1, -2) @ x
    if levels.shape[-1]:
        groups = np.moveaxis(_stretches(levels), -1, 0)
        if sum(int(group.max()) + 1 for group in groups) < x.shape[-2]:
            z = np.concatenate([group[..., None] == np.arange(group.max() + 1) for group in groups], axis=-1)
            totals = np.swapaxes(z, -1, -2) @ x  # each stretch's sum of the model columns
            inner = np.eye(z.shape[-1]) / variance_ratio + np.swapaxes(z, -1, -2) @ z.astype(float)
            information = information - np.swapaxes(totals, -1, -2) @ np.linalg.solve(inner, totals)
        else:  # more stretches than runs: the runs' own solve is the smaller; Z Z' says which runs share a stretch
            shared = sum(group[..., :, None] == group[..., None, :] for group in groups)
            covariance = np.eye(x.shape[-2]) + variance_ratio * shared
            information = np.swapaxes(x, -1, -2) @ np.linalg.solve(covariance, x)
    sign, log_det = np.linalg.slogdet(information + ridge * np.eye(x.shape[-1]))
    return np.where(sign > 0, log_det, -np.inf)


def _cheapest_path(settings: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """Return the order of the distinct settings of the costly factors that costs least to go through.

    The cheapest order of the runs keeps the runs of one setting together, as a change costs the same from
    anywhere, so it is the cheapest path through the settings. Up to :data:`_EXACT_SETTINGS` settings the path
    is the cheapest there is; above, it is a snake shortened by reversing segments, the cheapest found.
    """
    distance = ((settings[:, None, :] != settings[None, :, :]) * costs).sum(axis=2)
    if len(settings) <= _EXACT_SETTINGS:
        return _held_karp(distance)
    return _two_opt(_snake(settings), distance)


def _held_karp(distance: np.ndarray) -> np.ndarray:
    """Return the cheapest path through every setting, from any first one to any last (Held and Karp, 1962)."""
    n = len(distance)
    every = np.arange(n)
    # cost[visited, last]: the cheapest path through the settings of the bit set ``visited`` that ends at ``last``.
    cost = np.full((1 << n, n), np.inf)
    previous = np.zeros((1 << n, n), dtype=int)
    cost[1 << every, every] = 0.0
    for visited in range(1, 1 << n):
        through = cost[visited][:, None] + distance
        before = through.argmin(axis=0)
        unvisited = every[(visited >> every) & 1 == 0]
        extended, reached = visited | (1 << unvisited), through[before[unvisited], unvisited]
        better = reached < cost[extended, unvisited]
        cost[extended[better], unvisited[better]] = reached[better]
        previous[extended[better], unvisited[better]] = before[unvisited][better]
    path, visited = [int(cost[-1].argmin())], (1 << n) - 1
    while visited != 1 << path[-1]:
        visited, path = visited ^ (1 << path[-1]), [*path, int(previous[visited, path[-1]])]
    return np.array(path[::-1])


def _snake(settings: np.ndarray) -> np.ndarray:
    """Return the settings with each factor's levels in turn up and down, within a level of the factor before it.

    A factor's levels run the other way each time, so it keeps its level across a change of the factor before it.
    """
    down = [False] * settings.shape[1]

    def place(rows: np.ndarray, depth: int) -> list[int]:
        if depth == settings.shape[1]:
            return [int(row) for row in rows]
        values = np.unique(settings[rows, depth])
        values, down[depth] = (values[::-1] if down[depth] else values), not down[depth]
        return [row for value in values for row in place(rows[settings[rows, depth] == value], depth + 1)]

    return np.array(place(np.arange(len(settings)), 0))


def _two_opt(path: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Reverse a segment of the path while a reversal makes it cheaper."""

    def link(a: int, b: int) -> float:
        return float(distance[path[a], path[b]]) if a >= 0 and b < len(path) else 0.0

    improved = True
    while improved:
        improved = False
        for i, j in itertools.combinations(range(len(path)), 2):
            if link(i - 1, j) + link(i, j + 1) < link(i - 1, i) + link(j, j + 1) - _ZERO:
                path[i : j + 1] = path[i : j + 1][::-1].copy()
                improved = True
    return path


def _passes(setting_of_run: np.ndarray, path: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return an order that goes along the path of settings ``n`` times, forward and back in turn.

    The runs of each setting are shuffled and dealt to the passes in turn, so a setting with fewer runs than
    passes is left out of the last passes.
    """
    runs = [rng.permutation(np.flatnonzero(setting_of_run == setting)) for setting in range(len(path))]
    return np.array([run for k in range(n) for setting in path[:: 1 - 2 * (k % 2)] for run in runs[setting][k::n]])


def _exchanged(
    order: np.ndarray,
    x: np.ndarray,
    levels: np.ndarray,
    costs: np.ndarray,
    budget: float,
    ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exchange two runs at a time, in a random sequence, while an exchange within the budget adds information."""
    order, score = order.copy(), float(_log_information(x[order], levels[order], ratio))
    improved = True
    while improved:
        improved = False
        for i, j in rng.permutation(list(itertools.combinations(range(len(order)), 2))):
            trial = order.copy()
            trial[[i, j]] = trial[[j, i]]
            if not _within(_change_cost(levels[trial], costs), budget):
                continue
            trial_score = float(_log_information(x[trial], levels[trial], ratio))
            if trial_score > score + 1e-9:
                order, score, improved = trial, trial_score, True
    return order


def _ordered(
    frame: pd.DataFrame,
    order: np.ndarray,
    x: np.ndarray,
    costly: dict[str, float],
    variance_ratio: float,
    *,
    cheapest_cost: float,
) -> dict[str, Any]:
    """Return the order, the runs in it with their stretches, and what it costs and holds."""
    names = list(costly)
    levels = frame[names].to_numpy()[order]
    stretches = _stretches(levels) if names else np.zeros((len(order), 0), dtype=int)
    runs = frame.iloc[order].reset_index(drop=True)
    runs = runs.assign(**{f"{name}_stretch": stretches[:, k] + 1 for k, name in enumerate(names)})
    return {
        "order": [int(i) for i in order],
        "design": runs,
        "cost": _change_cost(levels, np.array(list(costly.values()))) if names else 0.0,
        "changes": {name: int(stretches[-1, k]) for k, name in enumerate(names)},
        "cheapest_cost": cheapest_cost,
        "log_information": float(_log_information(x[order], levels, variance_ratio)),
    }
