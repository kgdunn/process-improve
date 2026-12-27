# (c) Kevin Dunn, 2010-2026. MIT License.
"""Desirability functions, shared by the optimizer and the plots.

A goal has one of two shapes. ``"linear"``, the default, is the ramp of Derringer and
Suich: 0 at or beyond a limit, 1 at the target or the acceptable limit, and a power of
a straight line between them. ``"smooth"`` is the curve of Harrington, which has no
corner and never reaches 0, so a search can always tell which way is better:

- to a target, ``d = exp(-|z| ** exponent)``, where ``z`` is the distance from the
  target as a fraction of the distance from the target to the limit on that side.
  It is 1 at the target and ``exp(-1)``, about 0.37, at each limit;
- to maximize or minimize, ``d = exp(-exp(-(b0 + b1 * y)))``, with ``b0`` and ``b1``
  set by the desirability at ``low`` and the desirability at ``high``.

With a smooth shape ``low`` and ``high`` are therefore specification limits, at which a
response is at the edge of acceptable, and not the values at which the desirability
reaches 0.

Two quantities in this module are easy to confuse, so they are named apart:

*weight*
    The exponent that shapes an *individual* desirability ramp, per response.
    A weight of 1 gives a linear ramp from 0 to 1 across the acceptable range.
    A weight above 1 concentrates desirability near the good end, so only
    values close to the target score well. A weight below 1 flattens the ramp,
    so anything inside the range scores nearly as well as the target.

*importance*
    The exponent applied when the individual desirabilities are combined into
    the composite. It sets how much one response counts relative to another,
    and it has no effect on any individual ramp.

*in range*
    A goal that limits a response instead of scoring it: its desirability is 1 inside the limits and 0
    outside. It makes the composite 0 when it is not met, and it is left out
    of the geometric mean when it is (see :func:`overall_desirability`).

This module was previously duplicated in ``optimization.py`` and in
``visualization/plots/optimization_plots.py``, and the two copies drifted.
It now holds the union of their behavior: asymmetric target weights from the
plotting copy, and the strict argument checking from the optimizer copy.

References
----------
Derringer, G. and Suich, R. (1980). "Simultaneous Optimization of Several
Response Variables", *Journal of Quality Technology*, **12**, 214-219.

Harrington, E. C. (1965). "The Desirability Function", *Industrial Quality
Control*, **21** (10), 494-498.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "check_goal",
    "check_importances",
    "composite_desirability",
    "desirability_maximize",
    "desirability_minimize",
    "desirability_smooth",
    "desirability_smooth_target",
    "desirability_target",
    "individual_desirability",
    "overall_desirability",
]

#: The goals that score a response. An ``"in_range"`` goal only limits one.
SCORED_GOALS = ("maximize", "minimize", "target")

#: The desirability of a smooth goal at a specification limit: Harrington's ``exp(-1)``.
AT_SPECIFICATION_LIMIT = float(np.exp(-1.0))
#: The desirability a smooth ``"maximize"`` or ``"minimize"`` goal takes at its acceptable limit, unless the goal
#: gives one. The curve only approaches 1, so "fully acceptable" has to be a value below it.
AT_ACCEPTABLE_LIMIT = 0.99
#: The keys that set a smooth curve, which a linear ramp does not take.
_SMOOTH_KEYS = ("exponent", "desirability_at_low", "desirability_at_high")
#: How far past 1 a desirability given may be, by rounding.
_PAST_ONE = 1e-9
#: ``exp`` overflows a float a little past this, long after ``exp(-exp(...))`` has reached 0.
_LARGEST_EXPONENT = 700.0


def desirability_maximize(y: float, low: float, high: float, weight: float = 1.0) -> float:
    """One-sided desirability for maximization.

    Parameters
    ----------
    y : float
        Predicted response value.
    low : float
        Value at or below which the response is unacceptable, d = 0.
    high : float
        Value at or above which the response is fully acceptable, d = 1.
    weight : float
        Exponent shaping the ramp between *low* and *high*. See the module
        docstring for how this differs from importance.

    Returns
    -------
    float
        Desirability in [0, 1].
    """
    if y <= low:
        return 0.0
    if y >= high:
        return 1.0
    return ((y - low) / (high - low)) ** weight


def desirability_minimize(y: float, low: float, high: float, weight: float = 1.0) -> float:
    """One-sided desirability for minimization.

    Parameters
    ----------
    y : float
        Predicted response value.
    low : float
        Value at or below which the response is fully acceptable, d = 1.
    high : float
        Value at or above which the response is unacceptable, d = 0.
    weight : float
        Exponent shaping the ramp between *low* and *high*.

    Returns
    -------
    float
        Desirability in [0, 1].
    """
    if y <= low:
        return 1.0
    if y >= high:
        return 0.0
    return ((high - y) / (high - low)) ** weight


def desirability_target(
    y: float,
    low: float,
    target: float,
    high: float,
    weight_low: float = 1.0,
    weight_high: float = 1.0,
) -> float:
    """Two-sided desirability for a target value.

    Ramps up from *low* to *target*, then back down from *target* to *high*.
    Values outside ``[low, high]`` score zero.

    Parameters
    ----------
    y : float
        Predicted response value.
    low, target, high : float
        Lower bound, most desirable value, and upper bound.
    weight_low : float
        Exponent shaping the rising side, below the target.
    weight_high : float
        Exponent shaping the falling side, above the target.

    Returns
    -------
    float
        Desirability in [0, 1].
    """
    if y <= low or y >= high:
        return 0.0
    if y <= target:
        return ((y - low) / (target - low)) ** weight_low
    return ((high - y) / (high - target)) ** weight_high


def desirability_smooth(
    y: float, low: float, high: float, desirability_at_low: float, desirability_at_high: float
) -> float:
    """Smooth one-sided desirability: Harrington's ``exp(-exp(-(b0 + b1 * y)))``.

    The two constants are those of the one curve of this form that passes through the
    two points given. It rises with *y* when *desirability_at_high* is the larger, to
    maximize, and falls when it is the smaller, to minimize. It approaches 0 and 1 and
    reaches neither.

    Parameters
    ----------
    y : float
        Predicted response value.
    low, high : float
        The two response values at which the desirability is given, ``low < high``.
    desirability_at_low, desirability_at_high : float
        The desirability at *low* and at *high*, each strictly between 0 and 1, and
        not equal.

    Returns
    -------
    float
        Desirability in [0, 1]: 0.0 or 1.0 only where the curve is closer to it than a float can show.
    """
    at_low = -np.log(-np.log(desirability_at_low))
    at_high = -np.log(-np.log(desirability_at_high))
    scaled = at_low + (at_high - at_low) * ((y - low) / (high - low))  # divided first: a far y stays a float
    return _double_exponential(-scaled)


def smooth_scale(goal: dict[str, Any]) -> tuple[float, float]:
    """Return ``(b0, b1)`` of a checked smooth goal to maximize or minimize: ``d = exp(-exp(-(b0 + b1 * y)))``."""
    low, high = float(goal["low"]), float(goal["high"])
    at_low, at_high = (-float(np.log(-np.log(d))) for d in _desirabilities_at_limits(goal))
    per_unit = (at_high - at_low) / (high - low)
    return at_low - per_unit * low, per_unit


def desirability_smooth_target(y: float, low: float, target: float, high: float, exponent: float = 2.0) -> float:
    """Smooth two-sided desirability: Harrington's ``exp(-|z| ** exponent)``.

    ``z`` is the distance of *y* from *target* as a fraction of the distance from
    *target* to the limit on that side, so the desirability is 1 at the target and
    ``exp(-1)`` at each limit. With the target midway between the limits this is
    Harrington's function; elsewhere each side is scaled by its own distance.

    Parameters
    ----------
    y : float
        Predicted response value.
    low, target, high : float
        Lower specification limit, most desirable value, and upper specification limit.
    exponent : float
        How flat the curve is about the target, and how steep at the limits. With 2 it
        is the bell of a normal density. A larger exponent holds the desirability near
        1 over more of the range and drops it faster at the limits. At 1 or below the
        curve has a corner at the target.

    Returns
    -------
    float
        Desirability in [0, 1].
    """
    if y == target:
        return 1.0
    distance = (target - y) / (target - low) if y < target else (y - target) / (high - target)
    return _double_exponential(exponent * float(np.log(distance)))


def _double_exponential(exponent: float) -> float:
    """Return ``exp(-exp(exponent))``, which is 0.0 where the inner ``exp`` would overflow."""
    return float(np.exp(-np.exp(min(exponent, _LARGEST_EXPONENT))))


def _smooth_desirability(y: float, goal: dict[str, Any]) -> float:
    """Desirability of *y* for a checked goal of smooth shape."""
    low, high = float(goal["low"]), float(goal["high"])
    if goal["goal"] == "target":
        return desirability_smooth_target(y, low, float(goal["target"]), high, float(goal.get("exponent", 2.0)))
    return desirability_smooth(y, low, high, *_desirabilities_at_limits(goal))


def _desirabilities_at_limits(goal: dict[str, Any]) -> tuple[float, float]:
    """Return the desirability of a smooth one-sided goal at ``low`` and at ``high``: the goal's, or the default."""
    poor, good = AT_SPECIFICATION_LIMIT, AT_ACCEPTABLE_LIMIT
    at_low, at_high = (poor, good) if goal["goal"] == "maximize" else (good, poor)
    return float(goal.get("desirability_at_low", at_low)), float(goal.get("desirability_at_high", at_high))


def individual_desirability(y: float, goal: dict[str, Any]) -> float:
    """Desirability of one predicted response, given its goal.

    Parameters
    ----------
    y : float
        Predicted response value.
    goal : dict
        Keys: ``goal`` (one of ``"maximize"``, ``"minimize"``, ``"target"``,
        ``"in_range"``), ``low``, ``high``, ``target`` (required for a target
        goal), ``weight``, and optionally ``weight_high`` to make a target goal
        asymmetric. When ``weight_high`` is absent, ``weight`` applies to both
        sides. An ``"in_range"`` goal scores 1 from ``low`` to ``high`` and 0
        outside, and takes no weight. ``shape="smooth"`` replaces the ramp with
        Harrington's curve: see :func:`desirability_smooth_target` for a target
        goal, which takes ``exponent`` (default 2), and :func:`desirability_smooth`
        for the other two, which take ``desirability_at_low`` and
        ``desirability_at_high``. The defaults are ``exp(-1)`` at the limit the
        response should stay clear of and 0.99 at the other. A smooth goal takes
        no weight.

    Returns
    -------
    float
        Desirability in [0, 1].

    Raises
    ------
    ValueError
        If the goal is malformed; see :func:`check_goal`.
    """
    check_goal(goal)
    goal_type = goal["goal"]
    low = goal["low"]
    high = goal["high"]
    weight = goal.get("weight", 1.0)

    if goal_type == "in_range":
        return 1.0 if low <= y <= high else 0.0
    if goal.get("shape", "linear") == "smooth":
        return _smooth_desirability(y, goal)
    if goal_type == "maximize":
        return desirability_maximize(y, low, high, weight)
    if goal_type == "minimize":
        return desirability_minimize(y, low, high, weight)
    return desirability_target(y, low, goal["target"], high, weight, goal.get("weight_high", weight))


def check_goal(goal: dict[str, Any]) -> None:
    """Check that a desirability goal is one Derringer and Suich, or Harrington, define.

    The ramps need finite limits with ``low < high``, a target strictly between
    them, and positive exponents. Outside that, the ramp either never reaches 1
    (a target outside the limits), turns into a step (swapped limits), or leaves
    [0, 1] altogether (a negative weight), and the optimizer would chase it
    without complaint. A smooth curve needs the same limits and target, a
    positive exponent, and two desirabilities strictly between 0 and 1 that
    rise for a goal to maximize and fall for one to minimize.

    Parameters
    ----------
    goal : dict
        A goal as :func:`individual_desirability` takes it. ``goal["response"]``,
        when present, names the response in the error message.

    Raises
    ------
    ValueError
        If ``goal`` is missing or unrecognized, ``low`` or ``high`` is missing or
        not finite, ``low >= high``, a target goal has no target or one outside
        ``(low, high)``, ``weight`` / ``weight_high`` is not positive, or an
        ``"in_range"`` goal has a weight, which has no ramp to shape there. Also if
        ``shape`` is not ``"linear"`` or ``"smooth"``, a key belongs to the other
        shape, or a smooth goal's ``exponent`` or desirabilities at the limits
        cannot give its curve.
    """
    where = f" for response {goal['response']!r}" if goal.get("response") is not None else ""
    if "goal" not in goal:
        msg = (
            f"Goal dict{where} is missing the required 'goal' key. Use 'maximize', 'minimize', 'target' or 'in_range'."
        )
        raise ValueError(msg)
    goal_type = goal["goal"]
    if goal_type not in (*SCORED_GOALS, "in_range"):
        msg = f"Unknown goal type{where}: {goal_type!r}. Use 'maximize', 'minimize', 'target' or 'in_range'."
        raise ValueError(msg)
    if goal.get("low") is None or goal.get("high") is None:
        msg = f"The {goal_type!r} goal{where} needs both 'low' and 'high': the desirability ramps between them."
        raise ValueError(msg)
    low, high = float(goal["low"]), float(goal["high"])
    if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
        msg = f"The goal{where} needs finite limits with low < high; got low={low}, high={high}."
        raise ValueError(msg)
    if goal_type == "target":
        if goal.get("target") is None:
            msg = f"A goal of 'target'{where} requires a 'target' value in the goal dict."
            raise ValueError(msg)
        if not low < float(goal["target"]) < high:
            msg = f"The target{where} must lie strictly between low={low} and high={high}; got {goal['target']}."
            raise ValueError(msg)
    _check_weights(goal, where)
    _check_shape(goal, where)


def _check_weights(goal: dict[str, Any], where: str) -> None:
    """Refuse a weight that is not positive, and any weight on an ``"in_range"`` goal, which has no ramp."""
    if goal["goal"] == "in_range" and ("weight" in goal or "weight_high" in goal):
        msg = f"An 'in_range' goal{where} is 1 inside its limits and 0 outside, so it takes no weight."
        raise ValueError(msg)
    for key in ("weight", "weight_high"):
        if key in goal and not float(goal[key]) > 0:
            msg = f"The goal{where} needs a positive '{key}'; got {goal[key]}."
            raise ValueError(msg)


def _check_shape(goal: dict[str, Any], where: str) -> None:
    """Refuse a shape that is not known, and a key that belongs to the other shape or to no shape of this goal."""
    shape = goal.get("shape", "linear")
    if shape not in ("linear", "smooth"):
        msg = f"Unknown shape{where}: {shape!r}. Use 'linear' or 'smooth'."
        raise ValueError(msg)
    smooth_keys = [key for key in _SMOOTH_KEYS if key in goal]
    if goal["goal"] == "in_range":
        if "shape" in goal or smooth_keys:
            msg = (
                f"An 'in_range' goal{where} is 1 inside its limits and 0 outside, so it takes no 'shape' and "
                f"none of {list(_SMOOTH_KEYS)}."
            )
            raise ValueError(msg)
    elif shape == "linear":
        if smooth_keys:
            msg = f"{smooth_keys} set a smooth curve{where}: give shape='smooth' with them, or leave them out."
            raise ValueError(msg)
    else:
        _check_smooth(goal, where, smooth_keys)


def _check_smooth(goal: dict[str, Any], where: str, smooth_keys: list[str]) -> None:
    """Check the keys of a smooth goal: no weight, and only the keys that set the curve of its kind."""
    weights = [key for key in ("weight", "weight_high") if key in goal]
    if weights:
        msg = (
            f"A smooth goal{where} takes no {weights}: a weight shapes a linear ramp. Use 'exponent' for a "
            "smooth target, and 'desirability_at_low' and 'desirability_at_high' to maximize or minimize."
        )
        raise ValueError(msg)
    if goal["goal"] == "target":
        if others := [key for key in smooth_keys if key != "exponent"]:
            msg = f"A smooth target{where} is exp(-1) at both limits, so it takes no {others}; use 'exponent'."
            raise ValueError(msg)
        exponent = float(goal.get("exponent", 2.0))
        if not (np.isfinite(exponent) and exponent > 0):
            msg = f"The smooth target{where} needs a positive, finite 'exponent'; got {goal['exponent']}."
            raise ValueError(msg)
        return
    if "exponent" in goal:
        msg = (
            f"'exponent' shapes a smooth target; the goal{where} is {goal['goal']!r}, which takes "
            "'desirability_at_low' and 'desirability_at_high'."
        )
        raise ValueError(msg)
    at_low, at_high = _desirabilities_at_limits(goal)
    if not (0.0 < at_low < 1.0 and 0.0 < at_high < 1.0):
        msg = (
            f"The smooth goal{where} needs desirabilities strictly between 0 and 1, which its curve approaches and "
            f"never reaches; got desirability_at_low={at_low}, desirability_at_high={at_high}."
        )
        raise ValueError(msg)
    if at_low == at_high or (at_low < at_high) != (goal["goal"] == "maximize"):
        larger = "high" if goal["goal"] == "maximize" else "low"
        msg = (
            f"A smooth goal to {goal['goal']}{where} needs the larger desirability at '{larger}'; got "
            f"desirability_at_low={at_low}, desirability_at_high={at_high}."
        )
        raise ValueError(msg)


def composite_desirability(d_values: list[float], importances: list[float] | None = None) -> float:
    """Weighted geometric mean of the individual desirabilities.

    ``D = (d1^w1 * d2^w2 * ... * dk^wk) ^ (1 / sum(wi))``

    A single zero drives the composite to zero, whatever the other responses
    do. That is the defining property of the geometric mean here: a setting
    that fails one specification outright cannot be rescued by excelling
    elsewhere. A response of importance 0 has no say at all: its desirability
    is left out, also when it is zero.

    Parameters
    ----------
    d_values : list of float
        Individual desirabilities, each in [0, 1].
    importances : list of float, optional
        Relative importance per response, one per value in *d_values*. Each must
        be non-negative and at least one positive. Defaults to equal importance.

    Returns
    -------
    float
        Composite desirability in [0, 1]. Zero for an empty input or for any
        zero individual value whose importance is positive.

    Raises
    ------
    ValueError
        If *importances* has the wrong length, a negative entry, or no positive one,
        or a value of *d_values* is not a number from 0 to 1.
    """
    # A value past 1 by the rounding of the sum or ratio it came from is 1.
    outside = [float(d) for d in d_values if not 0.0 <= d <= 1.0 + _PAST_ONE]
    if outside:
        msg = f"d_values must be desirabilities, each a number from 0 to 1; got {outside}."
        raise ValueError(msg)
    return _weighted_geometric_mean([min(d, 1.0) for d in d_values], importances)


def _weighted_geometric_mean(d_values: list[float], importances: list[float] | None) -> float:
    """Return the composite of desirabilities known to be in [0, 1], or NaN where a prediction was NaN."""
    if not d_values:
        return 0.0

    weights = importances if importances is not None else [1.0] * len(d_values)
    check_importances(weights, len(d_values))
    counted = [(d, w) for d, w in zip(d_values, weights, strict=True) if w > 0]

    if any(d == 0.0 for d, _ in counted):
        return 0.0

    return float(np.exp(sum(w * np.log(d) for d, w in counted) / sum(weights)))


def overall_desirability(
    d_values: list[float], goals: list[dict[str, Any]], importances: list[float] | None = None
) -> float:
    """Composite desirability of the scored goals, and 0 when an ``"in_range"`` goal is not met.

    An ``"in_range"`` goal limits its response: the composite is 0 where it lies outside the
    limits, and where it lies inside, the goal is left out of the geometric mean, so it does not
    change the composite. This is the convention of commercial software, which Montgomery's printed
    composites follow (Section 11.3.4).

    Parameters
    ----------
    d_values : list of float
        Individual desirabilities, one per goal.
    goals : list of dict
        The goals, in the order of *d_values*.
    importances : list of float, optional
        Relative importance per goal; those of ``"in_range"`` goals are not used.

    Returns
    -------
    float
        Composite desirability in [0, 1].
    """
    if any(g["goal"] == "in_range" and d == 0.0 for d, g in zip(d_values, goals, strict=True)):
        return 0.0
    scored = [i for i, g in enumerate(goals) if g["goal"] != "in_range"]
    weights = None if importances is None else [importances[i] for i in scored]
    return _weighted_geometric_mean([d_values[i] for i in scored], weights)


def check_importances(importances: list[float], n_responses: int) -> None:
    """Check that *importances* can weight a geometric mean of *n_responses* values.

    Parameters
    ----------
    importances : list of float
        Relative importance per response.
    n_responses : int
        How many responses the composite combines.

    Raises
    ------
    ValueError
        If the length differs from *n_responses*, an entry is negative or not
        finite, or none is positive. A negative importance can push the composite
        above 1, and all-zero importances leave it undefined.
    """
    if len(importances) != n_responses:
        msg = f"Got {len(importances)} importance(s) for {n_responses} response(s); give one per response."
        raise ValueError(msg)
    if any(not np.isfinite(w) or w < 0 for w in importances) or not any(w > 0 for w in importances):
        msg = f"Importances must be finite and non-negative, with at least one positive; got {list(importances)}."
        raise ValueError(msg)
