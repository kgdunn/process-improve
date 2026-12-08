# (c) Kevin Dunn, 2010-2026. MIT License.

"""The sequential method of response surfaces: a path of steepest ascent, and the next design on it (#798).

A first design finds the direction in which the response improves. The experimenter steps along it,
runs a few settings on the path, and centers the next design on the best of them. Three functions set
that out from a fitted model:

- :func:`steepest_path` steps along the steepest ascent (or descent) as sources set it out: a round
  amount of one leading factor, in its own units, with the other factors in proportion to the slopes,
  turning along each linear limit it meets;
- :func:`next_design` centers a new design on a step of that path, each factor's range kept or rescaled;
- :func:`locate_on_path` finds where a run sits on the path, and how far from it.
"""

from __future__ import annotations

import ast
import math
import numbers
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import nnls

from process_improve.experiments.designs import generate_design
from process_improve.experiments.factor import Factor
from process_improve.experiments.optimization import (
    _build_model_evaluator,
    _coded_to_actual,
    _parsed_terms,
    _ranges_from_coding,
)
from process_improve.experiments.region import DesignRegion, _exact_affine

if TYPE_CHECKING:
    from process_improve.experiments.factor import DesignResult

#: The way a path goes for each goal.
_DIRECTIONS = {"maximize": "ascent", "minimize": "descent"}
#: A slope this small, next to the terms that add up to it or to the largest slope, is zero: what is left
#: when terms cancel (at a stationary point, say), or a factor the path barely moves, which cannot lead it.
_NO_SLOPE = 1e-9
#: How far past a limit, in coded units, a point may sit and still be on it: rounding of the step that reached it.
_ON_LIMIT = 1e-9


class _Leg:
    """A straight piece of a path: ``start + theta * direction`` for ``0 <= theta <= theta_end``."""

    def __init__(self, start: np.ndarray, direction: np.ndarray, held: list[tuple[int, float]]) -> None:
        self.start, self.direction, self.held = start, direction, held
        #: Where the leg meets its next limits, and which: None and [] for a leg that goes on.
        self.theta_end: float | None = None
        self.meets: list[int] = []


class NoSteepestDirectionError(ValueError):
    """The fitted model is flat at the base of the path, so no direction improves it fastest.

    Raised by :func:`steepest_path` when the gradient of the model at the base is zero: at the
    design center, when every first-order coefficient is zero.
    """


def steepest_path(
    model: dict[str, Any],
    step: float | Mapping[str, float] = 0.5,
    n_steps: int = 10,
    *,
    base: Mapping[str, float] | None = None,
    goal: str = "maximize",
    constraints: list[str] | None = None,
) -> dict[str, Any]:
    """Return the path of steepest ascent (or descent) of a fitted model, as a table of steps (#798 S1, S4).

    The path leaves ``base`` along the gradient of the fitted model there, which is the first-order
    coefficients when the base is the center of the design, and moves every factor in proportion
    to its slope in coded units. A curved surface turns away from this straight line; ridge
    analysis (``optimize_responses(..., method="ridge_analysis")``) follows the curve instead.

    Parameters
    ----------
    model : dict
        A fitted model, as :func:`~process_improve.experiments.analysis.analyze_experiment`
        returns it, or written out by hand: its ``coefficients`` on the coded factors, its
        ``factor_names``, and optionally its ``factor_coding`` (each factor's ``low`` and
        ``high``), which gives each step in actual units too.
    step : float or dict
        How far each step goes.

        - A number: the distance between successive points, in coded units (default 0.5).
        - ``{lead: amount}``: the lead factor moves ``amount`` a step, in its own units (its
          actual units when the model has its coding, else coded units), up or down as its slope
          says, and the others move in proportion. This is how sources set a path out: Davies
          (Table 11-22) steps 10 c.c. of solvent, Box, Hunter and Hunter (Table 15.2) 5 minutes of
          reaction time, and Schmidt and Launsby one coded unit of the factor with the smaller slope.
    n_steps : int
        The number of steps away from the base (default 10). The table holds ``n_steps + 1``
        rows: step 0 is the base.
    base : dict or None
        Where the path starts, each factor in its own units, as for ``step``. A factor left out
        is at the center of its range; by default the path starts at the center of the design.
    goal : {"maximize", "minimize"}
        ``"maximize"`` follows the steepest ascent, ``"minimize"`` the steepest descent.
    constraints : list of str or None
        Linear limits the path may not cross, in the same units as ``step``, as
        ``"4*X1 + 5*X2 + 6*X3 <= 371"`` or ``"X1 + X2 + X3 >= 26.4"``. An equality, as
        ``"X1 + X2 + X3 == 1"`` for the proportions of a mixture, holds the whole path on its plane:
        the base must be on it, and the path follows the gradient less its part across the plane.
        Where the path meets an inequality, it turns along it: its direction is the gradient less
        the part that would cross the limits it is on (Box and Draper, 2007, Sections 6.5 and
        19.6), and it goes on to the next limit. It stops where no direction within the limits has
        a positive slope along that gradient; with curvature in the model, the response may still
        improve beyond there.
        The steps keep their length along the turns; the lead factor of ``{lead: amount}``
        moves ``amount`` a step on the first leg only.

    Returns
    -------
    dict
        - ``goal``, and ``direction``: ``"ascent"`` or ``"descent"``.
        - ``lead``: the factor that sets each step, or ``None`` for a distance in coded units.
        - ``step_size``: the distance between successive points, in coded units.
        - ``gradient`` and ``gradient_norm``: the model's slopes at the base, in coded units,
          and their length (#798 S5).
        - ``direction_vector``: the unit vector of the first leg, in coded units.
        - ``increment``: each factor's change a step on the first leg, ``coded`` and, with the
          coding, ``actual``.
        - ``factor_ranges``: the ranges the coding gives, which :func:`next_design` reads.
        - ``legs``: the straight pieces of the path, one without ``constraints``. Each has its
          ``start`` (``coded`` and ``actual``); its ``direction`` in coded units, which the
          leg follows as ``start + theta * direction``; the ``limits`` it runs along, each with
          its ``normal`` (the coefficients, in coded units, of the limit written as ``<=``, or
          of ``L - R`` for an equality ``L == R``) and the ``multiple`` of it taken from the
          gradient to give the ``direction`` (of either sign for an equality, which every leg
          runs along, so lists); and
          ``theta_end``, ``end`` and ``meets``: the multiple at which it meets its next limits,
          where, and which (``None``, ``None`` and ``[]`` for a leg that goes on).
        - ``end``: where the path stops (``coded`` and ``actual``), or ``None`` when it goes on.
        - ``steps``: one row per step, with its ``step`` number, its ``coded`` settings, its
          ``actual`` settings when the model has its coding, its ``predicted_response``, its
          ``leg`` and its ``theta`` on that leg (on a first leg that runs along no limit, the
          multiple of the gradient that Box and Draper write the path in). A path that stops holds
          the steps before its end.

        The intervals on the predictions need the fit itself: pass the coded settings of the
        steps as ``new_points`` to ``analyze_experiment(..., analysis_type="prediction")``.

    Raises
    ------
    NoSteepestDirectionError
        If the gradient of the model is zero at the base.
    ValueError
        If ``step``, ``n_steps``, ``base``, ``goal`` or ``constraints`` is not one the path can
        take, the lead factor has no slope along the path at the base, so stepping it cannot set
        the path, or the base breaks a limit or sits where no direction within them improves the
        model.

    Examples
    --------
    >>> from process_improve.experiments import steepest_path
    >>> model = {
    ...     "coefficients": [
    ...         {"term": "Intercept", "coefficient": 75.9},
    ...         {"term": "x1", "coefficient": 4.55},
    ...         {"term": "x2", "coefficient": -1.45},
    ...     ],
    ...     "factor_names": ["x1", "x2"],
    ...     "factor_coding": {"x1": {"low": 100, "high": 200}, "x2": {"low": 125, "high": 175}},
    ... }
    >>> path = steepest_path(model, step={"x2": 25}, n_steps=1)
    >>> round(path["steps"][1]["actual"]["x1"], 1), path["steps"][1]["actual"]["x2"]
    (306.9, 125.0)
    """
    if goal not in _DIRECTIONS:
        raise ValueError(f"goal must be 'maximize' or 'minimize'; got {goal!r}.")
    if isinstance(n_steps, bool) or not isinstance(n_steps, numbers.Integral) or n_steps < 1:
        raise ValueError(f"n_steps must be a whole number of steps, at least 1; got {n_steps!r}.")
    missing = [key for key in ("coefficients", "factor_names") if key not in model]
    if missing:
        raise ValueError(f"model has no {missing}: pass the result of analyze_experiment, or write them out.")
    names = list(model["factor_names"])
    ranges = _ranges_from_coding([model], None) or {}
    start = _coded(base or {}, names, ranges)
    slopes = _gradient(model["coefficients"], names, start)
    if not np.any(slopes):
        raise NoSteepestDirectionError(
            "The fitted model is flat at the base of the path: every slope there is zero, so no direction "
            "improves it fastest."
        )
    way = slopes if goal == "maximize" else -slopes
    texts, normals, bounds, equal = _limits([] if constraints is None else constraints, names, ranges)
    legs = _legs(start, way, (normals, bounds, equal), texts)
    first = legs[0]
    lead, increment = _increment(first.direction, step, names, ranges)
    evaluate = _build_model_evaluator(model["coefficients"], names)

    def point(at: np.ndarray) -> dict[str, Any]:
        coded = dict(zip(names, map(float, at), strict=True))
        return {"coded": coded, "actual": _coded_to_actual(coded, ranges)} if ranges else {"coded": coded}

    # A step is ``increment`` on the first leg, exactly as without limits; past a turn it keeps its length.
    size = float(np.linalg.norm(increment))
    steps = []
    for number in range(int(n_steps) + 1):
        place = _place(legs, number * size)
        if place is None:
            break
        leg, theta = place
        at = start + number * increment if leg == 0 else legs[leg].start + theta * legs[leg].direction
        steps.append(
            {"step": number, **point(at), "predicted_response": float(evaluate(at)), "leg": leg, "theta": theta}
        )
    change = {"coded": dict(zip(names, map(float, increment), strict=True))}
    if ranges:
        change["actual"] = {name: value * _unit(name, ranges) for name, value in change["coded"].items()}
    last = legs[-1]
    return {
        "goal": goal,
        "direction": _DIRECTIONS[goal],
        "lead": lead,
        "step_size": size,
        "gradient": dict(zip(names, map(float, slopes), strict=True)),
        "gradient_norm": float(np.linalg.norm(slopes)),
        "direction_vector": dict(
            zip(names, map(float, first.direction / np.linalg.norm(first.direction)), strict=True)
        ),
        "increment": change,
        "factor_ranges": ranges,
        "legs": [_leg_entry(leg, texts, normals, point) for leg in legs],
        "end": None if last.theta_end is None else point(last.start + last.theta_end * last.direction),
        "steps": steps,
    }


def next_design(
    path: dict[str, Any],
    at_step: int,
    *,
    scale: Mapping[str, float] | None = None,
    **design: Any,  # noqa: ANN401
) -> DesignResult:
    """Return a new design centered on a step of a path of steepest ascent (#798 S2).

    The design's center is the path's setting at ``at_step``, and each factor keeps the width of
    its range, times ``scale[factor]`` where given: Davies (11.42) enlarges the units of the
    factors whose effects were small, Box, Hunter and Hunter widen the ranges near a maximum, and
    others narrow them. A factor whose range the path does not know (a model without its coding)
    is set out in the coded units of the first design, from -1 to +1 about its new center.

    Parameters
    ----------
    path : dict
        A path from :func:`steepest_path`.
    at_step : int
        The step to center on: 0 is the base of the path.
    scale : dict or None
        A factor's new range width over its old one; 1 for a factor left out.
    **design
        The design to make, as :func:`~process_improve.experiments.designs.generate_design`
        takes it: ``design_type="full_factorial", n_center_points=3``, say.

    Returns
    -------
    DesignResult
        The design, with ``design_actual`` in the factors' units about the new center.

    Raises
    ------
    ValueError
        If ``at_step`` is not a step of the path, or ``scale`` names a factor the path does not
        hold or gives a factor a width that is not a positive number.

    Examples
    --------
    >>> from process_improve.experiments import next_design, steepest_path
    >>> model = {
    ...     "coefficients": [
    ...         {"term": "Intercept", "coefficient": 40.0},
    ...         {"term": "A", "coefficient": 2.0},
    ...         {"term": "B", "coefficient": 1.0},
    ...     ],
    ...     "factor_names": ["A", "B"],
    ...     "factor_coding": {"A": {"low": 100, "high": 120}, "B": {"low": 1, "high": 3}},
    ... }
    >>> path = steepest_path(model, step={"A": 10}, n_steps=3)
    >>> new = next_design(path, at_step=3, scale={"B": 2.0}, design_type="full_factorial", n_center_points=3)
    >>> sorted(set(new.design_actual["A"])), sorted(set(new.design_actual["B"]))
    ([130.0, 140.0, 150.0], [1.5, 3.5, 5.5])
    """
    steps = path["steps"]
    if isinstance(at_step, bool) or not isinstance(at_step, numbers.Integral) or not 0 <= at_step < len(steps):
        raise ValueError(f"at_step must be a step of the path, 0 to {len(steps) - 1}; got {at_step!r}.")
    ranges = path.get("factor_ranges") or {}
    centre = steps[at_step]["coded"]
    widths = dict(scale or {})
    unknown = sorted(set(widths) - set(centre))
    if unknown:
        raise ValueError(f"scale names {unknown}, which the path does not hold; its factors are {list(centre)}.")
    bad = {name: value for name, value in widths.items() if not (math.isfinite(value) and value > 0)}
    if bad:
        raise ValueError(f"scale must give each factor a positive, finite width ratio; got {bad}.")
    factors = []
    for name, coded in centre.items():
        middle = _coded_to_actual({name: coded}, ranges)[name]
        half = _unit(name, ranges) * widths.get(name, 1.0)
        factors.append(Factor(name=name, low=middle - half, high=middle + half))
    return generate_design(factors, **design)


def locate_on_path(path: dict[str, Any], run: Mapping[str, float]) -> dict[str, Any]:
    """Return where a run sits on a path of steepest ascent, and how far it is from the path (#798).

    Sources run settings on the path and later read them back as "runs 8 to 10 lie on the path",
    or ask whether a proposed run is on it. The run's nearest point on the path answers both: how
    far the run is from it, in coded units, and which step of the path that point is.

    Parameters
    ----------
    path : dict
        A path from :func:`steepest_path`. Its legs go on past its last step, as the path does.
    run : dict or pandas.Series
        A setting of every factor of the path, in its own units (actual units when the path has the
        coding, else coded units). Other entries, such as the response, are not read.

    Returns
    -------
    dict
        - ``distance``: from the run to its nearest point on the path, in coded units; 0 for a run
          on the path.
        - ``nearest``: that point, ``coded`` and, with the coding, ``actual``.
        - ``leg`` and ``theta``: the leg the point is on, and its multiple there, as the path's
          ``steps`` give them; a point where two legs join is on the first of them.
        - ``step``: the point's distance along the path from the base, in steps: 2.0 is step 2, and
          a fraction lies between two steps.

    Raises
    ------
    ValueError
        If ``run`` leaves out a factor of the path, or gives one a setting that is not a finite
        number.

    Examples
    --------
    >>> from process_improve.experiments import locate_on_path, steepest_path
    >>> model = {
    ...     "coefficients": [
    ...         {"term": "Intercept", "coefficient": 40.0},
    ...         {"term": "A", "coefficient": 2.0},
    ...         {"term": "B", "coefficient": 1.0},
    ...     ],
    ...     "factor_names": ["A", "B"],
    ...     "factor_coding": {"A": {"low": 100, "high": 120}, "B": {"low": 1, "high": 3}},
    ... }
    >>> path = steepest_path(model, step={"A": 10}, n_steps=3)
    >>> on = locate_on_path(path, {"A": 130, "B": 3.0})
    >>> round(on["step"], 3), round(on["distance"], 3)
    (2.0, 0.0)
    >>> off = locate_on_path(path, {"A": 130, "B": 3.5})
    >>> round(off["step"], 3), round(off["distance"], 3), off["nearest"]["actual"]
    (2.2, 0.447, {'A': 132.0, 'B': 3.1})
    """
    names = list(path["gradient"])
    missing = [name for name in names if name not in run]
    if missing:
        raise ValueError(f"run leaves out {missing}: give a setting of every factor of the path, {names}.")
    settings = {name: run[name] for name in names}
    bad = {
        name: value
        for name, value in settings.items()
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value)
    }
    if bad:
        raise ValueError(f"run must give each factor of the path a finite number; got {bad}.")
    ranges = path.get("factor_ranges") or {}
    at = _coded(settings, names, ranges)
    best: tuple[float, int, float, np.ndarray, float] | None = None
    along = 0.0  # the length of the path before each leg
    for index, leg in enumerate(path["legs"]):
        start, direction = (np.array([leg[key]["coded"][name] for name in names]) for key in ("start", "direction"))
        end = math.inf if leg["theta_end"] is None else leg["theta_end"]
        theta = float(np.clip((at - start) @ direction / (direction @ direction), 0.0, end))
        nearest = start + theta * direction
        distance = float(np.linalg.norm(at - nearest))
        size = float(np.linalg.norm(direction))
        if best is None or distance < best[0] - _ON_LIMIT * (1.0 + best[0]):  # at a joint, the first leg
            best = (distance, index, theta, nearest, along + theta * size)
        if leg["theta_end"] is not None:
            along += leg["theta_end"] * size
    distance, index, theta, nearest, length = cast("tuple[float, int, float, np.ndarray, float]", best)
    coded = dict(zip(names, map(float, nearest), strict=True))
    point = {"coded": coded, "actual": _coded_to_actual(coded, ranges)} if ranges else {"coded": coded}
    return {"distance": distance, "nearest": point, "leg": index, "theta": theta, "step": length / path["step_size"]}


def _limits(
    constraints: list[str], names: list[str], ranges: Mapping[str, Mapping[str, float]]
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return linear limits as rows ``normal @ x <= bound`` in coded units, each with the text it came from.

    An equality is one row, ``normal @ x == bound``, which the last array marks.
    """
    if not isinstance(constraints, list) or not all(isinstance(text, str) for text in constraints):
        raise ValueError(f"constraints must be a list of linear limits, as ['A + B <= 10']; got {constraints!r}.")
    if not constraints:  # a coding with low above high makes no region, and needs none
        return [], np.zeros((0, len(names))), np.zeros(0), np.zeros(0, dtype=bool)
    ends = {
        name: (float(ranges[name]["low"]), float(ranges[name]["high"])) if name in ranges else (-1.0, 1.0)
        for name in names
    }
    factors = [Factor(name=name, low=low, high=high) for name, (low, high) in ends.items()]
    region = DesignRegion(factors, [_two_sided(text) for text in constraints])
    centre = np.array([(low + high) / 2.0 for low, high in ends.values()])
    half = np.array([(high - low) / 2.0 for low, high in ends.values()])
    texts: list[str] = []
    normals, bounds, equal = [], [], []
    for text, form in zip(constraints, region.linear_forms(), strict=True):
        # The path leaves the box, so a limit linear over the box only (abs(A) with A above 0) is not one.
        if form is None or not _linear_by_its_syntax(text):
            raise ValueError(f"The path turns along linear limits only; {text!r} is not one.")
        coefficients, low, high = form
        actual = np.array([coefficients.get(name, 0.0) for name in names])
        same = low is not None and low == high
        # In coded units, sum(c * X) = sum(c * centre) + sum(c * half * x).
        for sign, bound in ((1.0, high),) if same else ((1.0, high), (-1.0, low)):
            if bound is not None:
                texts.append(text)
                normals.append(sign * actual * half)
                bounds.append(sign * (bound - actual @ centre))
                equal.append(same)
    return texts, np.reshape(normals, (len(normals), len(names))), np.array(bounds), np.array(equal, dtype=bool)


def _two_sided(text: str) -> str:
    """Return an equality ``L == R`` as the limit ``0 <= (L) - (R) <= 0``, which a region takes; others as they are.

    The path then holds both sides of the equality from its base on, so it never leaves its plane.
    """
    try:
        body = ast.parse(text, mode="eval").body
    except SyntaxError:
        return text  # the region says what is wrong with it
    if isinstance(body, ast.Compare) and any(isinstance(op, ast.Eq) for op in body.ops):
        if len(body.ops) > 1:
            raise ValueError(f"An equality has two sides, as 'X1 + X2 + X3 == 1'; {text!r} chains more.")
        return f"0 <= ({ast.unparse(body.left)}) - ({ast.unparse(body.comparators[0])}) <= 0"
    return text


def _linear_by_its_syntax(text: str) -> bool:
    """Return whether every side of a comparison is linear as written, so linear everywhere."""
    compare = cast("ast.Compare", ast.parse(text, mode="eval").body)  # linear_forms read it as one comparison
    return all(_exact_affine(side) is not None for side in [compare.left, *compare.comparators])


def _legs(
    start: np.ndarray, way: np.ndarray, limits: tuple[np.ndarray, np.ndarray, np.ndarray], texts: list[str]
) -> list[_Leg]:
    """Return the straight legs of the path from ``start`` along ``way``, turning at each limit it meets.

    ``limits`` holds the rows ``normal @ x <= bound`` and which of them are equalities. The
    equalities hold the whole path on their plane: each leg's direction is projected onto it
    exactly. Within it, the direction is ``way`` less the non-negative multiples of the normals of
    the inequalities the leg starts on that keep it from crossing them: the projection of ``way``
    onto the directions the limits allow (non-negative least squares). Each turn takes a limit the
    direction would cross, so the direction gets strictly shorter and no set of limits comes back:
    the legs end.
    """
    normals, bounds, equal = limits
    lengths = np.linalg.norm(normals, axis=1)  # none is 0: linear_forms reads a limit of no factor as None
    units, room = normals / lengths[:, None], bounds / lengths  # each slack is then a distance in coded units
    # An equality as two opposite inequalities left nnls a rank-deficient problem it could get wrong.
    within = null_space(units[equal]) if equal.any() else np.eye(len(start))
    plane = within @ within.T
    legs: list[_Leg] = []
    at, met = start, np.zeros(len(room), dtype=bool)
    while True:
        slack = room - units @ at
        # A limit the last leg met is on, whatever the rounding of the step that reached it left in its slack.
        near = np.abs(slack) <= _ON_LIMIT * (1.0 + np.abs(room) + np.linalg.norm(at))
        on = ~equal & (met | near)
        broken = np.flatnonzero((equal & ~near) | (~on & ~equal & (slack < 0)))
        if not legs and broken.size:
            raise ValueError(
                f"The base of the path breaks the limit {texts[broken[0]]!r}, by {abs(slack[broken[0]]):.3g} in coded "
                "units; start it inside the limits, and on each equality."
            )
        across = plane @ units[on].T
        multiples = nnls(across, plane @ way)[0] if on.any() else np.zeros(0)
        direction = plane @ way - across @ multiples
        if np.linalg.norm(direction) <= _NO_SLOPE * np.linalg.norm(way):
            if not legs:
                raise ValueError(
                    "The base is where the limits stop the path: no direction within them follows the gradient."
                )
            return legs
        # What is left of the gradient across the equalities' plane is their multiples.
        rest = way - units[on].T @ multiples - direction
        fixed = np.linalg.lstsq(units[equal].T, rest, rcond=None)[0] if equal.any() else np.zeros(0)
        held = [
            (int(row), float(m / lengths[row])) for row, m in zip(np.flatnonzero(on), multiples, strict=True) if m > 0
        ]
        held += [(int(row), float(m / lengths[row])) for row, m in zip(np.flatnonzero(equal), fixed, strict=True)]
        leg = _Leg(at, direction, sorted(held))
        legs.append(leg)
        rate = units @ direction
        ahead = np.flatnonzero(~on & ~equal & (rate > _NO_SLOPE * np.linalg.norm(direction)))
        if not ahead.size:
            return legs
        reach = np.maximum(slack[ahead], 0.0) / rate[ahead]  # a limit crossed by rounding is met at once
        leg.theta_end = float(reach.min())
        leg.meets = [int(row) for row in ahead[np.isclose(reach, leg.theta_end, rtol=1e-9, atol=0.0)]]
        # The limits the leg ran along are still on at its end, however long it was.
        along = on & (np.abs(rate) <= _NO_SLOPE * np.linalg.norm(direction))
        # Back onto the equalities' plane: a long leg along a short direction carries its rounding off it.
        at = start + plane @ (at + leg.theta_end * direction - start)
        met = along | np.isin(np.arange(len(room)), leg.meets)


def _place(legs: list[_Leg], distance: float) -> tuple[int, float] | None:
    """Return the leg a distance along the path falls on, and ``theta`` there; None past the path's end."""
    for index, leg in enumerate(legs):
        size = float(np.linalg.norm(leg.direction))
        if leg.theta_end is None or distance <= leg.theta_end * size * (1 + 1e-12):
            return index, distance / size
        distance -= leg.theta_end * size
    return None


def _leg_entry(leg: _Leg, texts: list[str], normals: np.ndarray, point: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return a leg as :func:`steepest_path` reports it."""
    names = list(point(leg.start)["coded"])
    return {
        "start": point(leg.start),
        "direction": {"coded": dict(zip(names, map(float, leg.direction), strict=True))},
        "limits": [
            {
                "limit": texts[row],
                "normal": dict(zip(names, map(float, normals[row]), strict=True)),
                "multiple": multiple,
            }
            for row, multiple in leg.held
        ],
        "theta_end": leg.theta_end,
        "end": None if leg.theta_end is None else point(leg.start + leg.theta_end * leg.direction),
        "meets": [texts[row] for row in leg.meets],
    }


def _unit(name: str, ranges: Mapping[str, Mapping[str, float]]) -> float:
    """Return a factor's half-range, the actual amount one coded unit is, or 1 without its range."""
    if name not in ranges:
        return 1.0
    return (float(ranges[name]["high"]) - float(ranges[name]["low"])) / 2.0


def _coded(point: Mapping[str, float], names: list[str], ranges: Mapping[str, Mapping[str, float]]) -> np.ndarray:
    """Return a setting given in the factors' own units as a coded vector; a factor left out is at its center."""
    unknown = sorted(set(point) - set(names))
    if unknown:
        raise ValueError(f"base names {unknown}, which are not factors of the model; its factors are {names}.")
    coded = np.zeros(len(names))
    for i, name in enumerate(names):
        if name in point:
            low, high = (float(ranges[name][end]) for end in ("low", "high")) if name in ranges else (-1.0, 1.0)
            coded[i] = (float(point[name]) - (low + high) / 2.0) / ((high - low) / 2.0)
    return coded


def _gradient(coefficients: list[dict[str, Any]], names: list[str], at: np.ndarray) -> np.ndarray:
    """Return the fitted model's slopes at the coded point ``at``, term by term.

    A term is a product of factors (``A:I(B ** 2)`` is A, B and B), so its slope along a factor is
    the product of the others, once for each time the factor appears in it. A slope that is only
    what is left when its terms cancel is set to zero, so the judgment does not depend on the
    units of the response.
    """
    index = {name: i for i, name in enumerate(names)}
    slopes, sizes = np.zeros(len(names)), np.zeros(len(names))
    for parts, coefficient in _parsed_terms(coefficients, names):
        for k, name in enumerate(parts):
            term = coefficient * math.prod(at[index[other]] for other in parts[:k] + parts[k + 1 :])
            slopes[index[name]] += term
            sizes[index[name]] += abs(term)
    slopes[np.abs(slopes) <= _NO_SLOPE * sizes] = 0.0
    return slopes


def _increment(
    way: np.ndarray, step: float | Mapping[str, float], names: list[str], ranges: Mapping[str, Mapping[str, float]]
) -> tuple[str | None, np.ndarray]:
    """Return the lead factor (``None`` for a distance) and the coded change a step makes, along ``way``."""
    if isinstance(step, Mapping):
        if len(step) != 1:
            raise ValueError(f"step must name one lead factor and its amount, as {{'x1': 10}}; got {dict(step)}.")
        ((lead, amount),) = step.items()
        if lead not in names:
            raise ValueError(f"step leads with {lead!r}, which is not a factor of the model; its factors are {names}.")
        if not (isinstance(amount, numbers.Real) and math.isfinite(amount) and amount > 0):
            raise ValueError(f"The step of {lead!r} must be a positive number, in its own units; got {amount!r}.")
        slope = way[names.index(lead)]
        if abs(slope) <= _NO_SLOPE * np.abs(way).max():
            movers = [name for name, s in zip(names, way, strict=True) if abs(s) > _NO_SLOPE * np.abs(way).max()]
            raise ValueError(
                f"The path does not move {lead!r}: its slope along the path at the base is zero, so a step in it "
                f"cannot set the path. Lead with a factor the path moves: {movers}."
            )
        return lead, way * (float(amount) / _unit(lead, ranges)) / abs(slope)
    if isinstance(step, bool) or not (isinstance(step, numbers.Real) and math.isfinite(step) and step > 0):
        raise ValueError(f"step must be a positive number of coded units, or {{lead: amount}}; got {step!r}.")
    return None, way * float(step) / np.linalg.norm(way)
