# (c) Kevin Dunn, 2010-2026. MIT License.

"""The sequential method of response surfaces: a path of steepest ascent, and the next design on it (#798).

A first design finds the direction in which the response improves. The experimenter steps along it,
runs a few settings on the path, and centers the next design on the best of them. Three functions set
that out from a fitted model:

- :func:`steepest_path` steps along the steepest ascent (or descent) as sources set it out: a round
  amount of one leading factor, in its own units, with the other factors in proportion to the slopes,
  turning along each linear limit it meets; for several responses it steps along a compromise of
  their paths;
- :func:`next_design` centers a new design on a step of that path, each factor's range kept or rescaled;
- :func:`locate_on_path` finds where a run sits on the path, and how far from it.
"""

from __future__ import annotations

import ast
import math
import numbers
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import null_space
from scipy.optimize import nnls

from process_improve._linalg import is_singular
from process_improve.experiments.designs import generate_design
from process_improve.experiments.factor import Factor
from process_improve.experiments.optimization import (
    _build_model_evaluator,
    _coded_to_actual,
    _parsed_terms,
    _ranges_from_coding,
    _refuse_labels,
    _scatter_of,
    check_components,
    is_of_a_blend,
    refuse_constant_total,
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
#: How far from 1 a constraint may hold the total of a mixture's components.
_ON_TOTAL = 1e-6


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
    design center, when every first-order coefficient is zero. Raised by :func:`steepest_ascent_cone`
    when the slopes of the factors it is over are all zero.
    """


def steepest_path(
    model: Mapping[str, Any],
    step: float | Mapping[str, float] = 0.5,
    n_steps: int = 10,
    *,
    base: Mapping[str, float] | None = None,
    goal: str | Mapping[str, str] = "maximize",
    constraints: list[str] | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return the path of steepest ascent (or descent) of a fitted model, as a table of steps (#798 S1, S3, S4).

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

        For a path that improves several responses together, a dict of such models by the name
        of each response, as ``{"yield": fit_1, "cost": fit_2}``, fitted on the same coded factors.
        Each response pulls along its own steepest path, a vector of length 1 in coded units
        times its weight, and the path follows the sum of the pulls. The length of a response's
        gradient does not count, so its units do not either. A response that is flat at the base
        pulls nowhere.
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
    goal : {"maximize", "minimize"}, or dict
        ``"maximize"`` follows the steepest ascent, ``"minimize"`` the steepest descent. With
        several responses, one goal for them all or a goal for each, as
        ``{"yield": "maximize", "cost": "minimize"}``.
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
    weights : dict or None
        With several responses, how hard each pulls, as ``{"yield": 2, "cost": 1}``: a positive
        number, 1 for a response left out. Equal weights follow the direction halfway between two
        responses' own paths. Pulls that nearly cancel leave a direction that improves no response
        by much: read each response's ``fraction_of_steepest``.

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

        With several responses the path is the steepest ascent of the sum of their pulls, so:

        - ``goal`` is the goal of each response, and ``direction`` is ``"compromise"``.
        - ``gradient`` is the sum of the pulls, which ``theta`` and each ``multiple`` are of.
        - ``responses`` holds, for each response, its ``goal``, its ``weight``, its own
          ``gradient`` and ``gradient_norm`` at the base, and ``fraction_of_steepest``: how fast
          the first leg improves it, as a fraction of the rate of its own steepest path without
          ``constraints``. That is 1 when the first leg is that path, 0 when the leg does not
          change the response, and negative when the leg makes it worse, which more than two
          responses, unequal weights or a limit the base is on can do.
        - each step holds ``predicted_responses``, by response, in place of ``predicted_response``.

    Raises
    ------
    NoSteepestDirectionError
        If the gradient of the model is zero at the base; with several responses, if each is flat
        there or their pulls cancel.
    ValueError
        If ``step``, ``n_steps``, ``base``, ``goal``, ``constraints`` or ``weights`` is not one
        the path can take, the lead factor has no slope along the path at the base, so stepping it
        cannot set the path, or the base breaks a limit or sits where no direction within them
        improves the model. Also if the base names a factor whose coding has equal ends, or one
        that is not finite, so a setting of it has no coded value; or if two responses' models
        code a factor from different ranges. Also if a model has a term in a two-level categorical
        factor, which has no settings for a path to step through, or is of a mixture
        (``analyze_experiment`` names its ``mixture_components``) and no equality among the
        constraints holds the components' total at 1. The path of such a model also keeps
        each component at 0 or more, as if ``"x1 >= 0"`` were among the constraints, so its
        base is a blend.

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

    A second response, a cost to keep low, rises with ``x2`` alone. With equal weights the path
    goes halfway between the first response's ascent and the cost's descent, and each improves at
    0.81 of the rate of its own path:

    >>> cost = {
    ...     "coefficients": [{"term": "Intercept", "coefficient": 12.0}, {"term": "x2", "coefficient": 3.0}],
    ...     "factor_names": ["x1", "x2"],
    ... }
    >>> both = steepest_path({"y": model, "cost": cost}, goal={"y": "maximize", "cost": "minimize"})
    >>> {name: round(slope, 3) for name, slope in both["direction_vector"].items()}
    {'x1': 0.59, 'x2': -0.807}
    >>> {name: round(its["fraction_of_steepest"], 3) for name, its in both["responses"].items()}
    {'y': 0.807, 'cost': 0.807}
    """
    if not isinstance(model, Mapping):
        raise ValueError(  # noqa: TRY004 - a ValueError, as every other argument the path cannot take
            "model is one fitted model, or a dict of the responses' models, as {'yield': fit_1, 'cost': fit_2}; "
            f"got a {type(model).__name__}."
        )
    if model and "coefficients" not in model and all(isinstance(one, Mapping) for one in model.values()):
        return _compromise_path(model, (step, n_steps), base, goal, constraints, weights)
    if weights is not None or isinstance(goal, Mapping):
        raise ValueError(
            "weights, and a goal for each response, are for a path of several responses: pass model as a dict of "
            "the responses' models and nothing else, as {'yield': fit_1, 'cost': fit_2}."
        )
    missing = [key for key in ("coefficients", "factor_names") if key not in model]
    if missing:
        raise ValueError(f"model has no {missing}: pass the result of analyze_experiment, or write them out.")
    _refuse_labels([model], list(model["factor_names"]), "steepest_path")
    start = _coded(base or {}, list(model["factor_names"]), _ranges_from_coding([dict(model)], None) or {})
    return _path_from(dict(model), start, step, n_steps, goal, constraints)


def _compromise_path(
    models: Mapping[str, Mapping[str, Any]],
    steps: tuple[float | Mapping[str, float], int],
    base: Mapping[str, float] | None,
    goal: str | Mapping[str, str],
    constraints: list[str] | None,
    weights: Mapping[str, float] | None,
) -> dict[str, Any]:
    """Return the path that improves several responses together, for :func:`steepest_path` (#798 S3).

    Each response pulls along its own steepest path: its gradient at the base over the gradient's
    length, times its weight, and negated when its goal is to minimize. The sum of the pulls is the
    gradient of one model, the responses' models added up with those multipliers, so the path is
    that model's steepest ascent, limits and all.
    """
    if not isinstance(goal, (str, Mapping)) or not isinstance(weights, (Mapping, type(None))):
        raise ValueError(  # noqa: TRY004 - a ValueError, as every other argument the path cannot take
            "With several responses, goal is 'maximize', 'minimize' or a dict of them by response, and weights "
            "is a dict of numbers by response."
        )
    goals = dict(goal) if isinstance(goal, Mapping) else dict.fromkeys(models, goal)
    pulls = dict.fromkeys(models, 1.0) | dict(weights or {})
    for given, what in ((goals, "goal"), (pulls, "weights")):
        if set(given) != set(models):
            raise ValueError(f"{what} names {sorted(given)}, and the responses are {sorted(models)}: name each once.")
    wrong = {name: its for name, its in goals.items() if its not in _DIRECTIONS}
    if wrong:
        raise ValueError(f"A response's goal must be 'maximize' or 'minimize'; got {wrong}.")
    bad = {
        name: pull
        for name, pull in pulls.items()
        if isinstance(pull, bool) or not (isinstance(pull, numbers.Real) and math.isfinite(pull) and pull > 0)
    }
    if bad:
        raise ValueError(f"A response's weight must be a positive number; got {bad}.")
    for name, one in models.items():
        missing = [key for key in ("coefficients", "factor_names") if key not in one]
        if missing:
            raise ValueError(
                f"The model of {name!r} has no {missing}: pass the result of analyze_experiment, or write them out."
            )
    fits = {name: dict(one) for name, one in models.items()}
    names = list(dict.fromkeys(factor for one in fits.values() for factor in one["factor_names"]))
    _refuse_labels(list(fits.values()), names, "steepest_path")
    ranges = _ranges_from_coding([{"response_name": name, **one} for name, one in fits.items()], None) or {}
    start = _coded(base or {}, names, ranges)
    gradients = {name: _gradient(one["coefficients"], names, start) for name, one in fits.items()}
    lengths = {name: float(np.linalg.norm(slopes)) for name, slopes in gradients.items()}
    signs = {name: 1.0 if goals[name] == "maximize" else -1.0 for name in fits}
    # A response that is flat at the base has no path of its own, so it pulls nowhere.
    scales = {name: signs[name] * pulls[name] / lengths[name] if lengths[name] else 0.0 for name in fits}
    together = {
        "coefficients": [
            {"term": row["term"], "coefficient": scales[name] * float(row["coefficient"])}
            for name, one in fits.items()
            for row in one["coefficients"]
        ],
        "factor_names": names,
        "factor_coding": ranges,
        "mixture_components": [
            name for name in names if any(name in _components(one, list(one["factor_names"])) for one in fits.values())
        ],
    }
    try:
        path = _path_from(together, start, *steps, "maximize", constraints)
    except NoSteepestDirectionError:
        raise NoSteepestDirectionError(
            "No direction improves the responses together at the base of the path: each is flat there, or their "
            "pulls cancel. Change the weights, or follow one response."
        ) from None
    first = np.array(list(path["direction_vector"].values()))
    predict = {name: _build_model_evaluator(one["coefficients"], names) for name, one in fits.items()}
    for row in path["steps"]:
        del row["predicted_response"]  # of the models added up, which is no response
        at = np.array(list(row["coded"].values()))
        row["predicted_responses"] = {name: float(value(at)) for name, value in predict.items()}
    responses = {
        name: {
            "goal": goals[name],
            "weight": float(pulls[name]),
            "gradient": dict(zip(names, map(float, gradients[name]), strict=True)),
            "gradient_norm": lengths[name],
            "fraction_of_steepest": signs[name] * float(gradients[name] @ first) / lengths[name]
            if lengths[name]
            else 0.0,
        }
        for name in fits
    }
    return {**path, "goal": goals, "direction": "compromise", "responses": responses}


def _path_from(
    model: dict[str, Any],
    start: np.ndarray,
    step: float | Mapping[str, float],
    n_steps: int,
    goal: str,
    constraints: list[str] | None,
) -> dict[str, Any]:
    """Return :func:`steepest_path` from the coded point ``start``.

    ``optimize_responses`` takes its base coded, and starts the path here: a round trip through
    actual units would lose digits of the base where a factor's range is far from its center.
    """
    if goal not in _DIRECTIONS:
        raise ValueError(f"goal must be 'maximize' or 'minimize'; got {goal!r}.")
    if isinstance(n_steps, bool) or not isinstance(n_steps, numbers.Integral) or n_steps < 1:
        raise ValueError(f"n_steps must be a whole number of steps, at least 1; got {n_steps!r}.")
    names = list(model["factor_names"])
    ranges = _ranges_from_coding([model], None) or {}
    slopes = _gradient(model["coefficients"], names, start)
    if not np.any(slopes):
        raise NoSteepestDirectionError(
            "The fitted model is flat at the base of the path: every slope there is zero, so no direction "
            "improves it fastest."
        )
    way = slopes if goal == "maximize" else -slopes
    texts, normals, bounds, equal = _limits([] if constraints is None else constraints, names, ranges)
    if components := _components(model, names):
        texts, normals, bounds, equal = _on_the_simplex(components, names, ranges, (texts, normals, bounds, equal))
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
        half = abs(_unit(name, ranges)) * widths.get(name, 1.0)  # a size, also for a factor coded high to low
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
        number, or the path codes one of its factors from equal ends, or one that is not finite.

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


def steepest_ascent_cone(
    model: dict[str, Any],
    factors: Sequence[str] | None = None,
    *,
    goal: str = "maximize",
    significance_level: float = 0.05,
    directions: pd.DataFrame | Sequence[Mapping[str, float]] | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the confidence cone for the direction of steepest ascent (or descent) of a first-order fit (#789 B3).

    The fitted slopes ``b`` estimate the true slopes ``beta`` with error, so the direction they point in is
    uncertain too. The cone holds every direction ``delta`` that the data do not reject, at the level
    ``significance_level``, as the direction of ``beta``: the F test of ``beta = lambda * delta`` for some
    ``lambda >= 0`` (Box and Draper, 2007, Section 6.4). With ``V`` the covariance of the slopes, ``delta``
    is in the cone when

    ``b' V^-1 b - (b' V^-1 delta)^2 / (delta' V^-1 delta) <= (k - 1) F(k - 1, nu)``,

    with ``b' V^-1 delta > 0``, and ``nu`` the residual degrees of freedom. A narrow cone says the path of
    steepest ascent is well determined; a wide one, that a step along it may not improve the response, and
    that more runs, or a design with wider ranges, would settle the direction first.

    The cone is round, with the half-angle ``theta`` of ``sin^2 theta = (k - 1) F / (b' V^-1 b)``, in the
    scale where the slopes are uncorrelated and of unit variance. For a two-level factorial or a
    Plackett-Burman design, whose slopes are uncorrelated and of equal variance ``s_b^2``, that is the coded
    scale itself, ``sin^2 theta = (k - 1) s_b^2 F / sum(b_i^2)`` as Box and Draper give it, and
    ``circular`` is True. Otherwise the angle, ``t_value`` and ``fraction_of_directions`` are those of
    that scale, and the ``directions`` table tests directions in the coefficients' own units.

    The test takes ``lambda >= 0``: the cone is about the gradient, not its opposite. It then holds the
    true direction with probability ``1 - significance_level`` when the gradient is large against its
    standard errors, and less as the gradient shrinks: at the 5% level, with the error known, about 0.90
    for two factors and 0.92 for three when the true gradient is zero. Box and Draper's cone is the same.

    Parameters
    ----------
    model : dict
        A fit of :func:`~process_improve.experiments.analysis.analyze_experiment` with
        ``analysis_type`` holding ``"coefficients"``: its ``coefficients``, ``factor_names``,
        ``unscaled_covariance`` and ``model_summary`` (``mse_residual`` and ``df_residual``, or
        ``prior_sigma`` for an error known beforehand, or ``error_variance`` and ``error_df`` for one
        estimated from other runs). The slopes are its first-order
        coefficients, the gradient at the center of the design, in the coefficients' units
        (coded, by default). Written out by hand, ``unscaled_covariance`` is in the order of
        ``coefficients``. A split-plot design has two errors, which a least-squares fit merges into
        one: its cone is then not the design's.
    factors : list of str or None
        The factors whose directions the cone is over, at least two; by default all of the model's.
        Box and Draper first draw the cone for three of five factors.
    goal : {"maximize", "minimize"}
        ``"maximize"`` gives the cone about the steepest ascent, ``"minimize"`` about the descent.
    significance_level : float
        The level of the test, 0.05 by default: a 95% confidence cone, with the limit above.
    directions : DataFrame, dict, list of dict, or None
        Directions to test, one row each (a dict of numbers is one direction), with a column per
        factor in ``factors``, in the coefficients' units. Only a direction counts, not its length:
        the step (1, 2) is the same direction as (0.5, 1).

    Returns
    -------
    dict
        - ``goal`` and ``factors``.
        - ``gradient``: each factor's slope, as fitted.
        - ``direction_vector``: the unit vector the cone is about: the gradient, or its negative to
          minimize.
        - ``circular``: whether the slopes are uncorrelated and of equal variance, so that the cone
          is round in the coefficients' own units.
        - ``df_residual``: the degrees of freedom of the error, ``inf`` for a known error.
        - ``f_critical``: the upper ``significance_level`` point of F on ``k - 1`` and
          ``df_residual`` degrees of freedom (of chi-square over ``k - 1`` for a known error).
        - ``sin_squared``: ``sin^2 theta``; 1 or more when the cone holds every direction.
        - ``angle_degrees``: the half-angle ``theta``; None when the cone holds every direction,
          as it does when the gradient is short against its errors: ``b' V^-1 b <= (k - 1) F``.
        - ``t_value``: ``(k - 1)^(1/2) cot theta``, the point of Student's t on ``k - 1`` degrees of
          freedom whose upper tail is ``fraction_of_directions``; None as ``angle_degrees``.
        - ``fraction_of_directions``: the fraction of all directions inside the cone (the
          fractional solid angle), in the scale of the angle; 1.0 when it holds every direction.
        - ``directions``: with ``directions``, the table of them, with each one's ``f_statistic``,
          its ``p_value`` and ``in_cone``.

    Raises
    ------
    NoSteepestDirectionError
        If every slope of ``factors`` is zero.
    ValueError
        If the model lacks its coefficients, their covariance or the error's degrees of freedom; a
        factor of ``factors`` is not the model's, or has no first-order term; fewer than two factors
        are named; ``goal`` or ``significance_level`` is not one the cone can take; a slope or the
        error is not finite, or the error is zero; the design cannot tell the slopes apart (their
        covariance is singular); the coefficients are in actual units and a term of higher order
        holds a factor of the cone, so that its first-order coefficient is no slope at the center; or
        a direction is missing a factor, not finite, or zero.

    Examples
    --------
    Box and Draper's (2007, Section 6.4) cone over three slopes, each with a standard error of 0.97
    on 10 degrees of freedom: about 14% of all directions are still possible.

    >>> from process_improve.experiments import steepest_ascent_cone
    >>> model = {
    ...     "coefficients": [
    ...         {"term": "Intercept", "coefficient": 57.175},
    ...         {"term": "x1", "coefficient": -3.35},
    ...         {"term": "x2", "coefficient": -2.1625},
    ...         {"term": "x3", "coefficient": 0.275},
    ...     ],
    ...     "factor_names": ["x1", "x2", "x3"],
    ...     "unscaled_covariance": [[1 / 16, 0, 0, 0], [0, 1 / 16, 0, 0], [0, 0, 1 / 16, 0], [0, 0, 0, 1 / 16]],
    ...     "model_summary": {"mse_residual": 15.0785, "df_residual": 10},
    ... }
    >>> cone = steepest_ascent_cone(model)
    >>> round(cone["angle_degrees"], 1), round(cone["fraction_of_directions"], 3)
    (44.1, 0.141)
    """
    if goal not in _DIRECTIONS:
        raise ValueError(f"goal must be 'maximize' or 'minimize'; got {goal!r}.")
    if not (isinstance(significance_level, numbers.Real) and 0 < significance_level < 1):
        raise ValueError(f"significance_level must be between 0 and 1; got {significance_level!r}.")
    names, slopes, covariance, df = _slopes_and_scatter(model, factors)
    way = slopes if goal == "maximize" else -slopes
    k = len(names)
    critical = (
        float(stats.chi2.ppf(1 - significance_level, k - 1)) / (k - 1)
        if math.isinf(df)
        else float(stats.f.ppf(1 - significance_level, k - 1, df))
    )
    inverse = np.linalg.inv(covariance)  # well conditioned: _slopes_and_scatter refuses it otherwise
    size = float(way @ inverse @ way)  # the squared length of the gradient, in its standard errors
    sin_squared = (k - 1) * critical / size if size > 0 else math.inf
    every = sin_squared >= 1
    t_value = None if every else math.sqrt((k - 1) * (1 - sin_squared) / sin_squared)
    mean_variance = float(np.trace(covariance)) / k
    result: dict[str, Any] = {
        "goal": goal,
        "factors": names,
        "gradient": dict(zip(names, map(float, slopes), strict=True)),
        "direction_vector": dict(zip(names, map(float, way / np.linalg.norm(way)), strict=True)),
        "circular": bool(np.allclose(covariance / mean_variance, np.eye(k), rtol=0, atol=1e-9)),
        "df_residual": df,
        "f_critical": critical,
        "sin_squared": sin_squared,
        "angle_degrees": None if every else math.degrees(math.asin(math.sqrt(sin_squared))),
        "t_value": t_value,
        "fraction_of_directions": 1.0 if t_value is None else float(stats.t.sf(t_value, k - 1)),
    }
    if directions is not None:
        one = isinstance(directions, Mapping) and not any(np.ndim(value) for value in directions.values())
        table = pd.DataFrame([directions] if one else directions)
        result["directions"] = _tested_directions(table, names, way, inverse, (size, critical, df))
    return result


def _slopes_and_scatter(
    model: dict[str, Any], factors: Sequence[str] | None
) -> tuple[list[str], np.ndarray, np.ndarray, float]:
    """Return the cone's factors, their first-order slopes, the slopes' covariance and the error's degrees of freedom.

    The covariance is the residual mean square (or the known sigma squared) times the unscaled covariance.
    """
    missing = [key for key in ("coefficients", "factor_names") if key not in model]
    if missing:
        raise ValueError(f"model has no {missing}: pass the result of analyze_experiment, or write them out.")
    every = list(model["factor_names"])
    names = every if factors is None else list(factors)
    unknown = [name for name in names if name not in every]
    if unknown:
        raise ValueError(f"factors names {unknown}, which the model does not hold; its factors are {every}.")
    if len(names) < 2 or len(set(names)) < len(names):  # a cone is over two directions or more
        raise ValueError(
            f"The cone needs two factors or more, each named once; got {names}. With one factor the direction is "
            "the sign of its slope, which the slope's t test judges."
        )
    coefficients = model["coefficients"]
    rows = {str(row["term"]): index for index, row in enumerate(coefficients)}
    no_slope = [name for name in names if name not in rows]
    if no_slope:
        raise ValueError(
            f"The model has no first-order term for {no_slope}; the cone is over the slopes at the center."
        )
    if model.get("coding") == "actual":
        _check_slopes_at_the_center(rows, names, model.get("factor_coding") or {})
    index = [rows[name] for name in names]
    slopes = np.array([float(coefficients[i]["coefficient"]) for i in index])
    if not np.isfinite(slopes).all():
        raise ValueError(f"The slopes of {names} are {slopes.tolist()}: each needs to be a finite number.")
    if not np.any(slopes):
        raise NoSteepestDirectionError(f"Every slope of {names} is zero, so no direction improves the fit fastest.")
    scatter = _scatter_of(model)
    unscaled = np.asarray(scatter.get("unscaled_covariance", []), dtype=float)
    if unscaled.shape != (len(coefficients), len(coefficients)):
        raise ValueError(
            "The model has no unscaled_covariance of its coefficients: fit it with analyze_experiment(..., "
            "analysis_type=['coefficients'])."
        )
    variance, df = _error_variance(scatter)
    block = unscaled[np.ix_(index, index)]
    spread = np.sqrt(np.abs(np.diag(block)))
    # Judged as correlations, so that factors in units far apart are not called singular for it.
    if not (np.isfinite(spread).all() and np.all(spread > 0)) or is_singular(block / np.outer(spread, spread)):
        raise ValueError(
            f"The design cannot estimate the slopes of {names} apart from each other: their covariance is "
            "singular. Add runs that vary them separately, or leave the factors it confounds out of factors."
        )
    return names, slopes, variance * block, df


def _check_slopes_at_the_center(terms: Iterable[str], names: list[str], coding: Mapping[str, Any]) -> None:
    """Refuse a fit in actual units whose first-order coefficients are not the slopes at the design's center.

    In actual units a first-order coefficient is the slope where every factor is 0. That is the center when
    the runs were coded already (``coding`` is then empty); otherwise a term of higher order that holds a
    factor of the cone, and a factor whose center is not 0, moves the slope away from it.
    """
    off = {factor for factor, ends in coding.items() if float(ends["low"]) + float(ends["high"]) != 0}
    bent = [
        term
        for term in terms
        if term not in names and (held := set(re.findall(r"[A-Za-z_]\w*", term))) & set(names) and held & off
    ]
    if bent:
        raise ValueError(
            f"The coefficients are in actual units, where {sorted(off)} are not 0 at the center of the design, and "
            f"{bent} hold factors of the cone: the first-order coefficients are not the slopes at the center. Fit "
            "it with analyze_experiment(..., coding='coded')."
        )


def _error_variance(scatter: Mapping[str, Any]) -> tuple[float, float]:
    """Return the error's variance and its degrees of freedom.

    They are ``prior_sigma`` squared on ``inf``, an ``error_variance`` on its ``error_df`` (analyze_experiment's
    ``error``), else the fit's residual mean square on its degrees of freedom.
    """
    if "prior_sigma" in scatter:
        variance, df = float(scatter["prior_sigma"]) ** 2, math.inf
    elif "error_variance" in scatter and float(scatter.get("error_df", 0)) > 0:
        variance, df = float(scatter["error_variance"]), float(scatter["error_df"])
    elif "mse_residual" in scatter and float(scatter.get("df_residual", 0)) > 0:
        variance, df = float(scatter["mse_residual"]), float(scatter["df_residual"])
    else:
        raise ValueError(
            "The model has no estimate of the error: it needs mse_residual with df_residual above 0, an "
            "error_variance with error_df above 0 (analyze_experiment's error), or a prior_sigma "
            "(analyze_experiment's sigma)."
        )
    if not (math.isfinite(variance) and variance > 0):
        raise ValueError(f"The model's error variance is {variance}; the cone needs a finite one above 0.")
    return variance, df


def _tested_directions(
    table: pd.DataFrame, names: list[str], way: np.ndarray, inverse: np.ndarray, cone: tuple[float, float, float]
) -> pd.DataFrame:
    """Return the directions, each with the F statistic of the gradient along it, its p-value and ``in_cone``."""
    size, critical, df = cone
    missing = [name for name in names if name not in table.columns]
    if missing:
        raise ValueError(f"directions has no column for {missing}; it needs one for each of {names}.")
    steps = table[names].to_numpy(dtype=float)
    lengths = np.einsum("ij,jk,ik->i", steps, inverse, steps)
    if not np.isfinite(steps).all() or np.any(lengths <= 0):
        raise ValueError("Each direction needs a finite value for every factor, not all of them zero.")
    k = len(names)
    # The gradient fits a direction away from it best with lambda = 0, so such a direction meets the whole gradient.
    along = np.maximum(steps @ inverse @ way, 0.0)
    statistic = np.maximum(size - along**2 / lengths, 0.0) / (k - 1)
    p_value = stats.chi2.sf(statistic * (k - 1), k - 1) if math.isinf(df) else stats.f.sf(statistic, k - 1, df)
    return table.assign(f_statistic=statistic, p_value=p_value, in_cone=statistic <= critical)


def _components(model: Mapping[str, Any], names: list[str]) -> list[str]:
    """Return the mixture components of a model: those its fit names, or every factor of one that is of a blend.

    A fit that says what it is gets the answer of ``optimize_responses(method="steepest_ascent")``.
    """
    check_components(model, names)
    refuse_constant_total(model)
    if not is_of_a_blend(model, names, "steepest_path"):
        return []
    return list(model.get("mixture_components") or names)


def _on_the_simplex(
    components: Sequence[str],
    names: list[str],
    ranges: Mapping[str, Mapping[str, float]],
    limits: tuple[list[str], np.ndarray, np.ndarray, np.ndarray],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return the *limits* of a path, as :func:`_limits` does, with each of a mixture's *components* at 0 or more.

    Raises
    ------
    ValueError
        If no equality among the limits holds the components' total, or one holds it at other than 1.
    """
    texts, normals, bounds, equal = limits
    total = np.array([_unit(name, ranges) if name in components else 0.0 for name in names])  # for one coded unit
    centers = {name: sum(_ends(name, ranges)) / 2.0 for name in components}
    weights = np.linalg.lstsq(normals[equal].T, total, rcond=None)[0] if equal.any() else np.zeros(0)
    if not equal.any() or not np.allclose(normals[equal].T @ weights, total):
        raise ValueError(
            "The model is of a blend, whose components sum to 1; a path of steepest ascent moves each factor on its "
            f"own and would leave the simplex. Give steepest_path the constraint '{' + '.join(components)} == 1' and "
            "a base that is a blend, each component 0 or more: the path then keeps the total, and turns or stops "
            "where a component reaches 0. Or use optimize_responses with method='desirability' for the best blend."
        )
    if abs((held := float(weights @ bounds[equal]) + sum(centers.values())) - 1.0) > _ON_TOTAL:
        raise ValueError(f"The constraints hold the total of the components {list(components)} at {held:g}, not at 1.")
    rows = np.array([[-_unit(name, ranges) if name == one else 0.0 for name in names] for one in components])
    kept = [f"{name} >= 0" for name in components]
    return (
        [*texts, *kept],
        np.vstack([normals, rows]),
        np.append(bounds, list(centers.values())),
        np.append(equal, np.zeros(len(kept), dtype=bool)),
    )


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
    ends = {name: _ends(name, ranges) for name in names}
    # A coding may run from high to low; a region's factor may not, and a linear form does not depend on its ends.
    factors = [Factor(name=name, low=min(pair), high=max(pair)) for name, pair in ends.items()]
    read = [_as_inequality(text) for text in constraints]
    region = DesignRegion(factors, [limit for limit, _ in read])
    centre = np.array([(low + high) / 2.0 for low, high in ends.values()])
    half = np.array([(high - low) / 2.0 for low, high in ends.values()])
    texts: list[str] = []
    normals, bounds, equal = [], [], []
    for text, (_, equality), form in zip(constraints, read, region.linear_forms(), strict=True):
        # The path leaves the box, so a limit linear over the box only (abs(A) with A above 0) is not one.
        if form is None or not _linear_by_its_syntax(text):
            raise ValueError(f"The path turns along linear limits only; {text!r} is not one.")
        coefficients, low, high = form
        actual = np.array([coefficients.get(name, 0.0) for name in names])
        same = equality or (low is not None and low == high)
        sides: tuple[tuple[float, float | None], ...] = ((1.0, high), (-1.0, low))
        if equality:  # read as L <= R: its one bound is the equality's, on the side that makes the normal L - R's
            sides = sides[:1] if high is not None else sides[1:]
        elif same:
            sides = sides[:1]
        # In coded units, sum(c * X) = sum(c * centre) + sum(c * half * x).
        for sign, bound in sides:
            if bound is not None:
                texts.append(text)
                normals.append(sign * actual * half)
                bounds.append(sign * (bound - actual @ centre))
                equal.append(same)
    return texts, np.reshape(normals, (len(normals), len(names))), np.array(bounds), np.array(equal, dtype=bool)


def _as_inequality(text: str) -> tuple[str, bool]:
    """Return an equality ``L == R`` as ``L <= R``, which a region takes, and whether ``text`` was an equality.

    Only the ``==`` is rewritten, where it stands, so the limit keeps its length: a region refuses a limit
    of more than 500 characters, and any longer rewrite would refuse an equality the caller wrote within them.
    """
    try:
        body = ast.parse(text, mode="eval").body
    except SyntaxError:
        return text, False  # the region says what is wrong with it
    if not (isinstance(body, ast.Compare) and any(isinstance(op, ast.Eq) for op in body.ops)):
        return text, False
    if len(body.ops) > 1:
        raise ValueError(f"An equality has two sides, as 'X1 + X2 + X3 == 1'; {text!r} chains more.")
    # ast counts columns within a line, so a limit written over several lines is read on one: a line break
    # inside brackets is a space to Python. It counts them in UTF-8 bytes; the one ``==`` between the two
    # sides is the comparison's.
    flat = text.replace("\r", " ").replace("\n", " ")
    body = cast("ast.Compare", ast.parse(flat, mode="eval").body)
    raw, after, before = flat.encode(), body.left.end_col_offset, body.comparators[0].col_offset
    return (raw[:after] + raw[after:before].replace(b"==", b"<=", 1) + raw[before:]).decode(), True


#: The comparisons a limit is written with, as they are written.
_COMPARISONS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


def _linear_pieces(factors: list[Factor], limits: list[str]) -> tuple[list[str], list[str]]:
    """Return the comparisons in *limits* that are linear in *factors*, which a path can turn along, and the others.

    A chain is split into its comparisons, ``A <= B <= 0.8`` into ``A <= B`` and ``B <= 0.8``, each
    side as written: a region reads such a chain as no linear form, though each piece is one.
    """
    pieces = []
    for text in limits:
        compare = cast("ast.Compare", ast.parse(text, mode="eval").body)  # a region holds its limits as comparisons
        sides = [ast.get_source_segment(text, side) for side in [compare.left, *compare.comparators]]
        pieces += (
            [text]
            if len(compare.ops) == 1
            else [f"{a} {_COMPARISONS[type(op)]} {b}" for op, a, b in zip(compare.ops, sides, sides[1:], strict=False)]
        )
    forms = DesignRegion(factors, pieces).linear_forms()
    linear = [
        piece for piece, form in zip(pieces, forms, strict=True) if form is not None and _linear_by_its_syntax(piece)
    ]
    return linear, [piece for piece in pieces if piece not in linear]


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
            low, high = _ends(name, ranges)
            coded[i] = (float(point[name]) - (low + high) / 2.0) / ((high - low) / 2.0)
    return coded


def _ends(name: str, ranges: Mapping[str, Mapping[str, float]]) -> tuple[float, float]:
    """Return the settings a factor is coded -1 and +1 at: its range, or -1 and +1 without one."""
    low, high = (float(ranges[name][end]) for end in ("low", "high")) if name in ranges else (-1.0, 1.0)
    if not (math.isfinite(low) and math.isfinite(high) and low != high):
        raise ValueError(
            f"{name!r} is coded from {low:g} to {high:g}, which gives no coded unit: a range of finite, "
            "different ends is needed to read a setting of it."
        )
    return low, high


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
        # A factor coded from its high end to its low end has a negative unit: the amount is a size, not a way.
        return lead, way * (float(amount) / abs(_unit(lead, ranges))) / abs(slope)
    if isinstance(step, bool) or not (isinstance(step, numbers.Real) and math.isfinite(step) and step > 0):
        raise ValueError(f"step must be a positive number of coded units, or {{lead: amount}}; got {step!r}.")
    return None, way * float(step) / np.linalg.norm(way)
