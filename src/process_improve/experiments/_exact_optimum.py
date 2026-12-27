# (c) Kevin Dunn, 2010-2026. MIT License.

"""The setting of largest composite desirability, proven, when every model and every constraint is a straight line.

A response that is a straight line in the factors gives Derringer-Suich ramps that are
straight lines too, and the logarithm of the composite desirability is then a concave
function of those ramps. Over a region with straight constraints, factors that are left
out or used at no less than a minimum, and limits on how many factors are used, the
best setting solves a mixed-integer program with that concave objective.

A goal of smooth shape has Harrington's curve in place of a ramp. The logarithm of that
curve is itself concave in a straight-line response (a target's for an exponent of 1 or
more), so it takes the place of the logarithm of a ramp, and the rest is the same.

Each logarithm is replaced by tangents, which lie on or above it. What is left is a
mixed-integer *linear* program, which HiGHS solves to proven optimality: its solution
says which factors to use, and its objective is an upper bound on the desirability of
every setting in the region. With those factors in use the best setting is a linear
program's, refined with tangents where its own solution sits until bound and
desirability agree (Kelley's cutting planes, 1960). The tangents at that setting then
go to the mixed-integer program, whose bound for this set of factors is now exact,
and it is solved again: it returns the same set, which proves the setting, or a set
that may still be better. No setting of the region scores higher than a proven one,
which a search from starting points cannot say. The program leaves out the settings
where a linear ramp is below 0.001, so its setting is called proven only when it scores
no less than the most that any setting left out could.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint

from process_improve.experiments._desirability import smooth_scale

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

#: A ramp below this is taken as a desirability of 0, which this search does not look for.
_LOWEST_RAMP = 1e-3
#: The lowest desirability at which a tangent touches the logarithm of a smooth curve. A tangent lies above the
#: curve everywhere, so the bound holds below this too; a setting that scores lower is only never proven.
_LOWEST_SMOOTH = 1e-30
#: The desirabilities at which the tangents to the logarithm of a smooth curve touch it, before any are added.
_FIRST_SMOOTH = (_LOWEST_SMOOTH, 1e-12, 1e-5, 1e-2, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999)
#: Where the tangents to the logarithm of a ramp touch it, before any are added. A tangent at a low ramp is
#: steep, and steep rows beside flat ones are hard on the solver, so the low ones are added only where needed.
_FIRST_TANGENTS = np.geomspace(0.05, 1.0, 10)
#: The bound and the setting found agree when their composite desirabilities differ by less than this fraction.
#: HiGHS meets its constraints to about 1e-7, so a closer agreement is not to be had from it.
_AGREEMENT = 1e-6
#: The agreement asked of the best setting of one set of factors, whose tangents the bound is then built on.
_AGREEMENT_IN_SET = 1e-7
#: Two tangents whose points differ by less than this fraction are taken as the same tangent: the second would
#: lower the bound by less than 1e-8 of it, and HiGHS can hardly tell their two rows apart.
_SAME_TANGENT = 1e-4
#: The most rounds of tangents, and the seconds the search may take; one program is given what is left of them.
_ROUNDS = 30
_SECONDS = 20.0
#: The statuses :func:`scipy.optimize.milp` gives a program that HiGHS had no time to finish, and one that it could
#: not solve ("Solve error").
_TIME_LIMIT = 1
_SOLVE_ERROR = 4
#: How far inside the limits of an ``"in_range"`` goal the setting is kept, as a fraction of their width. A setting
#: on a limit is beyond it by rounding as often as not, and the goal then scores 0. HiGHS meets a row to about
#: 1e-7, so this leaves the setting inside by as much again. The bound is taken without it.
_INSIDE = 2e-7


@dataclass
class StraightRegion:
    """A region whose constraints are straight lines, over the factors of the models, in their order.

    Parameters
    ----------
    bounds : list[tuple[float, float]]
        The lowest and the highest setting of each factor.
    rows : list[tuple[np.ndarray, float]]
        Each ``(a, b)`` is the constraint ``a @ x <= b``.
    components : list[int]
        The factors that are proportions of a blend: they sum to 1. Empty without a blend.
    gaps : list[tuple[int, float, float]]
        ``(column, zero, minimum)`` for each factor that is left out (at ``zero``) or used
        at no less than ``minimum``.
    counts : list[tuple[list[int], int, int]]
        For each limit on how many factors are used: the positions in ``gaps`` of the
        factors it counts that can be left out, and the fewest and the most of those
        that may be used (the limit, less the factors it counts that are always used).
    """

    bounds: list[tuple[float, float]]
    rows: list[tuple[np.ndarray, float]] = field(default_factory=list)
    components: list[int] = field(default_factory=list)
    gaps: list[tuple[int, float, float]] = field(default_factory=list)
    counts: list[tuple[list[int], int, int]] = field(default_factory=list)


@dataclass
class ExactOptimum:
    """The setting found, and the composite desirability that no setting of the region exceeds."""

    x: np.ndarray
    #: The setting's own composite desirability.
    score: float
    #: The composite desirability no setting of the region exceeds, when ``holds``.
    bound: float
    #: Whether HiGHS solved the program the bound is from to the end, and the setting found scores no less than
    #: the most that a setting the program leaves out could. A bound that does not hold is no bound.
    holds: bool
    #: Whether the seconds allowed ended the search. A faster or less busy machine may then find, or prove, more.
    out_of_time: bool = False

    def proves(self, score: float) -> bool:
        """Whether a setting that scores ``score`` is proven the best: it reaches the bound, which holds."""
        return self.holds and abs(self.bound - score) <= _AGREEMENT * self.bound

    @property
    def proven(self) -> bool:
        """Whether the setting found is proven the best of the region."""
        return self.proves(self.score)


@dataclass
class _Curve:
    """The logarithm of one desirability: a concave curve of a variable that follows a straight line in the factors.

    A ramp's variable is the ramp, which is at most the line ``slope @ x + constant`` and at most 1.
    A smooth curve's variable is the line itself.
    """

    slope: np.ndarray
    constant: float
    #: The tangents to the curve at a point, each ``(gradient, intercept)``: two at a corner, one for each side.
    tangents: Callable[[float], list[tuple[float, float]]]
    #: The lowest and the highest point at which a tangent touches the curve.
    low: float
    high: float
    #: Where the tangents touch the curve before any are added.
    first: tuple[float, ...]
    #: Whether the variable is the line itself. A ramp is no more than its line, and stays between ``low`` and ``high``.
    on_line: bool = True
    #: Two tangents are the same when their points differ by less than `_SAME_TANGENT` of the larger of this and
    #: the point: 0 for a ramp, whose points are compared as fractions of one another.
    unit: float = 1.0
    #: The lowest the score is held to: the curve at ``low`` for a ramp, which goes no lower.
    floor: float = -np.inf
    #: Which response's score lies under the curve.
    score: int = 0


def _ramp(slope: np.ndarray, constant: float, exponent: float) -> _Curve:
    """Return ``exponent * log(ramp)``, for the ramp ``min(1, slope @ x + constant)``."""
    return _Curve(
        slope,
        constant,
        lambda touch: [(exponent / touch, exponent * (np.log(touch) - 1.0))],
        _LOWEST_RAMP,
        1.0,
        tuple(_FIRST_TANGENTS),
        on_line=False,
        unit=0.0,
        floor=exponent * np.log(_LOWEST_RAMP),
    )


def _smooth_one_sided(goal: dict[str, Any], slope: np.ndarray, intercept: float) -> _Curve:
    """Return ``-exp(-u)``, the logarithm of Harrington's one-sided curve; ``u`` is a straight line in the response."""
    at_zero, per_unit = smooth_scale(goal)
    lowest = -np.log(-np.log(_LOWEST_SMOOTH))
    return _Curve(
        per_unit * slope,
        at_zero + per_unit * intercept,
        lambda touch: [(float(np.exp(-touch)), -float(np.exp(-touch)) * (1.0 + touch))],
        lowest,
        np.inf,
        tuple(float(-np.log(-np.log(d))) for d in _FIRST_SMOOTH),
    )


def _smooth_target(goal: dict[str, Any], slope: np.ndarray, intercept: float) -> _Curve:
    """Return ``-|z| ** exponent``, the logarithm of Harrington's two-sided curve, for an exponent of 1 or more.

    The variable is the response's distance above the target as a fraction of ``high - low``, which is a
    straight line in the factors. ``z`` is that distance over the fraction of the range on its side.
    """
    low, target, high = float(goal["low"]), float(goal["target"]), float(goal["high"])
    exponent = float(goal.get("exponent", 2.0))
    below, above = (target - low) / (high - low), (high - target) / (high - low)

    def tangents(touch: float) -> list[tuple[float, float]]:
        if touch == 0.0:  # the top: flat for an exponent above 1, and a corner with a tangent on each side at 1
            return [(0.0, 0.0)] if exponent > 1.0 else [(-1.0 / above, 0.0), (1.0 / below, 0.0)]
        side, sign = (above, -1.0) if touch > 0.0 else (below, 1.0)
        z = abs(touch) / side
        return [(sign * exponent * z ** (exponent - 1.0) / side, (exponent - 1.0) * z**exponent)]

    farthest = float(-np.log(_LOWEST_SMOOTH)) ** (1.0 / exponent)
    reach = [float(-np.log(d)) ** (1.0 / exponent) for d in _FIRST_SMOOTH]
    first = (0.0, *(-below * z for z in reach), *(above * z for z in reach))
    width = high - low
    # The curve is as narrow as its narrower side, so that is the size two tangents' points are compared on: on
    # the whole range, the tangents a target near a limit needs on its narrow side would be taken as the same.
    return _Curve(
        slope / width,
        (intercept - target) / width,
        tangents,
        -below * farthest,
        above * farthest,
        first,
        unit=min(below, above),
    )


def _curves(
    goal: dict[str, Any], slope: np.ndarray, intercept: float
) -> tuple[list[_Curve], list[tuple[np.ndarray, float]]]:
    """Return a goal's curves and its limits, for the response ``slope @ x + intercept``.

    The logarithm of the goal's desirability is the lowest of its curves: one, or the two ramps of a
    linear target. A limit is a row ``(a, b)`` of ``a @ x <= b``, in units of the width of the range,
    which an ``"in_range"`` goal has in place of a curve.
    """
    low, high = float(goal["low"]), float(goal["high"])
    weight = float(goal.get("weight", 1.0))
    if goal["goal"] == "in_range":
        width = high - low
        return [], [(slope / width, (high - intercept) / width), (-slope / width, (intercept - low) / width)]
    if goal.get("shape", "linear") == "smooth":
        smooth = _smooth_target if goal["goal"] == "target" else _smooth_one_sided
        return [smooth(goal, slope, intercept)], []
    rising = _ramp(slope / (high - low), (intercept - low) / (high - low), weight)
    falling = _ramp(-slope / (high - low), (high - intercept) / (high - low), weight)
    if goal["goal"] == "maximize":
        return [rising], []
    if goal["goal"] == "minimize":
        return [falling], []
    target = float(goal["target"])
    below = _ramp(slope / (target - low), (intercept - low) / (target - low), weight)
    above = _ramp(
        -slope / (high - target), (high - intercept) / (high - target), float(goal.get("weight_high", weight))
    )
    return [below, above], []


class _Programme:
    """The mixed-integer linear program: its variables are the factors, the factors in use, the curves' and the scores.

    A score is the logarithm of one response's desirability, held under the tangents to
    its curves. The program maximizes the scores' weighted sum, the logarithm of the composite.
    """

    def __init__(
        self,
        region: StraightRegion,
        models: Sequence[tuple[np.ndarray, float]],
        goals: Sequence[dict[str, Any]],
        importances: Sequence[float] | None,
    ) -> None:
        self.k, self.n_gaps, self.gaps = len(region.bounds), len(region.gaps), region.gaps
        self.out_of_time = False  # whether HiGHS had to stop one of the programs before it was solved
        in_range: list[tuple[np.ndarray, float]] = []
        self.curves: list[_Curve] = []
        fractions: list[float] = []
        for i, ((slope, intercept), goal) in enumerate(zip(models, goals, strict=True)):
            curves, rows = _curves(goal, slope, intercept)
            in_range += rows
            for curve in curves:
                curve.score = len(fractions)
            if curves:
                self.curves += curves
                fractions.append(1.0 if importances is None else float(importances[i]))
        self.first_ramp = self.k + self.n_gaps
        self.first_score = self.first_ramp + len(self.curves)
        self.n = self.first_score + len(fractions)
        self.rows: list[np.ndarray] = []
        self.low: list[float] = []
        self.high: list[float] = []
        for a, b in region.rows:
            self._add({j: a[j] for j in range(self.k)}, -np.inf, b)
        self.kept_inside = range(len(self.rows), len(self.rows) + len(in_range))  # the rows of the in-range limits
        for a, b in in_range:
            self._add({j: a[j] for j in range(self.k)}, -np.inf, b - _INSIDE)
        self._add_region(region)
        for q, curve in enumerate(self.curves):
            row = {**{j: -curve.slope[j] for j in range(self.k)}, self.first_ramp + q: 1.0}
            self._add(row, curve.constant if curve.on_line else -np.inf, curve.constant)
        self.cost = np.zeros(self.n)
        self.cost[self.first_score :] = -np.array(fractions) / sum(fractions)
        self.touches: list[list[float]] = [[] for _ in self.curves]
        for q, curve in enumerate(self.curves):
            for touch in curve.first:
                self._add_tangent(q, float(touch))

    @property
    def left_out(self) -> float:
        """The composite desirability that every setting the program leaves out scores below.

        It leaves out a setting with a ramp below `_LOWEST_RAMP`. That response's desirability is then
        below its curve's floor and no other is above 1, so the composite is below the floor to the
        power of the response's fraction of the importances; the largest such value covers every ramp.
        """
        ramps = [curve for curve in self.curves if not curve.on_line]
        floors = [-self.cost[self.first_score + curve.score] * curve.floor for curve in ramps]
        return float(np.exp(max(floors))) if floors else 0.0

    def _add_region(self, region: StraightRegion) -> None:
        """Add the blend's sum, the factors left out or in use, and the limits on how many are, and set the bounds."""
        if region.components:
            self._add(dict.fromkeys(region.components, 1.0), 1.0, 1.0)
        lower, upper = (np.array(side, dtype=float) for side in zip(*region.bounds, strict=True))
        can_use = np.ones(self.n_gaps)
        for p, (j, zero, minimum) in enumerate(region.gaps):
            lower[j] = zero
            can_use[p] = float(upper[j] >= minimum)  # a search box that ends below the minimum leaves the factor out
            self._add({j: 1.0, self.k + p: -(upper[j] - zero)}, -np.inf, zero)  # at zero unless it is in use
            self._add({j: 1.0, self.k + p: -(minimum - zero)}, zero, np.inf)  # at its minimum or above when it is
        self.lower, self.upper = lower, upper
        for members, fewest, most in region.counts:
            self._add({self.k + p: 1.0 for p in members}, fewest, most)
        # A ramp stays between its lowest value and 1, and its score above the logarithm of the lowest ramp. A smooth
        # curve's variable is its line, wherever that goes, so neither it nor its score is held.
        deepest = min((curve.floor for curve in self.curves if not curve.on_line), default=0.0)
        lowest_score = np.full(self.n - self.first_score, deepest)
        lowest_score[[curve.score for curve in self.curves if curve.on_line]] = -np.inf
        self.bounds = Bounds(
            np.concatenate(
                [lower, np.zeros(self.n_gaps), [-np.inf if c.on_line else c.low for c in self.curves], lowest_score]
            ),
            np.concatenate(
                [upper, can_use, [np.inf if c.on_line else c.high for c in self.curves], np.zeros(len(lowest_score))]
            ),
        )
        self.integrality = np.zeros(self.n)
        self.integrality[self.k : self.first_ramp] = 1

    def _add(self, coefficients: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(self.n)
        for column, value in coefficients.items():
            row[column] = value
        self.rows.append(row)
        self.low.append(low)
        self.high.append(high)

    def _add_tangent(self, q: int, touch: float) -> bool:
        """Hold the score of curve ``q`` under the tangent to the curve at ``touch``.

        A tangent next to one already there adds nothing but two rows that HiGHS can
        hardly tell apart, so it is not added; the return says whether it was.
        """
        curve = self.curves[q]
        if any(abs(touch - other) <= _SAME_TANGENT * max(abs(other), curve.unit) for other in self.touches[q]):
            return False
        self.touches[q].append(touch)
        for gradient, intercept in curve.tangents(touch):
            self._add({self.first_score + curve.score: 1.0, self.first_ramp + q: -gradient}, -np.inf, intercept)
        return True

    def add_tangents(self, x: np.ndarray) -> bool:
        """Add the tangents at each curve's value at the setting ``x``; return whether any was new."""
        added = False
        for q, curve in enumerate(self.curves):
            value = float(np.clip(curve.slope @ x + curve.constant, curve.low, curve.high))
            added = self._add_tangent(q, value) or added
        return added

    def solve(
        self, used: np.ndarray | None = None, margin: float = _INSIDE, seconds: float = _SECONDS
    ) -> tuple[np.ndarray, np.ndarray, float, bool] | None:
        """Return the program's setting, the factors it uses, its bound on the desirability, and whether it is solved.

        With ``used``, which says for each factor that can be left out whether it is in
        use, the program is the linear one over that set of factors. ``margin`` is how
        far inside the limits of the in-range goals the setting is kept; with 0 the bound
        is the one over the whole region. ``seconds`` is the time HiGHS may take: a
        program it does not finish in them is not solved, and its bound proves nothing.
        """
        from process_improve.experiments.designs_omars_ilp import _run_milp  # noqa: PLC0415

        bounds, integrality = self.bounds, self.integrality
        if used is not None:
            lower, upper = bounds.lb.copy(), bounds.ub.copy()
            lower[self.k : self.k + self.n_gaps] = upper[self.k : self.k + self.n_gaps] = used
            bounds, integrality = Bounds(lower, upper), np.zeros(self.n)
        high = np.array(self.high)
        high[list(self.kept_inside)] += _INSIDE - margin
        rows = [LinearConstraint(np.array(self.rows), self.low, high)]
        options = {"time_limit": seconds, "mip_rel_gap": 0.0}
        solved = _run_milp(self.cost, rows, options, integrality=integrality, bounds=bounds)
        if solved.x is None and solved.status == _SOLVE_ERROR:
            # HiGHS's presolve fails on a program now and then that HiGHS solves without it.
            solved = _run_milp(self.cost, rows, {**options, "presolve": False}, integrality=integrality, bounds=bounds)
        self.out_of_time = self.out_of_time or solved.status == _TIME_LIMIT
        if solved.x is None:
            return None
        # HiGHS may stop within 1e-6 of the best objective: its own bound on that objective is the one that holds.
        dual = getattr(solved, "mip_dual_bound", None)  # None for a linear program
        lowest = float(solved.fun) if dual is None else min(float(solved.fun), float(dual))
        in_use = np.round(solved.x[self.k : self.k + self.n_gaps])
        # HiGHS meets a bound to about 1e-7: a factor left out is put at its zero, one in use at its minimum or above.
        x = np.clip(solved.x[: self.k], self.lower, self.upper)
        for p, (j, zero, minimum) in enumerate(self.gaps):
            x[j] = max(x[j], minimum) if in_use[p] else zero
        return x, in_use, float(np.exp(-lowest)), solved.status == 0

    def best_with(self, used: np.ndarray, start: np.ndarray, desirability: Callable[[np.ndarray], float]) -> np.ndarray:
        """Return the setting of largest desirability that uses the factors ``used`` marks, from ``start`` on.

        The tangents this adds on the way are taken out again: only those at the setting
        returned are for the caller to keep, which leaves the program's tangents apart
        from one another.
        """
        n_rows, n_touches = len(self.rows), [len(touches) for touches in self.touches]
        x = start
        for _ in range(_ROUNDS):
            if not self.add_tangents(x):
                break
            solved = self.solve(used)
            if solved is None:
                break
            x, bound = solved[0], solved[2]
            if bound - desirability(x) <= _AGREEMENT_IN_SET * bound:
                break
        del self.rows[n_rows:], self.low[n_rows:], self.high[n_rows:]
        for touches, n in zip(self.touches, n_touches, strict=True):
            del touches[n:]
        return x


def _is_smooth_target(goal: dict[str, Any]) -> bool:
    return goal["goal"] == "target" and goal.get("shape", "linear") == "smooth"


def exact_optimum(
    region: StraightRegion,
    models: Sequence[tuple[np.ndarray, float]],
    goals: Sequence[dict[str, Any]],
    importances: Sequence[float] | None,
    desirability: Callable[[np.ndarray], float],
) -> ExactOptimum | None:
    """Return the setting of largest composite desirability in ``region``, or None when no setting scores above 0.

    Parameters
    ----------
    region : StraightRegion
        Where to look.
    models : sequence of tuple[np.ndarray, float]
        The slopes and the intercept of each response: ``y = slopes @ x + intercept``.
    goals : sequence of dict
        The goal of each response, as :func:`~process_improve.experiments._desirability.individual_desirability`
        takes it.
    importances : sequence of float or None
        The relative importance of each response in the composite; equal when None.
    desirability : callable
        The composite desirability of a setting, by which the setting found is judged.

    Returns
    -------
    ExactOptimum or None
        The best setting found, its composite desirability, and the composite desirability
        that no setting of the region exceeds; the setting is proven when the two agree.
        None when the program has no solution: the region is empty, or every setting
        leaves a linear desirability at 0. None also for a smooth target with an exponent
        below 1, and when the setting found scores 0 as a float.

    Raises
    ------
    TimeoutError
        If the seconds allowed (:data:`_SECONDS`) ended the search before it found any setting.
    """
    # shortcut: a smooth target with an exponent below 1 is searched for from starting points and its setting is
    # not proven; the logarithm of its curve is convex on each side of the target, so tangents do not bound it.
    if any(_is_smooth_target(goal) and float(goal.get("exponent", 2.0)) < 1.0 for goal in goals):
        return None
    programme = _Programme(region, models, goals, importances)
    best_x, best_score, bound, holds = None, 0.0, 1.0, False
    began = time.monotonic()
    for _ in range(_ROUNDS):
        left = _SECONDS - (time.monotonic() - began)
        solved = programme.solve(seconds=max(left, 1.0))
        if solved is None:
            break
        start, used, bound, holds = solved
        x = programme.best_with(used, start, desirability)
        score = desirability(x)
        if best_x is None or score > best_score:
            best_x, best_score = x, score
        agree = bound - best_score <= _AGREEMENT * bound
        if agree or not holds or not programme.add_tangents(x):
            break
        if left <= 0:
            programme.out_of_time = True
            break
    if best_x is None and programme.out_of_time:
        msg = f"The exact search found no setting in the {_SECONDS:g} seconds it may take."
        raise TimeoutError(msg)
    if best_x is None or best_score <= 0.0:  # a smooth curve so far from its limits that a float shows it as 0
        return None
    if holds and len(programme.kept_inside):
        # The setting was kept inside the limits of the in-range goals: the bound is taken of the region up to them.
        whole = programme.solve(margin=0.0)
        holds = whole is not None and whole[3]
        bound = bound if whole is None else whole[2]
    # The bound is of the settings in the program. It holds for those left out too only when the setting
    # found scores as much as any of them could.
    return ExactOptimum(
        best_x, best_score, bound, holds and best_score >= programme.left_out, out_of_time=programme.out_of_time
    )
