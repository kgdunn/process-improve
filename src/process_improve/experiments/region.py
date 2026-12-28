# (c) Kevin Dunn, 2010-2026. MIT License.

"""The experimental region: the set of factor settings a design, an evaluation and an optimum may use.

A :class:`DesignRegion` joins the factors and their constraints into one object, so
the same region can drive the three places it matters:

- :func:`~process_improve.experiments.generate_design` places runs inside it;
- :func:`~process_improve.experiments.evaluate_design` averages (I-efficiency) and
  maximizes (G-efficiency) the prediction variance over it, not over the full box;
- :func:`~process_improve.experiments.optimize_responses` searches for an optimum
  inside it, so the recommended settings are ones the plant can run.

Three kinds of region exist, and each works in its own *design units*:

- ``"box"``: continuous (and categorical) factors, in coded units ``[-1, 1]``, with
  optional inequality constraints written in actual units;
- ``"mixture"``: mixture components, as proportions summing to 1, with optional
  component bounds and linear inequality constraints;
- ``"mixture_process"``: mixture components and process factors together, the product
  of a mixture region and a box region. Each constraint limits one of the two parts.

A box region's constraints may also name categorical factors (see
:mod:`~process_improve.experiments._rules`): ``"not (catalyst == 'B' and solvent == 'Y')"``
disallows a combination of levels, and ``"not (catalyst == 'B' and T > 180)"`` limits
``T`` on one level only. Such a region is one region of continuous settings for each
allowed combination of levels: :meth:`~DesignRegion.allowed_combinations` lists them,
:meth:`~DesignRegion.given` returns the one for a combination, and
:meth:`~DesignRegion.feasible` and :meth:`~DesignRegion.sample_frame` take the levels
into account.

``generate_design`` records the region it used in ``DesignResult.metadata["region"]``
as a plain dict, which :meth:`DesignRegion.from_dict` turns back into a region.

A box region also describes itself, in actual units, for someone writing limits on
the settings: the fraction of the box it keeps (:meth:`~DesignRegion.volume_fraction`,
exact for straight limits), whether anything is left (:meth:`~DesignRegion.is_empty`),
the range each factor can still reach (:meth:`~DesignRegion.implied_bounds`), a central
setting to hold other factors at (:meth:`~DesignRegion.centroid`), the limits that remove
nothing (:meth:`~DesignRegion.redundant_constraints`), each limit's affine form
(:meth:`~DesignRegion.linear_forms`), its corners (:meth:`~DesignRegion.vertices`), and
pictures of it on any two factors: its shadow (:meth:`~DesignRegion.shadow`), a slice
through it (:meth:`~DesignRegion.slice_polygon`, :meth:`~DesignRegion.slice_lines`) and
the slack of a grid (:meth:`~DesignRegion.slice_slack`). Every answer is deterministic,
and fast enough to recompute on each edit of 8 limits on 8 factors.
"""

from __future__ import annotations

import ast
import itertools
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.stats import qmc

from process_improve.experiments._count_rules import count_rules, is_count_rule, used_sets, without_count_rules
from process_improve.experiments._polytope_quadrature import box_rule, polytope_rule
from process_improve.experiments._region_geometry import (
    MAX_VERTICES,
    box_fraction,
    box_vertices,
    cells_meeting,
    clip_square,
    convex_polygon,
    points_inside,
    round_significant,
    simplex_fraction,
    uniform_points_inside,
)
from process_improve.experiments._region_quadrature import columns_named, curved_fraction
from process_improve.experiments._rules import Rules, compile_rules, text_labels
from process_improve.experiments._uniform_sampling import (
    _TOL,
    UniformSampler,
    _affine_form,
    _compares_numbers_only,
    _Inequality,
    _linear_row,
    _spread,
)
from process_improve.experiments.factor import Constraint, Factor, FactorType, as_constraints

#: Sobol points behind :meth:`DesignRegion.volume_fraction` and the searches of a curved region.
_N_SAMPLES = 2**14
#: Sobol points on which a curved limit is evaluated to find the factors it names.
_PROBE_POINTS = 2**8
#: Points spread inside the polytope of the linear constraints, to search a curved region with.
_N_INSIDE = 2**12
#: Cells per axis of a shadow mask, and grid points per axis of a slice mask.
_SHADOW_CELLS = 40
_SLICE_POINTS = 61
#: Significant figures of the numbers reported in actual units, and the relative size below which a
#: coefficient or a coordinate is taken to be zero.
_DIGITS = 12
_SNAP = 1e-9
#: A setting reported in actual units is rounded no coarser than this fraction of its factor's range, which
#: takes more than 12 figures for a range narrow next to its values, up to 16 figures (see ``_actual``).
_RESOLUTION = 1e-10
_MOST_DIGITS = 16
#: How far above its zero, in coded units, a factor a count rule counts without a ``min_when_used`` is taken as
#: used when a piece of the region is checked by a linear program: well above the solver's tolerance of 1e-7.
#: shortcut: a region that uses such a factor only below this is judged from a sample of its pieces, as before;
#: a least amount for a used factor would remove the shortcut.
_COUNTED_STEP = 1e-4
#: Seconds the mixed-integer search over a region's pieces may take, over all its programs. shortcut: a region it
#: cannot settle in that time (many factors held near their minimums, under a limit no set of them meets) is
#: judged as before: from a sample of its pieces, or as if it had no gaps; a faster exact search would remove it.
_PIECES_SECONDS = 5.0
#: Most pieces of a box with gaps (one per set of its factors with a ``min_when_used`` left out) whose vertices
#: are listed: 8 such factors. shortcut: with more, vertices() refuses and the shadow is sampled without the pieces;
#: listing only the pieces that hold a setting would raise it.
_MOST_PIECES = 2**8
#: ``scipy.optimize.linprog`` status of a problem with no feasible point.
_INFEASIBLE = 2
#: Most rows :meth:`DesignRegion.support_frame` lists.
_MAX_SUPPORT_ROWS = 100_000


class DesignRegion:
    """Factors plus constraints, with feasibility tests and uniform sampling in design units.

    A factor with a ``min_when_used`` is 0 or at least that minimum, so the region leaves
    out the settings between the two: :meth:`feasible` is False there, and :meth:`is_empty`
    and :meth:`implied_bounds` leave them out. The other diagnostics of a box region
    (:meth:`vertices`, :meth:`volume_fraction` and the others) describe the region over
    the factor's whole range, those settings included.

    Parameters
    ----------
    factors : list[Factor]
        Mixture components, continuous and categorical factors, or mixture components
        together with process factors.
    constraints : Sequence[Constraint | dict | str] or None
        Inequalities in actual units (proportions for mixtures): ``Constraint`` objects,
        their dict form (as :meth:`to_dict` writes it) or bare expressions such as
        ``"3*T + 5*D <= 600"``, mixed freely. In a mixture-process region each one names
        components only or process factors only. In a box region a constraint may also
        compare a categorical factor with its levels and join comparisons with ``and``,
        ``or`` and ``not``, as in ``"not (catalyst == 'B' and T > 180)"``.

    Examples
    --------
    >>> region = DesignRegion(
    ...     [Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)],
    ...     ["3*T + 5*D <= 600"],
    ... )
    >>> region.feasible(np.array([[1.0, 1.0], [-1.0, -1.0]]))  # coded (150, 60) and (100, 20)
    array([False,  True])
    """

    def __init__(self, factors: list[Factor], constraints: Sequence[Constraint | dict | str] | None = None) -> None:
        self.factors = list(factors)
        self.constraints: list[Constraint] = as_constraints(constraints) or []
        is_mixture = [f.type == FactorType.mixture for f in self.factors]
        self.kind: Literal["box", "mixture", "mixture_process"] = "box"
        if any(is_mixture):
            self.kind = "mixture" if all(is_mixture) else "mixture_process"
        #: Names of the numeric columns the region acts on, in order.
        self.names = [f.name for f in self.factors if f.type != FactorType.categorical]
        numeric = [f for f in self.factors if f.type != FactorType.categorical]
        #: The columns that hold mixture proportions, which sum to 1.
        self._mixture_columns = [j for j, f in enumerate(numeric) if f.type == FactorType.mixture]
        self._low = np.array([f.low for f in numeric], dtype=float)
        self._high = np.array([f.high for f in numeric], dtype=float)
        self._centre, self._half = (self._low + self._high) / 2.0, (self._high - self._low) / 2.0
        #: Per numeric column with a ``min_when_used``: the column, and that minimum in design units (coded for a
        #: process factor, whose 0 is -1; a proportion for a mixture component).
        self._gaps = [
            (j, f.min_when_used if f.type == FactorType.mixture else 2.0 * f.min_when_used / f.high - 1.0)  # type: ignore[operator]
            for j, f in enumerate(numeric)
            if f.min_when_used is not None
        ]
        #: The limits on how many factors a run may use (``count_nonzero(...)`` constraints), and the sets of
        #: factors they allow together; None without such a limit.
        self.counts = count_rules(self.constraints, self.factors)
        self._sets = used_sets(
            self.names, numeric, self.counts, {f.name: f.type != FactorType.mixture for f in numeric}
        )
        if self._sets is not None:  # a factor a rule counts can be left out too, with or without a minimum
            self._gaps = [(column, minimum) for column, _zero, minimum in self._sets.optional]
        #: The constraints the inequalities are read from: a count rule's place is held by a limit that always
        #: holds, so every index into :attr:`constraints` stays the index of the same constraint.
        ordinary = [Constraint(expression="0 <= 1") if is_count_rule(c.expression) else c for c in self.constraints]
        #: For each inequality, the index of the constraint it came from (a chain gives several).
        self._limit_of: list[int] = []
        #: The rules on categorical factors, if any constraint names one (a box region only).
        self.rules: Rules | None = None
        #: The inequalities that apply everywhere, as text, each with the index of the constraint it came from.
        self._plain = [(i, c.expression) for i, c in enumerate(ordinary)]
        if self.kind == "box" and self.constraints:
            categorical = {f.name: list(f.levels or []) for f in self.factors if f.type == FactorType.categorical}
            self._plain, self.rules = compile_rules(ordinary, self.names, categorical)
        self._inequalities = self._build_inequalities()  # a mixture-process region refuses rules here
        self._cache: dict[str, Any] = {}

    # -- construction ---------------------------------------------------------

    def _build_inequalities(self) -> list[_Inequality]:
        """Return functions of design-unit points (n, k), each feasible where ``<= 0``."""
        if self.kind == "mixture_process":
            return self._build_parts()
        if self.kind == "mixture":
            from process_improve.experiments.designs_mixture_constrained import mixture_inequalities  # noqa: PLC0415

            a_mat, b_vec = mixture_inequalities(self.factors, without_count_rules(self.constraints))
            self._a, self._b = a_mat, b_vec
            return [_linear_row(a_row, float(b_val)) for a_row, b_val in zip(a_mat, b_vec, strict=True)]

        from process_improve.experiments.designs_constrained import parse_constraint  # noqa: PLC0415

        centre, half = self._centre, self._half
        per_limit = [parse_constraint(text, set(self.names)) for _source, text in self._plain]
        gs = [g for group in per_limit for g in group]
        self._limit_of = [source for (source, _text), group in zip(self._plain, per_limit, strict=True) for _ in group]
        self._actual_inequalities = gs

        def wrap(g: Callable) -> _Inequality:
            def coded(x: np.ndarray) -> np.ndarray:
                actual = centre + np.atleast_2d(x) * half
                env = {n: actual[:, j] for j, n in enumerate(self.names)}
                return np.broadcast_to(np.asarray(g(env), dtype=float), (actual.shape[0],))

            return coded

        return [wrap(g) for g in gs]

    def _build_parts(self) -> list[_Inequality]:
        """Split a mixture-process region into its mixture part and its process part.

        Each part keeps its own inequalities, lifted here to act on its columns of the
        whole region's points.
        """
        from process_improve.experiments.designs_mixture_process import split_constraints  # noqa: PLC0415

        mixture = [f for f in self.factors if f.type == FactorType.mixture]
        process = [f for f in self.factors if f.type != FactorType.mixture]
        on_mixture, on_process = split_constraints(self.constraints, mixture, process)
        #: The two parts, and the columns of the whole region's points that each acts on.
        self._parts = (DesignRegion(mixture, on_mixture), DesignRegion(process, on_process))
        self._part_columns = tuple([self.names.index(n) for n in part.names] for part in self._parts)

        def lift(g: _Inequality, columns: list[int]) -> _Inequality:
            return lambda x: g(np.atleast_2d(x)[:, columns])

        return [
            lift(g, columns)
            for part, columns in zip(self._parts, self._part_columns, strict=True)
            for g in part.inequalities
        ]

    @property
    def mixture_names(self) -> list[str]:
        """Names of the columns that hold mixture proportions, which sum to 1: all of a mixture's, none of a box's."""
        return [self.names[j] for j in self._mixture_columns]

    @property
    def is_constrained(self) -> bool:
        """True unless the region is the plain box or the full simplex."""
        if self.kind == "mixture_process":
            return any(part.is_constrained for part in self._parts)
        if self.kind == "mixture":
            return bool(self.constraints) or any(f.low > 0 or f.high < 1 for f in self.factors)  # type: ignore[operator]
        return bool(self.constraints)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description, as stored in ``DesignResult.metadata["region"]``."""
        factors = [f.model_dump(mode="json") for f in self.factors]
        for spec in factors:  # a factor without a minimum or a group is written as it was before those existed
            for option in ("min_when_used", "group"):
                if spec[option] is None:
                    del spec[option]
        return {
            "kind": self.kind,
            "factors": factors,
            "constraints": [c.model_dump(mode="json") for c in self.constraints],
        }

    @classmethod
    def from_dict(cls, spec: dict[str, Any]) -> DesignRegion:
        """Rebuild a region from :meth:`to_dict` output.

        The constraints go through the constructor, so they may take any form it accepts
        (``Constraint`` dicts as :meth:`to_dict` writes them, or bare expressions), and a
        missing or ``None`` entry means no constraints.

        Parameters
        ----------
        spec : dict[str, Any]
            ``{"factors": [...], "constraints": [...]}``; a ``"kind"`` entry is ignored,
            since the factors decide it.

        Returns
        -------
        DesignRegion
            The region.

        Raises
        ------
        ValueError
            If *spec* has no list of factors, each a dict.
        """
        factors = spec.get("factors")
        if not isinstance(factors, list) or not all(isinstance(factor, dict) for factor in factors):
            raise ValueError(
                "A region is {'factors': [...], 'constraints': [...]}, as DesignRegion.to_dict() writes it, with "
                f"each factor a dict of its name, low and high; got factors={factors!r}."
            )
        return cls([Factor(**factor) for factor in factors], spec.get("constraints") or [])

    def __repr__(self) -> str:
        """Return a short summary."""
        expressions = [c.expression for c in self.constraints]
        return f"DesignRegion(kind={self.kind!r}, factors={self.names}, constraints={expressions})"

    # -- queries --------------------------------------------------------------

    @property
    def inequalities(self) -> list[_Inequality]:
        """Functions ``g(x)`` of design-unit points ``(n, k)``; a point is feasible where every ``g <= 0``."""
        return list(self._inequalities)

    @property
    def gaps(self) -> list[tuple[int, float]]:
        """``(column, minimum)`` per column of :attr:`names` with a ``min_when_used``, the minimum in design units.

        The factor is left out at its lower bound (0, which is -1 in coded units for a
        process factor), or set between that minimum and its upper bound.
        """
        return list(self._gaps)

    @property
    def bounds(self) -> list[tuple[float, float]]:
        """Per-column bounds in design units: ``(-1, 1)`` for a process factor, ``(low, high)`` for a component."""
        numeric = [f for f in self.factors if f.type != FactorType.categorical]
        return [
            (float(f.low), float(f.high)) if f.type == FactorType.mixture else (-1.0, 1.0)  # type: ignore[arg-type]
            for f in numeric
        ]

    def feasible(self, x: np.ndarray, tol: float = _TOL, labels: Mapping[str, Any] | None = None) -> np.ndarray:
        """Return a boolean per row of ``x`` (design units): inside the bounds and every constraint.

        Parameters
        ----------
        x : np.ndarray
            Points ``(n, k)`` in design units (coded for a box, proportions for a mixture,
            both for a mixture-process region).
        tol : float
            How far a point may lie outside. For a straight limit of a box region it is a
            distance in coded units (the limit's value divided by the length of its coded
            gradient), so a point within ``tol`` of the boundary passes and one further out
            fails, however the limit is scaled and whatever its units: ``X <= 0.5e-9`` on a
            range of ``1e-9`` is judged as ``X <= 0.5`` on a range of 1. For a curved
            limit it is ``tol`` times the largest size the limit takes over the box, at its
            corners and its center; for one that compares numbers only, and for a mixture,
            ``tol`` in the limit's own units. The corners the region reports
            (:meth:`vertices`, :meth:`shadow`, :meth:`slice_polygon`) pass, whose rounding
            (see :meth:`vertices`) moves a coordinate by at most ``1e-10`` in coded units,
            or a few times that for a factor whose values pass 100000 times its range.
            A blend whose proportions are written with five decimals or fewer meets its
            bounds, a limit and the sum of 1 to its rounding as well, on top of ``tol``:
            ``0.13333`` three times meets ``a + b + c >= 0.4``, as a candidate of
            :func:`~process_improve.experiments.designs_mixture_constrained.constrained_mixture_design`
            does (#1742). A point the package makes itself, such as a lattice point, is
            judged the same way.
        labels : Mapping[str, Any] or None
            Each point's level of every categorical factor the rules name (a DataFrame,
            or a mapping from name to values). Needed when the region has rules: a point
            in a combination of levels the rules do not allow is not feasible, and a
            limit that applies on some levels only is tested on those points.

        Returns
        -------
        np.ndarray
            A boolean per row.

        Raises
        ------
        ValueError
            If the region has rules and ``labels`` is missing or lacks one of their factors.
        """
        x = np.atleast_2d(np.asarray(x, dtype=float))
        ok = self._meets_limits(x, tol)
        mixture = self._mixture_columns
        if mixture and not ok.all():
            from process_improve.experiments.designs_mixture_constrained import _ROUNDING, _rounded  # noqa: PLC0415

            # a blend written with five decimals or fewer meets a limit, and sums to 1, to its rounding (#1742)
            retry = ~ok & _rounded(x[:, mixture])
            ok[retry] = self._meets_limits(x[retry], tol, _ROUNDING)
        for _name, trace in self._traces(x, tol):
            ok &= ~trace
        if self._sets is not None:
            ok &= self._sets.allows(x)
        if self.rules is None:
            return ok
        levels = self._level_text(labels, len(x))
        ok &= self.rules.allowed(levels)
        for fails, clause in self._conditional_failures(x, tol):
            ok &= ~(fails & self.rules.applies(levels)[:, clause])
        return ok

    def _in_gap(self, x: np.ndarray) -> np.ndarray:
        """Return, per point, whether it sets some factor between 0 and its ``min_when_used``."""
        traces = [trace for _name, trace in self._traces(x, _TOL)]
        return np.any(traces, axis=0) if traces else np.zeros(len(x), dtype=bool)

    def _traces(self, x: np.ndarray, tol: float) -> list[tuple[str, np.ndarray]]:
        """Return, per factor with a ``min_when_used``, its name and where ``x`` sets it between 0 and that minimum."""
        low = np.array(self.bounds, dtype=float).reshape(-1, 2)[:, 0]  # where the factor is left out
        below = np.full(x.shape, tol)  # how far under its minimum a factor in use may be
        mixture = self._mixture_columns
        if mixture:
            from process_improve.experiments.designs_mixture_constrained import _ROUNDING, _rounded  # noqa: PLC0415

            # a blend written with five decimals or fewer meets a minimum to its rounding (#1742)
            below[:, mixture] += np.where(_rounded(x[:, mixture]), _ROUNDING, 0.0)[:, None]
        return [
            (self.names[j], (x[:, j] > low[j] + tol) & (x[:, j] < minimum - below[:, j])) for j, minimum in self._gaps
        ]

    # -- rules on categorical factors -------------------------------------------

    def _level_text(self, labels: Mapping[str, Any] | None, n: int) -> dict[str, np.ndarray]:
        """Return each point's level, as text, for every factor the rules name."""
        rules = cast("Rules", self.rules)
        if labels is None:
            raise ValueError(
                f"This region has rules on the categorical factors {rules.factors}; pass each point's levels "
                "as labels=."
            )
        missing = [name for name in rules.factors if name not in labels]
        if missing:
            raise ValueError(f"labels has no levels for the categorical factor(s) {missing}.")
        out = {name: text_labels(np.asarray(labels[name], dtype=object).ravel()) for name in rules.factors}
        if any(len(values) != n for values in out.values()):
            raise ValueError(f"labels must give one level per point ({n}).")
        return out

    def _conditional(self) -> DesignRegion:
        """Return a region whose constraints are the limits that apply on some levels only, in clause order (cached).

        Its inequalities, their tolerances and the clause each came from (its ``_limit_of``)
        are those :meth:`feasible` tests on the points where a clause applies.
        """
        if "conditional" not in self._cache:
            rules = cast("Rules", self.rules)
            numeric = [f for f in self.factors if f.type != FactorType.categorical]
            self._cache["conditional"] = DesignRegion(numeric, [clause.limit or "" for clause in rules.limits])
        return self._cache["conditional"]

    def _conditional_failures(self, x: np.ndarray, tol: float) -> list[tuple[np.ndarray, int]]:
        """Return, per inequality of the limits on some levels only, where it fails and the clause it came from."""
        limits = self._conditional()
        with np.errstate(invalid="ignore", divide="ignore"):
            return [
                (~(g(x) <= tol * widen), clause)
                for g, widen, clause in zip(limits._inequalities, limits._widen(), limits._limit_of, strict=True)
            ]

    def allowed_combinations(self) -> pd.DataFrame:
        """Return the combinations of levels the rules allow, with the limits that apply on each.

        Returns
        -------
        pandas.DataFrame
            One row per allowed combination of the levels of the categorical factors the
            rules name, one column per factor, and a ``"limits"`` column listing the
            inequalities that apply there besides those that apply everywhere. Without
            rules, an empty frame.

        Examples
        --------
        >>> factors = [
        ...     Factor(name="T", low=150, high=200),
        ...     Factor(name="catalyst", type="categorical", levels=["A", "B"]),
        ...     Factor(name="solvent", type="categorical", levels=["X", "Y"]),
        ... ]
        >>> rules = ["not (catalyst == 'B' and solvent == 'Y')", "not (catalyst == 'B' and T > 180)"]
        >>> region = DesignRegion(factors, rules)
        >>> region.allowed_combinations()
          catalyst solvent      limits
        0        A       X          []
        1        A       Y          []
        2        B       X  [T <= 180]
        """
        if self.rules is None:
            return pd.DataFrame(columns=["limits"])
        table, applies = self.rules.allowed_table()
        out = self._level_objects(table)
        limits = [clause.limit for clause in self.rules.limits]
        out["limits"] = [[limit for limit, on in zip(limits, row, strict=True) if on] for row in applies]
        return out

    def _level_objects(self, table: pd.DataFrame) -> pd.DataFrame:
        """Replace the text of each level in ``table`` by the level as the factor gives it."""
        out = table.copy()
        for f in self.factors:
            if f.name in out.columns:
                by_text = {str(level): level for level in f.levels or []}
                out[f.name] = pd.Series([by_text[v] for v in out[f.name]], index=out.index, dtype=object)
        return out

    def given(self, **levels: object) -> DesignRegion:
        """Return the region of continuous settings for one combination of levels.

        Parameters
        ----------
        **levels
            The level of every categorical factor the rules name, such as
            ``catalyst="B", solvent="X"``.

        Returns
        -------
        DesignRegion
            A region of the numeric factors only, cut by the constraints that apply
            everywhere and by the limits that apply at this combination. Its diagnostics
            (:meth:`vertices`, :meth:`volume_fraction`, ...) describe that combination.

        Raises
        ------
        ValueError
            If the region has no rules, a factor the rules name is not given, or the
            rules do not allow the combination.
        """
        if self.rules is None:
            raise ValueError("This region has no rules on categorical factors; use it as it is.")
        missing = [name for name in self.rules.factors if name not in levels]
        if missing:
            raise ValueError(f"given() needs a level for each factor the rules name; missing {missing}.")
        text = {name: text_labels([levels[name]]) for name in self.rules.factors}
        for name, value in text.items():
            if value[0] not in self.rules.levels[name]:
                raise ValueError(
                    f"{name!r} has no level {levels[name]!r}; its levels are {list(self.rules.levels[name])}."
                )
        if not self.rules.allowed(text)[0]:
            shown = ", ".join(f"{name} = {levels[name]!r}" for name in self.rules.factors)
            raise ValueError(f"The constraints do not allow the combination {shown}.")
        return self._given_applies(self.rules.applies(text)[0])

    def _given_applies(self, applies: np.ndarray, counted: bool = True) -> DesignRegion:
        """Return the region of the numeric factors where the limits ``applies`` marks apply (cached).

        ``counted`` keeps the limits on how many factors are used and the gaps below each
        ``min_when_used``; without them the region is one convex piece, which has a volume.
        """
        key = ("given:" if counted else "uncounted:") + "".join("1" if a else "0" for a in applies)
        if key not in self._cache:
            rules = cast("Rules", self.rules)
            numeric = [f for f in self.factors if f.type != FactorType.categorical]
            if not counted:
                numeric = [f.model_copy(update={"min_when_used": None}) for f in numeric]
            chosen = [clause.limit or "" for clause, on in zip(rules.limits, applies, strict=True) if on]
            counts = [rule.expression for rule in self.counts] if counted else []
            self._cache[key] = DesignRegion(numeric, [text for _source, text in self._plain] + chosen + counts)
        return self._cache[key]

    def sample_frame(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        """Draw ``n`` points uniformly from the region, as a frame with a column per factor.

        Numeric factors are in design units, as :meth:`sample` gives them, and categorical
        factors hold their levels. Every setting the region allows is equally likely: each
        allowed combination of the levels the rules name is drawn in proportion to the
        volume of the region its limits leave (the :meth:`volume_fraction` of :meth:`given`),
        so one whose limits leave 60% of the box is drawn 0.6 times as often as one they
        leave whole, and one they leave no volume is not drawn. Every other categorical
        factor takes each level with the same probability, and the numeric settings of a
        point are uniform over the region its levels leave.

        Parameters
        ----------
        n : int
            Number of points.
        rng : numpy.random.Generator
            Source of randomness.

        Returns
        -------
        pandas.DataFrame
            ``n`` rows, one column per factor, in factor order.
        """
        categorical = [f for f in self.factors if f.type == FactorType.categorical]
        frame = pd.DataFrame(index=range(n))
        for f in categorical:
            levels = np.asarray(f.levels or [], dtype=object)
            frame[f.name] = levels[rng.integers(len(levels), size=n)]
        if self.rules is None:
            numeric = self.sample(n, rng)
        else:
            table, applies = self.rules.allowed_table()
            pick = self._draw_combinations(n, rng)
            chosen = self._level_objects(table).iloc[pick].reset_index(drop=True)
            for name in self.rules.factors:
                frame[name] = chosen[name].to_numpy()
            numeric = np.empty((n, len(self.names)))
            picked = applies[pick]
            for signature in np.unique(picked, axis=0):
                rows = np.all(picked == signature, axis=1)
                numeric[rows] = self._given_applies(signature).sample(int(rows.sum()), rng)
        for j, name in enumerate(self.names):
            frame[name] = numeric[:, j]
        return frame[[f.name for f in self.factors]]

    def _draw_combinations(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` rows of ``rules.allowed_table()``, each in proportion to the volume its region keeps.

        The volume is :meth:`volume_fraction` of the combination's region (see
        :meth:`given`), found once per group of combinations that share their limits. It
        is taken without the limits on how many factors are used, or the gaps below each
        ``min_when_used``, whose pieces have no volume of their own: a combination whose limits
        allow a factor only where it is left out is still drawn.
        """
        if "volumes" not in self._cache:
            _table, applies = cast("Rules", self.rules).allowed_table()
            groups, member = np.unique(applies, axis=0, return_inverse=True)
            volumes = np.array([self._given_applies(signature, False).volume_fraction() for signature in groups])
            self._cache["volumes"] = volumes[member.reshape(-1)]
        volumes = self._cache["volumes"]
        if np.all(volumes == volumes[0]):
            # Drawn as equal weights were before #783, so a region whose combinations keep equal volumes (rules
            # that only remove combinations, or no volume left anywhere) keeps the samples, and designs, it had.
            return rng.integers(len(volumes), size=n)
        return rng.choice(len(volumes), size=n, p=volumes / volumes.sum())

    def support_frame(self) -> pd.DataFrame:
        """Return :meth:`support_points` of each allowed combination of the levels the rules name, as a frame.

        Each combination's points come from :meth:`given`. The frame has a column per
        numeric factor (design units) and per factor the rules name.

        Raises
        ------
        ValueError
            If the region has no rules, or the points would be more than 100000 rows.
        """
        if self.rules is None:
            raise ValueError("This region has no rules on categorical factors; use support_points().")
        table, applies = self.rules.allowed_table()
        combos = self._level_objects(table)
        frames = []
        for signature in np.unique(applies, axis=0):
            points = self._given_applies(signature).support_points()
            members = combos[np.all(applies == signature, axis=1)].reset_index(drop=True)
            if len(points) * len(members) > _MAX_SUPPORT_ROWS:
                raise ValueError("The rules give too many support points to list.")
            crossed = members.loc[np.tile(np.arange(len(members)), len(points))].reset_index(drop=True)
            numeric = np.repeat(points, len(members), axis=0)
            for j, name in enumerate(self.names):
                crossed[name] = numeric[:, j]
            frames.append(crossed)
        return pd.concat(frames, ignore_index=True)[self.names + self.rules.factors]

    def broken_limits(
        self, x: np.ndarray, tol: float = _TOL, labels: Mapping[str, Any] | None = None
    ) -> list[list[str]]:
        """Return, for each point, the limits it breaks: the factor ranges it leaves, then the constraints it fails.

        A range is written in actual units, ``"100 <= T <= 150"``, and a constraint as its
        expression, each once. A factor set between 0 and its ``min_when_used`` is written
        ``"A = 0 or A >= 5"``. A point that :meth:`feasible` accepts with the same ``tol``
        breaks none, so this says why a setting cannot be run.

        Parameters
        ----------
        x : np.ndarray
            Points ``(n, k)`` in coded units.
        tol : float
            How far a point may lie outside, as for :meth:`feasible`.
        labels : Mapping[str, Any] or None
            Each point's levels, as for :meth:`feasible`; needed when the region has rules,
            which a point breaks by its combination of levels or by a limit on its levels.

        Returns
        -------
        list[list[str]]
            One list per row of ``x``, empty for a feasible point.

        Raises
        ------
        ValueError
            For a mixture region.

        Examples
        --------
        >>> region = DesignRegion(
        ...     [Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)],
        ...     ["3*T + 5*D <= 600"],
        ... )
        >>> region.broken_limits(np.array([[1.0, 1.0], [-1.0, -1.0], [1.5, -1.0]]))
        [['3*T + 5*D <= 600'], [], ['100 <= T <= 150']]
        """
        self._require_box("broken_limits", rules_allowed=True)
        x = np.atleast_2d(np.asarray(x, dtype=float))
        ranges = [
            f"{low:g} <= {name} <= {high:g}" for name, low, high in zip(self.names, self._low, self._high, strict=True)
        ]
        outside = (x < -1.0 - tol) | (x > 1.0 + tol)
        with np.errstate(invalid="ignore", divide="ignore"):
            fails = [~(g(x) <= tol * widen) for g, widen in zip(self._inequalities, self._widen(), strict=True)]
        broken = []
        for row in range(len(x)):
            found = [ranges[j] for j in np.flatnonzero(outside[row])]
            for fail, limit in zip(fails, self._limit_of, strict=True):
                expression = self.constraints[limit].expression
                if fail[row] and expression not in found:
                    found.append(expression)
            broken.append(found)
        minimums = {f.name: f.min_when_used for f in self.factors}
        for name, trace in self._traces(x, tol):
            for point in np.flatnonzero(trace):
                broken[point].append(f"{name} = 0 or {name} >= {minimums[name]:g}")
        for rule, breaks in [] if self._sets is None else self._sets.broken(x):
            for point in np.flatnonzero(breaks):
                broken[point].append(rule)
        if self.rules is not None:
            self._broken_rules(x, tol, labels, broken)
        return broken

    def _broken_rules(self, x: np.ndarray, tol: float, labels: Mapping[str, Any] | None, broken: list) -> None:
        """Add to ``broken`` the rules each point breaks, by its levels or by a limit on its levels."""
        rules = cast("Rules", self.rules)
        levels = self._level_text(labels, len(x))
        applies = rules.applies(levels)
        failing = [(clause.source, ~clause.exempt(levels)) for clause in rules.combinations]
        failing += [(rules.limits[j].source, fails & applies[:, j]) for fails, j in self._conditional_failures(x, tol)]
        for source, fails in failing:
            expression = self.constraints[source].expression
            for row in np.flatnonzero(fails):
                if expression not in broken[row]:
                    broken[row].append(expression)

    def _widen(self) -> np.ndarray:
        """Return, per inequality, what the tolerance on its value is multiplied by (cached).

        For a straight limit of a box region it is the length of its coded gradient, which
        turns the tolerance into a distance in coded units, and for a curved one the
        largest size it takes over the box (see :class:`_Rows`). It used to be at least 1,
        which kept the tolerance of a gentle limit in its own units: on a factor whose
        range is ``1e-9`` of its units, that was as wide as the range, and every setting
        passed.
        """
        if "widen" not in self._cache:
            widen: np.ndarray | list[float]
            if self.kind == "mixture_process":
                widen = np.concatenate([part._widen() for part in self._parts])
            elif self.kind == "box":
                widen = self._linear().widen
            else:
                widen = [1.0] * len(self._inequalities)
            self._cache["widen"] = np.asarray(widen, dtype=float).reshape(len(self._inequalities))
        return self._cache["widen"]

    def _meets_limits(self, x: np.ndarray, tol: float, rounding: float = 0.0) -> np.ndarray:
        """Return whether each row of ``x`` is inside the bounds, sums to 1 and meets every inequality.

        ``rounding`` is the most each mixture proportion may be off from the blend it rounds: it widens a proportion's
        bounds, the sum and each limit by the most that moves them, on top of ``tol``, and a process variable by
        nothing.
        """
        low, high = np.array(self.bounds, dtype=float).reshape(-1, 2).T
        mixture = self._mixture_columns
        margin = np.full(len(low), tol)
        margin[mixture] += rounding
        ok = np.all((x >= low - margin) & (x <= high + margin), axis=1)
        if self.kind != "box":
            ok &= np.abs(x[:, mixture].sum(axis=1) - 1.0) <= 1e-6 + len(mixture) * rounding
        for g, widen, moved in zip(self._inequalities, self._widen(), self._proportion_weights(), strict=True):
            ok &= g(x) <= tol * widen + rounding * moved
        return ok

    def _proportion_weights(self) -> np.ndarray:
        """Return, per inequality, the sum of its proportions' absolute coefficients: 0 for a limit on no proportion.

        Times the rounding of a blend, it is the most that rounding moves the limit's value.
        """
        if "weights" not in self._cache:
            if self.kind == "mixture":
                weights = np.abs(self._a).sum(axis=1)
            elif self.kind == "mixture_process":
                weights = np.concatenate([part._proportion_weights() for part in self._parts])
            else:
                weights = np.zeros(len(self._inequalities))
            self._cache["weights"] = weights
        return self._cache["weights"]

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` points uniformly from the region, in design units: an ``(n, 0)`` array without continuous factors.

        A box region is sampled from the coded cube. A mixture region is sampled from
        the smallest simplex holding the lower bounds (the L-pseudocomponent simplex),
        where a flat Dirichlet draw is uniform, so tight lower bounds cost nothing.
        When the constraints leave too small a part of that set for rejection to be
        cheap, hit-and-run chains started from the region's support points take over
        (see :class:`UniformSampler`).

        A factor with a ``min_when_used`` is left out (0) in about half of the points
        where nothing limits it, and is uniform between its minimum and its high level
        in the others: the measure :class:`UniformSampler` describes, on which the
        constraints then act. So the points say what the region's formulations look
        like, with ingredients left out, and not only its pieces of largest dimension.
        That holds for a process factor; a mixture region with such a component is
        not sampled.

        Raises
        ------
        ValueError
            If no point of the region can be found, the region has rules on
            categorical factors (use :meth:`sample_frame`, which draws the levels too), or
            a mixture component has a ``min_when_used``.
        """
        if self.rules is not None:
            raise ValueError(
                f"This region's rules on {self.rules.factors} tie the settings to the levels; use sample_frame()."
            )
        k = len(self.names)
        if k == 0:  # only categorical factors: no continuous dimension to sample
            return np.empty((n, 0))
        if self.kind == "mixture_process":
            # The region is the product of its parts, so independent uniform draws of each are uniform on it.
            points = np.empty((n, k))
            for part, columns in zip(self._parts, self._part_columns, strict=True):
                points[:, columns] = part.sample(n, rng)
            return points
        if self.kind == "mixture":
            if self._gaps:
                names = [self.names[j] for j, _minimum in self._gaps]
                raise ValueError(
                    f"A mixture region whose components {names} can each be left out (a min_when_used, or a limit "
                    "on how many are used) cannot be sampled: its pieces, one for each set of the components in "
                    "use, have no common measure that the sampler draws from. Its candidate blends are "
                    "region.support_points()."
                )
            low = np.array([f.low for f in self.factors], dtype=float)

            def propose(m: int) -> np.ndarray:
                return low + (1.0 - low.sum()) * rng.dirichlet(np.ones(k), size=m)
        else:

            def propose(m: int) -> np.ndarray:
                return rng.uniform(-1.0, 1.0, size=(m, k))

        bounds = tuple(np.array(self.bounds, dtype=float).T)
        sampler = UniformSampler(
            self._inequalities,
            bounds,
            propose,
            self.seed_points,
            on_simplex=self.kind == "mixture",
            tolerances=self._widen(),  # so a sampled point passes feasible()
            gaps=self.gaps,
            allowed=None if self._sets is None else self._sets.allows,
        )
        return sampler.draw(n, rng)

    def seed_points(self) -> np.ndarray:
        """Return :meth:`support_points`, or none for a box too large for a boundary grid."""
        try:
            return self.support_points()
        except ValueError:
            return np.empty((0, len(self.names)))

    def support_points(self) -> np.ndarray:
        """Return points on the region's boundary, in design units: where worst-case variance sits.

        For a mixture these are the extreme vertices and edge midpoints; for a box, the
        feasible grid points and the points where each constraint crosses a grid edge; for
        a mixture-process region, every such blend at every such process setting.
        """
        if self.rules is not None:
            raise ValueError(
                f"This region's rules on {self.rules.factors} tie the settings to the levels; use support_frame()."
            )
        if self.kind == "mixture_process":
            return self._crossed_support_points()
        if self.kind == "mixture":
            from process_improve.experiments.designs_mixture_constrained import (  # noqa: PLC0415
                candidate_blends,
                mixture_candidates,
            )

            if self._sets is not None:
                # The vertices of the region without its count rules seldom use a number of components the rules
                # allow, so the blends come from the rules' pieces.
                return candidate_blends(self.factors, self.constraints)
            candidates = mixture_candidates(self._a, self._b)
            points = np.vstack([candidates["vertex"], candidates["edge_midpoint"]])
            return points[self.feasible(points)] if self._gaps else points

        from process_improve.experiments.designs_constrained import _Region, build_candidates  # noqa: PLC0415

        continuous = [f for f in self.factors if f.type != FactorType.categorical]
        region = _Region(continuous, [], self._actual_inequalities, counts=self.counts)
        coded, _cats, _ = build_candidates(region, n_levels=3)
        return coded

    def _crossed_support_points(self) -> np.ndarray:
        """Return each support point of the mixture part at each support point of the process part."""
        blends, settings = (
            part.support_points() if columns else np.empty((1, 0))
            for part, columns in zip(self._parts, self._part_columns, strict=True)
        )
        points = np.empty((len(blends) * len(settings), len(self.names)))
        mixture_columns, process_columns = self._part_columns
        points[:, mixture_columns] = np.repeat(blends, len(settings), axis=0)
        points[:, process_columns] = np.tile(settings, (len(blends), 1))
        return points

    def quadrature(self, index: int, most_points: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Return points and weights that average a polynomial over the region exactly, or None.

        The region must be a convex polytope: a mixture region, a box with linear constraints
        or none, or a mixture-process region made of the two. The weighted sum of a polynomial
        at the points is then its average under the uniform distribution on the region.

        Parameters
        ----------
        index : int
            The rule is exact for a polynomial of degree up to ``2 index + 1``: in the
            factors together for a mixture or a constrained box (the rule of Grundmann and
            Moeller on each simplex of a triangulation), and in each factor for a box
            without constraints (``index + 1`` Gauss-Legendre points for each factor).
        most_points : int
            The most points the rule may have.

        Returns
        -------
        tuple[np.ndarray, np.ndarray] or None
            The points in design units, one column for each of :attr:`names`, and their
            weights, which add up to 1. None when the region has rules on categorical
            factors, a factor that can be left out (a ``min_when_used``, or a limit on how
            many are used), a curved constraint, no point, more vertices than are listed,
            seven or more dimensions unless it is a simplex, no cut into simplices that
            fills it, or a rule of more than ``most_points`` points.
        """
        if self.rules is not None or self._sets is not None or self._gaps:
            return None
        if self.kind == "mixture_process":
            return self._crossed_quadrature(index, most_points)
        if self.kind == "box" and not self._linear().nonlinear and not len(self._linear().a):
            return box_rule(len(self.names), index, most_points)
        vertices = self._polytope_vertices()
        return None if vertices is None else polytope_rule(vertices, index, most_points)

    def _straight_limits(self) -> tuple[np.ndarray, np.ndarray, list[int]] | None:
        """Return the limits beside :attr:`bounds` of a region that has straight ones only, in design units, or None.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, list[int]] or None
            ``(a, b, blended)``: a point ``x`` of the region meets ``a @ x <= b`` and its bounds, and its columns
            ``blended`` (the mixture components) sum to 1. None when the region has rules on categorical
            factors, a factor that can be left out, or a curved constraint.
        """
        if self.rules is not None or self._sets is not None or self._gaps:
            return None
        if self.kind == "mixture":
            n_bounds = 2 * len(self.names)  # the first rows are the components' bounds
            return self._a[n_bounds:], self._b[n_bounds:], self._mixture_columns
        if self.kind == "box":
            rows = self._linear()
            return None if rows.nonlinear else (rows.a, rows.b, [])
        parts = [part._straight_limits() for part in self._parts]
        a_rows, b_rows = [np.empty((0, len(self.names)))], [np.empty(0)]
        for limits, columns in zip(parts, self._part_columns, strict=True):
            if limits is None:
                return None
            lifted = np.zeros((len(limits[1]), len(self.names)))
            lifted[:, columns] = limits[0]
            a_rows.append(lifted)
            b_rows.append(limits[1])
        return np.vstack(a_rows), np.concatenate(b_rows), self._mixture_columns

    def _polytope_vertices(self) -> np.ndarray | None:
        """Return the vertices of a mixture region or a box with constraints, in design units.

        None when a constraint of the box is curved, or the vertices are too many to list.
        """
        if self.kind == "mixture":
            from process_improve.experiments.designs_mixture_constrained import (  # noqa: PLC0415
                TooManyVertices,
                extreme_vertices,
            )

            try:
                return extreme_vertices(self._a, self._b)
            except TooManyVertices:
                return None
        return None if self._linear().nonlinear else self._vertices_coded()

    def _crossed_quadrature(self, index: int, most_points: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Return each point of the mixture part's rule at each point of the process part's, or None."""
        blends = self._parts[0].quadrature(index, most_points)
        settings = self._parts[1].quadrature(index, most_points // len(blends[1])) if blends else None
        if blends is None or settings is None:
            return None
        points = np.empty((len(blends[0]) * len(settings[0]), len(self.names)))
        mixture_columns, process_columns = self._part_columns
        points[:, mixture_columns] = np.repeat(blends[0], len(settings[0]), axis=0)
        points[:, process_columns] = np.tile(settings[0], (len(blends[0]), 1))
        return points, np.repeat(blends[1], len(settings[1])) * np.tile(settings[1], len(blends[1]))

    # -- diagnostics of a box region (actual units in, actual units out) -------

    def _require_box(self, method: str, rules_allowed: bool = False) -> None:
        """Raise for a region with mixture components, where a box diagnostic has no meaning, or with rules.

        A region with rules on categorical factors is one region of settings per allowed
        combination of levels, so a diagnostic of one region is asked of :meth:`given`.
        """
        if self.kind != "box":
            raise ValueError(
                f"DesignRegion.{method}() describes a box of factor settings; this region holds mixture "
                "proportions that sum to 1, where it does not apply."
            )
        if self.rules is not None and not rules_allowed:
            raise ValueError(
                f"DesignRegion.{method}() describes one region of settings; the rules on {self.rules.factors} give "
                f"one for each allowed combination of their levels. Ask it of {self._given_example()}, or see "
                "region.allowed_combinations()."
            )
        if self.counts and not rules_allowed:
            raise ValueError(
                f"DesignRegion.{method}() describes one region of settings; the limits on how many factors are "
                f"used ({', '.join(rule.expression for rule in self.counts)}) give one for each set of the "
                "factors in use."
            )

    def _given_example(self) -> str:
        """Return a call of :meth:`given` at the first level of each factor the rules name, for a message."""
        rules = cast("Rules", self.rules)
        return "region.given(" + ", ".join(f"{name}={levels[0]!r}" for name, levels in rules.levels.items()) + ")"

    def _linear(self) -> _Rows:
        """Return the inequalities in coded units, split into unit-length affine rows and the rest (cached)."""
        if "rows" not in self._cache:
            self._cache["rows"] = _Rows.of(self._inequalities, self._limit_of, self._centre / self._half)
        return self._cache["rows"]

    def _vertices_coded(self) -> np.ndarray | None:
        """Return the vertices of the box cut by the affine rows, in coded units, or None when too many (cached)."""
        if "vertices" not in self._cache:
            rows = self._linear()
            try:
                self._cache["vertices"] = box_vertices(rows.a, rows.b)
            except ValueError as err:
                self._cache["vertices"], self._cache["too_many"] = None, str(err)
        return self._cache["vertices"]

    def _pieces_coded(self) -> list[np.ndarray] | None:
        """Return the vertices of each piece of a box with gaps that holds a setting, in coded units (cached).

        In each piece every factor with a ``min_when_used`` is either left out (held at its zero, coded -1) or at
        that minimum or above, so each piece is a polytope. None when the pieces or their vertices are too many.
        """
        if "pieces" not in self._cache:
            n_gaps = len(self._gaps)
            self._cache["pieces"] = None
            if 2**n_gaps > _MOST_PIECES:
                self._cache["too_many"] = (
                    f"The region has {n_gaps} factors that can be left out, so {2**n_gaps} pieces; vertices are "
                    f"listed for up to {_MOST_PIECES}."
                )
                return None
            listed: list[np.ndarray] = []
            for used in itertools.product((False, True), repeat=n_gaps):
                try:
                    listed.append(self._piece_vertices(used))
                except ValueError as err:
                    self._cache["too_many"] = str(err)
                    return None
                if sum(map(len, listed)) > MAX_VERTICES:  # the cap holds over all the pieces, not each
                    self._cache["too_many"] = f"The region has more than {MAX_VERTICES} vertices; they are not listed."
                    return None
            self._cache["pieces"] = [vertices for vertices in listed if len(vertices)]
        return self._cache["pieces"]

    def _piece_vertices(self, used: tuple[bool, ...]) -> np.ndarray:
        """Return the vertices of the piece that uses the gaps' factors ``used`` marks, in coded units.

        A factor left out is fixed, so the piece is cut from a box of fewer factors: the work is that of its own
        dimension, not of all the factors.
        """
        rows, k = self._linear(), len(self.names)
        low, high = np.full(k, -1.0), np.ones(k)
        for (j, minimum), in_use in zip(self._gaps, used, strict=True):
            low[j], high[j] = (minimum, 1.0) if in_use else (-1.0, -1.0)
        free = np.flatnonzero(high > low)
        centre, half = (low + high) / 2.0, (high - low) / 2.0
        a = rows.a[:, free] * half[free]  # x = centre + half * u, with u from -1 to 1 on each free factor
        b = rows.b - rows.a @ np.where(high > low, centre, low)
        size = np.linalg.norm(a, axis=1)
        flat = size <= _SNAP  # a row on the fixed factors alone: met by every point, or by none
        keep = ~flat | (b < -_TOL)  # one met by none stays as a zero row that no point meets
        scale = np.where(flat, 1.0, size)
        unit = box_vertices(
            np.where(flat[:, None], 0.0, a / scale[:, None])[keep], np.where(flat, -1.0, b / scale)[keep]
        )
        vertices = np.tile(low, (len(unit), 1))
        vertices[:, free] = np.where(
            unit == -1.0, low[free], np.where(unit == 1.0, high[free], centre[free] + half[free] * unit)
        )
        return vertices

    def _unit_sample(self, n_samples: int) -> np.ndarray:
        """Return ``n_samples`` unscrambled Sobol points, moved to their cells' midpoints, in coded units."""
        k = len(self.names)
        if k == 0:
            return np.zeros((1, 0))
        m = max(0, math.ceil(math.log2(max(n_samples, 1))))
        unit = qmc.Sobol(d=k, scramble=False).random_base2(m)[:n_samples]
        return 2.0 * (unit + 0.5 / 2**m) - 1.0

    def _cloud(self) -> np.ndarray:
        """Return the points a curved region is searched with (cached).

        They are a Sobol sample of the box, and the vertices of the polytope the linear
        constraints leave with points spread through it, which land inside a region too
        thin for the box sample to reach. (The support points would add the crossings of a
        grid's edges with the curved boundaries, but cost over 100 ms with 8 factors and 8
        constraints, against a few milliseconds for these.)
        """
        if "cloud" not in self._cache:
            parts = [self._unit_sample(_N_SAMPLES)]
            pieces = self._pieces_coded() if self._gaps and self.kind == "box" and self._sets is None else None
            # A piece that leaves a factor out is flat, so no point of the box's sample lies in it.
            listed = pieces if pieces is not None else [self._vertices_coded()]
            for vertices in listed:
                if vertices is not None and len(vertices):
                    parts += [vertices, points_inside(vertices, max(_N_INSIDE // len(listed), 2**6))]
            self._cache["cloud"] = np.vstack(parts)
        return self._cache["cloud"]

    def _cloud_slack(self) -> np.ndarray:
        """Return every inequality at every :meth:`_cloud` point, ``(points, inequalities)`` (cached)."""
        if "cloud_slack" not in self._cache:
            cloud = self._cloud()
            columns = [g(cloud) for g in self._inequalities]
            self._cache["cloud_slack"] = np.column_stack(columns) if columns else np.empty((len(cloud), 0))
        return self._cache["cloud_slack"]

    def _cloud_allowed(self) -> np.ndarray:
        """Return the :meth:`_cloud` points that meet every constraint (cached; all lie in the box)."""
        if "allowed" not in self._cache:
            self._cache["allowed"] = self._cloud()[np.all(self._cloud_slack() <= _TOL * self._widen(), axis=1)]
        return self._cache["allowed"]

    def _actual(self, coded: np.ndarray, columns: list[int] | None = None) -> np.ndarray:
        """Return coded values in actual units, exact at the box faces and rounded as :meth:`vertices` describes.

        Twelve figures alone are not enough for a factor whose range is narrow next to its
        values: they move a time stamp near ``1.7e9`` with a range of an hour by up to
        ``0.005``, ``3e-6`` in coded units, which takes a corner on a limit's boundary well
        outside the tolerance of :meth:`feasible`.
        """
        cols = list(range(len(self.names))) if columns is None else columns
        low, high, centre, half = self._low[cols], self._high[cols], self._centre[cols], self._half[cols]
        coded = np.asarray(coded, dtype=float)
        actual = np.where(coded == -1.0, low, np.where(coded == 1.0, high, centre + coded * half))
        actual = np.where(np.abs(actual) <= _SNAP * (high - low), 0.0, actual)
        with np.errstate(divide="ignore", invalid="ignore"):
            places = np.ceil(-np.log10(_RESOLUTION * (high - low)))  # decimal places that resolve 1e-10 of the range
            figures = np.floor(np.log10(np.abs(actual))) + 1 + places  # -inf for a zero, which keeps 12 figures
        figures = np.clip(np.nan_to_num(figures, nan=_DIGITS), _DIGITS, _MOST_DIGITS)
        return round_significant(actual, figures.astype(int))

    def _columns(self, x: str, y: str) -> tuple[int, int]:
        """Return the positions of the factors ``x`` and ``y``, which must be two different numeric factors."""
        for name in (x, y):
            if name not in self.names:
                raise ValueError(f"{name!r} is not a numeric factor of this region; it has {self.names}.")
        if x == y:
            raise ValueError(f"A picture of the region needs two different factors; got {x!r} twice.")
        return self.names.index(x), self.names.index(y)

    def _coded_point(self, at: Mapping[str, float] | None, skip: tuple[int, int]) -> np.ndarray:
        """Return the coded point at the values ``at`` (actual units), each factor not given at its center."""
        point = np.zeros(len(self.names))
        for name, value in (at or {}).items():
            if name not in self.names:
                raise ValueError(f"{name!r} is not a numeric factor of this region; it has {self.names}.")
            if not math.isfinite(float(value)):
                raise ValueError(f"The value of {name!r} must be a finite number; got {value!r}.")
            j = self.names.index(name)
            if j not in skip:
                point[j] = (float(value) - self._centre[j]) / self._half[j]
        return point

    def volume_fraction(self, n_samples: int = 2**14) -> float:
        """Return the fraction of the factor box the constraints and gaps leave: 1 without either, 0 when empty.

        With straight constraints only, the fraction is exact, to rounding. The factors are
        split into the groups the constraints tie together (a factor no constraint names
        keeps its whole range), and the fraction is the product of the groups' fractions: in
        closed form for a group under one constraint, a chained one such as ``"400 <= 3*T +
        5*D <= 600"`` included, and from the volume of the polytope's convex hull for a group
        of up to five factors under several (see
        :func:`~process_improve.experiments._region_geometry.box_fraction`).

        With a curved constraint, the fraction is integrated when, in each group of factors a
        curved constraint ties, one factor is named by every constraint that names two, and
        none names three: a constraint on one or two factors, or one beside a straight one that
        shares a factor with it, as ``"T*F <= 3600"`` beside ``"T + 25*P <= 250"``. At each
        value of that factor, each other one's allowed length is found along a line across the
        box, and their product is integrated by adaptive quadrature, to about 1e-10 (see
        :func:`~process_improve.experiments._region_quadrature.curved_fraction`). A stretch a
        curved constraint allows, or removes, narrower than 1/128 of such a line can be missed.

        Otherwise (a curved constraint on three factors, a chain of them that no one factor
        runs through, or six factors or more that several straight constraints tie together),
        the fraction is counted over ``n_samples`` points of the unscrambled Sobol sequence
        (moved to the midpoints of their cells). Beside a curved constraint, the
        fraction the straight ones leave is still exact, and the points count only what the
        curved ones take from it: the fraction is that exact fraction times the fraction of the
        points inside the straight constraints that meet every constraint. When the straight
        constraints leave too thin a region for any of the points to lie in it, ``n_samples``
        points uniform on that region take their place, for up to five factors. In every other
        case it is the fraction of all the points that meet every constraint. The
        points are fixed, so the result is the same on every run and on every platform; with
        the default ``2**14`` points it is within about 0.005 of the exact fraction for the
        regions of a few factors that limits describe.

        A factor with a ``min_when_used`` is 0 or at least that minimum. A setting that leaves it
        out lies on a face of the box (of the simplex, for a mixture component), which has no
        volume, so the fraction is that of the settings with every such factor at its minimum or
        above (#1259): 0.4 for a factor from 0 to 10 used at 6 or more, and no constraints.

        For a mixture region the fraction is of the blends the components' ranges allow (the
        whole simplex when every range is 0 to 1), and it is exact: a mixture's constraints
        are straight, so it is the volume of the polytope they leave over that of the
        polytope the ranges leave, each the hull of its extreme vertices (#810). A
        mixture-process region is the product of its two parts, so its fraction is the product
        of theirs.

        Parameters
        ----------
        n_samples : int
            Number of points, when the fraction is sampled; a power of two keeps the sequence
            balanced.

        Returns
        -------
        float
            The fraction of the box, or of the mixtures, between 0 and 1.

        Raises
        ------
        ValueError
            If ``n_samples`` is below 1, or a mixture's vertices are too many to list.

        Examples
        --------
        >>> T, D = Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)
        >>> round(DesignRegion([T, D], ["3*T + 5*D <= 600"]).volume_fraction(), 3)  # exactly 0.625
        0.625
        >>> blends = [Factor(name=name, type="mixture") for name in ("A", "B", "C")]
        >>> DesignRegion(blends, ["A <= 0.5"]).volume_fraction()  # all but the corner where A > 0.5, 1/4
        0.75
        """
        if n_samples < 1:
            raise ValueError(f"n_samples must be at least 1; got {n_samples}.")
        if not self.constraints and not self._gaps:
            return 1.0
        if self.rules is not None or self.counts:
            self._require_box("volume_fraction")
        if self.kind != "box":
            return self._mixture_fraction(n_samples)
        fraction = self._exact_fraction()
        if fraction is None:
            fraction = self._integrated_fraction()
        if fraction is not None:
            return fraction
        sample = self._unit_sample(n_samples)
        allowed = self._sample_allowed() if n_samples == _N_SAMPLES else self.feasible(sample)
        a, b = self._fraction_rows()
        straight = self._straight_fraction()
        inside = np.all(sample @ a.T <= b + _TOL, axis=1)
        if straight is None:
            return float(np.mean(allowed))
        if inside.any():
            return straight * float(np.mean(allowed[inside]))
        thin = self._thin_fraction(n_samples)
        return float(np.mean(allowed)) if thin is None else straight * thin

    def _thin_fraction(self, n_samples: int) -> float | None:
        """Return the fraction of the straight constraints' polytope that the curved ones leave (#810 item 2).

        It is for a polytope too thin for any point of the box's sample. Its own ``n_samples``
        points are uniform on it (see
        :func:`~process_improve.experiments._region_geometry.uniform_points_inside`), so the
        fraction of them that meet every constraint estimates the fraction. None when its
        vertices are too many to list, it has no volume, or the region has more than five
        factors.
        """
        a, b = self._fraction_rows()
        try:
            vertices = box_vertices(a, b) if self._gaps else self._vertices_coded()
        except ValueError:  # too many to list
            vertices = None
        points = None if vertices is None else uniform_points_inside(vertices, n_samples)
        return None if points is None else float(np.mean(self.feasible(points)))

    def _mixture_fraction(self, n_samples: int) -> float:
        """Return the fraction of the blends the components' ranges allow that the constraints leave, exactly (#810).

        A mixture's constraints are straight, so both are polytopes, each the hull of its extreme vertices.
        A mixture-process region's fraction is the product of its parts' fractions.
        """
        if self.kind == "mixture_process":
            return float(np.prod([part.volume_fraction(n_samples) for part in self._parts]))
        from process_improve.experiments.designs_mixture_constrained import (  # noqa: PLC0415
            extreme_vertices,
            mixture_inequalities,
        )

        return simplex_fraction(
            extreme_vertices(*self._fraction_rows()), extreme_vertices(*mixture_inequalities(self.factors, []))
        )

    def _exact_fraction(self) -> float | None:
        """Return the exact fraction of the box with straight constraints only, or None when it is sampled."""
        return None if self._linear().nonlinear else self._straight_fraction()

    def _integrated_fraction(self) -> float | None:
        """Return the fraction by quadrature, when each curved limit's group of factors has a hub (#810 item 1; cached).

        See :func:`~process_improve.experiments._region_quadrature.curved_fraction`. None when a
        group has none, and the fraction is sampled.
        """
        if "integrated_fraction" not in self._cache:
            rows, probe = self._linear(), self._unit_sample(_PROBE_POINTS)
            curved = [(g, columns_named(g, probe)) for g in rows.nonlinear]
            self._cache["integrated_fraction"] = curved_fraction(*self._fraction_rows(), curved)
        return self._cache["integrated_fraction"]

    def _straight_fraction(self) -> float | None:
        """Return the exact fraction of the box its straight constraints leave, or None when not had fast (cached)."""
        if "straight_fraction" not in self._cache:
            self._cache["straight_fraction"] = box_fraction(*self._fraction_rows())
        return self._cache["straight_fraction"]

    def _fraction_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the affine rows whose region has the volume of the region: every gap's factor in use.

        A piece that leaves a factor out holds it at its zero, so it has no volume: the region's volume is that of
        the piece in which every factor with a ``min_when_used`` is at that minimum or above. A mixture's rows are
        in proportions, a box's in coded units.
        """
        a, b = (self._a, self._b) if self.kind == "mixture" else (self._linear().a, self._linear().b)
        if not self._gaps:
            return a, b
        used = np.zeros((len(self._gaps), len(self.names)))
        used[np.arange(len(self._gaps)), [j for j, _minimum in self._gaps]] = -1.0
        return np.vstack([a, used]), np.concatenate([b, [-minimum for _j, minimum in self._gaps]])

    def _sample_allowed(self) -> np.ndarray:
        """Return whether each point of the default Sobol sample is allowed (cached)."""
        if "sample_allowed" not in self._cache:
            self._cache["sample_allowed"] = self.feasible(self._unit_sample(_N_SAMPLES))
        return self._cache["sample_allowed"]

    def centroid(self) -> dict[str, float] | None:
        """Return a central setting of the region, in actual units: where to hold factors that are not plotted.

        It is the mean of the allowed points of the Sobol sample behind
        :meth:`volume_fraction` (of the points :meth:`is_empty` searches with, when the
        region is too thin for that sample), so it is the region's centroid to within the
        sample's accuracy. A region that is not convex, such as a ring, can have its
        centroid outside it; the allowed point nearest the centroid is returned then, so
        the result can always be run.

        Returns
        -------
        dict[str, float] or None
            ``{name: value}`` for every numeric factor, rounded as :meth:`vertices`
            describes; ``None`` when no allowed point is found (see :meth:`is_empty`).

        Raises
        ------
        ValueError
            For a mixture region.

        Examples
        --------
        >>> factors = [Factor(name="A", low=-1, high=1), Factor(name="B", low=-1, high=1)]
        >>> middle = DesignRegion(factors, ["A + B >= 1"]).centroid()  # the triangle's centroid is (2/3, 2/3)
        >>> {name: round(value, 2) for name, value in middle.items()}
        {'A': 0.66, 'B': 0.66}
        """
        self._require_box("centroid")
        allowed = self._unit_sample(_N_SAMPLES)[self._sample_allowed()]
        if not len(allowed):
            allowed = self._cloud_allowed()
            allowed = allowed[~self._in_gap(allowed)]
        if not len(allowed):
            return None
        middle = allowed.mean(axis=0)
        if not self.feasible(middle[None, :])[0]:
            middle = allowed[np.argmin(np.sum((allowed - middle) ** 2, axis=1))]
        return {name: float(v) for name, v in zip(self.names, self._actual(middle), strict=True)}

    def is_empty(self) -> bool:
        """Return True when no setting inside the factor ranges meets every constraint.

        The linear constraints are decided exactly, from the vertices of the box they cut
        (a linear program when there are too many vertices to list). When some
        constraints are curved, a setting is searched for among a Sobol sample of the
        box and points spread through the polytope the linear constraints leave, its
        vertices included; a region so thin that none of these falls inside it is
        reported empty.

        A factor with a ``min_when_used`` is 0 or at least that minimum, and with limits on
        how many factors are used, only some sets of factors may be used together. The
        linear constraints are then decided exactly over every such piece of the region, by
        a mixed-integer linear program, and a setting is searched for among
        :meth:`support_points` (a sample of the pieces when many factors can be left out)
        when some constraints are curved. A region the program cannot settle within a few
        seconds, or one that uses a counted factor only within about 1e-6 of its range above
        zero, is judged from those points alone, or as if it had no gaps when it has no count
        rules.

        Returns
        -------
        bool
            Whether the region holds no setting at all.

        Raises
        ------
        ValueError
            For a mixture region.
        """
        if (self._gaps or self.counts) and self.kind == "box" and self.rules is None:
            empty = self._pieces_empty()
            if empty is not None:
                return empty
        self._require_box("is_empty")
        rows = self._linear()
        vertices = self._vertices_coded()
        if vertices is not None and not len(vertices):
            return True
        if vertices is None and _lp_extreme(np.zeros(len(self.names)), rows.a, rows.b) is None:
            return True
        if not rows.nonlinear:
            return False
        return not len(self._cloud_allowed())

    def _pieces_empty(self) -> bool | None:
        """Return whether a box with gaps or count rules holds no setting, or None to judge it as if it had no gaps."""
        try:
            if self._pieces_extreme(np.zeros(len(self.names)), time.monotonic() + _PIECES_SECONDS) is None:
                return True
        except _UndecidedError:  # judged as before
            return not len(self.seed_points()) if self.counts else None
        return bool(self._linear().nonlinear) and not len(self.seed_points())

    def _pieces_extreme(self, c: np.ndarray, deadline: float) -> np.ndarray | None:
        """Return the point of a box region minimizing ``c @ x`` over its pieces, in coded units, or None.

        A factor that can be left out is at its zero (coded -1) or at its minimum or above,
        and the count rules hold: a mixed-integer program with one binary per such factor,
        1 when it is used, over the affine rows (curved constraints are left out), finds the
        piece. Its tolerances let a factor within about 1e-6 of its zero count as left out,
        and its point misses the extreme by as much, so the piece is solved again as a
        linear program, which checks it and gives the exact extreme there.

        Raises
        ------
        _UndecidedError
            When the program does not finish by ``deadline`` (a :func:`time.monotonic`
            time), or the piece it found holds no setting.
        """
        rows, k, gaps = self._linear(), len(self.names), self._gaps
        a = np.zeros((len(rows.b) + 2 * len(gaps), k + len(gaps)))
        low, high = np.full(len(a), -np.inf), np.concatenate([rows.b, np.full(2 * len(gaps), np.inf)])
        a[: len(rows.b), :k] = rows.a
        for p, (j, minimum) in enumerate(gaps):
            used, least = len(rows.b) + 2 * p, len(rows.b) + 2 * p + 1
            a[used, [j, k + p]], high[used] = (1.0, -2.0), -1.0  # x <= -1 + 2 u: at its zero unless it is used
            a[least, [j, k + p]] = 1.0, -(minimum + 1.0)  # x >= -1 + (minimum + 1) u
            low[least], high[least] = -1.0, np.inf
        constraints = [LinearConstraint(a, low, high)]
        for members, always, rule in self._sets._members if self._sets is not None else []:
            counted = np.zeros(k + len(gaps))
            counted[k + members] = 1.0
            constraints.append(LinearConstraint(counted, rule.at_least - always, rule.at_most - always))
        result = milp(
            np.concatenate([c, np.zeros(len(gaps))]),
            constraints=constraints,
            integrality=np.concatenate([np.zeros(k), np.ones(len(gaps))]),
            bounds=Bounds(np.concatenate([np.full(k, -1.0), np.zeros(len(gaps))]), 1.0),
            options={"time_limit": max(deadline - time.monotonic(), 0.0), "mip_rel_gap": 0.0},
        )
        if result.status == _INFEASIBLE:
            return None
        if result.status != 0:
            raise _UndecidedError
        piece = [(-1.0, 1.0)] * k
        for p, (j, minimum) in enumerate(gaps):
            piece[j] = (max(minimum, -1.0 + _COUNTED_STEP), 1.0) if result.x[k + p] > 0.5 else (-1.0, -1.0)
        exact = linprog(c, A_ub=rows.a if len(rows.b) else None, b_ub=rows.b if len(rows.b) else None, bounds=piece)
        if exact.status != 0:
            raise _UndecidedError
        return np.asarray(exact.x)

    def _pieces_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return each factor's least and greatest coded value over the pieces of a box with gaps, or None."""
        k, deadline = len(self.names), time.monotonic() + _PIECES_SECONDS
        if self._pieces_extreme(np.zeros(k), deadline) is None:
            return None
        # The region is not empty, so each program has a solution.
        lows = [cast("np.ndarray", self._pieces_extreme(unit, deadline))[j] for j, unit in enumerate(np.eye(k))]
        highs = [cast("np.ndarray", self._pieces_extreme(-unit, deadline))[j] for j, unit in enumerate(np.eye(k))]
        return np.array(lows), np.array(highs)

    def implied_bounds(self) -> dict[str, tuple[float, float]] | None:
        """Return the range each factor can still take, in actual units, given the linear constraints.

        A limit can keep a factor inside its own range everywhere: with ``T`` from 150 to
        200 and ``P`` from 1 to 3, ``T + 25*P <= 215`` keeps ``T`` at or below 190 (``P`` is
        at least 1) and ``P`` at or below 2.6 (``T`` is at least 150). These bounds are
        the smallest and largest value of each factor over the region cut by the linear
        constraints, from its vertices (or a linear program per bound when there are too
        many vertices). Curved constraints are left out, so with any of them the bounds
        are outer bounds: no setting lies outside them, but the extremes may not be
        reachable. A factor with a ``min_when_used`` is 0 or at least that minimum, and the
        bounds are taken over those settings only, by a mixed-integer program per bound;
        when those programs take more than a few seconds, the bounds are taken over the
        factors' whole ranges, gaps included, which are outer bounds.

        Returns
        -------
        dict[str, tuple[float, float]] or None
            ``{name: (low, high)}`` for every numeric factor, in factor order, rounded as
            :meth:`vertices` describes; ``None`` when the linear constraints leave no
            setting.

        Raises
        ------
        ValueError
            For a mixture region.

        Examples
        --------
        >>> factors = [Factor(name="T", low=150, high=200), Factor(name="P", low=1, high=3)]
        >>> DesignRegion(factors, ["T + 25*P <= 215"]).implied_bounds()
        {'T': (150.0, 190.0), 'P': (1.0, 2.6)}
        """
        self._require_box("implied_bounds")
        try:
            found = self._pieces_bounds() if self._gaps and self.rules is None else self._polytope_bounds()
        except _UndecidedError:  # over the whole ranges, gaps included: outer bounds
            found = self._polytope_bounds()
        if found is None:
            return None
        lows, highs = (self._actual(np.clip(bound, -1, 1)) for bound in found)
        return {name: (float(lo), float(hi)) for name, lo, hi in zip(self.names, lows, highs, strict=True)}

    def _polytope_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return each factor's least and greatest coded value over the box cut by the linear constraints, or None."""
        k = len(self.names)
        vertices = self._vertices_coded()
        if vertices is not None:
            return (vertices.min(axis=0), vertices.max(axis=0)) if len(vertices) else None
        rows = self._linear()
        if _lp_extreme(np.zeros(k), rows.a, rows.b) is None:
            return None
        # The region is not empty, so each program has a solution.
        lows = [cast("np.ndarray", _lp_extreme(unit, rows.a, rows.b))[j] for j, unit in enumerate(np.eye(k))]
        highs = [cast("np.ndarray", _lp_extreme(-unit, rows.a, rows.b))[j] for j, unit in enumerate(np.eye(k))]
        return np.array(lows), np.array(highs)

    def redundant_constraints(self) -> list[int]:
        """Return the indices of the constraints that remove nothing the others do not already remove.

        Each constraint is tested against the region left by all the others: a linear one
        by a linear program per inequality (its largest value over that region), a curved
        one, or one the linear test cannot clear because some other constraint is curved,
        by checking that it removes none of the points that :meth:`is_empty` searches
        with (a Sobol sample of the box, and points spread through the polytope of the
        linear constraints) that the others keep. Two copies of the same constraint are
        both reported, since each removes nothing given the other; removing both is not
        safe.

        Returns
        -------
        list[int]
            Indices into ``constraints``, in order.

        Raises
        ------
        ValueError
            For a mixture region.
        """
        self._require_box("redundant_constraints")
        return [i for i in range(len(self.constraints)) if self._removes_nothing(i)]

    def _removes_nothing(self, i: int) -> bool:
        """Return whether constraint ``i`` removes no setting that the other constraints keep."""
        rows = self._linear()
        mine = rows.limit == i
        curved_here = i in rows.nonlinear_limit
        if not curved_here:
            others_a, others_b = rows.a[~mine], rows.b[~mine]
            for a_row, b_val in zip(rows.a[mine], rows.b[mine], strict=True):
                highest = _lp_extreme(-a_row, others_a, others_b)
                if highest is not None and a_row @ highest > b_val + _TOL:
                    break
            else:
                return True
            if not rows.nonlinear:  # the linear programs were exact
                return False
        slack = self._cloud_slack()
        limit_of = np.array(self._limit_of, dtype=int)
        within = slack <= _TOL * self._widen()  # NaN, where a limit is undefined, is not within: it removes
        kept_by_others = np.all(within[:, limit_of != i], axis=1)
        removed_here = np.any(~within[:, limit_of == i], axis=1)
        return not bool(np.any(kept_by_others & removed_here))

    def curved_constraints(self) -> list[int]:
        """Return the indices of the constraints that are curved: not affine over the factor box.

        A constraint is straight when each of its comparisons is affine over the box, by
        the test the design engines use, so ``"400 <= 3*T + 5*D <= 600"`` and ``"T <= 2*D"``
        are straight, and so is ``"abs(T) <= 3"`` over a box where ``T`` keeps one sign. The
        diagnostics treat the straight ones exactly and the curved ones by sampling (see
        :meth:`is_empty`); :meth:`implied_bounds` leaves the curved ones out, and
        :meth:`vertices` refuses a region that has any.

        Returns
        -------
        list[int]
            Indices into ``constraints``, in order.

        Raises
        ------
        ValueError
            For a mixture region.

        Examples
        --------
        >>> T, D = Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)
        >>> DesignRegion([T, D], ["3*T + 5*D <= 600", "T * D <= 7000", "T <= 2*D"]).curved_constraints()
        [1]
        """
        self._require_box("curved_constraints")
        return sorted(set(self._linear().nonlinear_limit))

    def linear_forms(self) -> list[tuple[dict[str, float], float | None, float | None] | None]:
        """Return each constraint as ``(coefficients, low, high)`` in actual units, or None where it is not affine.

        ``"3*T + 5*D <= 600"`` gives ``({"T": 3.0, "D": 5.0}, None, 600.0)`` and
        ``"400 <= 3*T + 5*D <= 600"`` gives ``({"T": 3.0, "D": 5.0}, 400.0, 600.0)``: the
        constraint reads ``low <= sum(coefficient * factor) <= high``, with ``None`` for a
        side it does not bound. The factors stay on the side they were written on, so
        ``"600 >= 3*T + 5*D"`` gives the same form, and ``"T <= 2*D"`` gives
        ``({"T": 1.0, "D": -2.0}, None, 0.0)``. Each comparison is tested for being
        affine over the factor box, the test the design engines use. Its form is then read
        off the expression in exact arithmetic, with each number taken as written, so
        ``"TK + 0.01*P <= 340"`` gives ``0.01`` and not ``0.00999999999999``; where the
        expression is affine over the box only (``abs(T)`` with ``T`` positive), it is read
        off a fit there. A coefficient whose effect over the box is below ``1e-9`` of the
        largest is set to zero, its factor held at the center of its range, where its term's
        value joins the bound; and every number is rounded to 12 significant figures, so
        floating-point residue such as ``1.65e-14`` or ``250.00000000000009`` does not
        appear.

        Returns
        -------
        list
            One entry per constraint, in order: the tuple above, or ``None`` for a
            constraint that is not affine, compares only numbers, chains two different
            combinations of factors (``"A <= B <= 2"``), or joins comparisons with
            ``and``, ``or`` or ``not``.
        """
        from process_improve.experiments.designs_constrained import (  # noqa: PLC0415
            _compile,
            _factor_names,
            factor_lookup,
        )

        names = factor_lookup(self.names)
        rules = {source for source, text in self._plain if text != self.constraints[source].expression}
        rules |= {clause.source for clause in (self.rules.combinations + self.rules.limits)} if self.rules else set()
        out: list[tuple[dict[str, float], float | None, float | None] | None] = []
        for index, constraint in enumerate(self.constraints):
            if index in rules:  # a rule on categorical factors, or comparisons joined by and, or, not
                out.append(None)
                continue
            # parse_constraint checked, when the region was built, that the expression is a comparison.
            compare = cast("ast.Compare", ast.parse(self._limit_text(constraint), mode="eval").body)
            terms = [compare.left, *compare.comparators]
            pairs = []
            for op, left, right in zip(compare.ops, terms[:-1], terms[1:], strict=True):
                g_left, g_right = _compile(left, names), _compile(right, names)
                mirrored = not _factor_names(left) and bool(_factor_names(right))
                upper = isinstance(op, ast.Lt | ast.LtE) != mirrored
                first, second = (g_right, g_left) if mirrored else (g_left, g_right)
                written = (right, left) if mirrored else (left, right)
                pairs.append((self._affine_actual(first, second, written), upper))
            out.append(_combine_forms(pairs, self.names))
        return out

    def _limit_text(self, constraint: Constraint) -> str:
        """Return a constraint as the region holds it: a ratio of components multiplied through, else as given."""
        part = self if self.kind == "mixture" else self._parts[0] if self.kind == "mixture_process" else None
        if part is None or constraint not in part.constraints:
            return constraint.expression
        from process_improve.experiments.designs_mixture_constrained import linear_limit  # noqa: PLC0415

        return linear_limit(constraint.expression, part.factors)[0]

    def _affine_actual(
        self, first: Callable, second: Callable, written: tuple[ast.expr, ast.expr] | None = None
    ) -> tuple[np.ndarray, float] | None:
        """Return ``first - second`` as ``(c, r)``, with ``first - second = c @ X - r`` in actual units, or None.

        ``written`` holds the two sides as parsed: when both are affine by their syntax,
        the form is read off them exactly rather than off the fit in coded units, whose
        digits run out when a constant is large next to a coefficient's effect over the box.
        """
        centre, half = self._centre, self._half

        def coded(x: np.ndarray) -> np.ndarray:
            actual = centre + np.atleast_2d(x) * half
            env = {n: actual[:, j] for j, n in enumerate(self.names)}
            value = np.asarray(first(env), dtype=float) - np.asarray(second(env), dtype=float)
            return np.broadcast_to(value, (actual.shape[0],))

        ones = np.ones(len(self.names))
        form = _affine_form(coded, -ones, ones, centre / half)
        if form is None:
            return None
        exact = None if written is None else _exact_difference(*written, self.names)
        if exact is not None:
            coef, rhs = exact
            effect = np.abs(coef) * half
            dropped = effect <= _SNAP * effect.max(initial=0.0)
            # A term dropped for its effect is held at its factor's center, as the fit below and the coded rows
            # behind vertices() hold it: its value there moves into the bound. (Held at zero, it moved the bound
            # of A + B <= 6 with A from 1 to 1 + 1e-9 from 4.9999999995 to 6.)
            rhs -= float(coef[dropped] @ centre[dropped])
            coef = np.where(dropped, 0.0, coef)
        else:
            a, b = form
            a = np.where(np.abs(a) <= _SNAP * (np.abs(a).sum() + abs(b)), 0.0, a)  # effect on g below 1e-9 of its size
            coef = a / half
            rhs = b + float(coef @ centre)
            # A fitted bound of zero carries the fit's residue; the bound read off the expression has none.
            scale = float(np.abs(coef) @ np.maximum(np.abs(self._low), np.abs(self._high))) + abs(rhs)
            rhs = 0.0 if abs(rhs) <= _SNAP * scale else rhs
        return round_significant(coef, _DIGITS), float(round_significant(np.array(rhs), _DIGITS))

    def vertices(self) -> np.ndarray:
        """Return the vertices of the region, in actual units, when every constraint is linear.

        The region is then a convex polytope: the box cut by the constraints. Its vertices
        are the extreme settings, where a D-optimal design for a main-effects model puts
        its runs (one for a quadratic model also puts runs between them).
        They are found by cutting the box one constraint at a time (see
        :func:`~process_improve.experiments._region_geometry.box_vertices`), so the work
        grows with the number of vertices rather than with the ways of choosing ``k``
        boundaries.

        A factor with a ``min_when_used`` is 0 or at least that minimum, so the region is in
        pieces: in each, every such factor is either left out or at its minimum or above. The
        vertices are those of every piece (#1259), and none lies in a gap.

        Returns
        -------
        np.ndarray
            ``(n, k)`` vertices, one column per numeric factor, without duplicates,
            sorted row by row in coded order; no rows when the region is empty. Each
            value is rounded to 12 significant figures, so that ``250.00000000000009``
            reads ``250.0``, or to more where its factor's range is narrow next to its
            values (a year, an absolute pressure, a time stamp): to the decimal place of
            ``1e-10`` times the range, up to 16 figures, about what a double holds.
            Every vertex then passes :meth:`feasible`, short of a factor whose values
            pass a million times its range, which a double cannot resolve that finely.

        Raises
        ------
        ValueError
            For a mixture region, a region with a curved constraint, or a region with
            too many vertices to list (more than 65536), or too many pieces (more than
            8 factors with a ``min_when_used``).
        """
        self._require_box("vertices")
        rows = self._linear()
        if rows.nonlinear:
            curved = sorted({self.constraints[i].expression for i in rows.nonlinear_limit})
            raise ValueError(f"The region has curved constraints {curved}, so it has no vertices to list.")
        if self._gaps:
            pieces = self._pieces_coded()
            listed = None if pieces is None else [np.empty((0, len(self.names))), *pieces]
            vertices = None if listed is None else np.unique(np.vstack(listed), axis=0)
        else:
            vertices = self._vertices_coded()
        if vertices is None:
            raise ValueError(self._cache["too_many"])
        return self._actual(vertices)

    def shadow(self, x: str, y: str) -> dict[str, Any]:
        """Return the region's shadow on the factors ``x`` and ``y``: the settings of the two that some run can use.

        A pair ``(x, y)`` is in the shadow when at least one setting of the other factors
        makes it allowed: the region seen from above, along the other factors' axes. For
        a region whose constraints are all linear the shadow is exact: the convex hull of
        the vertices' projections. With a factor that has a ``min_when_used`` the region is
        in pieces (see :meth:`vertices`), whose shadows together need not be convex: the
        shadow is then a mask of 40 by 40 cells, each marked where the shadow of a piece
        meets it. With a curved constraint, it is a mask of cells each marked where an
        allowed point falls, among those :meth:`is_empty` searches with.

        Parameters
        ----------
        x, y : str
            Two different numeric factors.

        Returns
        -------
        dict
            ``{"kind": "polygon", "points": [[x, y], ...]}`` in actual units: the corners
            counter-clockwise from the one with the smallest ``x``; two points when the
            shadow is a segment, one when it is a point, none when the region is empty.
            Or ``{"kind": "mask", "x": [...], "y": [...], "z": [[0 or 1, ...], ...]}``:
            the 40 cell centers along each axis, and ``z[i][j]`` for the cell at
            ``(x[j], y[i])``.

        Raises
        ------
        ValueError
            For a mixture region, or when ``x`` and ``y`` are not two different numeric
            factors.
        """
        self._require_box("shadow")
        ix, iy = self._columns(x, y)
        # The pieces of a region with gaps cast shadows whose union need not be convex.
        vertices = None if self._linear().nonlinear or self._gaps else self._vertices_coded()
        if vertices is None:
            return self._shadow_mask(ix, iy)
        corners = convex_polygon(vertices[:, [ix, iy]])
        return {"kind": "polygon", "points": self._actual(corners, [ix, iy]).tolist()}

    def _shadow_mask(self, ix: int, iy: int) -> dict[str, Any]:
        """Return the shadow on columns ``ix``, ``iy`` as a mask of cells.

        With straight limits and gaps, a cell is marked when the shadow of a piece meets it; otherwise when it holds
        an allowed point of the cloud.
        """
        pieces = None if self._linear().nonlinear else self._pieces_coded()
        z = np.zeros((_SHADOW_CELLS, _SHADOW_CELLS), dtype=int)
        for vertices in pieces or []:
            z |= cells_meeting(convex_polygon(vertices[:, [ix, iy]]), _SHADOW_CELLS)
        if pieces is None:
            allowed = self._cloud_allowed()
            allowed = allowed[~self._in_gap(allowed)]
            cells = np.clip(np.floor((allowed[:, [ix, iy]] + 1.0) / 2.0 * _SHADOW_CELLS), 0, _SHADOW_CELLS - 1)
            z[cells[:, 1].astype(int), cells[:, 0].astype(int)] = 1
        centres = -1.0 + (2.0 * np.arange(_SHADOW_CELLS) + 1.0) / _SHADOW_CELLS
        return {
            "kind": "mask",
            "x": self._actual(centres, [ix] * _SHADOW_CELLS).tolist(),
            "y": self._actual(centres, [iy] * _SHADOW_CELLS).tolist(),
            "z": z.tolist(),
        }

    def slice_polygon(self, x: str, y: str, at: Mapping[str, float] | None = None) -> dict[str, Any]:
        """Return the settings of ``x`` and ``y`` that are allowed with every other factor held at ``at``.

        For linear constraints this is exact: the ``x``-``y`` rectangle of the two
        factors' ranges, clipped by each constraint's half-plane at the held values
        (Sutherland-Hodgman); nothing when a held factor is between 0 and its
        ``min_when_used``. With a curved constraint, or when ``x`` or ``y`` has a
        ``min_when_used`` (the slice is then in two parts), it is a mask on a 61 by 61 grid
        over the rectangle.

        Parameters
        ----------
        x, y : str
            Two different numeric factors.
        at : Mapping[str, float] or None
            Values (actual units) of the other numeric factors; a factor not given is held
            at the center of its range, and entries for ``x`` and ``y`` are ignored. A
            value outside a factor's range leaves nothing to run.

        Returns
        -------
        dict
            ``{"kind": "polygon", "points": [[x, y], ...]}`` in actual units, as for
            :meth:`shadow` (no points when nothing can be run there), or
            ``{"kind": "mask", "x": [...], "y": [...], "z": [[0 or 1, ...], ...]}`` with
            the 61 grid values along each axis and ``z[i][j]`` for the point
            ``(x[j], y[i])``.

        Raises
        ------
        ValueError
            For a mixture region, when ``x`` and ``y`` are not two different numeric
            factors, or when ``at`` names a factor the region does not have or gives a
            value that is not a finite number.
        """
        self._require_box("slice_polygon")
        ix, iy = self._columns(x, y)
        point = self._coded_point(at, (ix, iy))
        rows = self._linear()
        # Across a factor's gap the slice is in two parts; with the gaps' factors held, it is one polygon.
        if rows.nonlinear or any(j in (ix, iy) for j, _minimum in self._gaps):
            grid = np.linspace(-1.0, 1.0, _SLICE_POINTS)
            xs, ys = self._actual(grid, [ix] * _SLICE_POINTS), self._actual(grid, [iy] * _SLICE_POINTS)
            allowed = self.slice_slack(x, y, xs[None, :], ys[:, None], self._at_actual(point)) <= 0
            coded = np.tile(point, (_SLICE_POINTS**2, 1))
            coded[:, ix], coded[:, iy] = np.tile(grid, _SLICE_POINTS), np.repeat(grid, _SLICE_POINTS)
            allowed &= ~self._in_gap(coded).reshape(allowed.shape)
            return {"kind": "mask", "x": xs.tolist(), "y": ys.tolist(), "z": allowed.astype(int).tolist()}
        others = [j for j in range(len(self.names)) if j not in (ix, iy)]
        if np.any(np.abs(point[others]) > 1.0 + _TOL) or self._in_gap(point[None, :])[0]:
            return {"kind": "polygon", "points": []}
        half_planes = []
        for a_row, b_val in zip(rows.a, rows.b, strict=True):
            c, d = a_row[[ix, iy]], b_val - a_row[others] @ point[others]
            size = float(np.linalg.norm(c))
            if size <= _SNAP:
                if d < -_TOL:
                    return {"kind": "polygon", "points": []}
                continue
            half_planes.append((c / size, d / size))
        corners = convex_polygon(clip_square(half_planes))
        return {"kind": "polygon", "points": self._actual(corners, [ix, iy]).tolist()}

    def _at_actual(self, point: np.ndarray) -> dict[str, float]:
        """Return a coded point as ``{name: actual value}`` (not rounded: it is passed straight back in)."""
        return {n: float(c + p * h) for n, c, p, h in zip(self.names, self._centre, point, self._half, strict=True)}

    def slice_lines(self, x: str, y: str, at: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
        """Return where each linear constraint's boundary crosses the ``x``-``y`` rectangle, the others held at ``at``.

        These are the lines a picture of the region draws and numbers: for a constraint
        in ``x`` and ``y`` alone the line does not depend on ``at``; for one that also
        names other factors it is the line in the slice at ``at`` (see
        :meth:`slice_polygon`). Each boundary is clipped to the rectangle of the two
        factors' ranges only, not by the other constraints.

        Parameters
        ----------
        x, y : str
            Two different numeric factors.
        at : Mapping[str, float] or None
            Values (actual units) of the other numeric factors, as for :meth:`slice_polygon`.

        Returns
        -------
        list[dict]
            ``{"limit": i, "points": [[x1, y1], [x2, y2]]}`` in actual units, one per
            inequality whose boundary crosses the rectangle, in constraint order; a
            chained constraint such as ``"400 <= 3*T + 5*D <= 600"`` can give two, both
            with its index ``i``. A boundary that misses the rectangle, only touches a
            corner of it, or does not involve ``x`` or ``y`` gives none, and curved
            constraints give none.

        Raises
        ------
        ValueError
            For a mixture region, when ``x`` and ``y`` are not two different numeric
            factors, or when ``at`` names a factor the region does not have or gives a
            value that is not a finite number.
        """
        self._require_box("slice_lines")
        ix, iy = self._columns(x, y)
        point = self._coded_point(at, (ix, iy))
        others = [j for j in range(len(self.names)) if j not in (ix, iy)]
        rows = self._linear()
        lines = []
        for a_row, b_val, limit in zip(rows.a, rows.b, rows.limit, strict=True):
            c, d = a_row[[ix, iy]], b_val - a_row[others] @ point[others]
            size = float(np.linalg.norm(c))
            if size <= _SNAP:
                continue
            ends = convex_polygon(clip_square([(c / size, d / size), (-c / size, -d / size)]))
            if len(ends) == 2:  # a segment, not a corner the boundary only touches
                lines.append({"limit": int(limit), "points": self._actual(ends, [ix, iy]).tolist()})
        return lines

    def slice_slack(
        self, x: str, y: str, x_grid: np.ndarray, y_grid: np.ndarray, at: Mapping[str, float] | None = None
    ) -> np.ndarray:
        """Return how far each grid point is from being allowed: ``<= 0`` exactly where it can be run.

        Each value is the largest slack over the factor ranges and the constraints, with
        the other factors held at ``at``. A linear constraint's slack is its signed
        distance from its boundary in coded units, so it varies linearly over the grid and
        a contour of it at zero draws a straight limit straight; a curved constraint's
        slack is its own value (the left side minus the right), and ``+inf`` where it cannot
        be evaluated. A value within the default tolerance of :meth:`feasible` (``1e-9``,
        as a coded distance for a straight limit) is returned as zero, so ``<= 0`` here
        agrees with :meth:`feasible` at every point.

        Parameters
        ----------
        x, y : str
            Two different numeric factors.
        x_grid, y_grid : np.ndarray
            Values of ``x`` and ``y`` in actual units; they are broadcast together, so the
            two arrays from ``np.meshgrid`` (or a row and a column) give a grid.
        at : Mapping[str, float] or None
            Values (actual units) of the other numeric factors, each one not given held at
            the center of its range; entries for ``x`` and ``y`` are ignored.

        Returns
        -------
        np.ndarray
            The slack, of the broadcast shape of ``x_grid`` and ``y_grid``.

        Raises
        ------
        ValueError
            For a mixture region, when ``x`` and ``y`` are not two different numeric
            factors, or when ``at`` names a factor the region does not have or gives a
            value that is not a finite number.
        """
        self._require_box("slice_slack")
        ix, iy = self._columns(x, y)
        xs, ys = np.broadcast_arrays(np.asarray(x_grid, dtype=float), np.asarray(y_grid, dtype=float))
        coded = np.tile(self._coded_point(at, (ix, iy)), (xs.size, 1))
        coded[:, ix] = (xs.ravel() - self._centre[ix]) / self._half[ix]
        coded[:, iy] = (ys.ravel() - self._centre[iy]) / self._half[iy]
        return self._slack(coded).reshape(xs.shape)

    def _slack(self, coded: np.ndarray) -> np.ndarray:
        """Return the largest slack per coded point, over the box and every inequality, zero within the tolerance."""
        box = np.abs(coded) - 1.0
        box_slack = np.max(np.where(np.abs(box) <= _TOL, 0.0, box), axis=1, initial=-np.inf)
        return np.maximum(box_slack, self._limit_slack(coded))

    def _limit_slack(self, coded: np.ndarray) -> np.ndarray:
        """Return the largest slack per coded point over the inequalities alone, zero within the tolerance.

        A linear inequality's slack is its signed distance from its boundary in coded
        units, a curved one's its own value, and ``+inf`` where a curved one cannot be
        evaluated (``sqrt`` or ``log`` of a negative number): :meth:`feasible` cannot run
        such a setting either, so ``> 0`` and ``<= 0`` both agree with it. ``-inf`` without
        inequalities. Leaving the box out keeps the slack of straight limits linear up to
        the box's faces, so a contour of it at zero is straight there too.
        """
        rows = self._linear()
        parts = []
        for g, scale, widen in zip(self._inequalities, rows.scale, self._widen(), strict=True):
            with np.errstate(invalid="ignore", divide="ignore"):
                value = g(coded)
            value = np.where(np.isnan(value), np.inf, value)
            parts.append(np.where(np.abs(value) <= _TOL * widen, 0.0, value / scale)[:, None])
        if not parts:
            return np.full(len(coded), -np.inf)
        return np.max(np.hstack(parts), axis=1)


class _UndecidedError(Exception):
    """The mixed-integer search did not settle a region's pieces in time, or found a piece with no setting."""


@dataclass(frozen=True)
class _Rows:
    """A box region's inequalities in coded units: unit-length affine rows ``a @ x <= b``, and the rest.

    Attributes
    ----------
    a, b : np.ndarray
        The affine rows ``(r, k)`` and right-hand sides ``(r,)``. An inequality that
        compares numbers only is left out when it holds, and kept as ``0 @ x <= -1`` when
        it does not.
    limit : np.ndarray
        For each row, the index of the constraint it came from.
    scale : list[float]
        For each inequality (affine or not, in order), the length of its coded gradient
        (1 for a curved or constant one): dividing by it turns a value into a distance.
    widen : list[float]
        For each inequality, what the tolerance on its value is multiplied by: the length of
        a straight one's coded gradient, which makes the tolerance a distance in coded
        units; the largest size a curved one takes over the box (see :func:`_spread`); and
        1 for one that compares numbers only.
    nonlinear, nonlinear_limit : list
        The inequalities that are not affine over the box, and their constraints' indices.
    """

    a: np.ndarray
    b: np.ndarray
    limit: np.ndarray
    scale: list[float]
    widen: list[float]
    nonlinear: list[_Inequality]
    nonlinear_limit: list[int]

    @classmethod
    def of(cls, inequalities: list[_Inequality], limit_of: list[int], offsets: np.ndarray) -> _Rows:
        """Classify ``inequalities`` (coded functions) with the test the design engines use.

        ``offsets`` holds each factor's ``centre / half-range`` (see :func:`_affine_form`).
        """
        k = len(offsets)
        ones = np.ones(k)
        a_rows, b_rows, limits, scale, widen, nonlinear, nonlinear_limit = [], [], [], [], [], [], []
        for g, limit in zip(inequalities, limit_of, strict=True):
            form = _affine_form(g, -ones, ones, offsets) if k else (np.zeros(0), -float(g(np.zeros((1, 0)))[0]))
            # The length without squaring: np.linalg.norm squares, which overflows from a length of 1e154, so
            # T <= 1e200 (whose fit carries noise near 1e184) and 1e200*T <= 1.2e202 were taken for curved.
            size = math.hypot(*form[0]) if form is not None else math.inf
            if not math.isfinite(size):  # not affine (a length past 1.8e308 would have overflowed the fit too)
                nonlinear.append(g)
                nonlinear_limit.append(limit)
                scale.append(1.0)
                widen.append(_spread(g, -ones, ones))
                continue
            a, b = cast("tuple[np.ndarray, float]", form)
            if _compares_numbers_only(a, b):
                scale.append(1.0)
                widen.append(1.0)
                if b < -_TOL:
                    a_rows.append(np.zeros(k))
                    b_rows.append(-1.0)
                    limits.append(limit)
                continue
            a = np.where(np.abs(a) <= _SNAP * size, 0.0, a)
            size = math.hypot(*a)
            scale.append(size)
            widen.append(size)
            a_rows.append(a / size)
            b_rows.append(b / size)
            limits.append(limit)
        a_mat = np.array(a_rows, dtype=float).reshape(len(a_rows), k)
        b_vec, limit_vec = np.array(b_rows, dtype=float), np.array(limits, dtype=int)
        return cls(a_mat, b_vec, limit_vec, scale, widen, nonlinear, nonlinear_limit)


_Exact = tuple[dict[str, Fraction], Fraction]
#: Most bits a power of constants may give and still be computed exactly: a limit of 500 characters can nest
#: powers, as in ``(((0.5**64)**64)**64)**64``, whose exact value takes a billion bits. Past this, floating point.
_EXACT_BITS = 4096


def _exact_difference(first: ast.expr, second: ast.expr, names: list[str]) -> tuple[np.ndarray, float] | None:
    """Return ``first - second`` as ``(c, r)`` with ``first - second = c @ X - r``, exactly, or None.

    None unless both sides are affine by their syntax (see :func:`_exact_affine`).
    """
    from process_improve.experiments.designs_constrained import nfkc  # noqa: PLC0415

    left, right = _exact_affine(first), _exact_affine(second)
    if left is None or right is None:
        return None
    # The parsed names are in NFKC form (#808), the factors' names as given.
    coefficients = np.array([float(left[0].get(nfkc(n), 0) - right[0].get(nfkc(n), 0)) for n in names])
    return coefficients, float(right[1] - left[1])


def _exact_affine(node: ast.expr) -> _Exact | None:
    """Return a parsed expression as ``({name: coefficient}, constant)`` in exact arithmetic, or None.

    Numbers are taken as written (``Fraction("0.01")``, not the double nearest it), and
    ``+``, ``-``, a product with a constant, a division by one and a whole power of a
    number (up to the 64th, and up to :data:`_EXACT_BITS` bits) are kept exact. Another
    part without factors (``2**0.5``, ``sqrt(2)``, ``(0.5**64)**64``) is evaluated in
    floating point. Anything else (a product of factors, a function of one) gives None.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        finite = math.isfinite(node.value)
        return ({}, Fraction(node.value if isinstance(node.value, int) else repr(node.value))) if finite else None
    if isinstance(node, ast.Name):
        return {node.id: Fraction(1)}, Fraction(0)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        inner = _exact_affine(node.operand)
        return inner if inner is None or isinstance(node.op, ast.UAdd) else _scaled(inner, Fraction(-1))
    if isinstance(node, ast.BinOp):
        left, right = _exact_affine(node.left), _exact_affine(node.right)
        return None if left is None or right is None else _exact_operation(node.op, left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
        argument = _exact_affine(node.args[0])
        return None if argument is None or _varies(argument) else _exact_function(node.func.id, argument[1])
    return None  # pragma: no cover - parse_constraint has refused every other node before the text is read here


def _varies(form: _Exact) -> bool:
    """Return whether an exact affine form depends on a factor."""
    return any(form[0].values())


def _exact_operation(op: ast.operator, left: _Exact, right: _Exact) -> _Exact | None:
    """Return ``left op right`` for two exact affine forms, or None when the result is not affine."""
    if isinstance(op, ast.Add | ast.Sub):
        sign = 1 if isinstance(op, ast.Add) else -1
        zero = Fraction(0)
        coefficients = {n: left[0].get(n, zero) + sign * right[0].get(n, zero) for n in set(left[0]) | set(right[0])}
        return coefficients, left[1] + sign * right[1]
    if isinstance(op, ast.Mult) and not (_varies(left) and _varies(right)):
        return _scaled(right, left[1]) if not _varies(left) else _scaled(left, right[1])
    if isinstance(op, ast.Div) and not _varies(right) and right[1] != 0:
        return _scaled(left, 1 / right[1])
    if isinstance(op, ast.Pow) and not _varies(left) and not _varies(right):
        base, power = left[1], right[1]
        size = max(base.numerator.bit_length(), base.denominator.bit_length())
        whole = power.denominator == 1 and abs(power) <= 64
        if whole and abs(power) * size <= _EXACT_BITS and (base != 0 or power > 0):
            return {}, base ** int(power)
        return _constant(lambda: float(base) ** float(power))
    return None


def _exact_function(name: str, value: Fraction) -> _Exact | None:
    """Return one of the allowed functions of a constant: ``abs`` exactly, the others in floating point."""
    if name == "abs":
        return {}, abs(value)
    function = {"sqrt": math.sqrt, "exp": math.exp, "log": math.log, "log10": math.log10}.get(name)
    return None if function is None else _constant(lambda: function(float(value)))


def _scaled(form: _Exact, factor: Fraction) -> _Exact:
    """Return an exact affine form multiplied by a constant."""
    return {n: c * factor for n, c in form[0].items()}, form[1] * factor


def _constant(evaluate: Callable[[], Any]) -> _Exact | None:
    """Return a constant computed in floating point as an exact form, or None where it is not a finite number."""
    try:
        value = evaluate()
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    return ({}, Fraction(repr(value))) if isinstance(value, float) and math.isfinite(value) else None


def _lp_extreme(c: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Return the point of ``{x in [-1, 1]^k : a @ x <= b}`` minimizing ``c @ x``, or None when there is none."""
    k = len(c)
    if k == 0:
        return np.zeros(0) if np.all(b >= -_TOL) else None
    # HiGHS's default reduced-cost tolerance, 1e-7, can stop it short of the optimum by more than _TOL, so a
    # constraint nearly parallel to another would pass for one that removes nothing (#973)
    result = linprog(
        c,
        A_ub=a if len(b) else None,
        b_ub=b if len(b) else None,
        bounds=[(-1.0, 1.0)] * k,
        method="highs",
        options={"dual_feasibility_tolerance": _TOL / 10},
    )
    return None if result.status == _INFEASIBLE else np.asarray(result.x)


def _combine_forms(
    pairs: list[tuple[tuple[np.ndarray, float] | None, bool]], names: list[str]
) -> tuple[dict[str, float], float | None, float | None] | None:
    """Join the comparisons of one constraint into ``(coefficients, low, high)``, or None when they do not share one.

    Each pair is ``((c, r), upper)``: the comparison reads ``c @ X <= r`` when ``upper``,
    else ``c @ X >= r``; ``None`` in place of ``(c, r)`` marks a comparison that is not affine.
    """
    coefficients: np.ndarray | None = None
    low: float | None = None
    high: float | None = None
    for form, upper in pairs:
        if form is None:
            return None
        c, r = form
        if not np.any(c):  # compares numbers: drop it when it holds
            if (r >= 0) if upper else (r <= 0):
                continue
            return None
        if coefficients is not None and not np.array_equal(c, coefficients):
            return None
        coefficients = c
        if upper:
            high = r if high is None else min(high, r)
        else:
            low = r if low is None else max(low, r)
    if coefficients is None:
        return None
    return {n: float(v) for n, v in zip(names, coefficients, strict=True) if v != 0}, low, high
