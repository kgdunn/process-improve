"""Tests for the region diagnostics of :class:`DesignRegion` and for renaming factors in constraints."""

from __future__ import annotations

import doctest
import importlib
import itertools
import json
import math
import time
import tracemalloc
import unicodedata
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy import integrate
from scipy.spatial import ConvexHull, QhullError

from process_improve.experiments import Constraint, DesignRegion, Factor, rename_factors
from process_improve.experiments import _region_geometry as geometry
from process_improve.experiments import _region_quadrature as quadrature
from process_improve.experiments._region_geometry import box_fraction, uniform_points_inside
from process_improve.experiments._region_quadrature import _integral, columns_named, curved_fraction
from process_improve.experiments.designs import _as_constraints
from process_improve.experiments.factor import as_constraints
from process_improve.experiments.optimization import _within_region

# The heat limit of tests/test_designs_constrained.py: it cuts the corner (150, 60) off the box.
HEAT_FACTORS = [Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)]
HEAT = "3*T + 5*D <= 600"
#: The three factors of the corner examples in the separating-limit spec.
TPF = [
    Factor(name="T", low=150, high=200, units="degC"),
    Factor(name="P", low=1, high=3, units="bar"),
    Factor(name="F", low=10, high=20, units="L/min"),
]
UNIT_SQUARE = [Factor(name="A", low=-1, high=1), Factor(name="B", low=-1, high=1)]
MIXTURE = [Factor(name=f"x{i}", type="mixture") for i in range(3)]

_settings = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)


# ---------------------------------------------------------------------------
# Constraints as text
# ---------------------------------------------------------------------------


class TestConstraintsAsText:
    def test_a_bare_string_a_dict_and_a_constraint_give_the_same_region(self):
        points = np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [0.2, 0.9]])
        expected = DesignRegion(HEAT_FACTORS, [Constraint(expression=HEAT)]).feasible(points)
        for form in (HEAT, {"expression": HEAT}, {"expression": HEAT, "type": "linear"}):
            region = DesignRegion(HEAT_FACTORS, [form])
            assert region.constraints == [Constraint(expression=HEAT)]
            np.testing.assert_array_equal(region.feasible(points), expected)

    def test_forms_mix_freely_and_keep_their_order(self):
        region = DesignRegion(HEAT_FACTORS, ["T <= 140", Constraint(expression="D >= 25"), {"expression": HEAT}])
        assert [c.expression for c in region.constraints] == ["T <= 140", "D >= 25", HEAT]

    def test_a_tuple_of_constraints_is_accepted(self):
        assert len(DesignRegion(HEAT_FACTORS, (HEAT,)).constraints) == 1

    def test_anything_else_is_refused(self):
        with pytest.raises(TypeError, match="Constraint, a dict or an expression string"):
            DesignRegion(HEAT_FACTORS, [42])  # type: ignore[list-item]

    @pytest.mark.parametrize("alone", ["T <= 140", {"expression": "T <= 140"}, Constraint(expression="T <= 140")])
    def test_a_single_limit_outside_a_list_is_refused_with_the_fix(self, alone):
        """Iterated, a string gives its characters and a dict its keys: the error would blame a limit named 'T'."""
        with pytest.raises(TypeError, match=r"wrap a single limit in a list: \["):
            DesignRegion(HEAT_FACTORS, alone)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="wrap a single limit in a list"):
            as_constraints(alone)  # type: ignore[arg-type]

    def test_the_designs_module_keeps_the_old_name(self):
        assert _as_constraints is as_constraints
        assert as_constraints(None) is None

    def test_a_text_region_round_trips_through_its_dict(self):
        region = DesignRegion(HEAT_FACTORS, [HEAT])
        again = DesignRegion.from_dict(region.to_dict())
        assert again.constraints == region.constraints

    def test_a_dict_takes_every_form_the_constructor_takes(self):
        factors = [f.model_dump(mode="json") for f in HEAT_FACTORS]
        written = DesignRegion.from_dict({"factors": factors, "constraints": [HEAT, {"expression": "T <= 140"}]})
        assert [c.expression for c in written.constraints] == [HEAT, "T <= 140"]
        for missing in ({"factors": factors}, {"factors": factors, "constraints": None}):
            assert DesignRegion.from_dict(missing).constraints == []
        with pytest.raises(TypeError, match="Constraint, a dict or an expression string"):
            DesignRegion.from_dict({"factors": factors, "constraints": [3]})


# ---------------------------------------------------------------------------
# Renaming factors inside a constraint
# ---------------------------------------------------------------------------


#: A factor name with a decomposed accent (e and a combining acute) and one with a full-width T: Python's parser
#: writes both, in a limit, in their NFKC forms, the composed accent and the plain T (#808).
_NORMALISED = ["Te\u0301mp", "\uff34"]


class TestNamesPythonNormalises:
    """A limit names a factor through its NFKC form, the spelling Python's parser gives it (#808)."""

    @pytest.mark.parametrize("name", _NORMALISED)
    @pytest.mark.parametrize("spelling", ["as given", "nfkc"])
    def test_a_limit_on_the_factor_holds(self, name: str, spelling: str) -> None:
        """It was refused with 'Unknown name', naming two strings that print alike."""
        typed = name if spelling == "as given" else unicodedata.normalize("NFKC", name)
        region = DesignRegion([Factor(name=name, low=0, high=10), Factor(name="Y", low=0, high=1)], [f"{typed} <= 5"])
        assert region.volume_fraction() == pytest.approx(0.5)
        assert region.feasible(np.array([[1.0, 0.0], [-1.0, 0.0]])).tolist() == [False, True]
        assert region.linear_forms() == [({name: 1.0}, None, 5.0)]  # keyed by the name as given

    def test_two_factors_that_read_as_one_name_are_refused(self) -> None:
        factors = [Factor(name="\uff34", low=0, high=10), Factor(name="T", low=0, high=1)]
        with pytest.raises(ValueError, match=r"factors 'T' and '\uff34' \(U\+FF34\) read as the same name, 'T'"):
            DesignRegion(factors, ["T <= 5"])

    def test_an_unknown_name_shows_the_code_points_of_one_that_is_not_ascii(self) -> None:
        """The refusal never names two strings that print alike without telling them apart."""
        decomposed = _NORMALISED[0]
        with pytest.raises(ValueError, match=r"factors \['Te\u0301mp' \(U\+0054 U\+0065 U\+0301 U\+006D U\+0070\)"):
            DesignRegion([Factor(name=decomposed, low=0, high=10)], ["Z <= 5"])

    @pytest.mark.parametrize("name", _NORMALISED)
    def test_the_factor_can_be_renamed_in_a_limit(self, name: str) -> None:
        assert rename_factors(f"{name} + Y <= 5", {name: "Temp"}) == "Temp + Y <= 5"
        assert rename_factors("Temp + Y <= 5", {"Temp": name}) == f"{name} + Y <= 5"

    def test_a_rename_onto_a_name_that_reads_as_another_is_refused(self) -> None:
        with pytest.raises(ValueError, match="would merge the factors"):
            rename_factors("A + T <= 5", {"A": "\uff34"})


class TestRenameFactors:
    def test_a_rename_gives_the_canonical_text(self):
        assert rename_factors(HEAT, {"T": "Temp"}) == "3 * Temp + 5 * D <= 600"

    def test_a_swap_is_done_all_at_once(self):
        assert rename_factors(HEAT, {"T": "D", "D": "T"}) == "3 * D + 5 * T <= 600"

    def test_a_cycle_of_three_is_done_all_at_once(self):
        assert rename_factors("A + 2*B + 3*C <= 6", {"A": "B", "B": "C", "C": "A"}) == "B + 2 * C + 3 * A <= 6"

    def test_function_names_are_untouched(self):
        assert rename_factors("sqrt(log) + log(log) <= 2", {"log": "L", "sqrt": "S"}) == "sqrt(L) + log(L) <= 2"

    def test_a_factor_may_be_renamed_to_a_function_name(self):
        text = rename_factors("sqrt(A) <= 2", {"A": "sqrt"})
        assert text == "sqrt(sqrt) <= 2"
        region = DesignRegion([Factor(name="sqrt", low=1, high=9)], [text])
        np.testing.assert_array_equal(region.feasible(np.array([[-1.0], [1.0]])), [True, False])

    def test_the_inverse_rename_gives_back_the_canonical_text(self):
        for expression in (HEAT, "0.5 <= A/B <= 2", "abs(A - 1e-5) + exp(-B) < 3", "-A**2 >= -4"):
            forward = {"A": "Alpha", "B": "Beta", "T": "Temp", "D": "Dose"}
            inverse = {new: old for old, new in forward.items()}
            assert rename_factors(rename_factors(expression, forward), inverse) == rename_factors(expression, {})

    def test_an_empty_rename_gives_the_canonical_text(self):
        assert rename_factors("3*T+5*D<=600", {}) == "3 * T + 5 * D <= 600"
        assert rename_factors("0.5<=A/B<=2", {}) == "0.5 <= A / B <= 2"

    def test_names_the_expression_does_not_use_are_ignored(self):
        assert rename_factors("T <= 140", {"Z": "Zeta"}) == "T <= 140"

    @pytest.mark.parametrize(
        ("expression", "names", "match"),
        [
            ("T <= 3", {"T": "1x"}, "not a valid identifier"),
            ("T <= 3", {"T": "for"}, "not a valid identifier"),
            ("T <= 3", {"T": "Temp (C)"}, "not a valid identifier"),
            ("T + D <= 3", {"T": "D"}, "merge the factors"),
            ("T == 3", {}, "only <, <=, >, >="),
            ("T = 3", {}, "not a valid expression"),
            ("T + 3", {}, "must be an inequality"),
            ("T(3) <= 1", {}, "Unsupported syntax"),
            ("__import__('os') <= 1", {}, "Unsupported syntax"),
            ("T" * 501 + " <= 1", {}, "longer than 500"),
        ],
    )
    def test_bad_input_is_refused(self, expression, names, match):
        with pytest.raises(ValueError, match=match):
            rename_factors(expression, names)

    def test_a_rename_that_makes_the_text_too_long_is_refused(self):
        expression = " + ".join(["A"] * 120) + " <= 1"
        with pytest.raises(ValueError, match="longer than 500"):
            rename_factors(expression, {"A": "Alpha"})


# ---------------------------------------------------------------------------
# Helpers: independent answers to compare the region's against
# ---------------------------------------------------------------------------


def _brute_vertices(lows, highs, coefficients, rhs) -> np.ndarray:
    """Every vertex of ``{low <= X <= high, coefficients @ X <= rhs}``: solve each choice of k boundaries."""
    k = len(lows)
    a = np.vstack([np.eye(k), -np.eye(k), np.reshape(coefficients, (-1, k))]).astype(float)
    b = np.concatenate([highs, -np.asarray(lows, dtype=float), np.ravel(rhs)]).astype(float)
    found = []
    for rows in itertools.combinations(range(len(a)), k):
        system = a[list(rows)]
        if abs(np.linalg.det(system)) < 1e-9:
            continue
        x = np.linalg.solve(system, b[list(rows)])
        if np.all(a @ x <= b + 1e-7 * (1 + np.abs(b))):
            found.append(x)
    return _distinct(np.reshape(found, (-1, k)))


def _distinct(points: np.ndarray, atol: float = 1e-7) -> np.ndarray:
    """Drop every point within ``atol`` (in each coordinate) of one kept before it."""
    kept: list[np.ndarray] = []
    for p in points:
        if not any(np.max(np.abs(p - q)) <= atol for q in kept):
            kept.append(p)
    return np.reshape(kept, (-1, points.shape[1]))


def _same_rows(got: np.ndarray, expected: np.ndarray, atol: float = 1e-7) -> bool:
    """Whether the two sets of points match one to one, within ``atol``, in any order."""
    got = np.asarray(got, dtype=float).reshape(-1, expected.shape[1])
    if len(got) != len(expected):
        return False
    if not len(got):
        return True
    gap = np.abs(got[:, None, :] - expected[None, :, :]).max(axis=2)
    return bool((gap.min(axis=1) <= atol).all() and (gap.min(axis=0) <= atol).all())


def _inside_polygon(points: np.ndarray, polygon: np.ndarray, tol: float) -> np.ndarray:
    """Whether each point lies in a convex counter-clockwise polygon (or on a segment, or at a point)."""
    if len(polygon) == 1:
        return np.linalg.norm(points - polygon[0], axis=1) <= tol
    if len(polygon) == 2:
        p, q = polygon
        t = np.clip((points - p) @ (q - p) / ((q - p) @ (q - p)), 0.0, 1.0)
        return np.linalg.norm(points - (p + t[:, None] * (q - p)), axis=1) <= tol
    edges = np.roll(polygon, -1, axis=0) - polygon
    rel = points[:, None, :] - polygon[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    lengths = np.linalg.norm(edges, axis=1)
    return np.all(cross >= -tol * lengths, axis=1)


def _is_hull_of(polygon: np.ndarray, points: np.ndarray, tol: float = 1e-6) -> bool:
    """Whether ``polygon`` is the convex hull of ``points``, with no corner that lies on an edge.

    Its corners must all be among the points, every point must lie inside it, and it must turn
    at every corner: together these pin the hull down without computing one.
    """
    if not len(points):
        return not len(polygon)
    corners_are_points = all(np.min(np.max(np.abs(points - c), axis=1)) <= tol for c in polygon)
    holds_points = _inside_polygon(points, polygon, tol).all()
    if len(polygon) < 3:
        return bool(corners_are_points and holds_points)
    before, after = polygon - np.roll(polygon, 1, axis=0), np.roll(polygon, -1, axis=0) - polygon
    turns = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    return bool(corners_are_points and holds_points and np.all(turns > 0))


@st.composite
def linear_regions(draw, max_factors: int = 4, max_limits: int = 4):
    """Draw a box of 2 to ``max_factors`` factors with integer ranges, cut by integer linear limits.

    Integer coefficients and right-hand sides put many vertices where more than k boundaries
    meet, the cases a vertex enumeration most often gets wrong.
    """
    k = draw(st.integers(2, max_factors))
    lows = draw(st.lists(st.integers(-5, 5), min_size=k, max_size=k))
    spans = draw(st.lists(st.integers(1, 6), min_size=k, max_size=k))
    highs = [lo + s for lo, s in zip(lows, spans, strict=True)]
    coefficients, rhs = [], []
    for _ in range(draw(st.integers(1, max_limits))):
        c = draw(st.lists(st.integers(-3, 3), min_size=k, max_size=k).filter(any))
        smallest = sum(ci * (lo if ci > 0 else hi) for ci, lo, hi in zip(c, lows, highs, strict=True))
        largest = sum(ci * (hi if ci > 0 else lo) for ci, lo, hi in zip(c, lows, highs, strict=True))
        coefficients.append(c)
        rhs.append(draw(st.integers(smallest - 1, largest + 1)))
    names = [f"X{j}" for j in range(k)]
    factors = [Factor(name=n, low=lo, high=hi) for n, lo, hi in zip(names, lows, highs, strict=True)]
    expressions = [
        " + ".join(f"{ci}*{n}" for ci, n in zip(c, names, strict=True)) + f" <= {r}"
        for c, r in zip(coefficients, rhs, strict=True)
    ]
    return (
        factors,
        expressions,
        np.array(lows, float),
        np.array(highs, float),
        np.array(coefficients, float),
        np.array(rhs, float),
    )


# ---------------------------------------------------------------------------
# Share kept, emptiness, implied bounds
# ---------------------------------------------------------------------------


class TestVolumeFraction:
    def test_the_heat_limit_keeps_five_eighths_of_the_box(self):
        assert DesignRegion(HEAT_FACTORS, [HEAT]).volume_fraction() == 0.625, "exact, as for every straight limit"

    def test_a_circle_keeps_a_quarter_of_pi(self):
        kept = DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 1"]).volume_fraction()
        assert kept == pytest.approx(math.pi / 4, rel=0.005)

    def test_it_is_deterministic(self):
        first = DesignRegion(HEAT_FACTORS, [HEAT]).volume_fraction()
        region = DesignRegion(HEAT_FACTORS, [HEAT])
        region.shadow("T", "D")
        assert region.volume_fraction() == first
        assert region.volume_fraction() == first  # from the cache

    def test_no_limits_keep_everything_and_conflicting_ones_nothing(self):
        assert DesignRegion(HEAT_FACTORS).volume_fraction() == 1.0
        assert DesignRegion(HEAT_FACTORS, ["T <= 110", "T >= 140"]).volume_fraction() == 0.0

    def test_another_sample_size_for_a_curved_limit(self):
        kept = DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 1"]).volume_fraction(n_samples=1000)
        assert kept == pytest.approx(math.pi / 4, abs=0.01)
        assert DesignRegion(HEAT_FACTORS, [HEAT]).volume_fraction(n_samples=1000) == 0.625, "a straight one is exact"

    def test_a_sample_size_below_one_is_refused(self):
        with pytest.raises(ValueError, match="at least 1"):
            DesignRegion(HEAT_FACTORS, [HEAT]).volume_fraction(n_samples=0)

    def test_categorical_factors_are_left_out(self):
        factors = [*HEAT_FACTORS, Factor(name="Cat", type="categorical", levels=["a", "b"])]
        assert DesignRegion(factors, [HEAT]).volume_fraction() == DesignRegion(HEAT_FACTORS, [HEAT]).volume_fraction()
        assert DesignRegion([factors[-1]]).volume_fraction() == 1.0

    def test_a_region_without_numeric_factors_holds_or_fails_as_a_whole(self):
        cat = [Factor(name="Cat", type="categorical", levels=["a", "b"])]
        assert DesignRegion(cat, ["1 <= 2"]).volume_fraction() == 1.0
        assert DesignRegion(cat, ["2 <= 1"]).volume_fraction() == 0.0
        assert DesignRegion(cat, ["2 <= 1"]).is_empty()
        assert DesignRegion(cat, ["2 <= 1"]).implied_bounds() is None
        assert DesignRegion(cat, ["1 <= 2"]).implied_bounds() == {}

    @_settings
    @given(linear_regions())
    def test_it_matches_the_hull_volume_of_the_vertices(self, case):
        factors, expressions, lows, highs, coefficients, rhs = case
        vertices = _brute_vertices(lows, highs, coefficients, rhs)
        try:
            exact = ConvexHull(vertices).volume / np.prod(highs - lows) if len(vertices) > len(lows) else 0.0
        except QhullError:  # a flat region: no volume
            exact = 0.0
        assert DesignRegion(factors, expressions).volume_fraction() == pytest.approx(exact, abs=1e-9)


#: Eight factors from -1 to +1, so a setting and its coded value agree.
UNITS = [Factor(name=n, low=-1, high=1) for n in "ABCDEFGH"]


def irwin_hall(m: int, t: float) -> float:
    """Return the chance that the sum of ``m`` uniforms on [0, 1] is at most ``t``, in exact fractions."""
    terms = (Fraction((-1) ** j * math.comb(m, j)) * (Fraction(t) - j) ** m for j in range(math.floor(t) + 1))
    return float(sum(terms, Fraction(0)) / math.factorial(m))


def hull_share(region: DesignRegion) -> float:
    """Return the fraction of the box a region of straight limits leaves, from the hull of its vertices."""
    coded = (region.vertices() - region._centre) / region._half
    return ConvexHull(coded).volume / 2 ** len(region.names)


class TestExactShare:
    """With straight limits only, the fraction of the box is exact: in closed form, or from the polytope's hull."""

    def test_a_corner_cut_off_is_exact_where_a_sample_is_not(self):
        factors = [
            Factor(name="T", low=150, high=200),
            Factor(name="P", low=1, high=3),
            Factor(name="F", low=10, high=20),
        ]
        region = DesignRegion(factors, ["T + 25*P <= 250"])
        assert region.volume_fraction() == 0.875
        assert float(np.mean(region._sample_allowed())) != 0.875, "the fixed sample is close, not exact"

    def test_a_chained_limit_is_exact(self):
        region = DesignRegion(HEAT_FACTORS, ["500 <= 3*T + 5*D <= 600"])
        assert region.volume_fraction() == pytest.approx(11 / 24, abs=1e-12)
        assert region.volume_fraction() == pytest.approx(hull_share(region), abs=1e-9), "corners rounded to 12 figures"

    def test_factors_no_limit_ties_together_multiply_their_shares(self):
        region = DesignRegion(UNITS[:4], ["A + B <= 1", "C + D <= 0"])
        assert region.volume_fraction() == 7 / 16, "7/8 of A and B, and half of C and D"
        assert DesignRegion(UNITS, ["A + B <= 1"]).volume_fraction() == 7 / 8, "factors no limit names keep it all"

    def test_one_limit_over_eight_factors_is_in_closed_form(self):
        """The sum of eight coded factors at most 2 is the sum of eight uniforms on [0, 1] at most 5."""
        region = DesignRegion(UNITS, ["A + B + C + D + E + F + G + H <= 2"])
        assert region.volume_fraction() == pytest.approx(irwin_hall(8, 5), rel=1e-12)
        assert DesignRegion(UNITS, ["2 <= A + B + C + D + E + F + G + H"]).volume_fraction() == pytest.approx(
            1 - irwin_hall(8, 5), rel=1e-12
        )
        assert DesignRegion(UNITS, ["A - B + 0.5*C - 2*D <= 0.3"]).volume_fraction() == pytest.approx(
            float(np.mean(DesignRegion(UNITS, ["A - B + 0.5*C - 2*D <= 0.3"]).feasible(_uniform(400_000, 8)))),
            abs=0.003,
        ), "signs and weights of every size"

    def test_up_to_five_factors_under_several_limits_it_is_the_hull_volume(self):
        region = DesignRegion(UNITS[:5], ["A + B + C <= 1", "C - D + E >= -1", "A - E <= 1.5"])
        assert region._exact_fraction() is not None
        assert region.volume_fraction() == pytest.approx(hull_share(region), abs=1e-9)

    def test_six_factors_under_several_limits_are_sampled(self):
        region = DesignRegion(UNITS[:6], ["A + B + C <= 1", "C - D + E >= -1", "A - F <= 1.5"])
        assert region._exact_fraction() is None, "the hull would take tenths of a second"
        assert region.volume_fraction() == pytest.approx(hull_share(region), abs=0.005)

    def test_a_curved_limit_is_sampled(self):
        assert DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 1"])._exact_fraction() is None

    @pytest.mark.parametrize(
        ("ceiling", "exact"),
        [
            # Integrated in closed form over T, with P and F held to the lengths the two limits allow.
            (3600, (500 + 95 + (810000 * math.log(10 / 9) - 79000) / 25) / 1000),
            (3990, 0.875 - (2247.5 - 897750 * math.log(400 / 399)) / 25 / 1000),
        ],
    )
    def test_beside_a_straight_limit_a_curved_one_is_integrated_over_their_shared_factor(self, ceiling, exact):
        """Both limits name ``T``, so the fraction is integrated over it, to 10 figures (#810 item 1).

        Counted over a fixed sample, it was within 1e-4 only once the straight 7/8 was exact,
        and the sliver ``T*F <= 3990`` takes 1.3e-5, which the sample missed altogether.
        """
        factors = [
            Factor(name="T", low=150, high=200),
            Factor(name="P", low=1, high=3),
            Factor(name="F", low=10, high=20),
        ]
        region = DesignRegion(factors, ["T + 25*P <= 250", f"T*F <= {ceiling}"])
        assert region._exact_fraction() is None
        assert region.volume_fraction() == pytest.approx(exact, abs=1e-9)

    def test_beside_a_straight_limit_a_curved_one_on_three_factors_is_sampled(self):
        """``T*F*P`` names three factors, so there is no factor to integrate over: the points count what it takes.

        They count it from the heat limit's exact 7/8, so the fraction is within 1e-3 of the
        integral in closed form over ``T`` and ``P``.
        """
        factors = [
            Factor(name="T", low=150, high=200),
            Factor(name="P", low=1, high=3),
            Factor(name="F", low=10, high=20),
        ]
        region = DesignRegion(factors, ["T + 25*P <= 250", "T*F*P <= 6000"])
        exact = integrate.dblquad(
            lambda p, t: max(0.0, min(20.0, 6000 / (t * p)) - 10.0), 150, 200, 1.0, lambda t: min(3.0, (250 - t) / 25)
        )[0]
        assert region._integrated_fraction() is None
        assert region.volume_fraction() == pytest.approx(exact / 1000, abs=1e-3)

    @pytest.mark.parametrize(
        ("ceiling", "fraction"),
        [
            pytest.param(27000, 1.0, id="T*D*P <= 27000 takes nothing"),
            pytest.param(12000, math.log(9 / 4) - 1 / 4, id="T*D*P <= 12000 leaves D*P up to 80"),
            pytest.param(6000, math.log(2) / 2 - 1 / 4, id="T*D*P <= 6000 leaves D*P up to 40"),
        ],
    )
    def test_a_straight_part_too_thin_for_the_sample_gets_points_of_its_own(self, ceiling, fraction):
        """T within 0.0001 of its top is 2e-6 of the box, and no point of the box's sample lies in it (#810 item 2).

        The curved limit names three factors, so the fraction is not integrated (see the
        ``TestCurvedShareByQuadrature`` cases). Points uniform on that slab count what the
        curved limit takes from it. Counted over the box's points, every fraction here read 0.
        """
        factors = [*HEAT_FACTORS, Factor(name="P", low=1, high=3)]
        region = DesignRegion(factors, ["T >= 149.9999", f"T * D * P <= {ceiling}"])
        assert region._integrated_fraction() is None
        assert not region._sample_allowed().any()
        straight = region._straight_fraction()
        assert straight == pytest.approx(2e-6, rel=1e-6)
        assert region.volume_fraction() / straight == pytest.approx(fraction, abs=2e-3)

    def test_a_thin_part_the_sampler_cannot_cover_keeps_the_share_of_all_the_points(self):
        """The sampler stops at five factors: with six, it stays the fraction of the box's points.

        ``A*B*C`` names three factors, so the fraction is not integrated either; beside ``A*C``,
        it is (see ``TestCurvedShareByQuadrature``).
        """
        factors = [Factor(name=name, low=-1, high=1) for name in "ABCDEF"]
        region = DesignRegion(factors, ["A + B <= 0.0001", "A + B >= -0.0001", "A*B*C <= 0"])
        assert region._straight_fraction() == pytest.approx(1e-4, rel=1e-4), "the band |A + B| <= 0.0001"
        assert region.volume_fraction() == 0.0

    def test_a_region_with_no_volume_keeps_nothing(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 120", "T >= 120"]).volume_fraction() == 0.0, "a flat slab"
        assert DesignRegion(UNITS[:3], ["A + B <= -1.5", "A - B >= 1.5"]).volume_fraction() == 0.0, "nothing left"
        assert DesignRegion(UNITS[:3], ["A + B + C <= 3", "A + B <= -2"]).volume_fraction() == 0.0, "a corner only"

    def test_the_share_is_had_fast_in_eight_factors(self):
        start = time.perf_counter()
        DesignRegion(UNITS, ["A + B + C + D + E + F + G + H <= 2"]).volume_fraction()
        DesignRegion(UNITS, ["A + B <= 1", "C + D + E <= 0", "C - E <= 1", "F - G + H <= 0.5"]).volume_fraction()
        assert time.perf_counter() - start < 2.0


def _uniform(n: int, k: int) -> np.ndarray:
    """Return ``n`` settings drawn uniformly from the coded box ``[-1, 1]^k``, with a fixed seed."""
    return np.random.default_rng(7).uniform(-1, 1, (n, k))


class TestBoxShare:
    def test_rows_no_point_meets_and_rows_naming_no_factor(self):
        assert box_fraction(np.zeros((1, 2)), np.array([-1.0])) == 0.0
        assert box_fraction(np.zeros((1, 2)), np.array([0.5])) == 1.0, "0 <= 0.5 holds everywhere"
        assert box_fraction(np.zeros((0, 2)), np.zeros(0)) == 1.0

    def test_a_half_space_that_misses_the_box_or_holds_all_of_it(self):
        row = np.array([[1.0, 0.0]])
        assert box_fraction(row, np.array([-2.0])) == 0.0
        assert box_fraction(row, np.array([2.0])) == 1.0
        assert box_fraction(row, np.array([0.0])) == 0.5

    def test_a_band_between_parallel_rows_and_one_with_no_width(self):
        row = np.array([[1.0, 0.0], [-1.0, 0.0]])
        assert box_fraction(row, np.array([0.5, 0.5])) == 0.5, "-0.5 <= x <= 0.5"
        assert box_fraction(row, np.array([0.5, -0.5])) == 0.0, "0.5 <= x <= 0.5 has no width"
        assert box_fraction(row[:1].repeat(2, axis=0), np.array([0.5, 0.0])) == 0.5, "the lower of two upper bounds"

    @pytest.mark.parametrize(
        ("name", "failure"),
        [("box_vertices", ValueError("too many vertices")), ("ConvexHull", QhullError("a precision failure"))],
    )
    def test_a_polytope_whose_volume_cannot_be_had_leaves_the_share_to_the_sample(self, monkeypatch, name, failure):
        def fail(*_args: object) -> None:
            raise failure

        monkeypatch.setattr(geometry, name, fail)
        # Two rows that share the middle factor: the fraction would come from the polytope's volume.
        a = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]) / np.sqrt(2)
        assert box_fraction(a, np.array([0.5, 0.5])) is None


class TestUniformPointsInside:
    """Points uniform on a polytope, read off a fixed sequence (#810 item 2)."""

    def test_the_share_of_the_points_is_the_share_of_the_volume(self):
        cube = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
        points = uniform_points_inside(cube, 2**14)
        assert points is not None
        assert points.shape == (2**14, 3)
        assert np.mean(points[:, 0] > 0.5) == pytest.approx(0.25, abs=1e-3), "a quarter of the cube"
        assert np.mean(points.sum(axis=1) > 2) == pytest.approx(1 / 48, abs=1e-3), "the corner beyond A + B + C = 2"

    def test_the_points_centre_on_the_centroid_of_the_area_not_of_the_vertices(self):
        """Four of the five vertices sit at one end, so their mean is not the centroid of the area."""
        kite = np.array([[0.0, 0.0], [4.0, -1.0], [4.0, 1.0], [4.1, -0.5], [4.1, 0.5]])
        points = uniform_points_inside(kite, 2**14)
        assert points is not None
        area = ConvexHull(kite)
        assert area.volume == pytest.approx(4.15)
        assert points.mean(axis=0) == pytest.approx([2.717, 0.0], abs=2e-3)

    def test_every_point_lies_in_the_hull_and_the_points_are_the_same_each_time(self):
        pentagon = np.array([[math.cos(t), math.sin(t)] for t in np.linspace(0, 2 * math.pi, 5, endpoint=False)])
        points = uniform_points_inside(pentagon, 1000)
        assert points is not None
        hull = ConvexHull(pentagon)
        assert np.all(points @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-12)
        np.testing.assert_array_equal(points, uniform_points_inside(pentagon, 1000))

    def test_one_factor_is_cut_into_equal_cells(self):
        points = uniform_points_inside(np.array([[-0.5], [0.25]]), 4)
        assert points is not None
        assert sorted(points.ravel()) == pytest.approx([-0.40625, -0.21875, -0.03125, 0.15625])

    @pytest.mark.parametrize(
        "vertices",
        [
            pytest.param(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), id="on a line"),
            pytest.param(np.array([[0.0, 0.0], [1.0, 1.0]]), id="too few vertices"),
            pytest.param(np.array(list(itertools.product([-1.0, 1.0], repeat=6))), id="six factors"),
        ],
    )
    def test_no_points_for_a_flat_hull_or_more_than_five_factors(self, vertices):
        assert uniform_points_inside(vertices, 8) is None

    def test_a_precision_failure_of_the_hull_gives_no_points(self, monkeypatch):
        def fail(*_args: object) -> None:
            raise QhullError("a precision failure")

        monkeypatch.setattr(geometry, "ConvexHull", fail)
        assert uniform_points_inside(np.eye(3), 8) is None
        assert uniform_points_inside(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), 8) is None


class TestCurvedShareByQuadrature:
    """A curved limit's fraction is integrated over a factor every limit of its group names, the hub (#810 item 1).

    Each case has its fraction in closed form, and a fixed sample of 16384 points was within
    about 0.005 of it.
    """

    @staticmethod
    def _square(low: float = -1.0, names: str = "AB") -> list[Factor]:
        return [Factor(name=name, low=low, high=1) for name in names]

    def test_the_guides_heat_load_limit(self):
        """``T*F <= 3600`` leaves (100 + 3600 ln(10/9)) / 500: the sample read 0.958374 for its 0.958596."""
        factors = [
            Factor(name="T", low=150, high=200),
            Factor(name="P", low=1, high=3),
            Factor(name="F", low=10, high=20),
        ]
        exact = (100 + 3600 * math.log(10 / 9)) / 500
        assert DesignRegion(factors, ["T*F <= 3600"]).volume_fraction() == pytest.approx(exact, abs=1e-9)

    @pytest.mark.parametrize(
        ("limits", "exact"),
        [
            pytest.param(["A**2 + B**2 <= 1"], math.pi / 4, id="a circle, two crossings a line"),
            pytest.param(["A**2 + B**2 <= 1", "A**2 + B**2 >= 0.25"], 0.75 * math.pi / 4, id="a ring, four"),
            pytest.param(["A**2 <= 0.25"], 0.5, id="one factor"),
            pytest.param(["A**2 <= 0.25", "A*B <= 0"], 0.25, id="the hub limited on its own"),
            pytest.param(["2 <= 1", "A*B <= 0"], 0.0, id="a limit no point meets"),
            pytest.param(["A**2 <= -1", "A*B <= 0"], 0.0, id="the hub left no value"),
        ],
    )
    def test_shares_in_closed_form(self, limits, exact):
        region = DesignRegion(self._square(), limits)
        assert region._integrated_fraction() is not None
        assert region.volume_fraction() == pytest.approx(exact, abs=1e-9)

    def test_groups_of_factors_the_limits_do_not_tie_multiply(self):
        """``A*B`` and ``C*D`` each leave 1/4 + ln(4)/4 of their own square."""
        region = DesignRegion(self._square(0.0, "ABCD"), ["A*B <= 0.25", "C*D <= 0.25"])
        assert region.volume_fraction() == pytest.approx((0.25 + math.log(4) / 4) ** 2, abs=1e-9)

    @pytest.mark.parametrize(
        ("ceiling", "exact"),
        [
            pytest.param(9000, 1.0, id="T*D <= 9000 takes nothing"),
            pytest.param(6000, (6000 * math.log(150 / 149.9999) - 20 * 1e-4) / 40e-4, id="T*D <= 6000"),
            pytest.param(4000, (4000 * math.log(150 / 149.9999) - 20 * 1e-4) / 40e-4, id="T*D <= 4000"),
        ],
    )
    def test_a_slab_too_thin_for_any_point_is_integrated_across(self, ceiling, exact):
        """``T`` within 0.0001 of its top: the slab is an interval of the hub, and the curved limit is read in it."""
        region = DesignRegion(HEAT_FACTORS, ["T >= 149.9999", f"T * D <= {ceiling}"])
        assert not region._sample_allowed().any()
        assert region.volume_fraction() / region._straight_fraction() == pytest.approx(exact, rel=1e-8)

    def test_a_band_narrower_than_the_grid_is_read_exactly(self):
        """``|A + B| <= e`` is a straight interval of B at each A, kinked where it meets the edge of the box.

        Both are had exactly, and ``A*C <= 0`` halves the rest: e/2 - e**2/8, with e = 1e-4.
        A grid across B (and the box's sample) would miss a band this narrow.
        """
        factors = self._square(names="ABCDEF")
        region = DesignRegion(factors, ["A + B <= 0.0001", "A + B >= -0.0001", "A*C <= 0"])
        assert region.volume_fraction() == pytest.approx(0.5e-4 - 1e-8 / 8, rel=1e-9)

    def test_a_curved_limit_on_three_factors_is_sampled(self):
        region = DesignRegion(self._square(names="ABC"), ["A*B*C <= 0"])
        assert region._integrated_fraction() is None
        assert region.volume_fraction() == pytest.approx(0.5, abs=0.005)

    def test_a_chain_of_limits_with_no_factor_in_common_is_sampled(self):
        """A and B, B and C, C and D: no factor is in every pair. Each sign fixes the next, so 1/8 is left."""
        region = DesignRegion(self._square(names="ABCD"), ["A*B <= 0", "B*C <= 0", "C*D <= 0"])
        assert region._integrated_fraction() is None
        assert region.volume_fraction() == pytest.approx(0.125, abs=0.005)

    def test_after_the_last_halving_the_panels_are_taken_as_they_are(self, monkeypatch):
        """With three halvings allowed, the panel around the kink of ``|x - 0.3|`` is 1/32 wide, and close enough."""
        monkeypatch.setattr(quadrature, "_MOST_HALVINGS", 3)
        assert _integral(lambda x: np.abs(x - 0.3), [(-1.0, 1.0)]) == pytest.approx((1.3**2 + 0.7**2) / 2, abs=1e-4)

    def test_an_integrand_that_bends_everywhere_stops_at_the_most_panels(self):
        """``|sin(500 pi x)|`` has 1000 kinks: past 512 open panels they all settle, near its 4/pi."""
        assert _integral(lambda x: np.abs(np.sin(500 * np.pi * x)), [(-1.0, 1.0)]) == pytest.approx(4 / np.pi, abs=0.01)

    def test_a_limit_counts_the_factors_it_is_evaluated_on(self):
        """The factors a curved limit names are found by moving each one: ``0*P`` names none."""
        factors = [
            Factor(name="T", low=150, high=200),
            Factor(name="P", low=1, high=3),
            Factor(name="F", low=10, high=20),
        ]
        region = DesignRegion(factors, ["T*F + 0*P <= 3600"])
        probe = region._unit_sample(2**8)
        assert [columns_named(g, probe).tolist() for g in region._linear().nonlinear] == [[0, 2]]

    def test_a_curved_limit_that_names_no_factor_is_not_integrated(self):
        no_factor = (lambda x: np.zeros(len(x)), np.array([], dtype=int))
        assert curved_fraction(np.zeros((0, 2)), np.zeros(0), [no_factor]) is None


class TestIsEmpty:
    def test_conflicting_linear_limits_are_empty(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 110", "T >= 140"]).is_empty()
        assert not DesignRegion(HEAT_FACTORS, [HEAT]).is_empty()
        assert not DesignRegion(HEAT_FACTORS).is_empty()

    def test_conflicting_curved_limits_are_empty(self):
        assert DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 0.01", "A >= 0.5"]).is_empty()
        assert DesignRegion(UNIT_SQUARE, ["A**2 + B**2 >= 3"]).is_empty()
        assert not DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 0.01"]).is_empty()

    def test_a_thin_region_left_by_linear_limits_is_found_for_a_curved_one(self):
        """The box sample misses a sliver 0.002 wide; the points spread inside the linear polytope do not."""
        region = DesignRegion(UNIT_SQUARE, ["A + B <= 0.001", "A + B >= -0.001", "A*B <= 0"])
        assert not region.is_empty()

    def test_a_flat_region_is_not_empty(self):
        assert not DesignRegion(HEAT_FACTORS, ["T <= 100"]).is_empty()

    def test_a_limit_comparing_numbers_only(self):
        assert DesignRegion(HEAT_FACTORS, ["2 <= 1"]).is_empty()
        assert not DesignRegion(HEAT_FACTORS, ["1 <= 2"]).is_empty()


class TestImpliedBounds:
    def test_a_limit_tightens_both_factors(self):
        bounds = DesignRegion(TPF[:2], ["T + 25*P <= 215"]).implied_bounds()
        assert bounds == {"T": (150.0, 190.0), "P": (1.0, 2.6)}

    def test_the_heat_limit_tightens_nothing(self):
        assert DesignRegion(HEAT_FACTORS, [HEAT]).implied_bounds() == {"T": (100.0, 150.0), "D": (20.0, 60.0)}

    def test_conflicting_limits_have_no_bounds(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 110", "T >= 140"]).implied_bounds() is None

    def test_curved_limits_are_left_out(self):
        bounds = DesignRegion(UNIT_SQUARE, ["A <= 0.5", "A**2 + B**2 <= 0.25"]).implied_bounds()
        assert bounds == {"A": (-1.0, 0.5), "B": (-1.0, 1.0)}

    def test_linear_programs_agree_with_the_vertices(self, monkeypatch):
        expected = DesignRegion(TPF, ["T + 25*P <= 215", "F >= T/10"]).implied_bounds()
        monkeypatch.setattr(geometry, "MAX_VERTICES", 2)  # too few for any box: the linear programs take over
        region = DesignRegion(TPF, ["T + 25*P <= 215", "F >= T/10"])
        assert region.implied_bounds() == {name: pytest.approx(bounds) for name, bounds in expected.items()}
        assert DesignRegion(TPF, ["T <= 160", "T >= 170"]).implied_bounds() is None
        assert DesignRegion(TPF, ["T <= 160", "T >= 170"]).is_empty()
        assert not region.is_empty()

    @_settings
    @given(linear_regions())
    def test_they_equal_the_extremes_of_the_vertices(self, case):
        factors, expressions, lows, highs, coefficients, rhs = case
        vertices = _brute_vertices(lows, highs, coefficients, rhs)
        bounds = DesignRegion(factors, expressions).implied_bounds()
        if not len(vertices):
            assert bounds is None
            return
        assert bounds is not None
        got = np.array(list(bounds.values()))
        np.testing.assert_allclose(got[:, 0], vertices.min(axis=0), atol=1e-7)
        np.testing.assert_allclose(got[:, 1], vertices.max(axis=0), atol=1e-7)


class TestCentroid:
    def test_the_heat_region(self):
        """The region is a 50 x 10 rectangle (centroid (125, 25)) plus a triangle of area 750 (centroid (116.7, 40))."""
        middle = DesignRegion(HEAT_FACTORS, [HEAT]).centroid()
        assert middle == pytest.approx({"T": 120.0, "D": 34.0}, abs=0.05)

    def test_without_limits_it_is_the_centre_of_the_box(self):
        assert DesignRegion(HEAT_FACTORS).centroid() == {"T": 125.0, "D": 40.0}

    def test_a_ring_gives_an_allowed_point_near_its_centre(self):
        region = DesignRegion(UNIT_SQUARE, ["A**2 + B**2 >= 0.5"])
        middle = region.centroid()
        assert middle is not None
        point = np.array([[middle["A"], middle["B"]]])
        assert region.feasible(point)[0]
        assert np.hypot(*point[0]) == pytest.approx(math.sqrt(0.5), abs=0.01)

    def test_a_sliver_too_thin_for_the_box_sample(self):
        region = DesignRegion(UNIT_SQUARE, ["A + B <= 0.001", "A + B >= -0.001", "A*B <= 0"])
        middle = region.centroid()
        assert middle is not None
        assert region.feasible(np.array([[middle["A"], middle["B"]]]))[0]

    def test_an_empty_region_has_none(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 110", "T >= 140"]).centroid() is None


# ---------------------------------------------------------------------------
# Redundant limits
# ---------------------------------------------------------------------------


class TestRedundantConstraints:
    def test_a_duplicate_limit_is_redundant(self):
        assert DesignRegion(HEAT_FACTORS, [HEAT, HEAT]).redundant_constraints() == [0, 1]

    def test_a_looser_limit_is_redundant(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 140", "T <= 130", HEAT]).redundant_constraints() == [0]

    def test_a_limit_outside_the_box_is_redundant(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 160", HEAT]).redundant_constraints() == [0]

    def test_two_nearly_parallel_limits_are_both_needed(self):
        """#973: they cross at B = 0.25, and each holds the region on one side of it."""
        factors = [Factor(name=name, low=0, high=1) for name in "AB"]
        cuts = ["A + B <= 0.5", "A + 1.0000001*B <= 0.500000025"]
        assert DesignRegion(factors, cuts).redundant_constraints() == []

    def test_no_limits_and_needed_limits(self):
        assert DesignRegion(HEAT_FACTORS).redundant_constraints() == []
        assert DesignRegion(HEAT_FACTORS, [HEAT, "T >= 110"]).redundant_constraints() == []

    def test_a_chain_counts_as_one_limit(self):
        """A chain is redundant only when neither of its comparisons removes anything."""
        assert DesignRegion(HEAT_FACTORS, ["110 <= T <= 140", "T <= 130"]).redundant_constraints() == []
        assert DesignRegion(HEAT_FACTORS, ["100 <= T <= 140", "T <= 130"]).redundant_constraints() == [0]

    def test_every_limit_of_an_empty_region_but_the_one_emptying_it(self):
        region = DesignRegion(HEAT_FACTORS, ["T <= 140", "T + D >= 300"])
        assert region.redundant_constraints() == [0]

    def test_curved_limits(self):
        assert DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 4"]).redundant_constraints() == [0]
        assert DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 1"]).redundant_constraints() == []
        region = DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 0.5", "A**2 + B**2 <= 0.6"])
        assert region.redundant_constraints() == [1]

    def test_a_linear_limit_made_redundant_by_a_curved_one(self):
        """The linear program cannot see the circle; the sampled check can."""
        region = DesignRegion(UNIT_SQUARE, ["A <= 0.9", "A**2 + B**2 <= 0.5"])
        assert region.redundant_constraints() == [0]
        assert DesignRegion(UNIT_SQUARE, ["A <= 0.5", "A**2 + B**2 <= 0.5"]).redundant_constraints() == []

    def test_a_limit_comparing_numbers_only(self):
        assert DesignRegion(HEAT_FACTORS, ["1 <= 2", HEAT]).redundant_constraints() == [0]
        assert DesignRegion(HEAT_FACTORS, ["2 <= 1", HEAT]).redundant_constraints() == [1]

    def test_a_region_without_numeric_factors(self):
        cat = [Factor(name="Cat", type="categorical", levels=["a", "b"])]
        assert DesignRegion(cat, ["2 <= 1", "1 <= 2"]).redundant_constraints() == [1]
        assert DesignRegion(cat, ["2 <= 1", "3 <= 1"]).redundant_constraints() == [0, 1]


class TestCurvedConstraints:
    def test_straight_limits_are_not_curved_whatever_their_form(self):
        straight = [HEAT, "600 >= 3*T + 5*D", "T <= 2*D", "400 <= 3*T + 5*D <= 600", "T/2 + D <= 90", "1 <= 2"]
        assert DesignRegion(HEAT_FACTORS, straight).curved_constraints() == []

    def test_a_chain_of_two_straight_comparisons_is_straight_though_it_has_no_one_affine_form(self):
        region = DesignRegion(HEAT_FACTORS, ["D <= T <= 140"])
        assert region.linear_forms() == [None]
        assert region.curved_constraints() == []

    def test_curved_limits_by_index(self):
        limits = ["T * D <= 7000", HEAT, "sqrt(T) + D <= 50", "D <= T**2 / 300 <= 60"]
        assert DesignRegion(HEAT_FACTORS, limits).curved_constraints() == [0, 2, 3]

    def test_a_function_that_is_affine_over_the_box_is_straight(self):
        """``abs(T)`` is ``T`` over a box where ``T`` is positive, as the design engines see it."""
        assert DesignRegion(HEAT_FACTORS, ["abs(T) + D <= 180"]).curved_constraints() == []
        assert DesignRegion(UNIT_SQUARE, ["abs(A) + B <= 1"]).curved_constraints() == [0]


# ---------------------------------------------------------------------------
# Affine forms of the limits
# ---------------------------------------------------------------------------


class TestLinearForms:
    @pytest.mark.parametrize(
        ("expression", "form"),
        [
            (HEAT, ({"T": 3.0, "D": 5.0}, None, 600.0)),
            ("600 >= 3*T + 5*D", ({"T": 3.0, "D": 5.0}, None, 600.0)),
            ("3*T + 5*D < 600", ({"T": 3.0, "D": 5.0}, None, 600.0)),
            ("400 <= 3*T + 5*D <= 600", ({"T": 3.0, "D": 5.0}, 400.0, 600.0)),
            ("600 >= 3*T + 5*D >= 400", ({"T": 3.0, "D": 5.0}, 400.0, 600.0)),
            ("3*T >= 600 - 5*D", ({"T": 3.0, "D": 5.0}, 600.0, None)),
            ("T <= 2*D", ({"T": 1.0, "D": -2.0}, None, 0.0)),
            ("T >= 2*D", ({"T": 1.0, "D": -2.0}, 0.0, None)),
            ("T - T + D <= 50", ({"D": 1.0}, None, 50.0)),
            ("0.1*T + 0.2*D <= 0.3*100", ({"T": 0.1, "D": 0.2}, None, 30.0)),
            ("(T + D)/3 <= 250/3", ({"T": 0.333333333333, "D": 0.333333333333}, None, 83.3333333333)),
            ("T <= 140 <= 200", ({"T": 1.0}, None, 140.0)),
            ("T <= 140 >= T", ({"T": 1.0}, None, 140.0)),
            ("abs(T) <= 140", ({"T": 1.0}, None, 140.0)),  # affine over the box, where T > 0
            # Parts without factors: abs exactly, a fractional or large power in floating point
            ("abs(-3)*T + 5*D <= 600", ({"T": 3.0, "D": 5.0}, None, 600.0)),
            ("T + 2**0.5*D <= 300", ({"T": 1.0, "D": 1.41421356237}, None, 300.0)),
            ("T <= 2**70 / 2**63", ({"T": 1.0}, None, 128.0)),
            ("T <= 10**100 / 10**98", ({"T": 1.0}, None, 100.0)),
            ("T + 0**0*D <= 300", ({"T": 1.0, "D": 1.0}, None, 300.0)),
        ],
    )
    def test_affine_limits(self, expression, form):
        assert DesignRegion(HEAT_FACTORS, [expression]).linear_forms() == [form]

    @pytest.mark.parametrize(
        ("ranges", "expression", "form"),
        [
            ({"T": (100, 150), "D": (20, 60)}, "T**2 - (T - 1)**2 <= 250", ({"T": 2.0}, None, 251.0)),
            ({"T": (100, 150), "D": (20, 60)}, "T**1 + D <= 190", ({"T": 1.0, "D": 1.0}, None, 190.0)),
            ({"T": (100, 150), "D": (1, 1 + 1e-12)}, "T*D <= 140", ({"T": 1.0}, None, 140.0)),
            ({"T": (100, 150), "D": (1, 1 + 1e-12)}, "T/(D + 1) <= 70", ({"T": 0.5}, None, 70.0)),
            # A number a double cannot hold, or cannot compute at all, on the way to one it can
            ({"T": (100, 150), "D": (20, 60)}, "T + 1/exp(1000) <= 140", ({"T": 1.0}, None, 140.0)),
            ({"T": (100, 150), "D": (20, 60)}, "T + 1/10**400 <= 140", ({"T": 1.0}, None, 140.0)),
            ({"T": (100, 150), "D": (20, 60)}, "T + 1/(0**-1) <= 140", ({"T": 1.0}, None, 140.0)),
        ],
    )
    def test_a_limit_affine_over_the_box_only_is_read_off_a_fit(self, ranges, expression, form):
        """A product, quotient or power of factors, and a number past a double's range, are not read off the text."""
        factors = [Factor(name=n, low=lo, high=hi) for n, (lo, hi) in ranges.items()]
        assert DesignRegion(factors, [expression]).linear_forms() == [form]

    @pytest.mark.parametrize(
        "expression",
        [
            "T*D <= 6000",
            "T <= D <= 2",
            "T <= 140 <= 100",
            "1 <= 2",
            "2 <= 1",
            "abs(T - 125) <= 10",
            "1.7e308*(2*abs(abs(2*(T - 125)/25) - 1) - 1) <= 0",  # a zigzag whose fit overflows
        ],
    )
    def test_limits_without_one_affine_form(self, expression):
        assert DesignRegion(HEAT_FACTORS, [expression]).linear_forms() == [None]

    @pytest.mark.parametrize("factors", [[Factor(name="Cat", type="categorical", levels=["x", "y"])], []])
    def test_a_region_without_numeric_factors_has_no_forms(self, factors):
        """A limit there compares numbers only; reading it used to fail on reshaping an empty set of probe points."""
        assert DesignRegion(factors, ["1 <= 2", "2 <= 1"]).linear_forms() == [None, None]

    def test_one_entry_per_limit_in_order(self):
        forms = DesignRegion(HEAT_FACTORS, [HEAT, "T*D <= 6000", "D >= 25"]).linear_forms()
        assert forms == [({"T": 3.0, "D": 5.0}, None, 600.0), None, ({"D": 1.0}, 25.0, None)]

    def test_numbers_carry_no_floating_point_residue(self):
        factors = [Factor(name="T", low=0.1, high=0.7), Factor(name="D", low=1e-3, high=3e-3)]
        (coefficients, low, high), *_ = DesignRegion(factors, ["0.1*T + 0.7*D - 0.3 <= 0.2 - 0.1"]).linear_forms()
        assert coefficients == {"T": 0.1, "D": 0.7}
        assert low is None
        assert high == 0.4

    @pytest.mark.parametrize(
        ("ranges", "expression", "form"),
        [
            ({"TK": (298, 348), "P": (1, 3)}, "TK + 0.01*P <= 340", ({"TK": 1.0, "P": 0.01}, None, 340.0)),
            ({"Pa": (1e5, 2e5), "T": (20, 40)}, "Pa + 0.7*T <= 180000", ({"Pa": 1.0, "T": 0.7}, None, 180000.0)),
            ({"A": (5, 9), "B": (1, 3)}, "20*A - 0.01*B <= 140", ({"A": 20.0, "B": -0.01}, None, 140.0)),
            (
                {"t": (1.7e9, 1.7e9 + 3600), "F": (0, 10)},
                "t + 100*F <= 1700003000",
                ({"t": 1.0, "F": 100.0}, None, 1.700003e9),
            ),
            ({"T": (100, 150), "D": (20, 60)}, "T <= 3e10", ({"T": 1.0}, None, 3e10)),  # was None: snapped against 3e10
            ({"T": (100, 150), "D": (20, 60)}, "sqrt(4)*T - 2**-1*D <= 10**2*3", ({"T": 2.0, "D": -0.5}, None, 300.0)),
            # 2**0.5 is computed in floating point, then taken as its shortest decimal; a fit gives P 0.00999999999999
            (
                {"TK": (298, 348), "P": (1, 3)},
                "TK + 0.01*P <= 240 * 2**0.5",
                ({"TK": 1.0, "P": 0.01}, None, 339.41125497),
            ),
            (
                {"Pa": (1e5, 2e5), "T": (20, 40)},
                "Pa + 2**0.5*T <= 180000",
                ({"Pa": 1.0, "T": 1.41421356237}, None, 180000.0),
            ),
        ],
    )
    def test_the_coefficients_are_the_ones_written(self, ranges, expression, form):
        """A coded fit loses the digits of a term whose effect over the box is small next to the constant."""
        factors = [Factor(name=n, low=lo, high=hi) for n, (lo, hi) in ranges.items()]
        assert DesignRegion(factors, [expression]).linear_forms() == [form]

    @pytest.mark.parametrize(
        ("expression", "bound"),
        [
            ("T + (((((0.5)**64)**64)**64)**64)**64 <= 140", 140.0),  # 2**-1073741824, a billion bits exactly
            ("T + ((1.0000001)**64)**64 <= 140", 138.999590316),  # 98304 bits exactly; in floating point now
            ("T + ((((1.0000001)**64)**64)**64)**64 <= 140", 134.646655445),
        ],
    )
    def test_nested_powers_of_numbers_stay_small(self, expression, bound):
        """Nested powers multiply the size of an exact number: the first took 9 s and 1 GB, the last over 150 s."""
        tracemalloc.start()
        try:
            forms = DesignRegion(HEAT_FACTORS, [expression]).linear_forms()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert forms == [({"T": 1.0}, None, bound)]
        assert peak < 16 * 2**20

    def test_round_coefficients_over_ordinary_ranges_come_back_as_written(self):
        """One limit in twelve used to come back with residue such as 0.00999999999999."""
        nice = [0.01, 0.02, 0.05, 0.1, 0.3, 0.7, 1, 2, 3, 7, 25, 100]
        ranges = [(100, 150), (20, 60), (1, 3), (298, 348), (0.5, 2.5), (60, 600), (5, 9), (1000, 3000)]
        rng = np.random.default_rng(1)
        for _ in range(150):
            (l1, h1), (l2, h2) = (ranges[i] for i in rng.choice(len(ranges), 2, replace=False))
            c1, c2 = (float(nice[i]) for i in rng.integers(len(nice), size=2))
            rhs = float(f"{c1 * (l1 + h1) / 2 - c2 * (l2 + h2) / 2:.3g}")
            factors = [Factor(name="A", low=l1, high=h1), Factor(name="B", low=l2, high=h2)]
            expression = f"{c1}*A - {c2}*B <= {rhs}"
            assert DesignRegion(factors, [expression]).linear_forms() == [({"A": c1, "B": -c2}, None, rhs)], expression

    @pytest.mark.parametrize(
        ("ranges", "expression", "form"),
        [
            # A's effect over its range is 1e-10 of B's: it is dropped, held at its center, not at zero (bound 6)
            ({"A": (1, 1 + 1e-9), "B": (0, 10)}, "A + B <= 6", ({"B": 1.0}, None, 4.9999999995)),
            (
                {"t1": (1.7e9, 1.7e9 + 3600), "t2": (1.7e9, 1.7e9 + 3600)},
                "t1 - t2 <= 1",
                ({"t1": 1.0, "t2": -1.0}, None, 1.0),
            ),
            (
                {"A": (1e6 - 5, 1e6 + 5), "C": (1e6 - 5e-4, 1e6 + 5e-4)},
                "-1 <= 1000*A - 1000*C <= 0",
                ({"A": 1000.0, "C": -1000.0}, -1.0, 0.0),
            ),
        ],
    )
    def test_a_bound_read_off_the_expression_is_kept(self, ranges, expression, form):
        """The last two bounds were snapped to zero as a fit's residue would be; the chain became an equality."""
        factors = [Factor(name=n, low=lo, high=hi) for n, (lo, hi) in ranges.items()]
        region = DesignRegion(factors, [expression])
        assert region.linear_forms() == [form]
        if len(form[0]) == 1:  # the dropped factor's bound agrees with the region's own
            assert region.implied_bounds()["B"] == (0.0, form[2])  # type: ignore[index]

    def test_each_form_agrees_with_the_region(self):
        """A setting meets a form's bounds where the region holds it, but for a sliver along the boundary.

        Random straight limits over factors whose ranges are narrow or wide next to their values,
        with coefficients from 1e-6 to 1e3. A term held at zero rather than at its factor's center
        once made the form and the region disagree on up to 10% of the box.
        """
        rng = np.random.default_rng(5)
        checked = 0
        for _ in range(120):
            k = int(rng.integers(2, 4))
            centres = rng.choice([0.0, 1.0, 40.0, 300.0, 1e5, 1.7e9], size=k)
            halves = np.maximum(np.abs(centres), 1.0) * rng.choice([1e-9, 1e-6, 1e-3, 0.2, 1.0], size=k)
            names = [f"X{j}" for j in range(k)]
            factors = [Factor(name=n, low=c - h, high=c + h) for n, c, h in zip(names, centres, halves, strict=True)]
            sizes, signs = rng.choice([1e-6, 0.01, 1.0, 7.0, 1e3], size=k), rng.choice([-1, 1], size=k)
            coefficients = [float(c) for c in sizes * signs]
            inside = centres + rng.uniform(-0.5, 0.5, size=k) * halves
            rhs = float(f"{sum(c * x for c, x in zip(coefficients, inside, strict=True)):.12g}")
            expression = " + ".join(f"({c!r})*{n}" for c, n in zip(coefficients, names, strict=True)) + f" <= {rhs!r}"
            region = DesignRegion(factors, [expression])
            form = region.linear_forms()[0]
            # Skip a limit the affine test cannot tell from a curved one in double precision. (One that changes by
            # less than 1e-5 over the box was skipped as well, while feasible() judged it in its own units, #807.)
            if form is None:
                continue
            checked += 1
            coded = rng.uniform(-1, 1, size=(4000, k))
            actual = region._centre + coded * region._half
            lhs = actual @ np.array([form[0].get(n, 0.0) for n in names])
            assert form[1] is None
            agree = (lhs <= form[2]) == region.feasible(coded)
            assert agree.mean() >= 0.999, expression
        assert checked >= 60

    @pytest.mark.parametrize(
        ("ranges", "expression", "form"),
        [
            ({"A": (0, 1)}, "2 <= 3 <= A * 1e-300", ({"A": 1e-300}, 3.0, None)),  # the coefficient came back NaN
            ({"A": (0, 1), "B": (0, 1)}, "1e-300*A + 1e-300*B <= 2e-300", ({"A": 1e-300, "B": 1e-300}, None, 2e-300)),
            ({"A": (0, 1), "B": (0, 1e12)}, "A + 1e-12*B <= 1", ({"A": 1.0, "B": 1e-12}, None, 1.0)),  # 1.0...02e-12
            ({"T": (100, 150), "D": (20, 60)}, "T <= 1e40", ({"T": 1.0}, None, 1e40)),  # 9.999999999999999e+39
        ],
    )
    def test_tiny_and_huge_numbers_are_the_ones_written(self, ranges, expression, form):
        factors = [Factor(name=n, low=lo, high=hi) for n, (lo, hi) in ranges.items()]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            forms = DesignRegion(factors, [expression]).linear_forms()
        assert forms == [form]
        json.dumps(forms, allow_nan=False)

    @pytest.mark.parametrize("expression", ["T <= 1e300", "T + D <= 1e200", "T + D <= 1e170"])
    def test_a_huge_constant_is_handled(self, expression):
        """A straight limit that holds everywhere, however large its constant.

        The coded fit of ``T <= 1e300`` overflowed, and its rows then divided by a zero
        length. Later the length of a fit's noise, near ``1e-16`` of the constant, overflowed
        when it was squared, from a constant of about ``1e170``: the limit was taken for curved,
        so it had no vertices and a mask for a shadow.
        """
        region = DesignRegion(HEAT_FACTORS, [expression])
        form = region.linear_forms()[0]
        assert form is not None
        assert form[2] == float(expression.split("<=")[1])
        assert not region.is_empty()
        assert region.implied_bounds() == {"T": (100.0, 150.0), "D": (20.0, 60.0)}
        assert region.redundant_constraints() == [0]
        assert region.vertices().tolist() == [[100.0, 20.0], [100.0, 60.0], [150.0, 20.0], [150.0, 60.0]]
        corners = [[100.0, 20.0], [150.0, 20.0], [150.0, 60.0], [100.0, 60.0]]
        assert region.shadow("T", "D") == region.slice_polygon("T", "D") == {"kind": "polygon", "points": corners}

    def test_a_huge_coefficient_is_a_straight_limit(self):
        """``1e200*T <= 1.2e202`` is ``T <= 120``; the length of its coded gradient overflowed when squared."""
        region = DesignRegion(HEAT_FACTORS, ["1e200*T <= 1.2e202"])
        assert region.linear_forms() == [({"T": 1e200}, None, 1.2e202)]
        assert region.implied_bounds() == {"T": (100.0, 120.0), "D": (20.0, 60.0)}
        assert region.vertices().tolist() == [[100.0, 20.0], [100.0, 60.0], [120.0, 20.0], [120.0, 60.0]]
        assert region.slice_lines("T", "D") == [{"limit": 0, "points": [[120.0, 20.0], [120.0, 60.0]]}]
        assert region.feasible(np.array([[-0.2, 0.0], [-0.2 + 1e-6, 0.0], [1.0, 1.0]])).tolist() == [True, False, False]
        assert region.redundant_constraints() == []

    def test_mixture_limits_have_forms_too(self):
        assert DesignRegion(MIXTURE, ["x0 + 2*x1 <= 0.8"]).linear_forms() == [({"x0": 1.0, "x1": 2.0}, None, 0.8)]

    @pytest.mark.parametrize(
        ("ranges", "expression"),
        [
            ({"A": (0, 1), "B": (0, 1)}, "A/B >= 10"),  # infinite (and 0/0) where B is 0
            ({"A": (0, 1), "B": (0, 1)}, "0.5 <= A/B <= 2"),
            ({"A": (100, 150), "B": (20, 60)}, "sqrt(A - 120) + B <= 70"),  # undefined below A = 120
            ({"A": (-1, 1), "B": (-1, 1)}, "log(A) + B <= 0"),
            ({"A": (-1, 3), "B": (0, 4)}, "sqrt(A) <= 5"),
        ],
    )
    def test_a_limit_undefined_over_part_of_the_box_is_curved(self, ranges, expression):
        """Where it cannot be evaluated it cannot be run, so no plane can stand in for it."""
        region = DesignRegion([Factor(name=n, low=lo, high=hi) for n, (lo, hi) in ranges.items()], [expression])
        with np.errstate(all="ignore"):
            assert region.linear_forms() == [None]
            with pytest.raises(ValueError, match="curved constraints"):
                region.vertices()
            assert region.shadow("A", "B")["kind"] == "mask"
            assert region.slice_polygon("A", "B")["kind"] == "mask"
            assert region.slice_lines("A", "B") == []
            assert not region.is_empty()
            assert region.redundant_constraints() == []  # each removes the settings where it is undefined

    def test_a_ratio_limit_is_found_where_it_holds(self):
        """``A/B >= 10`` keeps a thin wedge along B = 0; it used to be reported empty, with no shadow."""
        region = DesignRegion([Factor(name="A", low=0, high=1), Factor(name="B", low=0, high=1)], ["A/B >= 10"])
        with np.errstate(all="ignore"):
            assert region.volume_fraction() == pytest.approx(0.05, abs=0.005)
            assert not region.is_empty()
            assert region.implied_bounds() == {"A": (0.0, 1.0), "B": (0.0, 1.0)}  # outer bounds: no linear limits
            shadow = np.array(region.shadow("A", "B")["z"])
            assert shadow.any()
            assert not shadow[20:, :].any(), "nothing above B = 0.5 can be run"


#: Ranges of the factor X, in its own units: a mole fraction in parts per trillion and per billion, a
#: concentration in mol/L at the micromolar scale, and an ordinary range.
_RANGES = [1e-12, 1e-9, 1e-6, 1.0]


class TestLimitsInAnyUnits:
    """A limit reads the same whatever the units of its factors (#807).

    A tolerance of 1e-9 held in a limit's own units was as wide as a factor's whole range of
    1e-9: the region dropped ``X <= 0.5e-9``, every setting passed it, and a curved limit on such
    a factor was read as a straight one.
    """

    @staticmethod
    def _region(span: float, limit: str) -> DesignRegion:
        factors = [Factor(name="X", low=0.0, high=span), Factor(name="Y", low=0, high=1)]
        return DesignRegion(factors, [limit.format(r=span)])

    @pytest.mark.parametrize("span", _RANGES)
    def test_a_straight_limit_halves_the_box(self, span):
        region = self._region(span, "X <= 0.5*{r!r}")
        assert region.volume_fraction() == pytest.approx(0.5, abs=1e-12)
        assert region._linear().a.tolist() == [[1.0, 0.0]]
        assert region.vertices()[:, 0].max() == pytest.approx(0.5 * span, rel=1e-12)
        # Coded: the boundary is X = 0; within 1e-9 a setting passes, and further out it fails.
        settings = np.array([[0.0, 0.0], [0.9e-9, 0.5], [2e-9, -0.5], [1.0, 0.0]])
        assert region.feasible(settings).tolist() == [True, True, False, False]
        drawn = region.sample(500, np.random.default_rng(0))
        assert drawn[:, 0].max() <= 1e-9

    @pytest.mark.parametrize("span", _RANGES)
    def test_a_curved_limit_keeps_its_curve(self, span):
        """``X*Y <= r/4`` leaves 1/4 + ln(4)/4 of the box; read as straight, it left 1/2."""
        region = self._region(span, "X*Y <= 0.25*{r!r}")
        assert region._linear().nonlinear_limit == [0]
        assert region.volume_fraction() == pytest.approx(0.25 + math.log(4) / 4, abs=2e-3)

    @pytest.mark.parametrize("limit", ["X <= 0.5*{r!r}", "X + {r!r}*Y <= {r!r}", "X*Y <= 0.25*{r!r}"])
    def test_every_range_gives_the_region_of_the_ordinary_one(self, limit):
        """The same limit, written for each range, allows the same coded settings, point for point."""
        probes = np.random.default_rng(1).uniform(-1, 1, (4000, 2))
        allowed = [self._region(span, limit).feasible(probes) for span in _RANGES]
        for each in allowed[:-1]:
            np.testing.assert_array_equal(each, allowed[-1])
        assert 0.2 < allowed[-1].mean() < 0.8

    def test_factors_that_cancel_compare_numbers_only(self):
        """``0.1*A + 0.2*A <= 0.3*A`` holds everywhere; evaluated term by term it was rounding noise in A.

        Read as a limit with that noise for its gradient, it would have cut the box along a random line.
        """
        unit = [Factor(name="A", low=0, high=1), Factor(name="B", low=0, high=1)]
        region = DesignRegion(unit, ["0.1*A + 0.2*A <= 0.3*A", "A - A + 1 >= 2*B"])
        assert region._linear().a.tolist() == [[0.0, 1.0]]  # only the second limit, B <= 0.5, cuts the box
        assert region.volume_fraction() == pytest.approx(0.5, abs=1e-12)
        assert region.redundant_constraints() == [0]


class TestFeasible:
    @pytest.mark.parametrize(
        ("limit", "length"),
        [
            ("300*T + 500*D <= 60000", 12500.0),
            ("3*T + 5*D <= 600", 125.0),
            ("(3*T + 5*D) / 100 <= 6", 1.25),
            ("(3*T + 5*D) / 1000 <= 0.6", 0.125),
            ("(3*T + 5*D) / 1e5 <= 0.006", 0.00125),
        ],
    )
    def test_a_point_within_the_tolerance_passes_however_a_straight_limit_is_scaled(self, limit, length):
        """One limit written five ways: within 1e-9 of its boundary, in coded units, a point passes every one.

        Further out it fails every one. Where the coded gradient was shorter than 1, the tolerance used to
        stay 1e-9 in the limit's own units, a coded distance of 1e-9 divided by that length, so a point 2e-9
        (coded) outside passed the last two forms (#807).
        """
        region = DesignRegion(HEAT_FACTORS, [limit])
        assert region._linear().scale[0] == pytest.approx(length)

        # Coded, 3*T + 5*D - 600 is 75*t + 100*d - 25: its boundary passes through (0.5, -0.125), normal (0.6, 0.8).
        def passes(distance: float) -> bool:
            return bool(region.feasible(np.array([[0.5 + 0.6 * distance, -0.125 + 0.8 * distance]]))[0])

        assert passes(0.5e-9)
        assert passes(0.9e-9)
        assert not passes(1.1e-9)
        assert not passes(2e-9)

    @pytest.mark.parametrize("process", [False, True], ids=["mixture", "mixture with a process variable"])
    @pytest.mark.parametrize(
        ("fats", "rest", "inside"),
        [
            ((0.13333,) * 3, (0.3, 0.30001), True),  # 0.39999: each fat within 5e-6 of 0.4 / 3
            ((0.13333,) * 3, (0.3, 0.3), True),  # and the blend sums to 1 to its rounding
            ((0.1333,) * 3, (0.3, 0.3001), False),  # 0.3999: past what rounding to five decimals moves
            ((0.1333299, 0.1333299, 0.1333302), (0.3, 0.3), False),  # 0.39999 in seven decimals: not rounded
            ((0.4 / 3,) * 3, (0.3, 0.3), True),
        ],
    )
    def test_a_blend_written_to_five_decimals_meets_a_limit_to_its_rounding(self, fats, rest, inside, process):
        """Three fats of 0.4 / 3, written 0.13333, total 0.39999: inside ``>= 0.4``, as a candidate is (#1742)."""
        factors = [Factor(name=n, type="mixture") for n in "abcde"]
        factors += [Factor(name="T", low=10, high=20)] if process else []
        region = DesignRegion(factors, ["a + b + c >= 0.4"])
        point = [*fats, *rest, *([0.5] if process else [])]
        assert bool(region.feasible(np.array([point]))[0]) is inside
        # and so does the check of a setting the optimizer finds, given in the model's column order
        names = region.names[-1:] + region.names[:-1]
        assert _within_region(region, names, np.array(point[-1:] + point[:-1])) is inside

    @pytest.mark.parametrize(
        ("point", "inside"),
        [
            ((0.13333,) * 4 + (0.46668, 0.0), True),  # 0.53332: a limit on four proportions takes their rounding
            ((0.13333,) * 3 + (0.3, 0.30001, 0.6 + 1.2e-7), False),  # T 3e-6 past 140: a blend's rounding is not T's
        ],
    )
    def test_the_optimizer_widens_a_limit_by_the_rounding_of_the_proportions_in_it(self, point, inside):
        """A rounded blend moves a limit by its rounding times the limit's proportions, and a limit on T not at all."""
        factors = [*(Factor(name=n, type="mixture") for n in "abcde"), Factor(name="T", low=100, high=150)]
        region = DesignRegion(factors, ["a + b + c + d >= 0.53334", "T <= 140"])
        assert _within_region(region, region.names, np.array(point)) is inside

    @pytest.mark.parametrize("process", [False, True], ids=["mixture", "mixture with a process variable"])
    @pytest.mark.parametrize(
        ("blend", "inside"),
        [
            ((0.02, 0.49, 0.49), False),  # in the gap between 0 and 1/30
            ((0.03333, 0.48333, 0.48334), True),  # 1/30 to its rounding
            ((0.0333, 0.4833, 0.4834), False),
            ((0.0, 0.5, 0.5), True),
        ],
    )
    def test_a_minimum_when_used_is_met_to_the_rounding_of_a_blend(self, blend, inside, process):
        """A blend written with five decimals or fewer meets a ``min_when_used`` to its rounding (#1742).

        The optimizer's check of a setting finds a component in its gap too.
        """
        factors = [
            Factor(name="a", type="mixture", min_when_used=1 / 30),
            *(Factor(name=n, type="mixture") for n in "bc"),
        ]
        factors += [Factor(name="T", low=10, high=20)] if process else []
        region = DesignRegion(factors)
        point = [*blend, *([0.0] if process else [])]
        assert bool(region.feasible(np.array([point]))[0]) is inside
        assert _within_region(region, region.names, np.array(point)) is inside

    def test_a_blend_written_to_five_decimals_meets_a_bound_to_its_rounding(self):
        """A low of 1/30, written 0.03333, is inside the bound as the candidate check takes it (#1742)."""
        factors = [Factor(name="a", type="mixture", low=1 / 30), *(Factor(name=n, type="mixture") for n in "bc")]
        region = DesignRegion(factors)
        assert region.feasible(np.array([[0.03333, 0.48333, 0.48334], [0.0333, 0.4833, 0.4834]])).tolist() == [
            True,
            False,
        ]


# ---------------------------------------------------------------------------
# Vertices
# ---------------------------------------------------------------------------


class TestVertices:
    def test_the_heat_limit_cuts_one_corner(self):
        vertices = DesignRegion(HEAT_FACTORS, [HEAT]).vertices()
        assert vertices.tolist() == [[100.0, 20.0], [100.0, 60.0], [150.0, 20.0], [150.0, 30.0]]

    def test_no_limits_give_the_corners(self):
        assert len(DesignRegion(TPF).vertices()) == 8

    def test_an_empty_region_has_none(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 110", "T >= 140"]).vertices().shape == (0, 2)

    def test_curved_limits_have_none(self):
        with pytest.raises(ValueError, match="curved constraints"):
            DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 1", "A <= 0.5"]).vertices()

    def test_too_many_vertices_are_not_listed(self):
        factors = [Factor(name=f"X{j}", low=0, high=1) for j in range(17)]
        region = DesignRegion(factors, ["X0 + X1 <= 1.5"])
        with pytest.raises(ValueError, match="131072 corners"):
            region.vertices()
        assert region.implied_bounds()["X0"] == (0.0, 1.0)  # type: ignore[index]
        assert not region.is_empty()

    def test_eight_factors_cut_by_one_limit(self):
        factors = [Factor(name=f"X{j}", low=0, high=1 + j) for j in range(8)]
        expression = " + ".join(f"X{j}" for j in range(8)) + " <= 12"
        lows, highs = np.zeros(8), 1.0 + np.arange(8)
        expected = _brute_vertices(lows, highs, np.ones((1, 8)), [12.0])
        assert _same_rows(DesignRegion(factors, [expression]).vertices(), expected)

    def test_cuts_through_corners_and_coinciding_limits(self):
        """Degenerate vertices, where more boundaries meet than there are factors."""
        limits = ["T + P <= 152", "T - 25*P >= 125", "T + P <= 152", "F <= 0.4*T - 50"]
        region = DesignRegion(TPF, limits)
        coefficients = [[1, 1, 0], [-1, 25, 0], [1, 1, 0], [-0.4, 0, 1]]
        expected = _brute_vertices([150, 1, 10], [200, 3, 20], coefficients, [152, -125, 152, -50])
        assert _same_rows(region.vertices(), expected)

    @pytest.mark.parametrize(
        ("factors", "limit"),
        [
            ([Factor(name="Flow", low=1000, high=5000), Factor(name="Temp", low=50, high=90)], "Flow + 70*Temp <= 9e3"),
            (HEAT_FACTORS, "30*T + 70*D <= 7000"),
            ([*HEAT_FACTORS, Factor(name="F", low=1, high=7)], "120*T + 33*D + 450*F <= 17000"),
        ],
    )
    def test_the_corners_it_reports_can_be_run_however_the_limit_is_scaled(self, factors, limit):
        """Rounded for a reader, a corner lies up to 1e-12 off its boundary; times a steep limit's gradient, over 1e-9.

        feasible() used to compare the limit's value in its own units with 1e-9, so the
        corners of these regions, and the same limit divided by 100 did not, failed it.
        """
        region = DesignRegion(factors, [limit])
        lhs, rhs = limit.split("<=")
        scaled = DesignRegion(factors, [f"({lhs}) / 100 <= {rhs} / 100"])
        for each in (region, scaled):
            coded = (each.vertices() - each._centre) / each._half
            assert each.feasible(coded).all()
            x, y = each.names[:2]
            at = {each.names[-1]: factors[-1].high} if len(factors) > 2 else None
            corners = np.array(each.slice_polygon(x, y, at)["points"])
            full = np.column_stack([corners, np.full(len(corners), factors[-1].high)]) if at else corners
            assert each.feasible((full - each._centre) / each._half).all()
        probes = np.random.default_rng(0).uniform(-1, 1, (2000, len(factors)))
        probes = np.vstack([probes, (region.vertices() - region._centre) / region._half + 1e-11])
        # Equal only because divided by 100 these coded gradients stay longer than 1 (see TestFeasible).
        assert min(region._linear().scale[0], scaled._linear().scale[0]) > 1
        np.testing.assert_array_equal(region.feasible(probes), scaled.feasible(probes))

    @pytest.mark.parametrize(
        ("ranges", "limit"),
        [
            ({"Year": (2020, 2026), "X": (0, 1)}, "3*Year - X <= 6066.73"),
            ({"P": (101.3, 101.5), "T": (20, 30)}, "30*P - 0.13*T <= 3040.41"),  # kPa
            ({"P": (101000, 101500), "T": (20, 40)}, "3*P + 7*T <= 304000"),
            ({"Pa": (101000, 101650), "TK": (300, 300.9)}, "Pa + 333*TK <= 200952.326903595"),
            ({"t": (1.7e9, 1.7e9 + 3600), "F": (0, 10)}, "t + 100*F <= 1700003000.127"),
            ({"Pa": (101325, 101425), "T": (20, 40), "F": (1, 7)}, "3*Pa + T + 3*F <= 304233"),
            ({"t": (1.7e9, 1.7e9 + 3600), "F": (0, 10), "G": (0, 10)}, "3*t + F + G <= 5100009000"),
        ],
    )
    def test_the_corners_of_a_range_narrow_next_to_its_values_can_be_run(self, ranges, limit):
        """Twelve figures of a value move it by up to 5e-12 of the value: up to 5e-6 in coded units for a time stamp.

        The corners of these regions failed feasible(), each by more than its tolerance.
        """
        factors = [Factor(name=n, low=lo, high=hi) for n, (lo, hi) in ranges.items()]
        region = DesignRegion(factors, [limit])
        assert region.feasible((region.vertices() - region._centre) / region._half).all()
        for x, y in itertools.combinations(region.names, 2):
            others = [name for name in region.names if name not in (x, y)]
            for held in [{n: ranges[n][end] for n in others} for end in (0, 1)] if others else [{}]:
                pictures = [region.slice_polygon(x, y, held)] + ([] if others else [region.shadow(x, y)])
                for picture in (p for p in pictures if p["points"]):  # a slice at a held corner can be empty
                    full = np.tile(region._centre, (len(picture["points"]), 1))
                    full[:, [region.names.index(x), region.names.index(y)]] = picture["points"]
                    for name, value in held.items():
                        full[:, region.names.index(name)] = value
                    assert region.feasible((full - region._centre) / region._half).all(), (x, y, held, picture)

    def test_a_range_narrow_next_to_its_values_is_reported_to_the_digits_it_needs(self):
        clock = [Factor(name="t", low=1.7e9, high=1.7e9 + 3600), Factor(name="F", low=0, high=10)]
        region = DesignRegion(clock, ["t + 100*F <= 1700003000.127"])
        assert region.vertices().tolist() == [
            [1.7e9, 0.0],
            [1.7e9, 10.0],
            [1700002000.127, 10.0],
            [1700003000.127, 0.0],
        ]
        assert region.implied_bounds() == {"t": (1.7e9, 1700003000.127), "F": (0.0, 10.0)}
        pressure = [Factor(name="P", low=101000, high=101500), Factor(name="T", low=20, high=40)]
        assert DesignRegion(pressure, ["3*P + 7*T <= 304000"]).vertices()[-1].tolist() == [101286.66666667, 20.0]
        heat = DesignRegion(HEAT_FACTORS, ["3*T + 3*D <= 580"]).vertices()  # 12 figures for ordinary ranges
        assert heat.tolist() == [
            [100.0, 20.0],
            [100.0, 60.0],
            [133.333333333, 60.0],
            [150.0, 20.0],
            [150.0, 43.3333333333],
        ]

    @_settings
    @given(linear_regions())
    def test_they_match_every_choice_of_k_boundaries(self, case):
        factors, expressions, lows, highs, coefficients, rhs = case
        expected = _brute_vertices(lows, highs, coefficients, rhs)
        assert _same_rows(DesignRegion(factors, expressions).vertices(), expected)


# ---------------------------------------------------------------------------
# Pictures: shadows, slices, lines and slack
# ---------------------------------------------------------------------------


class TestShadow:
    def test_the_heat_limit(self):
        shadow = DesignRegion(HEAT_FACTORS, [HEAT]).shadow("T", "D")
        assert shadow == {"kind": "polygon", "points": [[100.0, 20.0], [150.0, 20.0], [150.0, 30.0], [100.0, 60.0]]}

    def test_the_axes_can_be_swapped(self):
        shadow = DesignRegion(HEAT_FACTORS, [HEAT]).shadow("D", "T")
        assert shadow["points"] == [[20.0, 100.0], [60.0, 100.0], [30.0, 150.0], [20.0, 150.0]]

    def test_a_shadow_is_wider_than_a_slice(self):
        """Some F lets every (T, P) run, but with F at 20 the corner (200, 3) cannot."""
        region = DesignRegion(TPF, ["T + 25*P + 5*F <= 350"])
        assert region.shadow("T", "P")["points"] == [[150.0, 1.0], [200.0, 1.0], [200.0, 3.0], [150.0, 3.0]]
        assert region.slice_polygon("T", "P", {"F": 20})["points"] == [
            [150.0, 1.0],
            [200.0, 1.0],
            [200.0, 2.0],
            [175.0, 3.0],
            [150.0, 3.0],
        ]

    def test_a_segment(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 100"]).shadow("T", "D")["points"] == [[100.0, 20.0], [100.0, 60.0]]
        diagonal = DesignRegion(HEAT_FACTORS, ["T + D <= 130", "T + D >= 130"]).shadow("T", "D")
        assert diagonal["points"] == [[100.0, 30.0], [110.0, 20.0]]

    def test_a_point(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 100", "D >= 60"]).shadow("T", "D")["points"] == [[100.0, 60.0]]

    def test_an_empty_region(self):
        assert DesignRegion(HEAT_FACTORS, ["T <= 110", "T >= 140"]).shadow("T", "D") == {
            "kind": "polygon",
            "points": [],
        }

    def test_a_curved_region_gives_a_mask(self):
        shadow = DesignRegion(UNIT_SQUARE, ["A**2 + B**2 <= 1"]).shadow("A", "B")
        assert shadow["kind"] == "mask"
        z = np.array(shadow["z"])
        assert z.shape == (40, 40)
        assert shadow["x"][0] == -0.975
        assert shadow["x"][-1] == 0.975
        centres = np.array(np.meshgrid(shadow["x"], shadow["y"]))
        radius = np.hypot(*centres)
        assert z[radius < 0.95].all()  # every cell well inside the circle holds a sampled point
        assert not z[radius > 1.05].any()

    def test_a_mask_on_a_pair_after_the_first_two_factors(self):
        """The shadow of the ellipsoid a**2/2 + b**2 + c**2 <= 1 (coded) on B and C is the unit disc there.

        On A and B it is the wider ellipse a**2/2 + b**2 <= 1, so the columns cannot be mixed up unseen.
        """
        factors = [Factor(name="A", low=-1, high=1), Factor(name="B", low=0, high=4), Factor(name="C", low=10, high=20)]
        region = DesignRegion(factors, ["A**2/2 + (B - 2)**2/4 + (C - 15)**2/25 <= 1"])
        shadow = region.shadow("B", "C")
        assert shadow["kind"] == "mask"
        assert shadow["x"][:2] == [0.05, 0.15]
        assert shadow["y"][:2] == [10.125, 10.375]
        z = np.array(shadow["z"])
        b, c = np.meshgrid((np.array(shadow["x"]) - 2) / 2, (np.array(shadow["y"]) - 15) / 5)
        assert z[np.hypot(b, c) < 0.95].all()
        assert not z[np.hypot(b, c) > 1.05].any()
        np.testing.assert_array_equal(np.array(region.shadow("C", "B")["z"]), z.T)

    def test_a_mask_is_drawn_in_actual_units(self):
        factors = [Factor(name="A", low=0, high=4), Factor(name="B", low=10, high=12)]
        shadow = DesignRegion(factors, ["(A - 2)**2 + (B - 11)**2 <= 1"]).shadow("A", "B")
        assert shadow["x"][:2] == [0.05, 0.15]
        assert shadow["y"][:2] == [10.025, 10.075]

    def test_the_linear_programs_fall_back_to_a_mask(self, monkeypatch):
        monkeypatch.setattr(geometry, "MAX_VERTICES", 2)
        assert DesignRegion(HEAT_FACTORS, [HEAT]).shadow("T", "D")["kind"] == "mask"

    @pytest.mark.parametrize(("x", "y", "match"), [("T", "T", "two different"), ("T", "Z", "not a numeric factor")])
    def test_bad_factor_names(self, x, y, match):
        with pytest.raises(ValueError, match=match):
            DesignRegion(HEAT_FACTORS, [HEAT]).shadow(x, y)

    @_settings
    @given(linear_regions(), st.data())
    def test_it_is_the_hull_of_the_projected_vertices_and_holds_every_allowed_point(self, case, data):
        """On any ordered pair of factors, so a mix-up of the columns or their ranges shows."""
        factors, expressions, lows, highs, coefficients, rhs = case
        pair = data.draw(st.lists(st.integers(0, len(factors) - 1), min_size=2, max_size=2, unique=True))
        region = DesignRegion(factors, expressions)
        points = np.array(region.shadow(f"X{pair[0]}", f"X{pair[1]}")["points"]).reshape(-1, 2)
        vertices = _brute_vertices(lows, highs, coefficients, rhs)
        if not len(vertices):
            assert not len(points)
            return
        assert _is_hull_of(points, vertices[:, pair])
        # Every allowed point of a sample of the box falls inside the shadow.
        sample = lows + (highs - lows) * np.random.default_rng(0).random((4000, len(lows)))
        allowed = sample[np.all(sample @ coefficients.T <= rhs + 1e-12, axis=1)]
        assert _inside_polygon(allowed[:, pair], points, tol=1e-6).all()


class TestSlicePolygon:
    def test_the_heat_limit_does_not_depend_on_a_third_factor(self):
        factors = [*HEAT_FACTORS, Factor(name="F", low=0, high=1)]
        for f in (0.0, 0.5, 1.0):
            sliced = DesignRegion(factors, [HEAT]).slice_polygon("T", "D", {"F": f})
            assert sliced["points"] == [[100.0, 20.0], [150.0, 20.0], [150.0, 30.0], [100.0, 60.0]]

    def test_the_held_values_move_the_limit(self):
        region = DesignRegion(TPF, ["T + 25*P + 5*F <= 350"])
        assert region.slice_polygon("T", "P", {"F": 10})["points"] == [
            [150.0, 1.0],
            [200.0, 1.0],
            [200.0, 3.0],
            [150.0, 3.0],
        ]
        assert region.slice_polygon("T", "P")["points"] == [  # F at its center, 15
            [150.0, 1.0],
            [200.0, 1.0],
            [200.0, 3.0],
            [150.0, 3.0],
        ]
        assert len(region.slice_polygon("T", "P", {"F": 20})["points"]) == 5

    def test_entries_for_the_two_axes_are_ignored(self):
        region = DesignRegion(TPF, ["T + 25*P + 5*F <= 350"])
        assert region.slice_polygon("T", "P", {"T": 1e6, "P": -5, "F": 20}) == region.slice_polygon("T", "P", {"F": 20})

    def test_nothing_can_be_run_in_some_slices(self):
        region = DesignRegion(TPF, ["T + 25*P + 5*F <= 250"])
        assert region.slice_polygon("T", "P", {"F": 10})["points"] == [[150.0, 1.0], [175.0, 1.0], [150.0, 2.0]]
        assert region.slice_polygon("T", "P", {"F": 20})["points"] == []  # 150 + 25 + 100 > 250
        assert region.slice_polygon("T", "P", {"F": 5}) == {"kind": "polygon", "points": []}  # outside F's range
        assert DesignRegion(TPF, ["F <= 12"]).slice_polygon("T", "P", {"F": 15}) == {"kind": "polygon", "points": []}

    def test_a_limit_on_the_held_factors_alone_keeps_or_empties_the_whole_rectangle(self):
        rectangle = [[150.0, 1.0], [200.0, 1.0], [200.0, 3.0], [150.0, 3.0]]
        assert DesignRegion(TPF, ["F <= 12"]).slice_polygon("T", "P", {"F": 11})["points"] == rectangle

    def test_a_slice_can_be_a_segment_or_a_point(self):
        region = DesignRegion(TPF, ["T + 25*P + 5*F <= 225"])
        assert region.slice_polygon("T", "P", {"F": 10})["points"] == [[150.0, 1.0]]
        region = DesignRegion(TPF, ["T + 5*F <= 200"])
        assert region.slice_polygon("T", "P", {"F": 10})["points"] == [[150.0, 1.0], [150.0, 3.0]]

    def test_a_curved_region_gives_a_mask_that_agrees_with_feasible(self):
        factors = [*UNIT_SQUARE, Factor(name="C", low=0, high=1)]
        region = DesignRegion(factors, ["A**2 + B**2 <= C"])
        sliced = region.slice_polygon("A", "B", {"C": 0.5})
        assert sliced["kind"] == "mask"
        z = np.array(sliced["z"])
        assert z.shape == (61, 61)
        a, b = np.meshgrid(sliced["x"], sliced["y"])
        coded = np.column_stack([a.ravel(), b.ravel(), np.zeros(a.size)])
        np.testing.assert_array_equal(z.ravel(), region.feasible(coded).astype(int))
        assert sliced["x"][0] == -1.0
        assert sliced["x"][-1] == 1.0

    @pytest.mark.parametrize(
        ("at", "match"),
        [({"Z": 1.0}, "not a numeric factor"), ({"F": float("nan")}, "finite"), ({"F": float("inf")}, "finite")],
    )
    def test_bad_held_values(self, at, match):
        with pytest.raises(ValueError, match=match):
            DesignRegion(TPF, ["T <= 190"]).slice_polygon("T", "P", at)

    @_settings
    @given(linear_regions(max_factors=4), st.integers(0, 8), st.data())
    def test_its_corners_meet_every_limit_and_it_is_the_clipped_rectangle(self, case, eighths, data):
        """Held values on a grid of eighths: exact, so the boundary cases are decided the same way by both.

        The pair is any ordered pair of factors, so a mix-up of the columns or their ranges shows.
        """
        factors, expressions, lows, highs, coefficients, rhs = case
        pair = data.draw(st.lists(st.integers(0, len(factors) - 1), min_size=2, max_size=2, unique=True))
        others = [j for j in range(len(factors)) if j not in pair]
        fraction = eighths / 8
        region = DesignRegion(factors, expressions)
        held = lows[others] + fraction * (highs[others] - lows[others])
        at = {f"X{j}": float(v) for j, v in zip(others, held, strict=True)}
        points = np.array(region.slice_polygon(f"X{pair[0]}", f"X{pair[1]}", at)["points"]).reshape(-1, 2)
        # The slice is {low <= p <= high, c[pair] @ p <= rhs - c[others] @ held}: try every pair of boundaries.
        reduced = rhs - coefficients[:, others] @ held
        expected = _brute_vertices(lows[pair], highs[pair], coefficients[:, pair], reduced)
        assert _is_hull_of(points, expected)
        full = np.zeros((len(points), len(factors)))
        full[:, pair], full[:, others] = points, held
        assert np.all(full @ coefficients.T <= rhs + 1e-7)
        assert np.all((points >= lows[pair] - 1e-9) & (points <= highs[pair] + 1e-9))

    def test_the_axes_follow_the_names_given(self):
        region = DesignRegion(TPF, ["T + 25*P + 5*F <= 350"])
        forward = region.slice_polygon("T", "P", {"F": 20})["points"]
        swapped = region.slice_polygon("P", "T", {"F": 20})["points"]
        assert swapped == [[1.0, 150.0], [3.0, 150.0], [3.0, 175.0], [2.0, 200.0], [1.0, 200.0]]
        assert sorted(point[::-1] for point in swapped) == sorted(forward)

    def test_a_pair_after_the_first_two_factors_uses_its_own_ranges(self):
        """T and F, with P held: F runs from 10 to 20, where P runs from 1 to 3."""
        region = DesignRegion(TPF, ["T + 5*F <= 250"])
        assert region.slice_polygon("T", "F", {"P": 2})["points"] == [[150.0, 10.0], [200.0, 10.0], [150.0, 20.0]]
        assert region.slice_polygon("F", "T")["points"] == [[10.0, 150.0], [20.0, 150.0], [10.0, 200.0]]


class TestSliceLines:
    def test_each_linear_limit_gives_its_boundary_in_the_rectangle(self):
        factors = [*HEAT_FACTORS, Factor(name="F", low=0, high=10)]
        region = DesignRegion(factors, [HEAT, "400 <= 3*T + 5*D + F <= 620", "T*D <= 9000", "F <= 20"])
        assert region.slice_lines("T", "D") == [
            {"limit": 0, "points": [[100.0, 60.0], [150.0, 30.0]]},
            {"limit": 1, "points": [[105.0, 60.0], [150.0, 33.0]]},
        ]
        assert region.slice_lines("T", "D", {"F": 10})[1] == {
            "limit": 1,
            "points": [[103.333333333, 60.0], [150.0, 32.0]],
        }

    def test_a_chain_can_give_two_lines(self):
        region = DesignRegion(HEAT_FACTORS, ["560 <= 3*T + 5*D <= 600"])
        assert [line["limit"] for line in region.slice_lines("T", "D")] == [0, 0]

    def test_lines_on_any_pair_in_either_order(self):
        region = DesignRegion(TPF, ["T + 5*F <= 250"])
        assert region.slice_lines("T", "F") == [{"limit": 0, "points": [[150.0, 20.0], [200.0, 10.0]]}]
        assert region.slice_lines("F", "T") == [{"limit": 0, "points": [[10.0, 200.0], [20.0, 150.0]]}]
        held = DesignRegion(TPF, ["T + 25*P + 5*F <= 350"])
        assert held.slice_lines("P", "T", {"F": 20}) == [{"limit": 0, "points": [[2.0, 200.0], [3.0, 175.0]]}]

    def test_a_boundary_touching_only_a_corner_gives_no_line(self):
        assert DesignRegion(HEAT_FACTORS, ["T + D <= 120"]).slice_lines("T", "D") == []
        assert DesignRegion(HEAT_FACTORS, ["T + D <= 125"]).slice_lines("T", "D") != []


class TestSliceSlack:
    def test_it_is_zero_or_below_exactly_where_a_point_can_be_run(self):
        factors = [*HEAT_FACTORS, Factor(name="F", low=0, high=1)]
        for limits in ([HEAT, "D >= 25 + 10*F"], [HEAT, "T*D <= 5000 + 1000*F"]):
            region = DesignRegion(factors, limits)
            t, d = np.meshgrid(np.linspace(100, 150, 51), np.linspace(20, 60, 41))
            slack = region.slice_slack("T", "D", t, d, {"F": 0.5})
            assert slack.shape == (41, 51)
            coded = np.column_stack([(t.ravel() - 125) / 25, (d.ravel() - 40) / 20, np.zeros(t.size)])
            np.testing.assert_array_equal(slack.ravel() <= 0, region.feasible(coded))

    def test_a_limit_that_cannot_be_evaluated_is_infinitely_far_from_allowed(self):
        """Where ``sqrt(A)`` is undefined no setting can be run: the slack is +inf there, never NaN."""
        region = DesignRegion([Factor(name="A", low=-1, high=3), Factor(name="B", low=0, high=4)], ["sqrt(A) + B <= 3"])
        a, b = np.meshgrid(np.linspace(-1, 3, 41), np.linspace(0, 4, 41))
        slack = region.slice_slack("A", "B", a, b)
        assert not np.isnan(slack).any()
        assert np.all(slack[a < 0] == np.inf)
        with np.errstate(invalid="ignore"):
            allowed = region.feasible(np.column_stack([(a.ravel() - 1) / 2, (b.ravel() - 2) / 2]))
        np.testing.assert_array_equal(slack.ravel() > 0, ~allowed)
        np.testing.assert_array_equal(slack.ravel() <= 0, allowed)

    def test_the_slack_follows_the_names_given(self):
        """P along x and T along y, with F held: (P, T) = (3, 150) can be run and (3, 200) cannot."""
        region = DesignRegion(TPF, ["T + 25*P + 5*F <= 350"])
        p, t = np.meshgrid(np.linspace(1, 3, 9), np.linspace(150, 200, 11))
        swapped = region.slice_slack("P", "T", p, t, {"F": 20})
        np.testing.assert_array_equal(swapped, region.slice_slack("T", "P", t, p, {"F": 20}))
        assert swapped[0, -1] == 0.0
        assert swapped[-1, -1] > 0
        coded = np.column_stack([(t.ravel() - 175) / 25, p.ravel() - 2, np.ones(t.size)])
        np.testing.assert_array_equal(swapped.ravel() <= 0, region.feasible(coded))

    def test_the_slack_of_a_pair_after_the_first_two_factors(self):
        region = DesignRegion(TPF, ["T + 5*F <= 250"])
        t, f = np.meshgrid(np.linspace(150, 200, 11), np.linspace(10, 20, 11))
        slack = region.slice_slack("T", "F", t, f, {"P": 3})
        coded = np.column_stack([(t.ravel() - 175) / 25, np.ones(t.size), (f.ravel() - 15) / 5])
        np.testing.assert_array_equal(slack.ravel() <= 0, region.feasible(coded))
        assert 0 < (slack <= 0).mean() < 1

    def test_a_linear_limit_gives_its_distance_in_coded_units(self):
        region = DesignRegion(HEAT_FACTORS, [HEAT])
        slack = region.slice_slack("T", "D", np.array([100.0, 150.0, 150.0, 125.0]), np.array([20.0, 60.0, 30.0, 40.0]))
        # In coded units the limit is 0.6 x + 0.8 y <= 0.2; (150, 30) lies on it and (100, 20) on two box faces.
        np.testing.assert_allclose(slack, [0.0, 1.2, 0.0, -0.2])

    def test_it_is_linear_along_a_line_for_linear_limits(self):
        region = DesignRegion(HEAT_FACTORS, [HEAT])
        t = np.linspace(140, 150, 11)
        slack = region.slice_slack("T", "D", t, np.full(11, 59.0))
        assert np.allclose(np.diff(slack, 2), 0.0, atol=1e-12)

    def test_points_outside_the_ranges_cannot_be_run(self):
        slack = DesignRegion(HEAT_FACTORS).slice_slack("T", "D", np.array([90.0, 125.0]), np.array([40.0, 70.0]))
        np.testing.assert_allclose(slack, [0.4, 0.5])

    def test_a_row_and_a_column_broadcast_to_a_grid(self):
        region = DesignRegion(HEAT_FACTORS, [HEAT])
        grid = region.slice_slack("T", "D", np.linspace(100, 150, 5)[None, :], np.linspace(20, 60, 3)[:, None])
        assert grid.shape == (3, 5)


# ---------------------------------------------------------------------------
# Mixtures and the geometry helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("centroid", ()),
        ("is_empty", ()),
        ("implied_bounds", ()),
        ("redundant_constraints", ()),
        ("curved_constraints", ()),
        ("vertices", ()),
        ("shadow", ("x0", "x1")),
        ("slice_polygon", ("x0", "x1")),
        ("slice_lines", ("x0", "x1")),
        ("slice_slack", ("x0", "x1", np.zeros(2), np.zeros(2))),
    ],
)
def test_box_diagnostics_refuse_a_mixture(method, args):
    with pytest.raises(ValueError, match="mixture proportions"):
        getattr(DesignRegion(MIXTURE, ["x0 <= 0.5"]), method)(*args)


@pytest.mark.parametrize(
    ("factors", "constraints", "fraction"),
    [
        pytest.param(MIXTURE, ["x0 <= 0.5"], 0.75, id="a-corner-cut-off"),
        pytest.param(MIXTURE, ["x0 + x1 <= 0.6"], 0.6**2, id="a-smaller-simplex"),
        pytest.param([Factor(name=f"x{i}", type="mixture") for i in range(4)], ["x0 <= 0.5"], 1 - 0.5**3, id="four"),
        pytest.param(MIXTURE[:2], ["x0 <= 0.3"], 0.3, id="two-components"),
        # One component: the only blend is x0 = 1, which a limit keeps whole or removes (#999).
        pytest.param(MIXTURE[:1], ["x0 <= 1"], 1.0, id="one-component"),
        pytest.param(MIXTURE[:1], ["x0 <= 0.5"], 0.0, id="one-component-cut-off"),
        pytest.param(MIXTURE, [], 1.0, id="no-limits"),
        pytest.param(MIXTURE, ["x0 >= 0.7", "x1 >= 0.7"], 0.0, id="empty"),
        pytest.param(MIXTURE, ["x0 >= 0.5", "x0 <= 0.5"], 0.0, id="flat"),
    ],
)
def test_a_mixture_s_fraction_is_the_volume_its_limits_leave_of_the_simplex(factors, constraints, fraction):
    """#810 item 3: exact, from the polytopes' hulls; a mixture region used to raise."""
    assert DesignRegion(factors, constraints).volume_fraction() == pytest.approx(fraction, abs=1e-12)


def test_a_mixture_s_share_is_of_the_blends_its_ranges_allow():
    """x0 at most 0.5 leaves 3/4 of the simplex; within that, x0 <= 0.25 leaves (1 - 0.75^2) / 0.75."""
    factors = [Factor(name="x0", type="mixture", low=0.0, high=0.5), *MIXTURE[1:]]
    assert DesignRegion(factors, ["x0 <= 0.25"]).volume_fraction() == pytest.approx((1 - 0.75**2) / 0.75)


def test_a_share_of_mixtures_with_no_volume_is_refused():
    one_blend = np.array([[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="no volume"):
        geometry.simplex_fraction(one_blend, one_blend)


@pytest.mark.parametrize(
    "module",
    [
        *("_region_geometry", "region", "compare", "separating", "designs_constrained"),
        *("designs_mixture_of_mixtures", "designs_mixture_process", "pseudocomponents"),
    ],
)
def test_the_examples_in_the_docstrings_print_what_they_show(module):
    """No CI step runs doctests, so an example whose output drifted (an array repr, say) would go unnoticed."""
    result = doctest.testmod(importlib.import_module(f"process_improve.experiments.{module}"), report=False)
    assert result.attempted > 0
    assert result.failed == 0


class TestGeometry:
    def test_round_significant(self):
        got = geometry.round_significant(np.array([250.00000000000009, 1.65e-14, -0.30000000000000004, 0.0, 1e22 / 3]))
        assert got.tolist() == [250.0, 1.65e-14, -0.3, 0.0, 3.33333333333e21]

    def test_round_significant_at_every_magnitude(self):
        """Beyond 10**22 a power of ten is not a double, and beyond 10**308 it overflowed: 1e-300 came back NaN."""
        values = [1e-300, 2.5e-297, 1e-290, 1e-12, 2e-12, 2.5e-12, 1e34, 1e40, 1e170, -1e300, 5e-324]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = geometry.round_significant(np.array(values))
            special = geometry.round_significant(np.array([math.inf, -math.inf, math.nan]))
        assert got.tolist() == values
        assert special[:2].tolist() == [math.inf, -math.inf]
        assert math.isnan(special[2])
        assert geometry.round_significant(np.array(1 / 3e-300), 3).item() == 3.33e299

    def test_round_significant_to_figures_that_differ_by_value(self):
        values = np.array([[1.23456789, 9.87654321], [1 / 3e-300, 2 / 3e-300]])
        got = geometry.round_significant(values, np.array([2, 4]))
        assert got.tolist() == [[1.2, 9.877], [3.3e299, 6.667e299]]
        assert geometry.round_significant(np.array(2 / 3), 3).item() == 0.667  # a single number too

    def test_box_vertices_match_every_choice_of_k_boundaries(self):
        rng = np.random.default_rng(3)
        for k, m in [(1, 1), (2, 1), (3, 3), (4, 4), (5, 3)]:
            for _ in range(10):
                a = rng.normal(size=(m, k))
                a /= np.linalg.norm(a, axis=1, keepdims=True)
                b = rng.uniform(-0.5, 1.2, m)
                expected = _brute_vertices(-np.ones(k), np.ones(k), a, b)
                assert _same_rows(geometry.box_vertices(a, b), expected)

    def test_box_vertices_in_blocks_of_any_size_are_the_same(self, monkeypatch):
        rng = np.random.default_rng(5)
        a = rng.normal(size=(4, 5))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = rng.uniform(-0.3, 0.8, 4)
        whole = geometry.box_vertices(a, b)
        monkeypatch.setattr(geometry, "_PRODUCT_CELLS", 3)  # one kept vertex per block
        np.testing.assert_array_equal(geometry.box_vertices(a, b), whole)

    @pytest.mark.parametrize("seed", range(4))
    def test_box_vertices_from_matched_edges_are_those_of_the_pairwise_test(self, monkeypatch, seed):
        """Past a product of ``_PRODUCT_CELLS`` the edges between simple vertices are matched by sorting (#1284).

        Rows of -1, 0 and 1 with whole-number bounds cut through corners and edges, so some vertices lie on more than
        ``k`` boundaries; a pair with such an end is still tested pair by pair.
        """
        rng = np.random.default_rng(seed)
        for trial in range(40):
            k, m = int(rng.integers(2, 9)), int(rng.integers(1, 5))
            if trial % 2:
                a, b = rng.normal(size=(m, k)), rng.uniform(-0.5, 1.0, m)
            else:
                a, b = rng.integers(-1, 2, size=(m, k)).astype(float), rng.integers(-1, 2, size=m).astype(float)
                a[~a.any(axis=1), 0] = 1.0
            norm = np.linalg.norm(a, axis=1)
            a, b = a / norm[:, None], b / norm
            monkeypatch.setattr(geometry, "_PRODUCT_CELLS", 2**40)
            pairwise = geometry.box_vertices(a, b)
            monkeypatch.setattr(geometry, "_PRODUCT_CELLS", 0)
            np.testing.assert_array_equal(geometry.box_vertices(a, b), pairwise)

    @pytest.mark.parametrize("seed", range(4))
    def test_box_vertices_by_rank_are_those_of_the_third_vertex_test(self, monkeypatch, seed):
        """Two degenerate vertices are joined when their shared boundaries have rank ``k - 1`` (#1284).

        That test is used where a cut through many corners leaves many vertices, as here when every cut is taken
        as large; the test that no third vertex lies on the shared boundaries decides in a small region.
        """
        rng = np.random.default_rng(seed)
        for _ in range(40):
            k, m = int(rng.integers(2, 9)), int(rng.integers(1, 5))
            a, b = rng.integers(-1, 2, size=(m, k)).astype(float), rng.integers(-1, 2, size=m).astype(float)
            a[~a.any(axis=1), 0] = 1.0
            norm = np.linalg.norm(a, axis=1)
            a, b = a / norm[:, None], b / norm
            third_vertex = geometry.box_vertices(a, b)
            monkeypatch.setattr(geometry, "_THIRD_VERTEX_CELLS", -1)
            np.testing.assert_array_equal(geometry.box_vertices(a, b), third_vertex)
            monkeypatch.undo()

    def test_box_vertices_count_the_pairs_tested_last(self):
        """A cut that the last pairs tested take past ``max_vertices`` is refused, as one that starts past it is.

        The limit ``x2 <= 1`` lies on the box's top face, so the two top corners are on three boundaries and the pair
        is tested: joined, it takes the cut of ``-x1 + x2 <= 1`` from four vertices to five.
        """
        a, b = np.array([[0.0, 1.0], [-1.0, 1.0]]), np.array([1.0, 1.0])
        a, b = a / np.linalg.norm(a, axis=1)[:, None], b / np.linalg.norm(a, axis=1)
        with pytest.raises(ValueError, match="more than 4 vertices"):
            geometry.box_vertices(a, b, 4)
        assert len(geometry.box_vertices(a, b, 5)) == 5

    def test_box_vertices_where_the_rank_is_unclear(self, monkeypatch):
        """Rows 1e-8 apart leave the rank of the shared boundaries unclear, so the third-vertex test decides."""
        monkeypatch.setattr(geometry, "_THIRD_VERTEX_CELLS", -1)
        a = np.array(
            [
                [-0.02709460207824617, 0.9996328738783161],
                [-0.027094601589081488, 0.9996328738915747],
                [-0.027094583710053927, 0.9996328743761776],
                [-0.027094602049144188, 0.999632873879105],
            ]
        )
        b = np.array([-0.005020888191419258, -0.005020888140409779, -0.005020888014909011, -0.0050208882795484125])
        expected = [[-1.0, -1.0], [-1.0, -0.03212729], [0.00973854, -0.00475877], [1.0, -1.0], [1.0, 0.0220818]]
        np.testing.assert_allclose(geometry.box_vertices(a, b), expected, atol=1e-8)

    def test_box_vertices_count_shared_boundaries_a_block_at_a_time(self):
        """One dense (kept x removed) matrix took 0.3 GB here, 2.5 GB at 15 factors and 6 GB at 16.

        ``is_empty()`` reaches it, and compare_designs(region=) calls that on every region.
        """
        k = 14
        tracemalloc.start()
        try:
            vertices = geometry.box_vertices(np.ones((1, k)) / math.sqrt(k), np.zeros(1))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert len(vertices) == (2**k + math.comb(k, k // 2)) // 2  # the corners on or below the plane
        assert peak < 128 * 2**20

    def test_box_vertices_of_a_zero_row(self):
        assert geometry.box_vertices(np.zeros((1, 2)), np.array([-1.0])).shape == (0, 2)
        assert len(geometry.box_vertices(np.zeros((0, 3)), np.zeros(0))) == 8

    def test_box_vertices_refuse_more_than_asked(self):
        with pytest.raises(ValueError, match="has 8 corners; vertices are listed for up to 4"):
            geometry.box_vertices(np.zeros((0, 3)), np.zeros(0), max_vertices=4)
        with pytest.raises(ValueError, match="more than 9 vertices"):  # the cut adds 3 vertices to the 8 corners
            geometry.box_vertices(np.ones((1, 3)) / math.sqrt(3), np.array([0.9]), max_vertices=9)
        assert len(geometry.box_vertices(np.ones((1, 3)) / math.sqrt(3), np.array([0.9]), max_vertices=10)) == 10

    def test_box_vertices_refuse_too_many(self, monkeypatch):
        monkeypatch.setattr(geometry, "MAX_VERTICES", 4)
        with pytest.raises(ValueError, match="more than 4 vertices"):  # a square with one corner cut has 5
            geometry.box_vertices(np.array([[1.0, 1.0]]) / math.sqrt(2), np.array([1.0]))
        with pytest.raises(ValueError, match="8 corners"):
            geometry.box_vertices(np.zeros((0, 3)), np.zeros(0))

    def test_convex_polygon(self):
        square = np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [0.0, 0.0], [0.5, -1.0]])
        assert geometry.convex_polygon(square).tolist() == [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
        assert geometry.convex_polygon(np.empty((0, 2))).shape == (0, 2)
        assert geometry.convex_polygon(np.array([[0.5, 0.5], [0.5, 0.5]])).tolist() == [[0.5, 0.5]]
        line = np.array([[1.0, 1.0], [0.0, 0.0], [0.5, 0.5], [-1.0, -1.0]])
        assert geometry.convex_polygon(line).tolist() == [[-1.0, -1.0], [1.0, 1.0]]

    def test_convex_polygon_drops_a_point_just_off_an_edge(self):
        """(1/3, -1/3) lies on the edge from (-1, -1) to (1, 0); rounding 1/3 to 12 decimals moves it off by 5e-13.

        The hull alone then lists it as a fourth corner.
        """
        third = round(1 / 3, 12)
        points = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 0.0], [third, -third]])
        assert len(ConvexHull(points).vertices) == 4
        assert geometry.convex_polygon(points).tolist() == [[-1.0, -1.0], [1.0, -1.0], [1.0, 0.0]]

    def test_convex_polygon_falls_back_to_a_segment(self, monkeypatch):
        def flat(*_args, **_kwargs):
            raise QhullError("QH6154 initial simplex is flat")

        monkeypatch.setattr(geometry, "ConvexHull", flat)
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        assert len(geometry.convex_polygon(points)) == 2

    def test_clip_square(self):
        half = geometry.clip_square([(np.array([1.0, 0.0]), 0.0)])
        assert geometry.convex_polygon(half).tolist() == [[-1.0, -1.0], [0.0, -1.0], [0.0, 1.0], [-1.0, 1.0]]
        assert geometry.clip_square([(np.array([1.0, 0.0]), -2.0)]).shape == (0, 2)
        assert geometry.clip_square([]).shape == (4, 2)

    def test_points_inside_lie_in_the_hull_and_are_fixed(self):
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
        points = geometry.points_inside(vertices, 500)
        assert points.shape == (500, 3)
        hull = ConvexHull(vertices)
        assert np.all(points @ hull.equations[:, :3].T + hull.equations[:, 3] <= 1e-12)
        np.testing.assert_array_equal(points, geometry.points_inside(vertices, 500))
        np.testing.assert_array_equal(geometry.points_inside(vertices[:1], 3), np.zeros((3, 3)))


# ---------------------------------------------------------------------------
# Eight factors and eight limits, as the browser app sends them on every edit
# ---------------------------------------------------------------------------

EIGHT = [Factor(name=n, low=10 * (i + 1), high=10 * (i + 1) + 20 + 5 * i) for i, n in enumerate("ABCDEFGH")]
EIGHT_LIMITS = [
    "A + 2*B <= 60",
    "3*C - D >= 20",
    "A + B + C + D + E + F + G + H <= 500",
    "E + 0.5*F <= 140",
    "G - H <= -5",
    "2*A + C + 3*H >= 200",
    "B + D + F + H <= 260",
    "10 <= A - B + G <= 80",
]


class TestEightFactors:
    def test_every_limit_is_recognised_as_linear(self):
        forms = DesignRegion(EIGHT, EIGHT_LIMITS).linear_forms()
        assert all(form is not None for form in forms)
        assert forms[7] == ({"A": 1.0, "B": -1.0, "G": 1.0}, 10.0, 80.0)

    def test_the_diagnostics_agree_with_each_other(self):
        region = DesignRegion(EIGHT, EIGHT_LIMITS)
        vertices = region.vertices()
        coded = (vertices - region._centre) / region._half
        assert region.feasible(coded).all()
        bounds = region.implied_bounds()
        assert bounds is not None
        np.testing.assert_allclose(np.array(list(bounds.values())), np.column_stack([vertices.min(0), vertices.max(0)]))
        assert region.redundant_constraints() == [5]
        assert not region.is_empty()
        assert 0 < region.volume_fraction() < 0.01
        # A shadow holds every vertex's projection.
        for x, y in [("A", "B"), ("C", "H"), ("E", "F")]:
            ix, iy = region.names.index(x), region.names.index(y)
            polygon = np.array(region.shadow(x, y)["points"])
            assert _inside_polygon(vertices[:, [ix, iy]], polygon, tol=1e-6).all()

    def test_a_curved_limit_among_them(self):
        region = DesignRegion(EIGHT, [*EIGHT_LIMITS[:7], "A*B <= 700"])
        assert not region.is_empty()
        assert region.shadow("A", "B")["kind"] == "mask"
        assert sum(map(sum, region.shadow("A", "B")["z"])) > 0
        assert region.slice_polygon("A", "B")["kind"] == "mask"
