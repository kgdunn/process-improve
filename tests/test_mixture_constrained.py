"""Tests for constrained mixture designs, Scheffé models and the DesignRegion they share."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from process_improve.experiments import (
    Constraint,
    DesignRegion,
    Factor,
    analyze_experiment,
    evaluate_design,
    generate_design,
    optimize_responses,
)
from process_improve.experiments.analysis import build_formula
from process_improve.experiments.designs_constrained import ConstrainedOptions
from process_improve.experiments.designs_mixture_constrained import (
    _drop_redundant_rows,
    _fixed_blends,
    _unique_rows,
    _user_blends,
    constrained_mixture_design,
    extreme_vertices,
    mixture_candidates,
    mixture_inequalities,
    scheffe_matrix,
    scheffe_model,
)

# A bounded three-component formulation, used throughout.
BOUNDED = [
    Factor(name="x1", type="mixture", low=0.1, high=0.5),
    Factor(name="x2", type="mixture", low=0.1, high=0.7),
    Factor(name="x3", type="mixture", low=0.05, high=0.3),
]
CAP = Constraint(expression="x1 + x2 <= 0.85")
FULL = [Factor(name=n, type="mixture") for n in "ABC"]


def _feasible(x: np.ndarray, factors: list[Factor], constraints: list[Constraint] | None = None) -> np.ndarray:
    return DesignRegion(factors, constraints).feasible(x, tol=1e-7)


# ---------------------------------------------------------------------------
# A ratio of components, which is linear once multiplied through by its denominator
# ---------------------------------------------------------------------------

RATIOS = [
    ("x1 / x2 <= 2.5", "x1 <= 2.5*x2"),
    ("2.5 >= x1 / x2", "x1 <= 2.5*x2"),
    ("x1 / x2 >= 0.4", "x1 >= 0.4*x2"),
    ("0.4 <= x1 / x2 <= 2.5", "0.4*x2 <= x1 <= 2.5*x2"),
    ("x1 / (x2 + x3) <= 2", "x1 <= 2*(x2 + x3)"),
    ("2 * x1 / x2 <= 5", "2*x1 <= 5*x2"),
    ("x1 / x2 <= x3 / x2", "x1 <= x3"),
]


def _limits(factors: list[Factor], expression: str) -> tuple[np.ndarray, np.ndarray]:
    return mixture_inequalities(factors, [Constraint(expression=expression)])


class TestRatioOfComponents:
    @pytest.mark.parametrize(("ratio", "flat"), RATIOS)
    def test_a_ratio_is_the_limit_it_gives_when_multiplied_through(self, ratio: str, flat: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the ratio is never divided out where its denominator is zero
            rows, bounds = _limits(BOUNDED, ratio)
        want_rows, want_bounds = _limits(BOUNDED, flat)
        np.testing.assert_allclose(rows, want_rows, atol=1e-12)
        np.testing.assert_allclose(bounds, want_bounds, atol=1e-12)

    @pytest.mark.parametrize("design_type", [None, "d_optimal"])
    def test_every_run_of_a_design_keeps_the_ratio(self, design_type: str | None) -> None:
        ratio = Constraint(expression="0.5 <= x1 / x2 <= 1.5")
        budget = None if design_type is None else 10
        runs = generate_design(BOUNDED, design_type=design_type, budget=budget, constraints=[ratio], random_state=1)
        share = runs.design["x1"] / runs.design["x2"]
        assert share.min() >= 0.5 - 1e-9
        assert share.max() <= 1.5 + 1e-9
        assert share.max() == pytest.approx(1.5)  # the limit binds: without it x1 / x2 reaches 5

    def test_a_ratio_beside_a_process_factor(self) -> None:
        factors = [*BOUNDED, Factor(name="T", low=20, high=80)]
        ratio = Constraint(expression="x1 / x2 <= 1.5")
        runs = generate_design(factors, budget=20, constraints=[ratio], random_state=1)
        assert (runs.design["x1"] / runs.design["x2"]).max() <= 1.5 + 1e-9

    @pytest.mark.parametrize("factors", [BOUNDED, [*BOUNDED, Factor(name="T", low=20, high=80)]])
    def test_a_region_states_the_limit_it_holds(self, factors: list[Factor]) -> None:
        region = DesignRegion(factors, [Constraint(expression="x1 / x2 <= 2.5")])
        assert region.linear_forms() == [({"x1": 1.0, "x2": -2.5}, None, 0.0)]

    def test_a_component_named_outside_nfkc(self) -> None:
        """Python's parser writes a name in its NFKC form, so the multiplied-through text holds T for U+FF34."""
        wide = [Factor(name="\uff34", type="mixture", low=0.1, high=0.6), *BOUNDED[1:]]
        region = DesignRegion(wide, [Constraint(expression="\uff34 / x2 <= 2.5")])
        assert region.linear_forms() == [({"\uff34": 1.0, "x2": -2.5}, None, 0.0)]

    def test_a_denominator_that_reaches_zero_is_refused_with_the_limit_to_write(self) -> None:
        free = [Factor(name=n, type="mixture") for n in ("x1", "x2", "x3")]
        with pytest.raises(ValueError, match=r"divides by 'x2', which falls to 0 .* as 'x1 <= 2\.5 \* x2'\."):
            _limits(free, "x1 / x2 <= 2.5")

    def test_a_denominator_that_turns_negative_is_refused_without_a_limit_to_write(self) -> None:
        with pytest.raises(ValueError, match=r"divides by 'x2 - 0\.5', which falls to -0\.4 .* above zero\.$"):
            _limits(BOUNDED, "x1 / (x2 - 0.5) <= 2")

    @pytest.mark.parametrize(
        "expression", ["x1 / x2 <= x3", "x1 / x2 <= x1 / x3", "x1 / x2 * 2 <= 5", "x1 / (x2 * x3) <= 2"]
    )
    def test_a_ratio_that_is_not_linear_when_multiplied_through_is_refused(self, expression: str) -> None:
        with pytest.raises(ValueError, match=r"not linear in the mixture proportions.*'x1 / x2 <= 2\.5'"):
            _limits(BOUNDED, expression)

    def test_a_division_by_a_number_is_read_as_written(self) -> None:
        """Linear as it stands, so it is not multiplied through: a negative divisor would turn it around."""
        rows, bounds = _limits(BOUNDED, "x1 / -2 >= -0.2")
        want_rows, want_bounds = _limits(BOUNDED, "x1 <= 0.4")
        np.testing.assert_allclose(rows, want_rows, atol=1e-12)
        np.testing.assert_allclose(bounds, want_bounds, atol=1e-12)


# ---------------------------------------------------------------------------
# Vertex enumeration and candidates
# ---------------------------------------------------------------------------


class TestExtremeVertices:
    def test_full_simplex_has_the_pure_components_as_vertices(self) -> None:
        vertices = extreme_vertices(*mixture_inequalities(FULL, None))
        assert {tuple(v) for v in vertices} == {(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)}

    def test_one_component_has_its_single_blend_as_the_vertex_when_the_limits_allow_it(self) -> None:
        """#999: with one component the only blend is x1 = 1; a limit keeps it or leaves no vertex."""
        one = [Factor(name="x1", type="mixture")]
        np.testing.assert_array_equal(extreme_vertices(*mixture_inequalities(one, None)), [[1.0]])
        kept = extreme_vertices(*mixture_inequalities(one, [Constraint(expression="x1 <= 1")]))
        np.testing.assert_array_equal(kept, [[1.0]])
        assert extreme_vertices(*mixture_inequalities(one, [Constraint(expression="x1 <= 0.5")])).shape == (0, 1)

    @pytest.mark.parametrize("constraints", [None, [CAP], [CAP, Constraint(expression="x1 >= 2*x3")]])
    def test_every_linear_optimum_is_attained_at_a_vertex(self, constraints: list[Constraint] | None) -> None:
        """A linear objective over a polytope is optimized at a vertex, so the LP optimum must be one of ours."""
        a_mat, b_vec = mixture_inequalities(BOUNDED, constraints)
        vertices = extreme_vertices(a_mat, b_vec)
        assert _feasible(vertices, BOUNDED, constraints).all()
        for c in np.random.default_rng(0).normal(size=(25, 3)):
            lp = linprog(c, A_ub=a_mat, b_ub=b_vec, A_eq=np.ones((1, 3)), b_eq=[1.0], bounds=(None, None))
            assert lp.status == 0
            assert (vertices @ c).min() == pytest.approx(lp.fun, abs=1e-9)

    def test_two_nearly_parallel_constraints_keep_every_vertex(self) -> None:
        """#973: they cross at B = 0.25, and each holds the region on one side of it.

        At its default tolerance the linear program found one of them implied by the other, and the
        region lost the two vertices that need it.
        """
        cuts = [Constraint(expression="A + B <= 0.5"), Constraint(expression="A + 1.0000001*B <= 0.500000025")]
        vertices = extreme_vertices(*mixture_inequalities(FULL, cuts))
        b_at_a_zero = 0.500000025 / 1.0000001
        want = [[0, 0, 1], [0.5, 0, 0.5], [0.25, 0.25, 0.5], [0, b_at_a_zero, 1 - b_at_a_zero]]
        np.testing.assert_allclose(sorted(vertices.tolist()), sorted(want), rtol=0, atol=1e-9)

    def test_two_rows_dropped_as_implied_do_not_filter_out_the_vertices(self) -> None:
        """#973: each lower bound on B is implied to within 1e-9, but the vertices miss the lower one by more."""
        factors = [FULL[0], Factor(name="B", type="mixture", low=0.25), FULL[2]]
        cuts = [Constraint(expression="B >= 0.2499999993"), Constraint(expression="B >= 0.2499999986")]
        vertices = extreme_vertices(*mixture_inequalities(factors, cuts))
        np.testing.assert_allclose(sorted(vertices.tolist()), [[0, 0.25, 0.75], [0, 1, 0], [0.75, 0.25, 0]], atol=1e-8)

    def test_vertices_closer_than_the_tolerance_are_one_blend(self) -> None:
        """#973: ``A + B <= 3e-10`` leaves three vertices equal to 9 decimals: one blend to within 1e-9.

        Kept apart, every constraint was active at all three, so the region had no edges and a linear
        design of four blends equal to 9 decimals was returned. It is one blend now, and refused as one.
        """
        cut = [Constraint(expression="A + B <= 3e-10")]
        vertices = extreme_vertices(*mixture_inequalities(FULL, cut))
        np.testing.assert_allclose(vertices, [[0, 0, 1]], rtol=0, atol=1e-9)
        with pytest.raises(ValueError, match="one blend only"):
            generate_design(FULL, design_type="extreme_vertices", constraints=cut, model_type="linear")
        wider = extreme_vertices(*mixture_inequalities(FULL, [Constraint(expression="A + B <= 2e-9")]))
        assert len(wider) == 3  # more than 1e-9 apart: three vertices still

    @pytest.mark.parametrize(
        ("factors", "constraints"),
        [
            (FULL, ["A + B <= 3e-10"]),
            ([Factor(name=n, type="mixture", low=low) for n, low in zip("ABC", (0.2, 0.3, 0.5), strict=True)], None),
        ],
        ids=["narrower than the tolerance", "lower bounds that sum to 1"],
    )
    def test_the_mixture_design_refuses_a_region_of_one_blend(self, factors, constraints) -> None:
        """#973: every run would be that one blend, and no model could be estimated from them."""
        with pytest.raises(ValueError, match="leave one blend only"):
            generate_design(factors, constraints=constraints, model_type="linear")

    def test_a_row_within_the_tolerance_of_a_row_dropped_is_kept(self) -> None:
        """#973: each row is held against the rows kept before it, in order, and not against the rows dropped."""
        rows = np.array([[0, 0, 1], [0, 0.8e-9, 1 - 0.8e-9], [0, 1.6e-9, 1 - 1.6e-9], [0, 0, 1]])
        np.testing.assert_array_equal(_unique_rows(rows), rows[[0, 2]])

    def test_edge_midpoints_lie_on_the_boundary(self) -> None:
        a_mat, b_vec = mixture_inequalities(BOUNDED, [CAP])
        candidates = mixture_candidates(a_mat, b_vec)
        slack = candidates["edge_midpoint"] @ a_mat.T - b_vec
        assert np.all(np.isclose(slack, 0.0, atol=1e-9).any(axis=1))  # at least one constraint active
        assert len(candidates["edge_midpoint"]) == len(candidates["vertex"])  # a polygon: as many edges as vertices


class TestInputErrors:
    def test_bounds_that_cannot_sum_to_one(self) -> None:
        tight = [Factor(name=n, type="mixture", low=0.4, high=0.9) for n in "ABC"]
        with pytest.raises(ValueError, match=r"lower bounds sum to 1\.2"):
            mixture_inequalities(tight, None)

    def test_nonlinear_constraint_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not linear"):
            mixture_inequalities(BOUNDED, [Constraint(expression="x1 * x2 <= 0.1", type="nonlinear")])

    def test_conflicting_constraints(self) -> None:
        with pytest.raises(ValueError, match="No mixture satisfies"):
            constrained_mixture_design(BOUNDED, None, [Constraint(expression="x3 >= 0.5")])

    def test_mixing_mixture_and_process_factors(self) -> None:
        """Components beside a process factor make a mixture-process region (see tests/test_mixture_process.py)."""
        assert DesignRegion([*BOUNDED, Factor(name="T", low=0, high=1)]).kind == "mixture_process"

    def test_unknown_mixture_model(self) -> None:
        with pytest.raises(
            ValueError,
            match=(
                r"^Unknown mixture model 'quartic'; "
                r"choose from scheffe_linear, scheffe_quadratic, scheffe_special_cubic, scheffe_cubic\.$"
            ),
        ):
            scheffe_model("quartic")

    def test_too_many_vertex_systems_are_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The vertex enumeration solves one system per subset of constraints; past the cap it stops and says why."""
        from process_improve.experiments import designs_mixture_constrained

        monkeypatch.setattr(designs_mixture_constrained, "MAX_VERTEX_SUBSETS", 1)
        with pytest.raises(
            ValueError, match=r"^Enumerating the vertices needs \d+ linear solves .* more than the limit of 1\."
        ):
            extreme_vertices(*mixture_inequalities(BOUNDED, [CAP]))

    @pytest.mark.parametrize(
        ("blends", "message"),
        [
            pytest.param(
                pd.DataFrame({"x1": [0.3], "x2": [0.5]}),
                r"^candidates is missing columns for mixture components: \['x3'\]\.$",
                id="missing-component",
            ),
            pytest.param(
                pd.DataFrame({"x1": ["a lot"], "x2": [0.5], "x3": [0.2]}),
                r"^candidates has missing or non-numeric proportions\.$",
                id="text-proportion",
            ),
            pytest.param(
                pd.DataFrame({"x1": [0.9], "x2": [0.05], "x3": [0.05]}),
                r"^No candidate blend satisfies the component bounds and constraints\.$",
                id="no-feasible-blend",
            ),
        ],
    )
    def test_unusable_user_candidates_are_refused(self, blends: pd.DataFrame, message: str) -> None:
        options = ConstrainedOptions(model_type="scheffe_linear", candidates=blends)
        with pytest.raises(ValueError, match=message):
            constrained_mixture_design(BOUNDED, None, options=options)

    def test_too_few_distinct_user_blends_cannot_support_the_model(self) -> None:
        """Two feasible blends, repeated, cannot fit the six-term quadratic model."""
        blends = pd.DataFrame({"x1": [0.3, 0.4], "x2": [0.5, 0.4], "x3": [0.2, 0.2]})
        options = ConstrainedOptions(model_type="scheffe_quadratic", candidates=blends)
        with pytest.raises(
            ValueError,
            match=(
                r"^The constrained mixture region cannot support a scheffe_quadratic model \(6 terms\): "
                r"it has too few distinct blends\."
            ),
        ):
            constrained_mixture_design(BOUNDED, None, options=options, random_state=0)


@pytest.mark.parametrize(("digits", "n_kept"), [(5, 60), (3, 57)])
def test_candidates_given_to_five_decimals_on_a_limit_are_kept(digits: int, n_kept: int) -> None:
    """Fat parts of 0.4 / 3, given to five decimals, total 0.39999 and meet ``>= 0.4`` (#1742); to three, they do not.

    Three of the sixty blends have the three fats equal at a total of 0.4.
    """
    names = ["butter", "palm", "shea", "flour", "sugar"]
    blends = pd.DataFrame(
        [
            [total * x / 3 for x in fats] + [(1 - total) * x / 2 for x in rest]
            for total in (0.4, 0.6)
            for fats in itertools.product(range(4), repeat=3)
            for rest in itertools.product(range(3), repeat=2)
            if sum(fats) == 3 and sum(rest) == 2
        ],
        columns=names,
    ).round(digits)
    blends = blends.div(blends.sum(axis=1), axis=0) if digits == 3 else blends
    options = ConstrainedOptions(model_type="scheffe_linear", candidates=blends, criterion="i_optimal")
    factors = [Factor(name=name, type="mixture") for name in names]
    _, meta = constrained_mixture_design(
        factors, 8, [Constraint(expression="butter + palm + shea >= 0.4")], options=options, random_state=0
    )
    assert (meta["n_candidates_supplied"], meta["n_candidates"]) == (60, n_kept)


FATS = [Factor(name=name, type="mixture") for name in ["butter", "palm", "shea", "flour", "sugar"]]


def _given(rows: list, factors: list[Factor] = FATS, rule: str = "butter + palm + shea >= 0.4") -> tuple:
    """Return the candidates kept, as the design uses them, and their labels; none when every one is dropped."""
    candidates = pd.DataFrame(rows, columns=[f.name for f in factors])
    try:
        return _user_blends(factors, candidates, *_limits(factors, rule))
    except ValueError as err:
        if "No candidate blend satisfies" not in str(err):
            raise
        return np.empty((0, len(factors))), []


class TestBlendsGivenRounded:
    """A blend of five decimals or fewer meets a limit, and sums to 1, to its rounding (#1742)."""

    @pytest.mark.parametrize(
        ("fats", "kept"),
        [
            ((0.13333, 0.13333, 0.13333), True),  # 0.39999: each fat within 5e-6 of 0.4 / 3
            ((0.13333, 0.13333, 0.13332), False),  # 0.39998: past what rounding moves three fats
            ((0.1333299, 0.1333299, 0.1333302), False),  # 0.39999 in seven decimals: not rounded, so exact
        ],
    )
    def test_a_blend_within_its_rounding_of_a_limit_is_kept(self, fats: tuple, kept: bool) -> None:
        _, labels = _given([[*fats, 0.3, 0.7 - sum(fats)], [0.2] * 5])
        assert labels == ([0, 1] if kept else [1])

    def test_a_kept_blend_is_moved_onto_the_limit_by_the_least(self) -> None:
        given = np.array([0.13333, 0.13333, 0.13333, 0.3, 0.30001])
        blends, _ = _given([given, [0.2, 0.2, 0.2, 0.4, 0.0]])
        moved = blends[0]
        assert moved[:3].sum() == pytest.approx(0.4, abs=1e-12)
        assert moved.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.abs(moved - given).max() < 1e-5
        np.testing.assert_array_equal(blends[1], [0.2, 0.2, 0.2, 0.4, 0.0])  # inside: as given, its zero too
        assert DesignRegion(FATS, [Constraint(expression="butter + palm + shea >= 0.4")]).feasible(blends).all()

    def test_a_proportion_at_its_min_when_used_is_not_moved_below_it(self) -> None:
        factors = [*FATS[:3], Factor(name="flour", type="mixture", min_when_used=0.3), FATS[4]]
        blends, labels = _given([[0.13333, 0.13333, 0.13333, 0.3, 0.30001]], factors)
        assert labels == [0]
        assert blends[0, 3] == 0.3
        assert blends[0, :3].sum() == pytest.approx(0.4, abs=1e-12)

    def test_a_blend_that_only_a_trace_could_move_onto_the_limit_is_dropped(self) -> None:
        """Flour sits at its min_when_used and sugar reaches its own: no proportion is left to make up the sum."""
        factors = [
            *FATS[:3],
            Factor(name="flour", type="mixture", min_when_used=0.59999),
            Factor(name="sugar", type="mixture", min_when_used=0.000022),
        ]
        _, labels = _given([[0.13333, 0.13333, 0.13333, 0.59999, 0.00003], [0.2, 0.2, 0.2, 0.4, 0.0]], factors)
        assert labels == [1]

    def test_a_tiny_limit_is_not_widened_for_a_blend_that_is_not_rounded(self) -> None:
        """A catalyst capped at 10 ppm: 14 ppm in a blend of six decimals is past the cap; 10 ppm in five is not."""
        factors = [Factor(name="a", type="mixture"), Factor(name="b", type="mixture"), Factor(name="c", type="mixture")]
        _, labels = _given([[0.5, 0.499986, 0.000014], [0.5, 0.49999, 0.00001]], factors, "c <= 0.00001")
        assert labels == [1]

    def test_six_proportions_of_five_decimals_may_sum_to_their_rounding(self) -> None:
        """Six sixths written as 0.16667 sum to 1.00002, which their rounding allows; in seven decimals it does not."""
        factors = [Factor(name=name, type="mixture") for name in "abcdef"]
        frame = pd.DataFrame([[0.16667] * 6], columns=list("abcdef"))
        assert len(_given(frame.to_numpy(), factors, "a <= 0.5")[0]) == 1
        assert _fixed_blends(factors, frame).shape == (1, 6)
        with pytest.raises(ValueError, match="Every fixed run must sum to 1"):
            _fixed_blends(factors, frame + 0.0000003)

    def test_an_equality_is_not_given_a_spread_by_the_rounding(self) -> None:
        """On an equality the linear model cannot be fitted; rounded candidates no longer make it seem to be."""
        rows = [
            [0.4 * x / 3 for x in fats] + [0.6 * x / 2 for x in rest]
            for fats in itertools.product(range(4), repeat=3)
            for rest in itertools.product(range(3), repeat=2)
            if sum(fats) == 3 and sum(rest) == 2
        ]
        options = ConstrainedOptions(
            "scheffe_linear",
            candidates=pd.DataFrame(rows, columns=[f.name for f in FATS]).round(5),
            criterion="a_optimal",
        )
        with pytest.raises(ValueError, match="cannot support a scheffe_linear model"):
            constrained_mixture_design(
                FATS, 10, [Constraint(expression="0.4 <= butter + palm + shea <= 0.4")], options, 0
            )


def test_a_single_inequality_is_never_dropped_as_redundant() -> None:
    """With nothing else to imply it, the one row stays, so the region keeps its only constraint."""
    a_mat, b_vec = _drop_redundant_rows(np.array([[1.0, 0.0]]), np.array([0.5]))
    np.testing.assert_array_equal(a_mat, [[1.0, 0.0]])
    np.testing.assert_array_equal(b_vec, [0.5])


def test_i_optimal_design_over_user_candidates_averages_over_those_blends() -> None:
    """With supplied candidates the I-criterion's region is the candidate set itself."""
    blends = pd.DataFrame(
        [(a, b, round(1 - a - b, 10)) for a in (0.1, 0.3, 0.5) for b in (0.1, 0.4, 0.7) if 0.05 <= 1 - a - b <= 0.3],
        columns=["x1", "x2", "x3"],
    )
    options = ConstrainedOptions(model_type="scheffe_linear", candidates=blends, criterion="i_optimal")
    design, meta = constrained_mixture_design(BOUNDED, 5, options=options, random_state=0)
    assert meta["method"] == "i_optimal_user_candidates"
    assert np.allclose(design.sum(axis=1), 1.0)
    supplied = {tuple(row) for row in blends.to_numpy()}
    assert all(tuple(row) in supplied for row in design)


# ---------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------


class TestDesigns:
    def test_extreme_vertices_design_on_the_full_simplex_is_the_simplex_centroid(self) -> None:
        """With no bounds, vertices + edge midpoints + centroid are the degree-2 simplex-centroid points."""
        design, meta = constrained_mixture_design(FULL, None, options=ConstrainedOptions("quadratic"))
        expected = {(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (1 / 3, 1 / 3, 1 / 3)}
        assert {tuple(np.round(r, 9)) for r in design} == {tuple(np.round(r, 9)) for r in expected}
        assert meta["method"] == "extreme_vertices"

    @pytest.mark.parametrize("model", ["scheffe_linear", "scheffe_quadratic", "scheffe_special_cubic"])
    def test_d_optimal_runs_are_feasible_blends(self, model: str) -> None:
        design, meta = constrained_mixture_design(BOUNDED, 14, [CAP], ConstrainedOptions(model), random_state=0)
        assert design.shape == (14, 3)
        np.testing.assert_allclose(design.sum(axis=1), 1.0)
        assert _feasible(design, BOUNDED, [CAP]).all()
        assert np.linalg.matrix_rank(scheffe_matrix(design, model)) == scheffe_matrix(design[:1], model).shape[1]
        assert meta["constraints_enforced"] is True

    def test_budget_below_the_model_is_refused(self) -> None:
        """A budget the caller gave is a limit: 3 runs for a 6-term model raise instead of growing (#957)."""
        with pytest.raises(
            ValueError, match=r"budget=3 run\(s\) cannot estimate the scheffe_quadratic model, which has 6"
        ):
            constrained_mixture_design(BOUNDED, 3, None, ConstrainedOptions("scheffe_quadratic"), random_state=0)

    def test_generate_design_picks_the_constrained_path_for_bounded_components(self) -> None:
        result = generate_design(BOUNDED)
        assert result.design_type == "mixture"
        assert result.metadata["method"] == "extreme_vertices"
        assert result.metadata["region"]["kind"] == "mixture"
        np.testing.assert_allclose(result.design_actual[["x1", "x2", "x3"]].sum(axis=1), 1.0)

    def test_d_optimal_request_with_mixture_factors_uses_the_mixture_engine(self) -> None:
        result = generate_design(BOUNDED, design_type="d_optimal", budget=10, constraints=[CAP], random_state=1)
        assert result.metadata["method"] == "d_optimal_extreme_vertices"
        assert _feasible(result.design[["x1", "x2", "x3"]].to_numpy(dtype=float), BOUNDED, [CAP]).all()

    @pytest.mark.parametrize(
        "candidates", [None, [[0.3, 0.5, 0.2], [0.5, 0.4, 0.1], [0.2, 0.7, 0.1], [0.45, 0.25, 0.3]]]
    )
    def test_without_a_budget_there_is_room_beside_the_runs_already_made(self, candidates: list | None) -> None:
        """One blend made ten times estimates one of the three coefficients: two runs more are needed."""
        made = pd.DataFrame([[0.3, 0.5, 0.2]] * 10, columns=["x1", "x2", "x3"])
        given = None if candidates is None else pd.DataFrame(candidates, columns=["x1", "x2", "x3"])
        options = ConstrainedOptions("scheffe_linear", fixed_runs=made, candidates=given)
        design, meta = constrained_mixture_design(BOUNDED, None, options=options, random_state=0)
        assert design.shape == (12, 3)
        assert meta["n_fixed_runs"] == 10

    def test_unbounded_mixture_keeps_the_simplex_centroid(self) -> None:
        assert generate_design(FULL).metadata["method"] == "simplex_centroid"


# ---------------------------------------------------------------------------
# Scheffé analysis
# ---------------------------------------------------------------------------


@pytest.fixture
def fitted_mixture() -> tuple:
    result = generate_design(BOUNDED, budget=12, constraints=[CAP], random_state=3)
    x = result.design[["x1", "x2", "x3"]].astype(float)
    y = 10 * x.x1 + 6 * x.x2 + 4 * x.x3 + 12 * x.x1 * x.x2 + np.random.default_rng(1).normal(0, 0.05, len(x))
    return result, x, y.rename("y")


def test_build_formula_for_scheffe_models() -> None:
    assert build_formula("y", ["A", "B", "C"], "scheffe_linear") == "y ~ -1 + A + B + C"
    assert build_formula("y", ["A", "B", "C"], "scheffe_quadratic") == "y ~ -1 + (A + B + C) ** 2"
    assert build_formula("y", ["A", "B", "C"], "scheffe_special_cubic") == "y ~ -1 + (A + B + C) ** 3"


def test_scheffe_fit_reports_a_centred_r_squared(fitted_mixture: tuple) -> None:
    """No intercept is fitted, but sum(x) = 1 carries one implicitly: R2 and df_model must be centered."""
    _, x, y = fitted_mixture
    summary = analyze_experiment(x, y, model="scheffe_quadratic", analysis_type="coefficients")["model_summary"]
    assert summary["n_terms"] == 6
    assert summary["df_model"] == 5
    design = scheffe_matrix(x.to_numpy(), "scheffe_quadratic")
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    assert summary["r_squared"] == pytest.approx(1 - (residual**2).sum() / ((y - y.mean()) ** 2).sum())


# ---------------------------------------------------------------------------
# DesignRegion
# ---------------------------------------------------------------------------


class TestDesignRegion:
    def test_round_trip_through_metadata(self) -> None:
        region = DesignRegion(BOUNDED, [CAP])
        again = DesignRegion.from_dict(region.to_dict())
        assert again.kind == "mixture"
        assert [c.expression for c in again.constraints] == ["x1 + x2 <= 0.85"]

    def test_mixture_samples_are_uniform_blends_inside_the_region(self) -> None:
        region = DesignRegion(BOUNDED, [CAP])
        points = region.sample(5000, np.random.default_rng(0))
        assert points.shape == (5000, 3)
        assert region.feasible(points).all()
        # Uniform in the polygon: the sample mean approaches the area centroid, which lies inside the hull.
        assert region.feasible(points.mean(axis=0, keepdims=True)).all()

    def test_box_region_codes_actual_constraints(self) -> None:
        region = DesignRegion(
            [Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)],
            [Constraint(expression="3*T + 5*D <= 600")],
        )
        assert region.feasible(np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -0.5]])).tolist() == [False, True, True]
        assert region.is_constrained

    def test_a_region_too_thin_for_rejection_is_still_sampled(self) -> None:
        """Half a part in a trillion of the square: hit-and-run from the boundary points takes over."""
        region = DesignRegion([Factor(name=n, low=0, high=1) for n in "AB"], [Constraint(expression="A + B <= 1e-6")])
        points = region.sample(100, np.random.default_rng(0))
        assert region.feasible(points).all()
        assert len(np.unique(points.round(15), axis=0)) > 50  # spread out, not one repeated seed


# ---------------------------------------------------------------------------
# Evaluation over the region
# ---------------------------------------------------------------------------


class TestEvaluateOverRegion:
    @pytest.fixture
    def heat_design(self) -> object:
        factors = [Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)]
        heat = Constraint(expression="3*T + 5*D <= 600")
        return generate_design(factors, budget=10, constraints=[heat], model_type="quadratic")

    def test_recorded_region_is_used_by_default(self, heat_design: object) -> None:
        """The cut-off corner dominates the cube's worst case; inside the region the design is far better."""
        kwargs = {"model": "quadratic", "metric": "g_efficiency", "n_samples": 20_000}
        inside = evaluate_design(heat_design, **kwargs)["g_efficiency"]
        cube = evaluate_design(heat_design, region="cuboidal", **kwargs)["g_efficiency"]
        assert inside > 5 * cube

    def test_fds_names_the_region(self, heat_design: object) -> None:
        assert evaluate_design(heat_design, model="quadratic", metric="fds", n_samples=2000)["fds"]["region"] == (
            "constrained"
        )

    def test_mixture_design_defaults_to_scheffe_quadratic(self) -> None:
        result = generate_design(BOUNDED, budget=10, random_state=0)
        metrics = evaluate_design(result, metric=["d_efficiency", "average_prediction_variance"], n_samples=5000)
        assert metrics["d_efficiency"] > 0
        assert metrics["average_prediction_variance"] is not None

    def test_explicit_region_on_a_dataframe(self) -> None:
        design = pd.DataFrame(
            constrained_mixture_design(BOUNDED, 10, None, random_state=0)[0], columns=["x1", "x2", "x3"]
        )
        metrics = evaluate_design(
            design, model="scheffe_quadratic", metric="g_efficiency", region=DesignRegion(BOUNDED)
        )
        assert 0 < metrics["g_efficiency"] <= 100

    def test_region_with_unknown_factor(self) -> None:
        design = pd.DataFrame({"A": [0.2, 0.5, 0.8], "B": [0.8, 0.5, 0.2]})
        with pytest.raises(ValueError, match="not columns of the design"):
            evaluate_design(
                design, model="scheffe_linear", metric="average_prediction_variance", region=DesignRegion(BOUNDED)
            )


# ---------------------------------------------------------------------------
# Optimization inside the region
# ---------------------------------------------------------------------------

HEAT_FACTORS = [Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)]
HEAT_REGION = DesignRegion(HEAT_FACTORS, [Constraint(expression="3*T + 5*D <= 600")])
# y = 60 + 8T + 6D - 2T^2 - 3D^2 in coded units: its unconstrained maximum is the forbidden corner (1, 1).
HEAT_MODEL = {
    "response_name": "y",
    "factor_names": ["T", "D"],
    "coefficients": [
        {"term": "Intercept", "coefficient": 60.0},
        {"term": "T", "coefficient": 8.0},
        {"term": "D", "coefficient": 6.0},
        {"term": "I(T ** 2)", "coefficient": -2.0},
        {"term": "I(D ** 2)", "coefficient": -3.0},
    ],
}
MAXIMISE = [{"response": "y", "goal": "maximize", "low": 40, "high": 75}]


def _heat_y(x: np.ndarray) -> np.ndarray:
    return 60 + 8 * x[:, 0] + 6 * x[:, 1] - 2 * x[:, 0] ** 2 - 3 * x[:, 1] ** 2


class TestOptimizeInRegion:
    def test_desirability_optimum_respects_the_constraint(self) -> None:
        free = optimize_responses([HEAT_MODEL], MAXIMISE)["desirability"]
        inside = optimize_responses([HEAT_MODEL], MAXIMISE, region=HEAT_REGION)["desirability"]
        assert not HEAT_REGION.feasible(np.array([list(free["optimal_coded"].values())]))[0]
        x = np.array([list(inside["optimal_coded"].values())])
        assert inside["within_region"] is True
        # No feasible point does better: compare with a dense sample of the region.
        best_sampled = _heat_y(HEAT_REGION.sample(20_000, np.random.default_rng(0))).max()
        assert _heat_y(x)[0] >= best_sampled - 1e-3

    def test_mixture_optimum_sums_to_one(self, fitted_mixture: tuple) -> None:
        result, x, y = fitted_mixture
        coefs = analyze_experiment(x, y, model="scheffe_quadratic", analysis_type="coefficients")["coefficients"]
        model = {"response_name": "y", "coefficients": coefs, "factor_names": ["x1", "x2", "x3"]}
        region = DesignRegion.from_dict(result.metadata["region"])
        goal = [{"response": "y", "goal": "maximize", "low": 5, "high": 12}]
        out = optimize_responses([model], goal, region=region)["desirability"]
        blend = np.array([list(out["optimal_coded"].values())])
        assert blend.sum() == pytest.approx(1.0)
        assert out["within_region"] is True

    def test_pareto_front_points_are_feasible(self) -> None:
        second = {**HEAT_MODEL, "response_name": "cost", "coefficients": [{"term": "T", "coefficient": 1.0}]}
        goals = [*MAXIMISE, {"response": "cost", "goal": "minimize"}]
        front = optimize_responses([HEAT_MODEL, second], goals, method="pareto_front", region=HEAT_REGION)
        points = np.array([[p["coded"]["T"], p["coded"]["D"]] for p in front["pareto_front"]["front"]])
        assert HEAT_REGION.feasible(points, tol=1e-6).all()

    def test_other_methods_warn_and_ignore_the_region(self) -> None:
        # A UserWarning, not a log record, since the caller has to act on it; it points at the call.
        with pytest.warns(UserWarning, match="ignored by 'stationary_point'") as record:
            optimize_responses([HEAT_MODEL], method="stationary_point", region=HEAT_REGION)
        assert record[0].filename == __file__

    def test_region_must_match_the_model_factors(self) -> None:
        with pytest.raises(ValueError, match="do not match"):
            optimize_responses([HEAT_MODEL], MAXIMISE, region=DesignRegion(BOUNDED))
