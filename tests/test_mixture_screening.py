"""Snee and Marquardt's simplex screening design for mixtures (#1563), and the standard errors of the Cox effects."""

import itertools

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from process_improve.experiments import (
    Constraint,
    Factor,
    analyze_experiment,
    designs_mixture_constrained,
    generate_design,
)
from process_improve.experiments.designs_mixture import _distinct_d_optimal, mixture_screening_design
from process_improve.experiments.designs_mixture_constrained import extreme_vertices, mixture_inequalities
from process_improve.tool_spec import execute_tool_call


def components(q: int, **bounds: dict) -> list[Factor]:
    return [Factor(name=f"x{i + 1}", type="mixture", **bounds.get(f"x{i + 1}", {})) for i in range(q)]


@pytest.mark.parametrize("q", [3, 4, 6, 10])
def test_the_design_is_the_pure_axial_centroid_and_end_effect_blends(q):
    blends, meta = mixture_screening_design(components(q))
    eye = np.eye(q)
    expected = np.vstack([eye, (q * eye + 1) / (2 * q), np.full((1, q), 1 / q), (1 - eye) / (q - 1)])
    assert blends.shape == (3 * q + 1, q)
    np.testing.assert_allclose(blends, expected, atol=1e-12)
    np.testing.assert_allclose(blends.sum(axis=1), 1.0)
    assert len(np.unique(blends.round(12), axis=0)) == 3 * q + 1
    assert meta == {"method": "simplex_screening", "model_type": "scheffe_linear"}


def test_four_blends_lie_on_each_components_cox_direction():
    """The end effect, the centroid, the axial check blend and the pure blend: the others in equal proportions."""
    q = 5
    blends, _ = mixture_screening_design(components(q))
    for i in range(q):
        others = np.delete(blends, i, axis=1)
        on_axis = np.isclose(others.max(axis=1), others.min(axis=1))
        assert sorted(blends[on_axis, i].round(12)) == [0.0, 0.2, 0.6, 1.0]


def test_generate_design_makes_it_in_proportions():
    result = generate_design(components(4), design_type="mixture_screening", random_state=0)
    assert result.design_type == "mixture_screening"
    assert result.n_runs == 13
    actual = result.design_actual[["x1", "x2", "x3", "x4"]].to_numpy()
    expected, _ = mixture_screening_design(components(4))
    assert sorted(map(tuple, actual.round(12))) == sorted(map(tuple, expected.round(12)))
    assert result.metadata["method"] == "simplex_screening"


def test_a_budget_below_its_runs_is_refused():
    with pytest.raises(ValueError, match="13"):
        generate_design(components(4), design_type="mixture_screening", budget=12)


def test_lower_bounds_give_the_design_in_l_pseudocomponents():
    """Blends are low + (1 - sum(low)) z: they keep their bounds and sum to 1, and a bound that does not cut is kept."""
    bounds = {"x1": {"low": 0.1}, "x2": {"low": 0.2, "high": 0.9}, "x3": {"high": 0.7}}
    blends, _ = mixture_screening_design(components(3, **bounds))
    plain, _ = mixture_screening_design(components(3))
    np.testing.assert_allclose(blends, np.array([0.1, 0.2, 0.0]) + 0.7 * plain)
    np.testing.assert_allclose(blends.sum(axis=1), 1.0)
    assert blends[:, 1].max() == pytest.approx(0.9)
    assert blends[:, 2].max() == pytest.approx(0.7)


@pytest.mark.parametrize(
    ("factors", "options", "match"),
    [
        (components(2), {}, "3 components or more; got 2"),
        (components(3, x1={"min_when_used": 0.1}), {}, "min_when_used"),
        (components(3, x1={"min_when_used": 0.1}, x3={"high": 0.6}), {}, r"upper bounds of \['x3'\]"),
        (components(4), {"constraints": ["count_nonzero(x1, x2, x3, x4) <= 2"]}, "constraints make another region"),
        ([*components(3), Factor(name="T", low=20, high=40)], {}, r"process factors \['T'\] need an optimal design"),
        (components(3, x1={"low": 0.5}, x2={"low": 0.5}), {}, "lower bounds of the components sum to 1"),
        (components(3), {"model_type": "scheffe_quadratic"}, "for the Scheffé linear model"),
    ],
)
def test_a_region_in_pieces_and_other_requests_are_refused(factors, options, match):
    with pytest.raises(ValueError, match=match):
        generate_design(factors, design_type="mixture_screening", **options)


def test_a_process_factor_is_refused_by_the_function_too():
    with pytest.raises(ValueError, match="every factor to be a mixture component"):
        mixture_screening_design([*components(3), Factor(name="T", low=20, high=40)])


def _fit(q: int, coefficients: list[float], noise: float, seed: int, bounds: dict | None = None):
    names = [f"x{i + 1}" for i in range(q)]
    blends, _ = mixture_screening_design(components(q, **(bounds or {})))
    runs = pd.DataFrame(blends, columns=names)
    y = blends @ np.array(coefficients) + np.random.default_rng(seed).normal(0, noise, len(blends))
    found = analyze_experiment(runs, pd.Series(y, name="y"), model="scheffe_linear", analysis_type="effects")
    return blends, y, found


def test_each_effect_and_its_standard_error_are_the_contrast_of_the_linear_fit():
    """The effect from left out to pure is b_i minus the mean of the other b; its variance is c' V c."""
    q, coefficients = 5, [12.0, 8.0, 8.0, 4.0, 8.0]
    blends, y, found = _fit(q, coefficients, noise=0.5, seed=3)
    direct = sm.OLS(y, blends).fit()
    for i in range(q):
        contrast = np.full(q, -1.0 / (q - 1))
        contrast[i] = 1.0
        assert found["effects"][f"x{i + 1}"] == pytest.approx(contrast @ direct.params)
        assert found["effect_std_errors"][f"x{i + 1}"] == pytest.approx(
            np.sqrt(contrast @ direct.cov_params() @ contrast)
        )
        assert found["effect_range"][f"x{i + 1}"] == pytest.approx([0.0, 1.0])


def test_without_noise_the_effects_are_the_true_ones():
    _, _, found = _fit(4, [10.0, 6.0, 4.0, 4.0], noise=0.0, seed=0)
    assert found["effects"] == pytest.approx({"x1": 10 - 14 / 3, "x2": 6 - 6, "x3": 4 - 20 / 3, "x4": 4 - 20 / 3})


def test_under_lower_bounds_each_effect_is_taken_inside_the_region():
    """The Cox direction in the proportions, through the centroid (0.3, 0.5, 0.2), stops where x2 reaches 0.3."""
    bounds = {"x1": {"low": 0.1}, "x2": {"low": 0.3}}
    _, _, found = _fit(3, [10.0, 6.0, 4.0], noise=0.0, seed=0, bounds=bounds)
    assert found["effect_reference"] == pytest.approx({"x1": 0.3, "x2": 0.5, "x3": 0.2})
    # x2 = 0.5 (1 - x1) / 0.7 >= 0.3 holds up to x1 = 0.58; the others' ratio 5:2 gives 10 - (5 * 6 + 2 * 4) / 7.
    assert found["effect_range"]["x1"] == pytest.approx([0.1, 0.58])
    assert found["effects"]["x1"] == pytest.approx(0.48 * (10 - 38 / 7))
    # With noise, the standard error is that of the contrast between the span's two blends.
    blends, y, noisy = _fit(3, [10.0, 6.0, 4.0], noise=0.5, seed=4, bounds=bounds)
    contrast = 0.48 * np.array([1.0, -5 / 7, -2 / 7])
    direct = sm.OLS(y, blends).fit()
    assert noisy["effect_std_errors"]["x1"] == pytest.approx(np.sqrt(contrast @ direct.cov_params() @ contrast))


def test_a_prior_sigma_gives_the_standard_errors_even_of_a_saturated_fit():
    """With sigma, an effect's variance is sigma squared times c' (X'X)^-1 c, as for the coefficients."""
    blends, y, _ = _fit(4, [10.0, 6.0, 4.0, 4.0], noise=0.5, seed=5)
    runs = pd.DataFrame(blends, columns=["x1", "x2", "x3", "x4"])
    found = analyze_experiment(runs, pd.Series(y, name="y"), model="scheffe_linear", analysis_type="effects", sigma=0.5)
    contrast = np.array([1.0, -1 / 3, -1 / 3, -1 / 3])
    expected = 0.5 * np.sqrt(contrast @ np.linalg.inv(blends.T @ blends) @ contrast)
    assert found["effect_std_errors"]["x1"] == pytest.approx(expected)
    saturated = analyze_experiment(
        pd.DataFrame(np.eye(3), columns=["x1", "x2", "x3"]),
        pd.Series([3.0, 2.0, 1.0], name="y"),
        model="scheffe_linear",
        analysis_type="effects",
        sigma=1.0,
    )
    assert saturated["effect_std_errors"]["x1"] == pytest.approx(np.sqrt(1.5))


def test_an_effect_the_model_cannot_evaluate_at_its_span_has_no_standard_error():
    """A term that is 0/0 at a span's end gives NaN there, and the other effects are still reported."""
    blends, _ = mixture_screening_design(components(3))
    runs = pd.DataFrame(blends, columns=["x1", "x2", "x3"])
    runs["y"] = blends @ [10.0, 6.0, 4.0] + np.random.default_rng(1).normal(0, 0.3, len(blends))
    found = analyze_experiment(
        runs, response_column="y", model="x1 + x2 + x3 + I(x1*x2/(x1 + x2)) - 1", analysis_type="effects"
    )
    assert np.isnan(found["effects"]["x3"])
    assert found["effect_std_errors"]["x3"] is None
    assert np.isfinite(found["effects"]["x1"])
    assert found["effect_std_errors"]["x1"] > 0


@pytest.mark.filterwarnings("ignore:The design matrix is rank-deficient")
def test_an_effect_the_design_cannot_estimate_has_no_standard_error():
    """Four components under unequal lower bounds and a quadratic model of rank 8 out of 10."""
    bounds = {"x1": {"low": 0.1}, "x2": {"low": 0.2}}
    blends, _ = mixture_screening_design(components(4, **bounds))
    runs = pd.DataFrame(blends, columns=["x1", "x2", "x3", "x4"])
    y = pd.Series(blends @ [10.0, 6.0, 4.0, 4.0] + np.random.default_rng(2).normal(0, 0.3, len(blends)), name="y")
    with pytest.warns(RuntimeWarning, match="rank 8"):
        found = analyze_experiment(runs, y, model="scheffe_quadratic", analysis_type="effects")
    assert None in found["effect_std_errors"].values()


def test_no_standard_error_without_degrees_of_freedom():
    """A saturated fit: the effects are reported, their standard errors are None."""
    runs = pd.DataFrame(np.eye(3), columns=["x1", "x2", "x3"])
    found = analyze_experiment(
        runs, pd.Series([3.0, 2.0, 1.0], name="y"), model="scheffe_linear", analysis_type="effects"
    )
    assert found["effects"]["x1"] == pytest.approx(1.5)
    assert found["effect_std_errors"] == {"x1": None, "x2": None, "x3": None}


def test_a_quadratic_fit_reports_standard_errors_too():
    """Any Scheffé model: the effect is a contrast of its coefficients, and its standard error follows."""
    q = 3
    blends, _ = mixture_screening_design(components(q))
    names = ["x1", "x2", "x3"]
    pairs = list(itertools.combinations(range(q), 2))
    y = blends @ [10.0, 6.0, 4.0] + sum(8.0 * blends[:, i] * blends[:, j] for i, j in pairs)
    y = y + np.random.default_rng(0).normal(0, 0.3, len(y))
    found = analyze_experiment(
        pd.DataFrame(blends, columns=names), pd.Series(y, name="y"), model="scheffe_quadratic", analysis_type="effects"
    )
    terms = np.hstack([blends, np.column_stack([blends[:, i] * blends[:, j] for i, j in pairs])])
    direct = sm.OLS(y, terms).fit()
    pure, left_out = np.array([1.0, 0, 0, 0, 0, 0]), np.array([0, 0.5, 0.5, 0, 0, 0.25])
    contrast = pure - left_out
    assert found["effects"]["x1"] == pytest.approx(contrast @ direct.params)
    assert found["effect_std_errors"]["x1"] == pytest.approx(np.sqrt(contrast @ direct.cov_params() @ contrast))


def test_the_tool_makes_it():
    out = execute_tool_call(
        "generate_design",
        {"factors": [{"name": f"x{i}", "type": "mixture"} for i in range(1, 5)], "design_type": "mixture_screening"},
    )
    assert out["n_runs"] == 13


# ---------------------------------------------------------------------------
# A region that upper bounds or constraints cut: the extreme-vertices screening design
# ---------------------------------------------------------------------------

#: The eight components of Snee and Marquardt's example 5.1, with their lower and upper bounds.
_EIGHT = {
    "x1": (0.10, 0.45), "x2": (0.05, 0.50), "x3": (0.0, 0.10), "x4": (0.0, 0.10),
    "x5": (0.10, 0.60), "x6": (0.05, 0.20), "x7": (0.0, 0.05), "x8": (0.0, 0.05),
}  # fmt: skip
#: The 16 vertices of the design the paper ran (its Table 4).
_PUBLISHED = np.array(
    [
        [0.10, 0.50, 0.00, 0.00, 0.10, 0.20, 0.05, 0.05],
        [0.10, 0.05, 0.00, 0.00, 0.55, 0.20, 0.05, 0.05],
        [0.10, 0.50, 0.00, 0.10, 0.10, 0.20, 0.00, 0.00],
        [0.15, 0.05, 0.00, 0.10, 0.60, 0.05, 0.05, 0.00],
        [0.10, 0.05, 0.10, 0.00, 0.55, 0.20, 0.00, 0.00],
        [0.10, 0.50, 0.10, 0.10, 0.10, 0.05, 0.00, 0.05],
        [0.10, 0.05, 0.10, 0.10, 0.55, 0.05, 0.00, 0.05],
        [0.40, 0.05, 0.10, 0.10, 0.10, 0.20, 0.05, 0.00],
        [0.35, 0.05, 0.10, 0.10, 0.10, 0.20, 0.05, 0.05],
        [0.30, 0.50, 0.00, 0.00, 0.10, 0.05, 0.00, 0.05],
        [0.10, 0.50, 0.10, 0.00, 0.20, 0.05, 0.05, 0.00],
        [0.45, 0.05, 0.00, 0.00, 0.45, 0.05, 0.00, 0.00],
        [0.45, 0.20, 0.00, 0.10, 0.10, 0.05, 0.05, 0.05],
        [0.45, 0.15, 0.00, 0.10, 0.10, 0.20, 0.00, 0.00],
        [0.45, 0.25, 0.10, 0.00, 0.10, 0.05, 0.05, 0.00],
        [0.45, 0.10, 0.10, 0.00, 0.10, 0.20, 0.00, 0.05],
    ]
)


def _eight() -> list[Factor]:
    return [Factor(name=name, type="mixture", low=low, high=high) for name, (low, high) in _EIGHT.items()]


def _region_vertices(factors: list[Factor], constraints: list | None = None) -> np.ndarray:
    return extreme_vertices(*mixture_inequalities(factors, constraints))


def _is_row_of(rows: np.ndarray, points: np.ndarray) -> np.ndarray:
    return (np.abs(rows[:, None, :] - points[None, :, :]).max(axis=2) < 1e-9).any(axis=1)


def _limits(*expressions: str) -> list[Constraint]:
    return [Constraint(expression=expression) for expression in expressions]


def _d_criterion(blends: np.ndarray) -> float:
    """Return the paper's ``|(X'X)^-1|^(1/q)``, which a better design makes smaller."""
    return float(np.linalg.det(np.linalg.inv(blends.T @ blends)) ** (1 / blends.shape[1]))


class TestTheEightComponentExample:
    """Section 5.1 of the paper: 182 vertices, of which 16 were run."""

    def test_the_region_has_the_vertices_the_paper_counts(self):
        vertices = _region_vertices(_eight())
        assert len(vertices) == 182
        assert _is_row_of(_PUBLISHED, vertices).all()

    def test_the_default_is_q_plus_ten_runs_of_distinct_vertices_and_their_centroid(self):
        blends, metadata = mixture_screening_design(_eight(), random_state=1)
        chosen, centroid = blends[:-1], blends[-1]
        assert len(blends) == 8 + 10
        assert len(np.unique(chosen.round(9), axis=0)) == 17
        assert _is_row_of(chosen, _region_vertices(_eight())).all()
        assert centroid == pytest.approx(chosen.mean(axis=0))
        np.testing.assert_allclose(blends.sum(axis=1), 1.0)
        low, high = np.array(list(_EIGHT.values())).T
        assert ((blends >= low - 1e-9) & (blends <= high + 1e-9)).all()
        assert metadata["method"] == "extreme_vertices_screening"
        assert metadata["model_type"] == "scheffe_linear"
        assert metadata["n_vertices"] == 182
        assert metadata["vertices_sampled"] is False

    def test_the_statistics_are_those_the_paper_judges_a_design_by(self):
        """The largest prediction variance at a vertex, 1.0 or less, and 100 q / (n d), 50% or more."""
        blends, metadata = mixture_screening_design(_eight(), random_state=1)
        vertices = _region_vertices(_eight())
        variance = np.einsum("ij,jk,ik->i", vertices, np.linalg.inv(blends.T @ blends), vertices)
        assert metadata["max_prediction_variance"] == pytest.approx(variance.max())
        assert metadata["g_efficiency"] == pytest.approx(100 * 8 / (18 * variance.max()))
        assert metadata["max_prediction_variance"] <= 1.0
        assert metadata["g_efficiency"] >= 50.0

    def test_the_papers_own_design_has_the_statistics_it_prints(self):
        """Of its 16 vertices: a largest prediction variance of 0.61 and a G-efficiency of 82%."""
        vertices = _region_vertices(_eight())
        variance = np.einsum("ij,jk,ik->i", vertices, np.linalg.inv(_PUBLISHED.T @ _PUBLISHED), vertices).max()
        assert variance == pytest.approx(0.61, abs=0.005)
        assert 100 * 8 / (16 * variance) == pytest.approx(82, abs=0.5)

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_sixteen_vertices_are_as_good_as_the_sixteen_the_paper_ran(self, seed):
        blends, _ = mixture_screening_design(_eight(), budget=17, random_state=seed)
        assert len(blends) == 17
        assert _d_criterion(blends[:-1]) <= _d_criterion(_PUBLISHED)

    def test_the_same_seed_gives_the_same_design(self):
        first, _ = mixture_screening_design(_eight(), random_state=5)
        again, _ = mixture_screening_design(_eight(), random_state=np.random.default_rng(5))
        np.testing.assert_array_equal(first, again)

    def test_generate_design_makes_it_to_a_budget(self):
        result = generate_design(_eight(), design_type="mixture_screening", budget=20, random_state=1)
        assert result.n_runs == 20
        assert result.metadata["method"] == "extreme_vertices_screening"
        np.testing.assert_allclose(result.design_actual[list(_EIGHT)].sum(axis=1), 1.0)

    def test_the_effects_are_read_through_the_designs_own_centroid(self):
        result = generate_design(_eight(), design_type="mixture_screening", random_state=1)
        blends = result.design_actual[list(_EIGHT)]
        y = blends.to_numpy() @ np.arange(1.0, 9.0) + np.random.default_rng(0).normal(0, 0.1, len(blends))
        found = analyze_experiment(
            blends, pd.Series(y, name="y"), model="scheffe_linear", analysis_type="effects", effect_direction="piepel"
        )
        centroid, _ = mixture_screening_design(_eight(), random_state=1)
        assert list(found["effect_reference"].values()) == pytest.approx(centroid[-1])
        assert all(error > 0 for error in found["effect_std_errors"].values())


def test_a_region_with_few_vertices_gives_them_all():
    """Piepel's (1982) region has four vertices: the design is those and their centroid, whatever the budget."""
    bounds = {"x1": {"low": 0.1, "high": 0.7}, "x2": {"low": 0.1, "high": 0.2}, "x3": {"low": 0.1, "high": 0.8}}
    blends, metadata = mixture_screening_design(components(3, **bounds), budget=12)
    assert metadata["n_vertices"] == 4
    assert {tuple(row) for row in blends[:-1].round(9)} == {
        (0.1, 0.1, 0.8), (0.7, 0.1, 0.2), (0.1, 0.2, 0.7), (0.7, 0.2, 0.1)
    }  # fmt: skip
    assert blends[-1] == pytest.approx([0.40, 0.15, 0.45])


def test_a_constraint_cuts_the_region_too():
    """At least 0.4 of x1 and x2 together: the vertex of x3 alone gives way to two on that limit."""
    blends, metadata = mixture_screening_design(components(3), _limits("x1 + x2 >= 0.4"))
    assert (blends[:, 0] + blends[:, 1] >= 0.4 - 1e-9).all()
    assert metadata["n_vertices"] == 4
    assert metadata["constraints"] == ["x1 + x2 >= 0.4"]
    assert generate_design(components(3), design_type="mixture_screening", constraints=["x1 + x2 >= 0.4"]).n_runs == 5


@pytest.mark.parametrize(
    ("factors", "options", "match"),
    [
        (components(3, x3={"high": 0.6}), {"budget": 4}, "needs 5 runs or more for 3 components"),
        (components(3, x1={"high": 0.2}, x2={"high": 0.2}, x3={"high": 0.2}), {}, "No mixture satisfies"),
        (components(3), {"constraints": _limits("x1 >= 0.7", "x2 >= 0.7")}, "No mixture satisfies all the constraints"),
        (components(3, x1={"high": 0.2}, x2={"high": 0.3}, x3={"high": 0.5}), {}, "leave one blend only"),
        (components(3), {"constraints": _limits("x3 <= 0.5", "x3 >= 0.5")}, "leave 2 of the 3 free to vary: x3 cannot"),
        ([*components(3, x3={"high": 0.6}), Factor(name="T", low=20, high=40)], {}, "every factor to be a mixture"),
    ],
)
def test_a_cut_region_the_design_cannot_cover_is_refused(factors, options, match):
    with pytest.raises(ValueError, match=match):
        mixture_screening_design(factors, **options)


def test_a_region_with_too_many_vertices_to_list_takes_those_linear_programs_reach(monkeypatch):
    monkeypatch.setattr(designs_mixture_constrained, "MAX_VERTEX_SUBSETS", 10)
    blends, metadata = mixture_screening_design(_eight(), random_state=1)
    assert metadata["vertices_sampled"] is True
    assert metadata["n_vertices"] < 182
    assert _is_row_of(blends[:-1], _region_vertices_listed()).all()


def _region_vertices_listed() -> np.ndarray:
    """Return every vertex of the eight-component region, whatever limit a test has set."""
    return designs_mixture_constrained.sampled_vertices(*mixture_inequalities(_eight(), None))


@pytest.mark.parametrize("n", [3, 4, 5])
def test_the_exchange_finds_the_best_distinct_subset(n):
    """Of the six vertices of a hexagon inside the triangle, against every subset in turn."""
    bounds = {name: {"low": 0.1, "high": 0.6} for name in ("x1", "x2", "x3")}
    vertices = _region_vertices(components(3, **bounds))
    assert len(vertices) == 6
    rows = _distinct_d_optimal(vertices, n, np.random.default_rng(0))
    assert len(set(rows.tolist())) == n
    best = max(np.linalg.det(vertices[list(s)].T @ vertices[list(s)]) for s in itertools.combinations(range(6), n))
    assert np.linalg.det(vertices[rows].T @ vertices[rows]) == pytest.approx(best)
    assert _distinct_d_optimal(vertices, 6, np.random.default_rng(0)).tolist() == list(range(6))


def test_the_tool_makes_the_design_of_a_cut_region():
    factors = [{"name": name, "type": "mixture", "low": low, "high": high} for name, (low, high) in _EIGHT.items()]
    out = execute_tool_call(
        "generate_design", {"factors": factors, "design_type": "mixture_screening", "budget": 14, "random_state": 2}
    )
    assert out["n_runs"] == 14


class TestARegionThatIsASimplex:
    """Bounds or constraints can leave a simplex: the design is the ``3q + 1`` blends in its own coordinates."""

    def test_a_constraint_that_is_a_lower_bound_gives_the_design_of_that_lower_bound(self):
        by_constraint, metadata = mixture_screening_design(components(4), _limits("x1 >= 0.1"))
        by_bound, _ = mixture_screening_design(components(4, x1={"low": 0.1}))
        assert metadata["method"] == "simplex_screening"
        assert metadata["constraints"] == ["x1 >= 0.1"]
        assert _is_row_of(by_constraint, by_bound).all()
        assert _is_row_of(by_bound, by_constraint).all()

    def test_a_constraint_that_cuts_nothing_leaves_the_simplex_design(self):
        blends, _ = mixture_screening_design(components(4), _limits("x1 + x2 <= 1"))
        assert _is_row_of(blends, mixture_screening_design(components(4))[0]).all()
        assert len(blends) == 13

    def test_upper_bounds_can_leave_an_inverted_simplex(self):
        """No component above a half: the triangle whose vertices are the three 50:50 blends."""
        half = {name: {"high": 0.5} for name in ("x1", "x2", "x3")}
        design = generate_design(components(3, **half), design_type="mixture_screening", random_state=1)
        blends = design.design_actual[["x1", "x2", "x3"]].to_numpy()
        assert design.n_runs == 10
        np.testing.assert_allclose(blends.sum(axis=1), 1.0)
        assert (blends <= 0.5 + 1e-9).all()
        assert (blends >= -1e-9).all()
        assert _is_row_of(np.array([[0.5, 0.5, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.25, 0.25, 0.5]]), blends).all()
        with pytest.raises(ValueError, match="gives 10 runs"):
            generate_design(components(3, **half), design_type="mixture_screening", budget=8)


def test_a_thin_region_does_not_keep_the_search_going():
    """A component with almost no range: the gains of the exchange are rounding, and it still ends."""
    bounds = {"x1": {"low": 0.1, "high": 0.10001}} | {f"x{i}": {"high": 0.5} for i in range(2, 6)}
    blends, metadata = mixture_screening_design(components(5, **bounds), budget=7, random_state=0)
    assert len(blends) == 7
    assert len(np.unique(blends.round(12), axis=0)) == 7
    assert metadata["max_prediction_variance"] > 0


def test_vertices_that_cannot_fit_a_component_held_at_one_value_screen_the_others():
    """Refused before #1989, with "use a smaller model" where there is none; the search now leaves ``x1`` out."""
    bounds = {f"x{i}": {"high": 0.4} for i in range(1, 7)}
    blends, metadata = mixture_screening_design(components(6, **bounds), _limits("x1 >= 0.2", "x1 <= 0.2"), budget=8)
    assert metadata["inestimable_columns"] == ["x1"]
    assert len(blends) == 8
    assert blends[:, 0] == pytest.approx(0.2)
    assert np.linalg.matrix_rank(blends[:, 1:]) == 5


def test_a_budget_counts_every_replicate_of_a_cut_region():
    """Seven blends twice in 14 runs; the largest prediction variance is the finished design's."""
    half = {f"x{i}": {"high": 0.5} for i in range(1, 6)}
    once = generate_design(components(5, **half), design_type="mixture_screening", budget=7, random_state=0)
    twice = generate_design(
        components(5, **half), design_type="mixture_screening", budget=14, n_replicates=2, random_state=0
    )
    assert (once.n_runs, twice.n_runs) == (7, 14)
    blends = twice.design_actual[[f"x{i}" for i in range(1, 6)]].to_numpy()
    assert len(np.unique(blends.round(9), axis=0)) == 7
    vertices = _region_vertices(components(5, **half))
    variance = np.einsum("ij,jk,ik->i", vertices, np.linalg.inv(blends.T @ blends), vertices).max()
    assert twice.metadata["max_prediction_variance"] == pytest.approx(variance)
    assert twice.metadata["max_prediction_variance"] == pytest.approx(once.metadata["max_prediction_variance"] / 2)
    assert twice.metadata["g_efficiency"] == pytest.approx(100 * 5 / (14 * variance))
