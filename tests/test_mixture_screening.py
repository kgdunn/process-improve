"""Snee and Marquardt's simplex screening design for mixtures (#1563), and the standard errors of the Cox effects."""

import itertools

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from process_improve.experiments import Factor, analyze_experiment, generate_design
from process_improve.experiments.designs_mixture import mixture_screening_design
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
        (components(3, x3={"high": 0.6}), {}, r"upper bounds of \['x3'\]"),
        (components(3, x1={"low": 0.2}, x2={"high": 0.7}), {}, r"upper bounds of \['x2'\]"),
        (components(3, x1={"min_when_used": 0.1}), {}, "min_when_used"),
        (components(3), {"constraints": ["x1 + x2 <= 0.8"]}, "constraints"),
        ([*components(3), Factor(name="T", low=20, high=40)], {}, r"process factors \['T'\] need an optimal design"),
        (components(3, x1={"low": 0.5}, x2={"low": 0.5}), {}, "lower bounds of the components sum to 1"),
        (components(3), {"model_type": "scheffe_quadratic"}, "for the Scheffé linear model"),
    ],
)
def test_a_region_other_than_a_simplex_is_refused(factors, options, match):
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
