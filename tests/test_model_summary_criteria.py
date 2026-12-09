"""The overall F test and the likelihood criteria in ``analyze_experiment``'s model summary."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments.analysis import analyze_experiment

# Montgomery's 2^2 with three replicates (Table 6.1): reactant concentration A, catalyst B, yield.
RUNS = pd.DataFrame(
    {
        "A": [-1, 1, -1, 1] * 3,
        "B": [-1, -1, 1, 1] * 3,
        "y": [28, 36, 18, 31, 25, 32, 19, 30, 27, 32, 23, 29],
    }
)


def _summary(model: str) -> dict:
    return analyze_experiment(RUNS, response_column="y", model=model, analysis_type="coefficients", coding="actual")[
        "model_summary"
    ]


def test_the_overall_f_test_compares_the_model_with_the_intercept_alone():
    found = _summary("y ~ A + B + A:B")
    y = RUNS["y"].to_numpy(dtype=float)
    x = np.column_stack([np.ones(12), RUNS["A"], RUNS["B"], RUNS["A"] * RUNS["B"]])
    fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    regression, residual = float(((fitted - y.mean()) ** 2).sum()), float(((y - fitted) ** 2).sum())
    f = (regression / 3) / (residual / 8)
    assert found["f_statistic"] == pytest.approx(f)
    assert found["f_p_value"] == pytest.approx(stats.f.sf(f, 3, 8))


def test_the_aics_differ_by_a_constant_and_rank_models_alike():
    full, reduced = _summary("y ~ A + B + A:B"), _summary("y ~ A + B")
    n = 12
    for found, p in ((full, 4), (reduced, 3)):
        rss = found["mse_residual"] * found["df_residual"]
        assert found["aic_step"] == pytest.approx(n * np.log(rss / n) + 2 * p)  # R's step and extractAIC
        assert found["log_likelihood"] == pytest.approx(-n / 2 * (np.log(2 * np.pi * rss / n) + 1))
        assert found["aic"] == pytest.approx(-2 * found["log_likelihood"] + 2 * (p + 1))  # R's AIC
        assert found["bic"] == pytest.approx(-2 * found["log_likelihood"] + np.log(n) * (p + 1))
        assert found["aic"] - found["aic_step"] == pytest.approx(n * (np.log(2 * np.pi) + 1) + 2)
    assert (full["aic"] < reduced["aic"]) == (full["aic_step"] < reduced["aic_step"])


def test_without_an_intercept_the_f_test_is_against_zero():
    """With no intercept, and columns that do not span one, R tests the model against zero."""
    found = _summary("y ~ A + B - 1")
    y = RUNS["y"].to_numpy(dtype=float)
    x = RUNS[["A", "B"]].to_numpy(dtype=float)
    fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    f = (float(fitted @ fitted) / 2) / (float(((y - fitted) ** 2).sum()) / 10)
    assert found["f_statistic"] == pytest.approx(f)


def test_the_corrected_aic_adds_the_small_sample_term_and_is_none_where_it_is_undefined():
    found, n, k = _summary("y ~ A + B + A:B"), 12, 5  # four coefficients and the error variance
    assert found["aicc"] == pytest.approx(found["aic"] + 2 * k * (k + 1) / (n - k - 1))
    few = analyze_experiment(RUNS.iloc[:4], response_column="y", model="y ~ A + B", coding="actual")
    assert few["model_summary"]["aicc"] is None  # n - k - 1 = 4 - 4 - 1 < 0


def test_the_press_and_the_residual_standard_deviation():
    """PRESS sums the squared deleted residuals, e / (1 - h): each run predicted by a fit without it."""
    found = _summary("y ~ A + B + A:B")
    x = np.column_stack([np.ones(12), RUNS["A"], RUNS["B"], RUNS["A"] * RUNS["B"]])
    y = RUNS["y"].to_numpy(dtype=float)
    residuals = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    leverage = np.diag(x @ np.linalg.inv(x.T @ x) @ x.T)
    assert found["press"] == pytest.approx(float(((residuals / (1 - leverage)) ** 2).sum()))
    assert found["press"] == pytest.approx(70.5)  # every leverage is 1/3, so PRESS is 9/4 of the 31.33 residual SS
    assert found["std_dev_residual"] == pytest.approx(np.sqrt(found["mse_residual"]))


def test_a_saturated_fit_has_neither():
    found = analyze_experiment(
        RUNS.iloc[:4], response_column="y", model="y ~ A + B + A:B", analysis_type="coefficients", coding="actual"
    )["model_summary"]
    assert found["std_dev_residual"] is None
    assert found["press"] is None


def test_a_run_of_leverage_one_in_real_units_has_no_press():
    """A saturated 2^3 in the factors' units: rounding leaves each left-out residual near 0 over near 0."""
    cube = np.array([[a, b, c] for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)], dtype=float)
    runs = pd.DataFrame(cube * [25, 0.5, 7.5] + [175, 2.0, 37.5], columns=["Temp", "Press", "Time"])
    runs["y"] = np.round(np.random.default_rng(0).normal(60, 8, 8), 1)
    found = analyze_experiment(runs, response_column="y", model="y ~ Temp*Press*Time", analysis_type="coefficients")
    assert found["model_summary"]["press"] is None


@pytest.mark.filterwarnings("ignore")  # the rank and rounded-blend warnings this case raises by design
def test_an_aliased_term_leaves_a_rounded_mixture_s_percents_as_they_were():
    """Blends rounded to 3 decimals sum to 1 only after rounding; the alias chain's refit keeps their constant."""
    blends = np.round([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], [1 / 3] * 3], 3)
    half = [[-1, -1, 1], [1, -1, -1], [-1, 1, -1], [1, 1, 1]]  # z3 = z1 z2
    runs = pd.DataFrame([[*b, *z] for b in blends for z in half], columns=["A", "B", "C", "z1", "z2", "z3"])
    runs["y"] = runs[["A", "B", "C"]].to_numpy() @ [10, 20, 15] + 2 * runs["z1"]
    runs["y"] += np.random.default_rng(7).normal(0, 0.5, len(runs))
    residual = {}
    for extra in ("", " + z1:z2"):
        model = f"y ~ A + B + C + z1 + z2 + z3{extra} - 1"
        table = analyze_experiment(runs, response_column="y", model=model, analysis_type="anova")["anova_table"]
        residual[extra] = next(row["percent_of_total"] for row in table if row["source"] == "Residual")
    assert residual[" + z1:z2"] == pytest.approx(residual[""])


def test_each_anova_row_gives_its_percent_of_the_total_sum_of_squares():
    table = analyze_experiment(RUNS, response_column="y", model="y ~ A + B + A:B", analysis_type="anova")["anova_table"]
    percent = {row["source"]: row["percent_of_total"] for row in table}
    assert percent["A"] == pytest.approx(100 * 208.333 / 323, rel=1e-5)
    assert sum(percent.values()) == pytest.approx(100.0)  # the model rows and the residual make up the total


@pytest.mark.parametrize(("sigma", "alpha"), [(None, 0.05), (2.0, 0.10)])
def test_the_effect_limits_are_the_standard_error_times_the_t_or_bonferroni_value(sigma, alpha):
    """Three effects, eight residual df; with a known sigma the normal distribution gives the values."""
    result = analyze_experiment(
        RUNS,
        response_column="y",
        model="y ~ A + B + A:B",
        analysis_type="effects",
        sigma=sigma,
        significance_level=alpha,
    )
    limits, errors = result["effect_limits"], result["effect_std_errors"]
    critical = stats.norm.ppf if sigma else lambda q: stats.t.ppf(q, 8)
    assert limits["df"] == (None if sigma else 8)
    assert (limits["alpha"], limits["n_effects"]) == (alpha, 3)
    assert limits["individual_critical"] == pytest.approx(critical(1 - alpha / 2))
    assert limits["bonferroni_critical"] == pytest.approx(critical(1 - alpha / 6))
    for name, error in errors.items():
        assert limits["individual"][name] == pytest.approx(limits["individual_critical"] * error)
        assert limits["bonferroni"][name] == pytest.approx(limits["bonferroni_critical"] * error)
