# (c) Kevin Dunn, 2010-2026. MIT License.
"""analyze_experiment(weights=...): a fit by weighted least squares (#801 F3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from process_improve.experiments import analyze_experiment
from process_improve.experiments._tools.analyze_experiment import AnalyzeExperimentInput, analyze_experiment_tool

#: A 2^2 factorial run twice, each response the average of ``n`` readings, so its variance is sigma^2 / n.
_RUNS = pd.DataFrame(
    {
        "A": np.tile([-1.0, 1.0], 4),
        "B": np.repeat([-1.0, 1.0], 4),
        "n": [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0],
    }
)
_RUNS["y"] = (
    10 + 2 * _RUNS.A - _RUNS.B + 0.5 * _RUNS.A * _RUNS.B + np.random.default_rng(5).normal(0, 1, 8) / _RUNS.n**0.5
)
_WLS = smf.wls("y ~ A * B", _RUNS, weights=_RUNS.n).fit()


def _analyze(runs: pd.DataFrame = _RUNS, **kwargs: object) -> dict:
    return analyze_experiment(runs, response_column="y", model="interactions", weights="n", **kwargs)


@pytest.mark.parametrize(
    ("weights", "slope"),
    [
        (np.ones_like, lambda x, y: (x @ y) / (x @ x)),  # constant variance
        (lambda x: 1 / x, lambda x, y: y.sum() / x.sum()),  # variance proportional to x
        (lambda x: 1 / x**2, lambda x, y: np.mean(y / x)),  # standard deviation proportional to x
    ],
)
def test_the_three_weightings_of_a_slope_through_the_origin(weights, slope):
    """Box, Hunter and Hunter's Appendix 14D: each weighting gives its own closed-form slope."""
    x = np.array([1.0, 2.0, 3.0, 5.0, 8.0])
    y = np.array([2.3, 3.9, 6.4, 9.6, 16.8])
    runs = pd.DataFrame({"x": x, "y": y, "w": weights(x)})
    found = analyze_experiment(
        runs, response_column="y", model="y ~ x - 1", analysis_type="coefficients", coding="actual", weights="w"
    )
    assert found["coefficients"][0]["coefficient"] == pytest.approx(slope(x, y))


def test_averages_weighted_by_their_counts_give_the_fit_of_every_reading():
    readings = _RUNS.loc[_RUNS.index.repeat(_RUNS.n.astype(int))].reset_index(drop=True)
    readings["y"] += np.random.default_rng(1).normal(0, 0.1, len(readings))
    averages = readings.groupby(["A", "B", "n"], as_index=False, sort=False)["y"].mean()
    every = analyze_experiment(
        readings.drop(columns="n"), response_column="y", model="interactions", analysis_type="coefficients"
    )
    weighted = _analyze(averages, analysis_type="coefficients")
    assert [c["coefficient"] for c in weighted["coefficients"]] == pytest.approx(
        [c["coefficient"] for c in every["coefficients"]]
    )


def test_the_model_summary_is_of_the_weighted_fit():
    summary = _analyze(analysis_type="coefficients")["model_summary"]
    assert summary["weights"] == "n"
    assert summary["mse_residual"] == pytest.approx(_WLS.mse_resid)  # the variance of a run of weight 1
    assert summary["r_squared"] == pytest.approx(_WLS.rsquared)
    assert summary["log_likelihood"] == pytest.approx(_WLS.llf)
    assert summary["ss_total"] == pytest.approx(_WLS.centered_tss)  # about the weighted mean
    assert summary["ss_total_uncorrected"] == pytest.approx(_WLS.uncentered_tss)
    assert summary["ss_mean"] == pytest.approx(_WLS.uncentered_tss - _WLS.centered_tss)
    assert summary["ss_model"] == pytest.approx(_WLS.ess)
    assert summary["ss_model_uncorrected"] == pytest.approx(_RUNS.n @ _WLS.fittedvalues**2)
    assert summary["ss_residual"] == pytest.approx(_WLS.ssr)


def test_the_prediction_r_squared_leaves_each_weighted_run_out():
    press = 0.0
    for i in range(len(_RUNS)):
        left = _RUNS.drop(index=i)
        fit = smf.wls("y ~ A * B", left, weights=left.n).fit()
        press += _RUNS.n[i] * (_RUNS.y[i] - fit.predict(_RUNS.iloc[[i]]).iloc[0]) ** 2
    summary = _analyze(analysis_type="coefficients")["model_summary"]
    assert summary["r_squared_pred"] == pytest.approx(1 - press / _WLS.centered_tss)


def test_the_average_fitted_variance_averages_each_runs_own():
    exog, unscaled = _WLS.model.exog, _WLS.normalized_cov_params.to_numpy()
    each = np.einsum("ij,jk,ik->i", exog, unscaled, exog) * _WLS.mse_resid
    summary = _analyze(analysis_type="coefficients")["model_summary"]
    assert summary["average_fitted_variance"] == pytest.approx(each.mean())


def test_the_coefficients_effects_and_anova_are_weighted():
    found = _analyze(analysis_type=["coefficients", "effects", "anova", "significance", "confidence_intervals"])
    assert [c["coefficient"] for c in found["coefficients"]] == pytest.approx(_WLS.params.to_list())
    assert [c["std_error"] for c in found["coefficients"]] == pytest.approx(_WLS.bse.to_list())
    assert list(found["effects"].values()) == pytest.approx((2 * _WLS.params[1:]).to_list())
    without_interaction = smf.wls("y ~ A + B", _RUNS, weights=_RUNS.n).fit()
    interaction = next(row for row in found["anova_table"] if row["source"] == "A:B")
    assert interaction["sum_sq"] == pytest.approx(without_interaction.ssr - _WLS.ssr)


def test_a_new_point_is_predicted_as_one_run_of_weight_1():
    point = pd.DataFrame({"A": [0.5], "B": [-0.2]})
    found = _analyze(analysis_type="prediction", new_points=point)["predictions"][0]
    expected = _WLS.get_prediction(point).summary_frame(alpha=0.05).iloc[0]
    assert found["predicted"] == pytest.approx(expected["mean"])
    assert (found["pi_low"], found["pi_high"]) == pytest.approx((expected["obs_ci_lower"], expected["obs_ci_upper"]))


def test_aliased_terms_are_tested_once_on_the_weighted_fit():
    half = pd.DataFrame({"A": [-1.0, 1, -1, 1], "B": [-1.0, -1, 1, 1]}).assign(C=lambda d: d.A * d.B)
    runs = pd.concat([half, half], ignore_index=True).assign(n=[1.0, 2, 3, 4, 2, 1, 4, 3])
    runs["y"] = 5 + runs.A + 2 * runs.C + np.random.default_rng(2).normal(0, 0.5, 8)
    found = _analyze(runs, analysis_type="anova")
    main_effects = smf.wls("y ~ A + B + C", runs, weights=runs.n).fit()
    residual = next(row for row in found["anova_table"] if row["source"] == "Residual")
    assert residual["sum_sq"] == pytest.approx(main_effects.ssr)


def test_blocks_are_taken_out_of_the_weighted_total():
    runs = _RUNS.assign(Block=[1, 1, 2, 2, 1, 1, 2, 2])  # orthogonal to A, B and A:B
    summary = _analyze(runs, analysis_type="coefficients")["model_summary"]
    blocks_only = smf.wls("y ~ C(Block)", runs, weights=runs.n).fit()
    assert summary["ss_blocks"] == pytest.approx(blocks_only.ess)
    full = smf.wls("y ~ A * B + C(Block)", runs, weights=runs.n).fit()
    assert summary["r_squared_without_blocks"] == pytest.approx(1 - full.ssr / blocks_only.ssr)


def test_the_weights_column_is_not_a_factor_and_a_run_without_a_weight_is_left_out():
    runs = _RUNS.assign(n=_RUNS.n.where(_RUNS.index != 7))
    with pytest.warns(UserWarning, match=r"1 run\(s\) with a missing"):
        found = _analyze(runs, analysis_type="coefficients")
    assert found["factor_names"] == ["A", "B"]
    assert found["model_summary"]["n_obs"] == 7


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"analysis_type": "lack_of_fit"}, "'lack_of_fit' cannot use weights"),
        ({"analysis_type": ["anova", "residual_diagnostics", "box_cox"]}, "'residual_diagnostics', 'box_cox' cannot"),
        ({"analysis_type": "coefficients", "transform": "box_cox"}, "transform='box_cox'"),
    ],
)
def test_an_analysis_that_works_from_the_runs_unweighted_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _analyze(**kwargs)


@pytest.mark.parametrize(
    ("runs", "weights", "error", "message"),
    [
        (_RUNS, "m", ValueError, "The weights column 'm' is not in the data"),
        (_RUNS, 3, TypeError, "weights must name a column"),
        (_RUNS.assign(n=_RUNS.n - 1), "n", ValueError, "Every weight in 'n' must be a positive number"),
        (_RUNS.assign(n=np.inf), "n", ValueError, "must be a positive number"),
    ],
)
def test_weights_that_are_not_a_column_of_positive_numbers_are_refused(runs, weights, error, message):
    with pytest.raises(error, match=message):
        analyze_experiment(runs, response_column="y", analysis_type="coefficients", weights=weights)


def test_the_tool_passes_the_weights_on():
    spec = AnalyzeExperimentInput(
        design_matrix=_RUNS.to_dict("records"),
        response_column="y",
        model="interactions",
        analysis_type="coefficients",
        weights="n",
    )
    result = analyze_experiment_tool(spec)
    assert result["model_summary"]["mse_residual"] == pytest.approx(_WLS.mse_resid)
