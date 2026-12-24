# (c) Kevin Dunn, 2010-2026. MIT License.
"""The Box-Cox plot draws the profile likelihood of the fitted model (Box and Cox, 1964).

``L(lambda) = -n/2 log(RSS(lambda)/n) + (lambda - 1) sum(log y)``, with RSS the residual sum of squares
of the model fitted to the transformed response. For the response alone it is ``scipy.stats.boxcox_llf``.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats

from process_improve.experiments import analyze_experiment
from process_improve.experiments.visualization.plots import create_plot


def _runs(seed: int = 1) -> pd.DataFrame:
    """Return a replicated 2 x 3 x 2 factorial with additive errors, so no transform is needed."""
    rows = list(itertools.product((150.0, 200.0), (1, 2, 3), ("new", "old"))) * 2
    runs = pd.DataFrame(rows, columns=["A", "B", "Cat"])
    runs["Block"] = np.arange(len(runs)) // 8 + 1
    a, noise = (runs["A"] - 175) / 25, np.random.default_rng(seed).normal(0, 1, len(runs))
    runs["y"] = 40 + 10 * a + 6 * runs["B"] + 5 * a * runs["B"] + 4 * (runs["Cat"] == "new") + noise
    return runs


def _spec(runs: pd.DataFrame, analysis: dict[str, Any] | None = None, **options: Any) -> Any:  # noqa: ANN401
    rows = runs.to_dict("records")
    return create_plot("box_cox", analysis_results=analysis, design_data=rows, response_column="y", **options).to_spec()


def _line(spec: Any) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN401
    data = spec.panels[0].layers[0].data
    return np.array([row["lambda"] for row in data]), np.array([row["log_likelihood"] for row in data])


@pytest.mark.parametrize(
    ("model", "same"),
    [
        ("A * B", None),
        ("interactions", "C(Block) + (A + B + Cat) ** 2"),
        ("A * Block + B", "A * C(Block) + B"),
        ("A * C(B) + np.log(B)", None),
    ],
)
def test_the_plot_is_the_profile_of_the_fitted_model(model: str, same: str | None) -> None:
    runs = _runs()
    if "Block" not in (same or model):
        runs = runs.drop(columns="Block")
    analysis = analyze_experiment(
        runs, response_column="y", model=model, analysis_type=["coefficients", "box_cox"], significance_level=0.05
    )
    spec = _spec(runs, analysis)
    found = analysis["box_cox"]
    assert spec.metadata["optimal_lambda"] == pytest.approx(found["lambda"], abs=1e-6)
    assert spec.title == "Box-Cox Transformation"

    lambdas, drawn = _line(spec)
    assert {-1.0, 0.0, 0.5, 1.0} <= set(lambdas)
    log_y = np.log(runs["y"])
    for lam in (-1.0, 0.0, 0.5, 1.0, 2.0):
        power = log_y if lam == 0 else (runs["y"] ** lam - 1) / lam
        residual = smf.ols(f"z ~ {same or model}", runs.assign(z=power)).fit().ssr
        expected = -len(runs) / 2 * np.log(residual / len(runs)) + (lam - 1) * log_y.sum()
        assert drawn[np.flatnonzero(lambdas == lam)[0]] == pytest.approx(expected, rel=1e-8)

    # The line of the interval meets the profile at the ends of the analysis's interval.
    bound = next(a.value for a in spec.panels[0].annotations if a.axis == "y")
    np.testing.assert_allclose(np.interp(found["lambda_ci"], lambdas, drawn), bound, atol=0.02)


def test_effects_do_not_call_for_a_transform() -> None:
    """The errors are additive, so no transform is needed; the response's own spread said an inverse power."""
    runs = _runs().drop(columns=["Block", "Cat"])
    runs["y"] = 20 + 8 * (a := (runs["A"] - 175) / 25) + 6 * (b := runs["B"] - 2) + 6 * a * b
    runs["y"] += np.random.default_rng(1).normal(0, 1, len(runs))
    analysis = analyze_experiment(runs, response_column="y", model="A * B", analysis_type="coefficients")
    fitted, alone = _spec(runs, analysis).metadata["optimal_lambda"], _spec(runs).metadata["optimal_lambda"]
    assert fitted == pytest.approx(1.0, abs=0.35)
    assert abs(alone - 1.0) > abs(fitted - 1.0)


@pytest.mark.parametrize("center", [True, False])
def test_coded_runs_are_put_back_in_the_units_of_the_formula(center: bool) -> None:
    """``np.log(T)`` is undefined at a coded 0 or -1: those runs were dropped, or broke the fit."""
    temperatures = (150.0, 175.0, 200.0) if center else (150.0, 200.0)
    runs = pd.DataFrame(
        list(itertools.product(temperatures, (10.0, 30.0), ("new", "old"))) * 3, columns=["T", "t", "L"]
    )
    runs["y"] = np.log(runs["T"]) * 20 + runs["t"] + np.random.default_rng(0).normal(0, 0.5, len(runs))
    analysis = analyze_experiment(
        runs, response_column="y", model="np.log(T) + t + L", analysis_type=["coefficients", "box_cox"]
    )
    coded = runs.assign(T=(runs["T"] - 175) / 25, t=(runs["t"] - 20) / 10, L=runs["L"].map({"new": -1, "old": 1}))
    for drawn in (runs, coded):
        assert _spec(drawn, analysis).metadata["optimal_lambda"] == pytest.approx(
            analysis["box_cox"]["lambda"], abs=1e-6
        )
    del analysis["factor_coding"]  # nothing gives the ranges
    assert _spec(runs, analysis).metadata["optimal_lambda"] == pytest.approx(analysis["box_cox"]["lambda"], abs=1e-6)
    with pytest.raises(ValueError, match="not those the model"):
        _spec(coded, analysis)


def test_runs_that_give_another_fit_are_refused_where_the_units_matter() -> None:
    runs = _runs().drop(columns=["Block", "Cat"]).assign(B=lambda d: d["B"] - 2.0)
    analysis = analyze_experiment(runs, response_column="y", model="A + np.exp(B)", analysis_type="box_cox")
    with pytest.raises(ValueError, match="its fit to them is another one"):  # np.exp is defined at any setting
        _spec(runs.assign(B=runs["B"] * 2), analysis)
    assert _spec(runs.iloc[:-3], analysis).title == "Box-Cox Transformation"  # some of the runs


@pytest.mark.parametrize("model", ["I(T ** 2) + t", "np.exp(T / 100) + t", "T:t", "T * t + I(T ** 2)"])
def test_coded_runs_never_give_another_lambda_than_the_analysis(model: str) -> None:
    """Only the last of these is the same model in coded units; nothing but the fit says which."""
    runs = pd.DataFrame(list(itertools.product((150.0, 175.0, 200.0), (10.0, 20.0, 30.0))) * 2, columns=["T", "t"])
    runs["y"] = 20 + runs["T"] ** 2 / 1000 + runs["t"] + np.random.default_rng(0).normal(0, 0.8, len(runs))
    coded = runs.assign(T=(runs["T"] - 175) / 25, t=(runs["t"] - 20) / 10)
    analysis = analyze_experiment(runs, response_column="y", model=model, analysis_type="box_cox")
    found = pytest.approx(analysis["box_cox"]["lambda"], abs=1e-5)
    assert _spec(runs, analysis).metadata["optimal_lambda"] == found
    if model == "T * t + I(T ** 2)":
        assert _spec(coded, analysis).metadata["optimal_lambda"] == found
    else:
        with pytest.raises(ValueError, match="its fit to them is another one"):
            _spec(coded, analysis)


def test_a_weighted_fit_is_refused_as_the_analysis_refuses_it() -> None:
    runs = _runs().assign(w=np.tile([1.0, 2.0], 12))
    asked = {"response_column": "y", "model": "A * B", "weights": "w"}
    with pytest.raises(ValueError, match="'box_cox' cannot use weights") as refused:
        analyze_experiment(runs, analysis_type="box_cox", **asked)
    with pytest.raises(ValueError, match="'box_cox' cannot use weights") as drawn:
        _spec(runs, analyze_experiment(runs, analysis_type="coefficients", **asked))
    assert str(drawn.value) == str(refused.value)


def test_the_response_alone_is_scipys_profile_and_says_so() -> None:
    y = np.random.default_rng(2).lognormal(3, 0.4, 30)
    spec = _spec(pd.DataFrame({"y": y}))
    assert spec.title == "Box-Cox Transformation of the Response Alone"
    lambdas, drawn = _line(spec)
    np.testing.assert_allclose(drawn, [stats.boxcox_llf(lam, y) for lam in lambdas], rtol=1e-9)
    assert spec.metadata["optimal_lambda"] == pytest.approx(stats.boxcox_normmax(y, method="mle"), abs=1e-4)


def test_a_transformed_fit_is_profiled_on_the_response_as_measured() -> None:
    runs = _runs().drop(columns="Block")
    plain, logged = (
        _spec(runs, analyze_experiment(runs, response_column="y", model="A * B", analysis_type="anova", transform=t))
        for t in (None, "log")
    )
    assert logged.metadata == plain.metadata


def test_a_run_without_a_response_or_a_setting_is_left_out() -> None:
    runs = _runs().drop(columns="Block")
    analysis = analyze_experiment(runs, response_column="y", model="A * B", analysis_type="anova")
    gaps = runs.assign(y=runs["y"].where(runs.index != 3), A=runs["A"].where(runs.index != 5))
    expected = _spec(runs.drop(index=[3, 5]), analysis).metadata["optimal_lambda"]
    assert _spec(gaps, analysis).metadata["optimal_lambda"] == pytest.approx(expected, abs=1e-9)


def test_what_cannot_be_profiled_says_why() -> None:
    runs = _runs().drop(columns="Block").iloc[:4]
    saturated = {"model_summary": {"formula": "y ~ C(B) * Cat"}}
    assert "The model leaves 0 residual degrees of freedom" in _spec(runs, saturated).metadata["reason"]
    with pytest.raises(ValueError, match="Zinc"):
        _spec(runs, {"model_summary": {"formula": "y ~ A + Zinc"}})
    with pytest.raises(
        ValueError, match="dunder access"
    ):  # the formula is evaluated, and can come from a tool's caller
        _spec(runs, {"model_summary": {"formula": "y ~ I(__import__('os').getpid())"}})


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # a saturated fit divides by its zero degrees of freedom
@pytest.mark.parametrize(
    ("model", "residual_df", "response"),
    [
        ("A * B * C", 0, "noisy"),
        ("(A + B + C) ** 2", 1, "noisy"),
        ("A * B + A:C + C", 2, "noisy"),
        ("A * B + C", 3, "noisy"),
        ("A + B + C", 4, "on the plane"),
        ("A + B + C", 4, "constant"),
    ],
)
def test_the_plot_gives_the_analysis_s_lambda_or_refuses_for_its_reason(
    model: str, residual_df: int, response: str
) -> None:
    runs = pd.DataFrame(list(itertools.product((-1.0, 1.0), repeat=3)), columns=list("ABC"))
    noise = np.random.default_rng(5).normal(0, 0.1, 8)
    runs["y"] = {
        "noisy": np.exp(3 + 0.3 * runs["A"] + 0.2 * runs["B"] + noise),
        "on the plane": 10 + 2 * runs["A"] + runs["B"],
        "constant": 5.0 + 0 * runs["A"],
    }[response]
    analysis = analyze_experiment(runs, response_column="y", model=model, analysis_type="box_cox")
    found, spec = analysis["box_cox"], _spec(runs, analysis)
    assert found["residual_df"] == residual_df
    assert (found["lambda"] is None) == (residual_df < 2 or response != "noisy")
    if found["lambda"] is None:
        assert spec.title == "Box-Cox Plot - no power can be chosen"
        assert spec.metadata["reason"] == found["note"]
        assert spec.panels == []
        assert "optimal_lambda" not in spec.metadata
    else:
        assert spec.metadata["optimal_lambda"] == pytest.approx(found["lambda"], abs=1e-6)


def test_a_peak_at_the_end_of_the_range_is_named_as_one() -> None:
    y = np.random.default_rng(4).normal(10, 2, 40) ** (-1 / 12)  # its power -12 is normal
    spec = _spec(pd.DataFrame({"y": y}))
    assert spec.metadata["optimal_lambda"] == -3.0
    assert "the end of the range searched" in spec.panels[0].layers[1].name
