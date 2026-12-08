# (c) Kevin Dunn, 2010-2026. MIT License.
"""The maximum likelihood fit of a nonlinear model, checked against scipy's and statsmodels' fits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.optimize import curve_fit

from process_improve.experiments import Factor
from process_improve.experiments import designs_nonlinear as nonlinear

MICHAELIS_MENTEN = "v_max * substrate / (k_m + substrate)"
SUBSTRATE = [Factor(name="substrate", low=0, high=10)]
DOSE = [Factor(name="dose", low=0, high=2)]
START = {"v_max": 2.0, "k_m": 1.5}


def _rate(substrate: np.ndarray, v_max: float, k_m: float) -> np.ndarray:
    return v_max * substrate / (k_m + substrate)


@pytest.fixture
def runs() -> pd.DataFrame:
    """Return rates measured with noise, on an index that is not 0 to n - 1."""
    rng = np.random.default_rng(3)
    substrate = np.array([0.5, 1.0, 1.0, 2.5, 5.0, 10.0, 10.0])
    rate = _rate(substrate, 2.2, 2.4) + rng.normal(0, 0.05, len(substrate))
    return pd.DataFrame({"substrate": substrate, "rate": rate}, index=[f"run {i}" for i in range(len(substrate))])


def test_a_normal_response_matches_least_squares(runs: pd.DataFrame) -> None:
    fit = nonlinear.fit_nonlinear(MICHAELIS_MENTEN, SUBSTRATE, runs, "rate", START)

    estimates, covariance = curve_fit(
        _rate, runs["substrate"], runs["rate"], p0=list(START.values()), xtol=1e-14, ftol=1e-14
    )
    np.testing.assert_allclose(fit["estimates"].to_numpy(), estimates, rtol=1e-8)
    np.testing.assert_allclose(fit["covariance"].to_numpy(), covariance, rtol=1e-5)
    np.testing.assert_allclose(fit["standard_errors"].to_numpy(), np.sqrt(np.diag(covariance)), rtol=1e-5)
    residuals = runs["rate"] - _rate(runs["substrate"], *estimates)
    assert fit["deviance"] == pytest.approx((residuals**2).sum(), rel=1e-10)
    assert fit["residual_sd"] == pytest.approx(np.sqrt((residuals**2).sum() / (len(runs) - 2)), rel=1e-10)
    pd.testing.assert_series_equal(fit["fitted"], (runs["rate"] - residuals).rename("rate"), rtol=1e-8)
    assert list(fit["estimates"].index) == list(fit["covariance"].columns) == ["v_max", "k_m"]


def test_a_callable_model_gives_the_fit_of_the_expression(runs: pd.DataFrame) -> None:
    text = nonlinear.fit_nonlinear(MICHAELIS_MENTEN, SUBSTRATE, runs, "rate", START)
    function = nonlinear.fit_nonlinear(_rate, SUBSTRATE, runs, "rate", START)

    pd.testing.assert_series_equal(function["estimates"], text["estimates"], rtol=1e-8)


@pytest.mark.parametrize(
    ("model", "response", "family"),
    [
        ("exp(intercept + slope * dose)", "poisson", sm.families.Poisson()),
        ("1 / (1 + exp(-(intercept + slope * dose)))", "binomial", sm.families.Binomial()),
    ],
)
def test_a_count_or_a_success_matches_a_generalized_linear_model(model: str, response: str, family: object) -> None:
    """With the canonical link written into the mean, the fit is the GLM's."""
    rng = np.random.default_rng(1)
    dose = np.linspace(0, 2, 30)
    linear = 0.5 + 0.8 * dose if response == "poisson" else -2 + 1.5 * dose
    observed = rng.poisson(np.exp(linear)) if response == "poisson" else rng.binomial(1, 1 / (1 + np.exp(-linear)))
    runs = pd.DataFrame({"dose": dose, "y": observed})

    fit = nonlinear.fit_nonlinear(model, DOSE, runs, "y", {"intercept": 0.0, "slope": 0.0}, response=response)

    glm = sm.GLM(observed, sm.add_constant(dose), family=family).fit(tol=1e-12)
    np.testing.assert_allclose(fit["estimates"].to_numpy(), glm.params, rtol=1e-8)
    np.testing.assert_allclose(fit["standard_errors"].to_numpy(), glm.bse, rtol=1e-6)
    assert fit["deviance"] == pytest.approx(glm.deviance, rel=1e-10)
    assert fit["residual_sd"] is None


def test_the_parameter_values_keep_the_mean_and_the_correlation_of_the_estimates(runs: pd.DataFrame) -> None:
    fit = nonlinear.fit_nonlinear(MICHAELIS_MENTEN, SUBSTRATE, runs, "rate", START)
    values = fit["parameter_values"]

    assert values.shape == (256, 2)
    assert list(values.columns) == ["v_max", "k_m"]
    np.testing.assert_allclose(values.mean().to_numpy(), fit["estimates"].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(np.cov(values.to_numpy().T), fit["covariance"].to_numpy(), rtol=0.01)


def test_a_fit_without_noise_is_exact() -> None:
    """The deviance reaches rounding before the step's predicted fall meets the tolerance."""
    substrate = np.array([0.5, 1.0, 2.5, 10.0])
    runs = pd.DataFrame({"substrate": substrate, "rate": _rate(substrate, 2.2, 2.4)})

    fit = nonlinear.fit_nonlinear(MICHAELIS_MENTEN, SUBSTRATE, runs, "rate", START)

    np.testing.assert_allclose(fit["estimates"].to_numpy(), [2.2, 2.4], rtol=1e-10)
    assert fit["residual_sd"] == pytest.approx(0.0, abs=1e-10)
    assert np.isfinite(fit["parameter_values"].to_numpy()).all()


def test_the_fit_is_the_prior_for_the_runs_that_are_added(runs: pd.DataFrame) -> None:
    fit = nonlinear.fit_nonlinear(MICHAELIS_MENTEN, SUBSTRATE, runs, "rate", START)

    more = nonlinear.nonlinear_design(
        MICHAELIS_MENTEN, SUBSTRATE, fit["parameter_values"], n_runs=2, fixed_runs=runs, random_state=0
    )

    assert len(more["design"]) == 2
    assert np.isfinite(more["expected_log_determinant"])


def test_the_function_is_exported() -> None:
    from process_improve.experiments import fit_nonlinear

    assert fit_nonlinear is nonlinear.fit_nonlinear


_SEPARATED = pd.DataFrame({"dose": np.linspace(0, 2, 10), "y": (np.linspace(0, 2, 10) > 1).astype(float)})


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"start": {}}, "start is a mapping from each parameter's name to a finite number"),
        ({"start": [2.0, 1.5]}, "start is a mapping"),
        ({"start": {"v_max": 2.0, "k_m": np.nan}}, "start is a mapping"),
        ({"start": {"v_max": 2.0, "k_m": {"distribution": "normal", "mean": 1, "sd": 1}}}, "start is a mapping"),
        ({"response": "gamma"}, "response must be one of 'normal', 'binomial', 'poisson'; got 'gamma'"),
        ({"start": {"v_max": 2.0, "substrate": 1.5}}, "'substrate' names both a factor and a parameter"),
        ({"response_column": "yield"}, "runs has no column 'yield' for the response"),
        ({"runs": pd.DataFrame({"dose": [1.0], "rate": [1.0]})}, "runs has no column for 'substrate'"),
        ({"runs": pd.DataFrame({"substrate": [1.0, 2.0, 3.0], "rate": [1.0, np.nan, 2.0]})}, "holds nan; a normal"),
        (
            {"runs": pd.DataFrame({"substrate": [1.0, 2.0], "rate": [1.0, 1.5]})},
            "2 runs cannot fit 2 parameters to a normal response; give at least 3",
        ),
        (
            {"runs": pd.DataFrame({"substrate": [1.0, 2.0], "rate": [0.2, 1.5]}), "response": "binomial"},
            "holds 1.5; a binomial response needs fractions of successes, from 0 to 1",
        ),
        (
            {"runs": pd.DataFrame({"substrate": [1.0, 2.0], "rate": [-1.0, 3.0]}), "response": "poisson"},
            "holds -1; a poisson response needs counts of 0 or more",
        ),
        (
            {"runs": pd.DataFrame({"substrate": [1.0, 2.0], "rate": [0.0, 1.0]}), "response": "binomial"},
            "gives a mean that is not finite, or not one the response can have, at a run with the start values",
        ),
        ({"model": "v_max * k_m * substrate"}, "cannot tell the parameters v_max, k_m apart"),
        (
            {
                "model": "1 / (1 + exp(-(v_max + k_m * dose)))",
                "factors": DOSE,
                "runs": _SEPARATED,
                "response_column": "y",
                "response": "binomial",
                "start": {"v_max": 0.0, "k_m": 0.0},
            },
            "The fit gives a mean of .* at run 0, at the edge of what a binomial response can have",
        ),
    ],
)
def test_what_is_refused(runs: pd.DataFrame, kwargs: dict, message: str) -> None:
    arguments = {
        "model": MICHAELIS_MENTEN,
        "factors": SUBSTRATE,
        "runs": runs,
        "response_column": "rate",
        "start": START,
    } | kwargs

    with pytest.raises(ValueError, match=message):
        nonlinear.fit_nonlinear(**arguments)


def test_a_fit_that_runs_out_of_steps_is_refused(runs: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nonlinear, "_MAX_ITERATIONS", 1)

    with pytest.raises(ValueError, match="did not converge in 1 steps"):
        nonlinear.fit_nonlinear(MICHAELIS_MENTEN, SUBSTRATE, runs, "rate", START)
