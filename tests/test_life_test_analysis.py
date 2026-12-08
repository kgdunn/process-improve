"""Fitting an accelerated life test: the estimates against independent fits, closed forms and the plans' information."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

from process_improve.experiments import accelerated_life_test_plan, analyze_life_test, evaluate_life_test_plan

BOLTZMANN = 8.617333262e-5
TEMPERATURE = {"temperature": {"relationship": "arrhenius", "use": 50}}
TWO = {
    "temperature": {"relationship": "arrhenius", "use": 40},
    "voltage": {"relationship": "inverse_power", "use": 10},
}


def _stress_rows(data: pd.DataFrame, stresses: dict) -> np.ndarray:
    """Return the model's rows written out by hand: 1, then minus the change of each stress's function from use."""
    functions = {
        "arrhenius": lambda c: -1.0 / (BOLTZMANN * (np.asarray(c, dtype=float) + 273.15)),
        "inverse_power": lambda v: np.log(np.asarray(v, dtype=float)),
        "linear": lambda s: np.asarray(s, dtype=float),
    }
    columns = [np.ones(len(data))]
    for name, stress in stresses.items():
        g = functions[stress["relationship"]]
        columns.append(-(g(data[name]) - g(stress["use"])))
    return np.column_stack(columns)


def _simulated(stresses: dict, truth: dict, plan: pd.DataFrame, censoring: float, seed: int, distribution: str):
    """Return units drawn from the model at a plan's settings, each censored at ``censoring``."""
    rng = np.random.default_rng(seed)
    units = plan.loc[plan.index.repeat(plan["n_units"])].drop(columns="n_units").reset_index(drop=True)
    x = _stress_rows(units, stresses)
    location = x @ np.r_[math.log(truth["life_at_use"]), [truth[name] for name in stresses]]
    error = np.log(rng.exponential(size=len(units))) if distribution == "weibull" else rng.standard_normal(len(units))
    life = np.exp(location + truth["sigma"] * error)
    return units.assign(time=np.minimum(life, censoring), failed=(life < censoring).astype(int))


def _independent_negative_log_likelihood(theta, data, stresses, distribution):
    """Return minus the log-likelihood from scipy's distributions of life, in (log life at use, coefficients, sigma)."""
    location, sigma = _stress_rows(data, stresses) @ theta[:-1], theta[-1]
    t, failed = data["time"].to_numpy(dtype=float), data["failed"].to_numpy() == 1
    if distribution == "weibull":
        life = stats.weibull_min(1.0 / sigma, scale=np.exp(location))
    else:
        life = stats.lognorm(sigma, scale=np.exp(location))
    return -(life.logpdf(t)[failed].sum() + life.logsf(t)[~failed].sum())


def _hessian(function, at: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """Return the second derivatives by central differences, each step relative to the parameter."""
    h = step * np.maximum(np.abs(at), 1.0)
    n = len(at)
    out = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            e_i, e_j = np.eye(n)[i] * h[i], np.eye(n)[j] * h[j]
            out[i, j] = (
                function(at + e_i + e_j)
                - function(at + e_i - e_j)
                - function(at - e_i + e_j)
                + function(at - e_i - e_j)
            ) / (4 * h[i] * h[j])
    return out


@pytest.mark.parametrize("distribution", ["weibull", "lognormal"])
@pytest.mark.parametrize(
    ("stresses", "truth"),
    [
        (TEMPERATURE, {"life_at_use": 50_000, "sigma": 0.5, "temperature": 0.7}),
        (TWO, {"life_at_use": 80_000, "sigma": 0.6, "temperature": 0.6, "voltage": 1.5}),
    ],
)
def test_the_estimates_and_their_covariance_against_an_independent_fit(distribution, stresses, truth):
    """Censored units, fitted again with scipy's distributions of life by a derivative-free search."""
    levels = {"temperature": [80, 100, 120, 120], "voltage": [20, 15, 10, 20]}
    plan = pd.DataFrame({name: levels[name] for name in stresses} | {"n_units": [15, 10, 10, 10]})
    data = _simulated(stresses, truth, plan, censoring=2000, seed=3, distribution=distribution)
    fit = analyze_life_test(data, stresses, distribution=distribution)

    def negative(theta):
        return _independent_negative_log_likelihood(theta, data, stresses, distribution)

    start = np.r_[math.log(truth["life_at_use"]), [truth[name] for name in stresses], truth["sigma"]]
    found = optimize.minimize(
        negative,
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 40_000, "maxfev": 80_000},
    )
    estimate = fit["coefficients"]["estimate"].to_numpy()
    assert np.r_[math.log(estimate[0]), estimate[1:]] == pytest.approx(found.x, rel=1e-5)
    assert fit["log_likelihood"] == pytest.approx(-found.fun, rel=1e-9)
    theta = np.r_[math.log(estimate[0]), estimate[1:]]
    assert np.linalg.inv(fit["covariance"].to_numpy()) == pytest.approx(_hessian(negative, theta), rel=1e-4, abs=1e-4)
    assert (fit["n_units"], fit["n_failures"]) == (45, int(data["failed"].sum()))


def test_a_lognormal_life_without_censoring_is_least_squares():
    """With every unit failed, the coefficients are the least-squares line of the log times, and sigma^2 is RSS/n."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"temperature": np.repeat([80.0, 100.0, 120.0], 8)})
    x = _stress_rows(data, TEMPERATURE)
    log_time = x @ [math.log(1e5), 0.7] + 0.4 * rng.standard_normal(len(data))
    fit = analyze_life_test(data.assign(time=np.exp(log_time), failed=1), TEMPERATURE, distribution="lognormal")
    beta, rss, *_ = np.linalg.lstsq(x, log_time, rcond=None)
    sigma = math.sqrt(rss[0] / len(data))
    estimate = fit["coefficients"]["estimate"]
    assert [math.log(estimate["life_at_use"]), estimate["temperature"], estimate["sigma"]] == pytest.approx(
        [*beta, sigma], rel=1e-8
    )
    covariance = fit["covariance"].to_numpy()
    assert covariance[:2, :2] == pytest.approx(sigma**2 * np.linalg.inv(x.T @ x), rel=1e-6)
    assert covariance[2, 2] == pytest.approx(sigma**2 / (2 * len(data)), rel=1e-6)
    assert covariance[:2, 2] == pytest.approx(0.0, abs=1e-10)
    # The median at use and its interval, from the log scale.
    error = math.sqrt(covariance[0, 0])
    median = analyze_life_test(
        data.assign(time=np.exp(log_time), failed=True), TEMPERATURE, distribution="lognormal", quantile=0.5
    )["quantile_at_use"]
    assert median["estimate"] == pytest.approx(math.exp(beta[0]))
    assert median["precision_factor"] == pytest.approx(math.exp(stats.norm.ppf(0.975) * error))
    assert median["ci_low"] * median["precision_factor"] == pytest.approx(median["estimate"])


def test_a_large_test_has_the_precision_its_plan_promised():
    """The observed information of many units comes near the expected information the plan is made from."""
    truth = {"life_at_use": 200_000, "sigma": 0.5, "temperature": 0.7}
    plan = pd.DataFrame({"temperature": [95.0, 120.0], "n_units": [1400, 600]})
    data = _simulated(TEMPERATURE, truth, plan, censoring=5000, seed=11, distribution="weibull")
    fit = analyze_life_test(data, TEMPERATURE)
    promised = evaluate_life_test_plan(plan, TEMPERATURE, truth, censoring_time=5000)
    assert fit["quantile_at_use"]["precision_factor"] == pytest.approx(
        math.exp(stats.norm.ppf(0.975) * promised["quantile_standard_error"]), rel=0.05
    )
    low, high = fit["coefficients"].loc["temperature", ["ci_low", "ci_high"]]
    assert low < truth["temperature"] < high


def test_each_unit_may_stop_at_its_own_time_and_the_estimates_plan_the_next_test():
    truth = {"life_at_use": 50_000, "sigma": 0.5, "temperature": 0.7}
    plan = pd.DataFrame({"temperature": [90, 110, 130], "n_units": [20, 15, 10]})
    data = _simulated(TEMPERATURE, truth, plan, censoring=3000, seed=5, distribution="weibull")
    stopped = data.assign(time=np.where(data.index % 3 == 0, np.minimum(data["time"], 1500), data["time"]))
    stopped["failed"] = np.where(data.index % 3 == 0, (data["time"] < 1500) & (data["failed"] == 1), data["failed"])
    fit = analyze_life_test(stopped, TEMPERATURE)
    assert fit["n_failures"] < data["failed"].sum()
    by_hand = analyze_life_test(
        stopped.rename(columns={"time": "hours", "failed": "broke"}), TEMPERATURE, "hours", "broke"
    )
    assert by_hand["log_likelihood"] == pytest.approx(fit["log_likelihood"])
    ranges = {"temperature": {"relationship": "arrhenius", "use": 50, "low": 60, "high": 130}}
    assert len(accelerated_life_test_plan(ranges, fit["planning_values"], n_units=50, censoring_time=3000)["plan"]) >= 2


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"distribution": "gamma"}, "distribution must be one of"),
        ({"quantile": 1.0}, "quantile must be a number between 0 and 1"),
        ({"conflevel": 1.5}, "conflevel must lie in"),
        ({"time": "hours"}, "data has no column 'hours'"),
        ({"stresses": {"humidity": {"relationship": "linear", "use": 0}}}, "data has no column 'humidity'"),
        ({"stresses": {"temperature": {"relationship": "eyring", "use": 50}}}, "needs a 'relationship'"),
        ({"stresses": {"sigma": {"relationship": "linear", "use": 0}}}, "A stress cannot be named 'sigma'"),
    ],
)
def test_arguments_that_cannot_be_used_are_refused(change, match):
    data = pd.DataFrame({"temperature": [100, 100, 130, 130], "time": [10.0, 20.0, 5.0, 6.0], "failed": 1})
    arguments = {"data": data, "stresses": TEMPERATURE} | change
    with pytest.raises(ValueError, match=match):
        analyze_life_test(**arguments)


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (pd.DataFrame(), "data must be a DataFrame with one row per unit"),
        (pd.DataFrame({"temperature": [100, 130], "time": [0.0, 5.0], "failed": 1}), "must be a positive number"),
        (pd.DataFrame({"temperature": [100, 130], "time": [1.0, 5.0], "failed": [1, 2]}), "must be 0 or 1"),
        (pd.DataFrame({"temperature": [-300, 130], "time": [1.0, 5.0], "failed": 1}), "above -273.15"),
        (pd.DataFrame({"temperature": [100] * 4, "time": [1.0, 2, 3, 4], "failed": 1}), "too few settings"),
        (
            pd.DataFrame({"temperature": [100, 100, 130, 130], "time": [1.0, 2, 3, 4], "failed": [1, 0, 1, 0]}),
            "2 units failed",
        ),
    ],
)
def test_data_that_cannot_be_fitted_are_refused(data, match):
    with pytest.raises(ValueError, match=match):
        analyze_life_test(data, TEMPERATURE)


def test_failures_at_one_setting_alone_do_not_determine_the_slope():
    """Every unit at the lower temperature still ran: the likelihood rises as the coefficient grows without end."""
    data = pd.DataFrame(
        {"temperature": [100] * 4 + [130] * 4, "time": [1000.0] * 4 + [50, 80, 120, 160], "failed": [0] * 4 + [1] * 4}
    )
    with pytest.raises(ValueError, match="do not determine every coefficient"):
        analyze_life_test(data, TEMPERATURE)


def test_units_that_all_failed_at_one_time_at_each_setting_have_no_fit():
    """With no spread in the log times, the likelihood grows without end as sigma falls to zero."""
    data = pd.DataFrame({"temperature": [100] * 3 + [130] * 3, "time": [10.0] * 3 + [5.0] * 3, "failed": 1})
    with pytest.raises(ValueError, match="The fit did not converge"):
        analyze_life_test(data, TEMPERATURE)
