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
        ({"conflevel": 1.5}, "conflevel must be a number between 0 and 1"),
        ({"conflevel": "0.95"}, "conflevel must be a number between 0 and 1"),
        ({"distribution": ["weibull"]}, "distribution must be one of"),
        ({"stresses": {"time": {"relationship": "linear", "use": 0}}}, "need a column of their own"),
        ({"stresses": {"log_life_at_use": {"relationship": "linear", "use": 0}}}, "cannot be named 'log_life_at_use'"),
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


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d: d.assign(time=pd.to_timedelta(d["time"], unit="h")), "not a date or a duration"),
        (lambda d: pd.concat([d, d[["time"]]], axis=1), "more than one column named 'time'"),
        (lambda d: d.assign(temperature=["hot"] + [130] * (len(d) - 1)), r"Got \[nan\]"),
        (lambda d: d.assign(failed=["True"] * len(d)), "must be 0 or 1, or a boolean"),
    ],
    ids=["duration", "duplicate-column", "word", "text-boolean"],
)
def test_columns_that_cannot_be_read_are_refused(change, match):
    data = pd.DataFrame({"temperature": [100, 100, 130, 130], "time": [10.0, 20.0, 5.0, 6.0], "failed": 1})
    with pytest.raises(ValueError, match=match):
        analyze_life_test(change(data), TEMPERATURE)


def test_a_bad_value_among_thousands_is_named_without_the_column():
    data = pd.DataFrame({"temperature": [100.0, 130.0] * 5000, "time": 10.0, "failed": 1})
    data.loc[7, "temperature"] = np.nan
    with pytest.raises(ValueError, match=r"Got \[nan\]\.$"):
        analyze_life_test(data, TEMPERATURE)


@pytest.mark.parametrize("units", [1.0, 1e3, 1e-6])
def test_the_fit_does_not_depend_on_the_units_of_a_stress(units):
    """A linear stress in rpm or in thousands of rpm is the same test: only its coefficient scales (#1554)."""
    rng = np.random.default_rng(7)
    level = np.repeat([20.0, 40.0, 60.0], 15)
    life = np.exp(math.log(1e4) - 0.05 * level + 0.5 * np.log(rng.exponential(size=45)))
    data = pd.DataFrame({"speed": level * units, "time": np.minimum(life, 2000), "failed": (life < 2000).astype(int)})
    fit = analyze_life_test(data, {"speed": {"relationship": "linear", "use": 0}})
    estimate = fit["coefficients"]["estimate"]
    assert estimate["speed"] * units == pytest.approx(0.0532, abs=5e-4)
    assert estimate["sigma"] == pytest.approx(0.547, abs=1e-3)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_use_conditions_too_far_for_a_float_are_refused():
    """Two temperatures a tenth of a degree apart give a slope with an interval wider than a float holds."""
    data = pd.DataFrame(
        {
            "temperature": [100] * 6 + [100.1] * 6,
            "time": [310, 520, 690, 800, 1000, 1000, 95, 150, 210, 260, 330, 450],
            "failed": [1, 1, 1, 1, 0, 0] + [1] * 6,
        }
    )
    for use in (0, 50):
        with pytest.raises(ValueError, match="too far from the stresses tested"):
            analyze_life_test(data, {"temperature": {"relationship": "arrhenius", "use": use}})


@pytest.mark.parametrize(("quantile", "conflevel"), [(0.1, 0.9), (0.01, 0.99), (0.632, 0.95)])
def test_the_intervals_are_those_of_the_covariance_at_the_level_asked(quantile, conflevel):
    """Life and sigma on their logarithms, the coefficients as they are, the quantile through (1, 0, z_p) (#1554)."""
    data = _simulated(
        TEMPERATURE,
        {"life_at_use": 5e4, "temperature": 0.6, "sigma": 0.5},
        pd.DataFrame({"temperature": [90, 110, 130], "n_units": [20, 15, 15]}),
        3000.0,
        seed=3,
        distribution="weibull",
    )
    fit = analyze_life_test(data, TEMPERATURE, quantile=quantile, conflevel=conflevel)
    z, table, covariance = stats.norm.ppf(0.5 + conflevel / 2), fit["coefficients"], fit["covariance"].to_numpy()
    error = np.sqrt(np.diag(covariance))
    life, slope, sigma = table["estimate"]
    assert table.loc["life_at_use", "std_error"] == pytest.approx(life * error[0])
    assert table.loc["life_at_use", ["ci_low", "ci_high"]].tolist() == pytest.approx(
        [life * math.exp(-z * error[0]), life * math.exp(z * error[0])]
    )
    assert table.loc["temperature", ["ci_low", "ci_high"]].tolist() == pytest.approx(
        [slope - z * error[1], slope + z * error[1]]
    )
    assert table.loc["sigma", ["ci_low", "ci_high"]].tolist() == pytest.approx(
        [sigma * math.exp(-z * error[2] / sigma), sigma * math.exp(z * error[2] / sigma)]
    )
    z_p = math.log(-math.log(1 - quantile))
    contrast = np.array([1.0, 0.0, z_p])
    at_use = fit["quantile_at_use"]
    assert at_use["estimate"] == pytest.approx(life * math.exp(sigma * z_p))
    assert at_use["precision_factor"] == pytest.approx(math.exp(z * math.sqrt(contrast @ covariance @ contrast)))
    assert at_use["ci_low"] * at_use["precision_factor"] == pytest.approx(at_use["estimate"])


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


CHI2 = stats.chi2.ppf(0.95, 1)


def _profile_gap(data, stresses, distribution, contrast, value):
    """Return twice the fall of the log-likelihood, maximised by scipy with ``contrast @ theta`` held at ``value``.

    The coordinate ``contrast`` picks is solved for from the others, ``sigma`` taken on its logarithm.
    """
    held = int(np.flatnonzero(contrast)[0])

    def negative(free):
        theta = np.insert(free, held, 0.0)
        theta[-1] = math.exp(theta[-1])
        theta[held] = (value - np.delete(contrast, held) @ np.delete(theta, held)) / contrast[held]
        return _independent_negative_log_likelihood(theta, data, stresses, distribution)

    fit = analyze_life_test(data, stresses, distribution=distribution)
    estimate = np.r_[math.log(fit["coefficients"]["estimate"].iloc[0]), fit["coefficients"]["estimate"].iloc[1:]]
    peak = -_independent_negative_log_likelihood(estimate, data, stresses, distribution)
    start = np.r_[estimate[:-1], math.log(estimate[-1])]
    best = min(
        (
            optimize.minimize(negative, np.delete(start, held), method=method, tol=1e-12)
            for method in ("Nelder-Mead", "BFGS")
        ),
        key=lambda found: found.fun,
    )
    return 2.0 * (peak + best.fun)


def test_likelihood_intervals_of_an_uncensored_lognormal_life_have_their_closed_form():
    """With every unit failed the fit is least squares: b +- (c_jj RSS (e^(chi2/n) - 1))^(1/2) is the ratio interval."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"temperature": np.repeat([80.0, 100.0, 120.0], 8)})
    x = _stress_rows(data, TEMPERATURE)
    log_time = x @ [math.log(1e5), 0.7] + 0.4 * rng.standard_normal(len(data))
    fit = analyze_life_test(data.assign(time=np.exp(log_time), failed=1), TEMPERATURE, distribution="lognormal")
    beta, rss, *_ = np.linalg.lstsq(x, log_time, rcond=None)
    n, rss = len(data), rss[0]
    half = np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * rss * math.expm1(CHI2 / n))
    table = fit["coefficients"]
    assert table.loc["temperature", ["likelihood_ci_low", "likelihood_ci_high"]].tolist() == pytest.approx(
        [beta[1] - half[1], beta[1] + half[1]], rel=1e-6
    )
    assert table.loc["life_at_use", ["likelihood_ci_low", "likelihood_ci_high"]].tolist() == pytest.approx(
        [math.exp(beta[0] - half[0]), math.exp(beta[0] + half[0])], rel=1e-6
    )
    # sigma: n (u - 1 - ln u) = chi2 at u = sigma_hat^2 / sigma^2, on either side of 1.
    ends = [optimize.brentq(lambda u: n * (u - 1 - math.log(u)) - CHI2, *bracket) for bracket in ((1, 10), (1e-6, 1))]
    sigma = math.sqrt(rss / n)
    assert table.loc["sigma", ["likelihood_ci_low", "likelihood_ci_high"]].tolist() == pytest.approx(
        [sigma / math.sqrt(u) for u in ends], rel=1e-6
    )


@pytest.mark.slow
@pytest.mark.parametrize("distribution", ["weibull", "lognormal"])
def test_the_likelihood_falls_by_half_the_chi_square_quantile_at_each_end(distribution):
    """Maximising scipy's likelihood with an end held: the quantile's and a coefficient's ends (#1554)."""
    data = _simulated(
        TEMPERATURE,
        {"life_at_use": 5e4, "temperature": 0.6, "sigma": 0.5},
        pd.DataFrame({"temperature": [90, 110, 130], "n_units": [8, 6, 6]}),
        3000.0,
        seed=3,
        distribution=distribution,
    )
    fit = analyze_life_test(data, TEMPERATURE, distribution=distribution, quantile=0.1)
    z_p = math.log(-math.log(0.9)) if distribution == "weibull" else stats.norm.ppf(0.1)
    at_use = fit["quantile_at_use"]
    for end in ("likelihood_ci_low", "likelihood_ci_high"):
        assert _profile_gap(data, TEMPERATURE, distribution, np.array([1.0, 0.0, z_p]), math.log(at_use[end])) == (
            pytest.approx(CHI2, abs=1e-4)
        )
        slope = fit["coefficients"].loc["temperature", end]
        assert _profile_gap(data, TEMPERATURE, distribution, np.array([0.0, 1.0, 0.0]), slope) == pytest.approx(
            CHI2, abs=1e-4
        )
    # Few failures: the ratio interval of the quantile is not the large-sample one.
    assert at_use["likelihood_ci_low"] < at_use["estimate"] < at_use["likelihood_ci_high"]
    assert at_use["likelihood_ci_low"] != pytest.approx(at_use["ci_low"], rel=0.01)


def test_a_large_test_has_likelihood_intervals_near_the_large_sample_ones():
    truth = {"life_at_use": 200_000, "sigma": 0.5, "temperature": 0.7}
    plan = pd.DataFrame({"temperature": [95.0, 120.0], "n_units": [1400, 600]})
    fit = analyze_life_test(
        _simulated(TEMPERATURE, truth, plan, censoring=5000, seed=11, distribution="weibull"), TEMPERATURE
    )
    table = fit["coefficients"]
    assert table["likelihood_ci_low"].to_numpy() == pytest.approx(table["ci_low"].to_numpy(), rel=0.02)
    assert table["likelihood_ci_high"].to_numpy() == pytest.approx(table["ci_high"].to_numpy(), rel=0.02)
    at_use = fit["quantile_at_use"]
    assert [at_use["likelihood_ci_low"], at_use["likelihood_ci_high"]] == pytest.approx(
        [at_use["ci_low"], at_use["ci_high"]], rel=0.03
    )


def test_an_end_the_likelihood_never_falls_below_is_open(monkeypatch):
    """With no step allowed the search cannot cross, as when the profile flattens: the end is open."""
    from process_improve.experiments import life_test_analysis

    monkeypatch.setattr(life_test_analysis, "_DOUBLINGS", 0)
    data = _simulated(
        TEMPERATURE,
        {"life_at_use": 5e4, "temperature": 0.6, "sigma": 0.5},
        pd.DataFrame({"temperature": [90, 130], "n_units": [6, 6]}),
        3000.0,
        seed=3,
        distribution="weibull",
    )
    fit = analyze_life_test(data, TEMPERATURE)
    ends = fit["coefficients"][["likelihood_ci_low", "likelihood_ci_high"]]
    assert ends.loc["temperature"].tolist() == [-math.inf, math.inf]
    assert ends.loc["life_at_use"].tolist() == [0.0, math.inf]
    assert [fit["quantile_at_use"]["likelihood_ci_low"], fit["quantile_at_use"]["likelihood_ci_high"]] == [
        0.0,
        math.inf,
    ]


DOCSTRING_UNITS = pd.DataFrame(
    {
        "temperature": [100] * 6 + [130] * 6,
        "time": [310, 520, 690, 800, 1000, 1000, 95, 150, 210, 260, 330, 450],
        "failed": [1, 1, 1, 1, 0, 0] + [1] * 6,
    }
)


@pytest.mark.parametrize("units", [1e-6, 1e6])
def test_the_likelihood_intervals_do_not_depend_on_the_units_of_a_stress(units):
    """A pressure in Pa, not MPa: the slope's ends scale with it, and the search does not run away (#1554)."""
    ends = ["likelihood_ci_low", "likelihood_ci_high"]
    plain = analyze_life_test(DOCSTRING_UNITS, {"temperature": {"relationship": "linear", "use": 50}})
    scaled = analyze_life_test(
        DOCSTRING_UNITS.assign(temperature=DOCSTRING_UNITS["temperature"] * units),
        {"temperature": {"relationship": "linear", "use": 50 * units}},
    )
    assert (scaled["coefficients"].loc["temperature", ends] * units).tolist() == pytest.approx(
        plain["coefficients"].loc["temperature", ends].tolist(), rel=1e-6
    )
    assert scaled["quantile_at_use"]["likelihood_ci_high"] == pytest.approx(
        plain["quantile_at_use"]["likelihood_ci_high"], rel=1e-6
    )


@pytest.mark.parametrize(
    "stress", [{"relationship": "linear", "use": -300}, {"relationship": "arrhenius", "use": -100}]
)
def test_a_use_far_from_the_stresses_tested_still_has_likelihood_intervals(stress):
    """Far out, a fit of the profile can step to a sigma that overflows; it is refused as a step, not raised."""
    fit = analyze_life_test(DOCSTRING_UNITS, {"temperature": stress})
    at_use = fit["quantile_at_use"]
    assert 0 < at_use["likelihood_ci_low"] < at_use["estimate"] < at_use["likelihood_ci_high"]
