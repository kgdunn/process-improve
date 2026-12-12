"""Accelerated life test plans: the information of a censored unit and the plans, against independent checks.

Nothing here is taken from a table in a book. The information is checked against closed forms, direct
quadrature, the second derivatives of the expected log-likelihood and a simulation; the plans against
closed forms for a test that is not censored, a search over every two-level plan, and competitors.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize
from scipy.stats import norm

from process_improve import experiments
from process_improve.experiments import accelerated_life_test_plan, evaluate_life_test_plan
from process_improve.experiments import designs_life_test as life
from process_improve.experiments.designs_nonlinear import _parameter_values

BOLTZMANN = 8.617333262e-5
TEMPERATURE = {"temperature": {"relationship": "arrhenius", "use": 50, "low": 60, "high": 120}}
PLANNING = {"life_at_use": 200_000, "sigma": 0.5, "temperature": 0.7}
LOAD = {"load": {"relationship": "linear", "use": 0.0, "low": 1.0, "high": 3.0}}
TWO = {
    "temperature": {"relationship": "arrhenius", "use": 40, "low": 60, "high": 110},
    "voltage": {"relationship": "inverse_power", "use": 10, "low": 10, "high": 20},
}
TWO_PLANNING = {"life_at_use": 500_000, "sigma": 0.6, "temperature": 0.65, "voltage": 2.0}
PRIOR = {
    "life_at_use": {"distribution": "lognormal", "median": 200_000, "sd_log": 0.7},
    "sigma": {"distribution": "uniform", "low": 0.4, "high": 0.7},
    "temperature": {"distribution": "normal", "mean": 0.7, "sd": 0.05},
}


def _unpolished(test: object, coded: np.ndarray, fractions: np.ndarray, _criterion: str) -> tuple:
    """Stand in for the polish: the settings and fractions as they are, joined."""
    kept, joined, coded = life._joined(test, coded, fractions)  # type: ignore[arg-type]
    return coded[kept], joined


def _normal_elements(zeta: float) -> tuple[float, float, float]:
    """Return the textbook closed forms of the three elements for a normal error."""
    density, hazard = norm.pdf(zeta), norm.pdf(zeta) / norm.sf(zeta)
    return (
        norm.cdf(zeta) - zeta * density + density * hazard,
        -density * (1.0 + zeta * (zeta - hazard)),
        2.0 * norm.cdf(zeta) - zeta * density * (1.0 + zeta * zeta - zeta * hazard),
    )


def _by_hand(offsets: list[float], counts: list[int], location_at_use: float, slope: float, sigma: float) -> dict:
    """Return the lognormal information of a one-stress plan, built from the closed forms, censored at time 1."""
    information = np.zeros((3, 3))
    failing = []
    for offset, count in zip(offsets, counts, strict=True):
        zeta = (0.0 - (location_at_use - slope * offset)) / sigma
        f11, f12, f22 = _normal_elements(zeta)
        x = np.array([1.0, -offset])
        unit = np.zeros((3, 3))
        unit[:2, :2] = f11 * np.outer(x, x)
        unit[:2, 2] = unit[2, :2] = f12 * x
        unit[2, 2] = f22
        information += count * unit / sigma**2
        failing.append(norm.cdf(zeta))
    return {"information": information, "failing": np.array(failing)}


def _variance(test: life._LifeTest, coded: np.ndarray, fractions: np.ndarray) -> float:
    precision = life._precision(test, test.settings(np.atleast_2d(coded)), np.asarray(fractions, dtype=float))
    return math.inf if precision is None else precision.variance


# --- The information of one unit ---------------------------------------------------------------


@pytest.mark.parametrize("zeta", [-6.0, -3.0, -1.0, 0.0, 0.4, 1.0, 2.5, 5.0])
def test_normal_elements_have_their_closed_forms(zeta: float) -> None:
    assert life._elements(np.array(zeta), "lognormal") == pytest.approx(_normal_elements(zeta), rel=1e-10, abs=1e-14)


@pytest.mark.parametrize("zeta", [-20.0, -6.0, -1.0, 0.0, 1.0, 2.0])
def test_weibull_location_element_is_the_failure_probability(zeta: float) -> None:
    """With u = exp(z), the integral of (1 - u)^2 exp(-u) up to U, plus U^2 exp(-U), is 1 - exp(-U)."""
    assert life._elements(np.array(zeta), "weibull")[0] == pytest.approx(-math.expm1(-math.exp(zeta)), rel=1e-10)


def test_elements_of_a_complete_sample() -> None:
    """With no censoring: (1, 0, 2) for the normal; (1, 1 - gamma, pi^2/6 + (1 - gamma)^2) for the Weibull."""
    gamma = np.euler_gamma
    assert life._elements(np.array(50.0), "lognormal") == pytest.approx([1.0, 0.0, 2.0], abs=1e-12)
    assert life._elements(np.array(50.0), "weibull") == pytest.approx(
        [1.0, 1.0 - gamma, math.pi**2 / 6.0 + (1.0 - gamma) ** 2], abs=1e-12
    )


@pytest.mark.parametrize("distribution", ["weibull", "lognormal"])
@pytest.mark.parametrize("zeta", [-5.0, -2.0, -0.5, 0.0, 0.7, 1.5, 3.0])
def test_elements_equal_direct_quadrature(distribution: str, zeta: float) -> None:
    standard = life.LIFE_DISTRIBUTIONS[distribution]
    survivor = math.exp(2.0 * standard.log_density(zeta) - standard.log_survival(zeta))
    expected = [
        integrate.quad(lambda z, k=k: float(life._score_products(np.array(z), standard)[k]), -45.0, zeta)[0]
        + survivor * zeta**k
        for k in range(3)
    ]
    assert life._elements(np.array(zeta), distribution) == pytest.approx(expected, rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("distribution", ["weibull", "lognormal"])
@pytest.mark.parametrize("zeta", [-1.0, 0.5, 2.0])
def test_elements_are_minus_the_second_derivatives_of_the_expected_log_likelihood(
    distribution: str, zeta: float
) -> None:
    """The information is also minus the expected Hessian, which uses none of the score's formulas."""
    standard = life.LIFE_DISTRIBUTIONS[distribution]

    def expected_log_likelihood(location: float, scale: float) -> float:
        failures = integrate.quad(
            lambda y: (
                math.exp(standard.log_density(y))
                * (float(standard.log_density((y - location) / scale)) - math.log(scale))
            ),
            -45.0,
            zeta,
            epsabs=1e-13,
            epsrel=1e-13,
        )[0]
        return failures + math.exp(standard.log_survival(zeta)) * float(
            standard.log_survival((zeta - location) / scale)
        )

    h = 1e-3
    centre = expected_log_likelihood(0.0, 1.0)
    f11 = -(expected_log_likelihood(h, 1.0) - 2.0 * centre + expected_log_likelihood(-h, 1.0)) / h**2
    f22 = -(expected_log_likelihood(0.0, 1.0 + h) - 2.0 * centre + expected_log_likelihood(0.0, 1.0 - h)) / h**2
    f12 = -(
        expected_log_likelihood(h, 1.0 + h)
        - expected_log_likelihood(h, 1.0 - h)
        - expected_log_likelihood(-h, 1.0 + h)
        + expected_log_likelihood(-h, 1.0 - h)
    ) / (4.0 * h**2)
    assert life._elements(np.array(zeta), distribution) == pytest.approx([f11, f12, f22], rel=2e-5, abs=2e-6)


def test_elements_outside_the_table() -> None:
    """Far below, a unit tells nothing; far above, it is a complete observation."""
    assert np.abs(life._elements(np.array([-80.0, -500.0]), "weibull")).max() < 1e-12
    assert life._elements(np.array(30.0), "weibull") == pytest.approx(life._elements(np.array(8.0), "weibull"))
    assert life._elements(np.array([[0.0, 1.0], [2.0, 3.0]]), "lognormal").shape == (2, 2, 3)


@pytest.mark.slow
def test_simulated_estimates_have_the_variance_the_information_gives() -> None:
    """Fit 1000 simulated tests by maximum likelihood: the log-quantile's variance is the large-sample one."""
    rng = np.random.default_rng(20261206)
    stress = np.repeat([1.0, 2.0], 300)
    location_at_use, slope, sigma, log_censoring = 3.0, 1.0, 0.8, 1.5
    z_p = math.log(-math.log1p(-0.1))

    def negative_log_likelihood(theta: np.ndarray, log_life: np.ndarray, failed: np.ndarray) -> float:
        scale = math.exp(theta[2])
        z = (log_life - (theta[0] - theta[1] * stress)) / scale
        return -float(np.where(failed, z - np.exp(z) - theta[2], -np.exp(z)).sum())

    estimates = []
    for _ in range(1000):
        log_life = location_at_use - slope * stress + sigma * np.log(rng.exponential(size=stress.size))
        failed = log_life < log_censoring
        fit = optimize.minimize(
            negative_log_likelihood,
            [location_at_use, slope, math.log(sigma)],
            args=(np.minimum(log_life, log_censoring), failed),
            method="BFGS",
        )
        estimates.append(fit.x[0] + z_p * math.exp(fit.x[2]))

    result = evaluate_life_test_plan(
        pd.DataFrame({"load": [1.0, 2.0], "n_units": [300, 300]}),
        {"load": {"relationship": "linear", "use": 0.0}},
        {"life_at_use": math.exp(location_at_use), "sigma": sigma, "load": slope},
        censoring_time=math.exp(log_censoring),
    )
    # The variance of 1000 estimates has a standard error of 4.5%.
    assert np.var(estimates) == pytest.approx(result["quantile_standard_error"] ** 2, rel=0.15)
    assert np.mean(estimates) == pytest.approx(location_at_use + z_p * sigma, abs=0.02)


# --- A plan the caller gives -------------------------------------------------------------------


def test_evaluation_equals_the_information_built_by_hand() -> None:
    celsius, counts = [80.0, 100.0, 120.0], [50, 30, 20]
    offsets = [-1.0 / (BOLTZMANN * (t + 273.15)) + 1.0 / (BOLTZMANN * 323.15) for t in celsius]
    # Censoring at time 1 by hand, so the life is in units of the censoring time.
    by_hand = _by_hand(offsets, counts, math.log(200_000 / 5000), 0.7, 0.5)
    result = evaluate_life_test_plan(
        pd.DataFrame({"temperature": celsius, "n_units": counts}),
        {"temperature": {"relationship": "arrhenius", "use": 50}},
        PLANNING,
        censoring_time=5000,
        distribution="lognormal",
        quantile=0.05,
    )
    contrast = np.array([1.0, 0.0, norm.ppf(0.05)])
    variance = contrast @ np.linalg.solve(by_hand["information"], contrast)
    assert result["quantile_standard_error"] == pytest.approx(math.sqrt(variance), rel=1e-9)
    assert result["precision_factor"] == pytest.approx(math.exp(norm.ppf(0.975) * math.sqrt(variance)), rel=1e-9)
    assert result["log_determinant"] == pytest.approx(np.linalg.slogdet(by_hand["information"])[1], rel=1e-9)
    assert result["plan"]["failure_probability"].to_numpy() == pytest.approx(by_hand["failing"], rel=1e-9)
    assert result["plan"]["expected_failures"].to_numpy() == pytest.approx(by_hand["failing"] * counts, rel=1e-9)
    assert result["plan"]["temperature"].tolist() == celsius
    assert result["plan"]["n_units"].tolist() == counts


def test_more_units_in_the_same_proportions() -> None:
    """Twice the units: the standard error falls by the square root of 2 and the determinant rises by 2^3."""
    plan = pd.DataFrame({"temperature": [85, 120], "n_units": [70, 30]})
    stress = {"temperature": {"relationship": "arrhenius", "use": 50}}
    once = evaluate_life_test_plan(plan, stress, PLANNING, 5000)
    twice = evaluate_life_test_plan(plan.assign(n_units=[140, 60]), stress, PLANNING, 5000)
    assert twice["quantile_standard_error"] == pytest.approx(once["quantile_standard_error"] / math.sqrt(2.0))
    assert twice["log_determinant"] == pytest.approx(once["log_determinant"] + 3.0 * math.log(2.0))
    assert twice["plan"]["failure_probability"].tolist() == once["plan"]["failure_probability"].tolist()


def test_a_table_of_planning_values_averages_the_variance() -> None:
    plan = pd.DataFrame({"temperature": [85, 120], "n_units": [70, 30]})
    stress = {"temperature": {"relationship": "arrhenius", "use": 50}}
    table = pd.DataFrame({"sigma": [0.5, 0.8], "temperature": [0.7, 0.6], "life_at_use": [200_000, 90_000]})
    each = [evaluate_life_test_plan(plan, stress, dict(row), 5000) for _, row in table.iterrows()]
    both = evaluate_life_test_plan(plan, stress, table, 5000)
    assert both["quantile_standard_error"] ** 2 == pytest.approx(
        np.mean([one["quantile_standard_error"] ** 2 for one in each])
    )
    assert both["log_determinant"] == pytest.approx(np.mean([one["log_determinant"] for one in each]))
    assert both["plan"]["failure_probability"].to_numpy() == pytest.approx(
        np.mean([one["plan"]["failure_probability"] for one in each], axis=0)
    )


def test_the_variance_is_a_quadratic_in_the_quantile_of_the_error() -> None:
    """The log-quantile is mu + z_p * sigma, so its variance is a + 2 b z_p + c z_p^2: three fix the fourth."""
    plan = pd.DataFrame({"temperature": [85, 120], "n_units": [70, 30]})
    stress = {"temperature": {"relationship": "arrhenius", "use": 50}}
    quantiles = np.array([0.01, 0.1, 0.5, 0.9])
    z = np.log(-np.log1p(-quantiles))
    variances = [
        evaluate_life_test_plan(plan, stress, PLANNING, 5000, quantile=q)["quantile_standard_error"] ** 2
        for q in quantiles
    ]
    coefficients = np.linalg.solve(np.vander(z[:3], 3), variances[:3])
    assert variances[3] == pytest.approx(np.polyval(coefficients, z[3]), rel=1e-9)


# --- The best plan -----------------------------------------------------------------------------


def test_uncensored_quantile_plan_is_the_closed_form() -> None:
    """With every unit failing, the log-quantile is a point on a straight line, extrapolated to the use load.

    The best plan for an extrapolation tests at the two ends, with fractions in proportion to the other
    end's distance from the use load: 3/4 at load 1 and 1/4 at load 3. Its variance per unit is
    ((1 + 3) / (3 - 1))^2 for the line, plus z_p^2 / 2 for sigma.
    """
    result = accelerated_life_test_plan(LOAD, {"life_at_use": 10.0, "sigma": 1.0, "load": 1.0}, 400, 1e9, "lognormal")
    assert result["plan"]["load"].tolist() == pytest.approx([1.0, 3.0], abs=1e-6)
    assert result["plan"]["n_units"].tolist() == [300, 100]
    assert result["quantile_standard_error"] ** 2 * 400 == pytest.approx(4.0 + norm.ppf(0.1) ** 2 / 2.0, rel=1e-6)
    assert result["efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-4)
    assert result["plan"]["expected_failures"].tolist() == pytest.approx([300.0, 100.0])


def test_uncensored_d_optimal_plan_is_half_at_each_end() -> None:
    result = accelerated_life_test_plan(
        LOAD, {"life_at_use": 10.0, "sigma": 1.0, "load": 1.0}, 400, 1e9, "lognormal", "d_optimal"
    )
    assert result["plan"]["load"].tolist() == pytest.approx([1.0, 3.0], abs=1e-6)
    assert result["plan"]["n_units"].tolist() == [200, 200]
    # The information is (1/sigma^2) diag-blocks: 200 * [[2, 4], [4, 10]] for the line, and 800 for sigma.
    assert result["log_determinant"] == pytest.approx(math.log(200.0**2 * 4.0 * 800.0))
    assert result["efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("distribution", ["weibull", "lognormal"])
def test_no_two_level_plan_has_a_smaller_variance(distribution: str) -> None:
    """Search every plan with the high level at the top: 100 lower levels by 99 fractions."""
    test = life._life_test(TEMPERATURE, PLANNING, (5000, distribution, 0.1), ranges=True)
    coded, fractions = life._best_fractions(test, "quantile_variance")
    found = _variance(test, coded, fractions)
    scanned = min(
        _variance(test, np.array([[lower], [1.0]]), [fraction, 1.0 - fraction])
        for lower in np.linspace(0.0, 0.99, 100)
        for fraction in np.linspace(0.01, 0.99, 99)
    )
    assert found <= scanned
    assert found == pytest.approx(scanned, rel=2e-3)
    limit = life._limit(test, coded, fractions, "quantile_variance")
    assert limit <= found
    assert limit == pytest.approx(found, rel=2e-4)


@pytest.mark.slow
@pytest.mark.parametrize("distribution", ["weibull", "lognormal"])
def test_no_two_level_plan_has_a_larger_determinant(distribution: str) -> None:
    test = life._life_test(TEMPERATURE, PLANNING, (5000, distribution, 0.1), ranges=True)
    coded, fractions = life._best_fractions(test, "d_optimal")
    found = life._precision(test, test.settings(coded), fractions).log_determinant
    scanned = max(
        life._precision(
            test, test.settings(np.array([[lower], [1.0]])), np.array([fraction, 1.0 - fraction])
        ).log_determinant
        for lower in np.linspace(0.0, 0.99, 100)
        for fraction in np.linspace(0.01, 0.99, 99)
    )
    assert found >= scanned
    assert found == pytest.approx(scanned, abs=2e-3)
    limit = life._limit(test, coded, fractions, "d_optimal")
    assert found <= limit <= found + 1e-5


@pytest.mark.parametrize("criterion", life.CRITERIA)
def test_no_competitor_passes_the_limit(criterion: str) -> None:
    """Random plans of two to five levels never do better than the limit the bound is made from."""
    test = life._life_test(TEMPERATURE, PLANNING, (5000, "weibull", 0.1), ranges=True)
    limit = life._limit(test, *life._best_fractions(test, criterion), criterion)
    rng = np.random.default_rng(3)
    for _ in range(400):
        n_levels = int(rng.integers(2, 6))
        precision = life._precision(test, test.settings(rng.random((n_levels, 1))), rng.dirichlet(np.ones(n_levels)))
        if precision is not None:
            if criterion == "d_optimal":
                assert precision.log_determinant <= limit
            else:
                assert precision.variance >= limit


@pytest.mark.parametrize("criterion", life.CRITERIA)
def test_the_slope_of_the_loss_is_its_derivative(criterion: str) -> None:
    test = life._life_test(TEMPERATURE, PRIOR, (5000, "weibull", 0.1), ranges=True)
    units = test.units(test.settings(np.array([[0.2], [0.6], [1.0]])))
    fractions = np.array([0.5, 0.2, 0.3])
    loss, slope = life._loss_and_slope(fractions, test, units, criterion)
    for index in range(3):
        step = np.zeros(3)
        step[index] = 1e-6
        numeric = (
            life._loss_and_slope(fractions + step, test, units, criterion)[0]
            - life._loss_and_slope(fractions - step, test, units, criterion)[0]
        ) / 2e-6
        assert slope[index] == pytest.approx(numeric, rel=1e-5)
    assert math.isfinite(loss)


@pytest.mark.parametrize("distribution", life.LIFE_DISTRIBUTIONS)
def test_the_slope_of_the_elements_is_their_derivative(distribution: str) -> None:
    """Across the table and on both sides of its ends, where the elements stop changing."""
    zeta = np.linspace(life._LOWEST + 0.01, life._HIGHEST - 0.01, 901)
    numeric = (life._elements(zeta + 1e-5, distribution) - life._elements(zeta - 1e-5, distribution)) / 2e-5
    slopes = life._element_slopes(zeta, distribution)
    assert np.abs(slopes - numeric).max(axis=0) == pytest.approx(0.0, abs=1e-9 * np.abs(slopes).max())
    assert not life._element_slopes(np.array([life._LOWEST - 1.0, life._HIGHEST + 1.0]), distribution).any()


@pytest.mark.parametrize("criterion", life.CRITERIA)
@pytest.mark.parametrize(("stresses", "planning"), [(TWO, TWO_PLANNING), (TEMPERATURE, PRIOR)], ids=["two", "prior"])
def test_the_slopes_of_a_plan_are_its_derivatives(criterion: str, stresses: dict, planning: object) -> None:
    """Minus the loss, in each coded setting of each stress and in each fraction."""
    test = life._life_test(stresses, planning, (5000, "lognormal", 0.1), ranges=True)
    coded = np.array([[0.1, 0.2], [0.9, 0.3], [0.4, 0.9], [1.0, 1.0]])[:, : len(stresses)]
    fractions = np.array([0.4, 0.3, 0.2, 0.1])
    _, by_setting, by_fraction = life._plan_value(test, coded, fractions, criterion)

    def value(at: np.ndarray, units: np.ndarray) -> float:
        return life._plan_value(test, at, units, criterion)[0]

    for index in np.ndindex(coded.shape):
        step = np.zeros_like(coded)
        step[index] = 1e-6
        numeric = (value(coded + step, fractions) - value(coded - step, fractions)) / 2e-6
        assert by_setting[index] == pytest.approx(numeric, rel=1e-5, abs=1e-8 * np.abs(by_setting).max())
    for index in range(4):
        step = np.eye(4)[index] * 1e-6
        numeric = (value(coded, fractions + step) - value(coded, fractions - step)) / 2e-6
        assert by_fraction[index] == pytest.approx(numeric, rel=1e-5)


def test_a_climb_from_a_plan_that_loses_a_coefficient_stays_there() -> None:
    start = np.array([[0.2], [0.7]])
    value, place = life._climbed(lambda at: (-math.inf, np.zeros_like(at)), start)
    assert value == -math.inf
    assert place is start


def test_a_climb_that_finds_nothing_better_keeps_its_start() -> None:
    """Slopes that overflow count as a lost coefficient, so the climb cannot leave for a worse plan."""
    start = np.array([[0.2], [0.7]])
    value, place = life._climbed(lambda at: (-float(at.sum()), np.full_like(at, np.nan)), start)
    assert value == pytest.approx(-0.9)
    assert place is start
    value, place = life._climbed(lambda at: (-float(((at - 0.5) ** 2).sum()), -2 * (at - 0.5)), start)
    assert value == pytest.approx(0.0)
    assert place == pytest.approx(np.full((2, 1), 0.5))


def test_a_polish_that_takes_every_unit_away_scores_as_a_lost_coefficient(monkeypatch: pytest.MonkeyPatch) -> None:
    test = life._life_test(TEMPERATURE, PLANNING, (5000, "weibull", 0.1), ranges=True)
    seen: list[float] = []

    def at_no_units(function: object, start: np.ndarray) -> tuple[float, np.ndarray]:
        seen.append(function(np.concatenate([start[:2], np.zeros(2)]))[0])
        return 0.0, start

    monkeypatch.setattr(life, "_climbed", at_no_units)
    life._polished(test, np.array([[0.2], [1.0]]), np.array([0.6, 0.4]), "quantile_variance")
    assert seen == [-math.inf]


def test_a_plan_that_loses_a_coefficient_scores_poorly_in_the_search() -> None:
    test = life._life_test(TEMPERATURE, PLANNING, (5000, "weibull", 0.1), ranges=True)
    units = test.units(test.settings(np.array([[0.2], [1.0]])))
    for fractions in ([1.0, 0.0], [1.5, -0.5]):
        loss, slope = life._loss_and_slope(np.array(fractions), test, units, "quantile_variance")
        assert loss == life._SINGULAR
        assert not slope.any()


def test_each_criterion_wins_on_its_own_measure() -> None:
    by_variance = accelerated_life_test_plan(TEMPERATURE, PLANNING, 100, 5000)
    by_determinant = accelerated_life_test_plan(TEMPERATURE, PLANNING, 100, 5000, criterion="d_optimal")
    assert by_variance["quantile_standard_error"] < by_determinant["quantile_standard_error"]
    assert by_determinant["log_determinant"] > by_variance["log_determinant"]
    for result in (by_variance, by_determinant):
        assert result["plan"]["n_units"].sum() == 100
        assert result["efficiency_lower_bound"] > 0.999


def test_result_is_the_evaluation_of_its_own_plan() -> None:
    result = accelerated_life_test_plan(TEMPERATURE, PLANNING, 100, 5000)
    assert list(result) == [
        "plan",
        "quantile_standard_error",
        "precision_factor",
        "log_determinant",
        "efficiency_lower_bound",
    ]
    assert list(result["plan"].columns) == ["temperature", "n_units", "failure_probability", "expected_failures"]
    assert result["plan"]["temperature"].is_monotonic_increasing
    assert result["plan"]["temperature"].between(60, 120).all()
    again = evaluate_life_test_plan(
        result["plan"][["temperature", "n_units"]],
        {"temperature": {"relationship": "arrhenius", "use": 50}},
        PLANNING,
        5000,
    )
    for key in ("quantile_standard_error", "precision_factor", "log_determinant"):
        assert again[key] == pytest.approx(result[key], rel=1e-9)
    pd.testing.assert_frame_equal(again["plan"], result["plan"])
    pd.testing.assert_frame_equal(accelerated_life_test_plan(TEMPERATURE, PLANNING, 100, 5000)["plan"], result["plan"])


def test_the_unit_of_time_does_not_matter() -> None:
    hours = accelerated_life_test_plan(TEMPERATURE, PLANNING, 100, 5000)
    minutes = accelerated_life_test_plan(TEMPERATURE, {**PLANNING, "life_at_use": 200_000 * 60}, 100, 5000 * 60)
    pd.testing.assert_frame_equal(hours["plan"], minutes["plan"])
    assert hours["quantile_standard_error"] == pytest.approx(minutes["quantile_standard_error"], rel=1e-12)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_censoring_time_far_past_the_life_fails_every_unit_without_a_warning() -> None:
    # exp(z) of the Weibull's survival overflows here; the plan reports the failure probability it implies, 1.
    stresses = {"LOAD": {"use": 0.5, "low": 0.6, "high": 1.0, "relationship": "linear"}}
    planning = {"life_at_use": 10, "sigma": 0.02, "LOAD": 2.0}
    plan = accelerated_life_test_plan(stresses, planning, 400, 1e9)["plan"]
    assert (plan["failure_probability"] == 1.0).all()
    assert (plan["expected_failures"] == plan["n_units"]).all()


def test_a_failure_probability_that_underflows_is_zero_not_minus_zero() -> None:
    plan = pd.DataFrame({"LOAD": [0.5, 0.9, 1.0], "n_units": [30] * 3})
    planning = {"life_at_use": 1e6, "sigma": 0.01, "LOAD": 20.0}
    result = evaluate_life_test_plan(plan, {"LOAD": {"use": 0.5, "relationship": "linear"}}, planning, 1e3, "lognormal")
    failing = result["plan"]["failure_probability"].to_numpy()
    assert failing[0] == 0.0
    assert not np.signbit(failing).any()


@pytest.mark.parametrize("criterion", life.CRITERIA)
def test_a_relationship_is_a_straight_line_in_its_own_scale(criterion: str) -> None:
    """The Arrhenius plan is the linear plan in -1/(kT), and the inverse-power plan the linear one in ln(V)."""

    def scale(celsius: float) -> float:
        return -1.0 / (BOLTZMANN * (celsius + 273.15))

    arrhenius = accelerated_life_test_plan(TEMPERATURE, PLANNING, 100, 5000, criterion=criterion)
    straight = accelerated_life_test_plan(
        {"temperature": {"relationship": "linear", "use": scale(50), "low": scale(60), "high": scale(120)}},
        PLANNING,
        100,
        5000,
        criterion=criterion,
    )
    assert arrhenius["plan"]["n_units"].tolist() == straight["plan"]["n_units"].tolist()
    assert [scale(t) for t in arrhenius["plan"]["temperature"]] == pytest.approx(
        straight["plan"]["temperature"], rel=1e-9
    )
    assert arrhenius["quantile_standard_error"] == pytest.approx(straight["quantile_standard_error"], rel=1e-9)

    planning = {"life_at_use": 50_000, "sigma": 0.8, "voltage": 4.0}
    power = accelerated_life_test_plan(
        {"voltage": {"relationship": "inverse_power", "use": 100, "low": 150, "high": 400}},
        planning,
        60,
        800,
        "lognormal",
        criterion,
    )
    straight = accelerated_life_test_plan(
        {"voltage": {"relationship": "linear", "use": math.log(100), "low": math.log(150), "high": math.log(400)}},
        planning,
        60,
        800,
        "lognormal",
        criterion,
    )
    assert power["plan"]["n_units"].tolist() == straight["plan"]["n_units"].tolist()
    assert np.log(power["plan"]["voltage"]).to_numpy() == pytest.approx(
        straight["plan"]["voltage"].to_numpy(), rel=1e-9
    )
    assert power["log_determinant"] == pytest.approx(straight["log_determinant"], rel=1e-9)


def test_a_stress_that_lengthens_life_mirrors_one_that_shortens_it() -> None:
    planning = {"life_at_use": 2000.0, "sigma": 0.7, "load": 1.2}
    shortens = accelerated_life_test_plan(LOAD, planning, 80, 300)
    lengthens = accelerated_life_test_plan(
        {"load": {"relationship": "linear", "use": 0.0, "low": -3.0, "high": -1.0}}, {**planning, "load": -1.2}, 80, 300
    )
    assert lengthens["plan"]["load"].tolist()[::-1] == pytest.approx((-shortens["plan"]["load"]).tolist(), abs=1e-6)
    assert lengthens["plan"]["n_units"].tolist()[::-1] == shortens["plan"]["n_units"].tolist()
    assert lengthens["quantile_standard_error"] == pytest.approx(shortens["quantile_standard_error"], rel=1e-8)


@pytest.mark.parametrize("criterion", life.CRITERIA)
def test_two_stresses_give_a_plan_that_estimates_both(criterion: str) -> None:
    """The plan has three settings or more, off one line, and no random competitor passes its bound."""
    result = accelerated_life_test_plan(TWO, TWO_PLANNING, 200, 3000, criterion=criterion)
    plan = result["plan"]
    assert len(plan) >= 3
    assert plan["n_units"].sum() == 200
    assert plan["temperature"].between(60, 110).all()
    assert plan["voltage"].between(10, 20).all()
    assert result["efficiency_lower_bound"] > 0.999

    test = life._life_test(TWO, TWO_PLANNING, (3000, "weibull", 0.1), ranges=True)
    rng = np.random.default_rng(11)
    for _ in range(400):
        n_levels = int(rng.integers(3, 7))
        precision = life._precision(test, test.settings(rng.random((n_levels, 2))), rng.dirichlet(np.ones(n_levels)))
        if precision is not None and criterion == "d_optimal":
            efficiency = math.exp((precision.log_determinant + 4 * math.log(200) - result["log_determinant"]) / 4)
            assert efficiency * result["efficiency_lower_bound"] <= 1.0 + 1e-9
        elif precision is not None:
            efficiency = result["quantile_standard_error"] ** 2 * 200 / precision.variance
            assert efficiency * result["efficiency_lower_bound"] <= 1.0 + 1e-9


@pytest.mark.parametrize("criterion", life.CRITERIA)
def test_three_stresses(criterion: str) -> None:
    stresses = {**TWO, "humidity": {"relationship": "linear", "use": 40, "low": 40, "high": 85}}
    result = accelerated_life_test_plan(stresses, {**TWO_PLANNING, "humidity": 0.03}, 300, 3000, criterion=criterion)
    plan = result["plan"]
    assert list(plan.columns[:3]) == ["temperature", "voltage", "humidity"]
    assert len(plan) >= 4
    assert plan["n_units"].sum() == 300
    assert plan["humidity"].between(40, 85).all()
    assert result["efficiency_lower_bound"] > 0.995
    # The plan can be evaluated as the caller's own, so every coefficient is estimable.
    again = evaluate_life_test_plan(
        plan[["temperature", "voltage", "humidity", "n_units"]], stresses, {**TWO_PLANNING, "humidity": 0.03}, 3000
    )
    assert again["log_determinant"] == pytest.approx(result["log_determinant"], rel=1e-8)


def test_the_fractions_of_three_stresses_are_found_before_the_iteration_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first choice of fractions is over 27 settings, whose sum is rounded beyond 1e-15 of 1."""
    stresses = {**TWO, "humidity": {"relationship": "linear", "use": 40, "low": 40, "high": 85}}
    test = life._life_test(stresses, {**TWO_PLANNING, "humidity": 0.03}, (3000, "weibull", 0.1), ranges=True)
    iterations = []

    def counted(*args: object, **kwargs: object) -> optimize.OptimizeResult:
        result = optimize.minimize(*args, **kwargs)
        if not iterations:
            assert len(args[1]) == 27, "the first choice is over every setting of three stresses at 3 levels"  # type: ignore[arg-type]
        iterations.append(result.nit)
        return result

    monkeypatch.setattr(life, "minimize", counted)
    monkeypatch.setattr(life, "_polished", _unpolished)
    life._best_fractions(test, "d_optimal")
    assert 0 < iterations[0] < 100


@pytest.mark.slow
def test_two_stresses_lose_nothing_against_the_plan_on_one_line() -> None:
    """A plan on a line through the use conditions cannot estimate both stresses; the plan built matches it.

    With the voltage held in a fixed proportion to the temperature's scale, the two stresses are one, and the
    best plan for that one stress is found by the one-stress search. The two-stress plan, which estimates
    every coefficient, has a variance no larger than any such line's, to the weight of the D-criterion.
    """
    result = accelerated_life_test_plan(TWO, TWO_PLANNING, 20_000, 3000)
    variance = result["quantile_standard_error"] ** 2 * 20_000
    test = life._life_test(TWO, TWO_PLANNING, (3000, "weibull", 0.1), ranges=True)
    contrast = np.array([1.0, 0.0, test.contrast[-1]])
    smallest = math.inf
    for direction in np.linspace(0.0, 1.0, 21):
        # Settings from the use conditions to the point on the region's edge that `direction` picks.
        end = test.settings(np.array([[1.0, direction]]))[0] - test.use
        for lower in np.linspace(0.05, 0.95, 37):
            for fraction in np.linspace(0.05, 0.95, 37):
                information = np.zeros((3, 3))
                for along, weight in ((lower, fraction), (1.0, 1.0 - fraction)):
                    setting = test.use + along * end
                    if (setting < test.low - 1e-12).any():
                        information[:] = np.nan
                        break
                    f11, f12, f22 = life._elements(test.censoring(setting[None, :])[0, 0], "weibull") / 0.6**2
                    x = np.array([1.0, -along])
                    unit = np.array(
                        [
                            [f11, -along * f11, f12],
                            [-along * f11, along * along * f11, -along * f12],
                            [f12, -along * f12, f22],
                        ]
                    )
                    assert unit[:2, :2] == pytest.approx(f11 * np.outer(x, x))
                    information += weight * unit
                if np.isfinite(information).all():
                    smallest = min(smallest, contrast @ np.linalg.solve(information, contrast))
    assert variance <= smallest * (1.0 + 2e-4)


def test_a_prior_spreads_the_plan_and_a_table_is_the_same_prior() -> None:
    result = accelerated_life_test_plan(TEMPERATURE, PRIOR, 100, 5000)
    assert result["plan"]["n_units"].sum() == 100
    assert result["efficiency_lower_bound"] > 0.99
    local = accelerated_life_test_plan(TEMPERATURE, PLANNING, 100, 5000)
    assert result["quantile_standard_error"] > local["quantile_standard_error"]

    names, values = _parameter_values(PRIOR)
    table = accelerated_life_test_plan(TEMPERATURE, pd.DataFrame(values, columns=names), 100, 5000)
    pd.testing.assert_frame_equal(table["plan"], result["plan"])
    assert table["efficiency_lower_bound"] == pytest.approx(result["efficiency_lower_bound"])


def test_a_search_stopped_early_reports_a_lower_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """With one round of additions the plan is not the best, and the bound still holds."""
    best = accelerated_life_test_plan(TEMPERATURE, PLANNING, 1000, 5000, criterion="d_optimal")
    monkeypatch.setattr(life, "_MAX_ADDITIONS", 1)
    monkeypatch.setattr(life, "_MAX_REFINEMENTS", 0)
    monkeypatch.setattr(life, "_polished", _unpolished)
    monkeypatch.setattr(
        life,
        "_whole_units",
        lambda _test, coded, fractions, n_units, _criterion: (coded, np.round(fractions * n_units)),
    )
    early = accelerated_life_test_plan(TEMPERATURE, PLANNING, 1000, 5000, criterion="d_optimal")
    efficiency = math.exp((early["log_determinant"] - best["log_determinant"]) / 3)
    assert early["efficiency_lower_bound"] <= efficiency + 1e-9 < 1.0


def test_few_units_are_all_used() -> None:
    result = accelerated_life_test_plan(TEMPERATURE, {**PLANNING, "life_at_use": 20_000}, 10, 5000)
    assert result["plan"]["n_units"].sum() == 10
    assert (result["plan"]["n_units"] >= 1).all()
    assert len(result["plan"]) >= 2
    assert 0.5 < result["efficiency_lower_bound"] <= 1.0


def test_whole_units_empty_a_setting_that_holds_almost_nothing() -> None:
    test = life._life_test(TEMPERATURE, PLANNING, (5000, "weibull", 0.1), ranges=True)
    coded = np.array([[0.63], [0.2], [1.0], [0.05], [0.4]])
    fractions = np.array([0.69, 0.005, 0.295, 0.005, 0.005])
    settings, counts = life._whole_units(test, coded, fractions, 12, "quantile_variance")
    assert counts.sum() == 12
    assert (counts >= 1).all()
    assert len(settings) == len(counts) < 5
    # The settings that the search moved to the same place are one setting of the plan.
    gaps = np.abs(settings[:, None, 0] - settings[None, :, 0])[~np.eye(len(settings), dtype=bool)]
    assert gaps.min() > 0.01
    # More settings than units: the three that hold the most.
    settings, counts = life._whole_units(test, coded, fractions, 3, "quantile_variance")
    assert counts.sum() == 3
    assert len(settings) <= 3


def test_whole_units_take_nothing_from_an_empty_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """A setting that the search has emptied gives no more units.

    The loss here is a function of the counts alone, so the moves are the same on every platform.
    """
    test = life._life_test(TEMPERATURE, PLANNING, (5000, "weibull", 0.1), ranges=True)
    wanted = np.array([0, 4, 2]) / 6

    def distance(_test: object, coded: np.ndarray, fractions: np.ndarray, _criterion: str) -> tuple:
        return -float(((fractions - wanted) ** 2).sum()), np.zeros_like(coded), np.zeros_like(fractions)

    monkeypatch.setattr(life, "_plan_value", distance)
    coded = np.array([[0.1], [0.5], [0.9]])
    settings, counts = life._whole_units(test, coded, np.array([0.34, 0.33, 0.33]), 6, "quantile_variance")
    assert settings[:, 0].tolist() == [0.5, 0.9]
    assert counts.tolist() == [4, 2]
    # Two moves take the units from 2, 2, 2 to 0, 4, 2; the rounding stops after the most moves it makes.
    monkeypatch.setattr(life, "_MAX_MOVES", 1)
    settings, counts = life._whole_units(test, coded, np.array([0.34, 0.33, 0.33]), 6, "quantile_variance")
    assert settings[:, 0].tolist() == [0.5, 0.9, 0.1]
    assert counts.tolist() == [3, 2, 1]


def test_settings_that_meet_are_joined() -> None:
    test = life._life_test(TEMPERATURE, PLANNING, (5000, "weibull", 0.1), ranges=True)
    coded = np.array([[0.5], [0.9], [0.5004], [0.2]])
    kept, fractions, _ = life._joined(test, coded, np.array([0.3, 0.4, 0.3 - 1e-12, 1e-12]))
    assert coded[kept].tolist() == [[0.9], [0.5]]
    assert fractions == pytest.approx([0.4, 0.6])


def test_a_setting_the_model_needs_is_not_joined() -> None:
    """The voltage in use is its lowest level, so only the setting that moves off it estimates the voltage.

    That setting is kept, and moved to the far end of the voltage's range: next to the first setting, the voltage's
    coefficient would be estimable in name only.
    """
    test = life._life_test(TWO, TWO_PLANNING, (3000, "weibull", 0.1), ranges=True)
    coded = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0005]])
    kept, fractions, moved = life._joined(test, coded, np.array([0.5, 0.4, 0.1]))
    assert kept.tolist() == [0, 1, 2]
    assert moved[kept].tolist() == [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    assert fractions == pytest.approx([0.5, 0.4, 0.1])
    assert coded[2].tolist() == [0.0, 0.0005]  # the caller's settings are not changed
    # With a fourth setting that estimates the voltage, the setting next to the first is joined to it.
    coded = np.vstack([coded, [[1.0, 1.0]]])
    kept, fractions, moved = life._joined(test, coded, np.array([0.5, 0.3, 0.1, 0.1]))
    assert kept.tolist() == [0, 1, 3]
    assert moved[kept].tolist() == coded[kept].tolist()
    assert fractions == pytest.approx([0.6, 0.3, 0.1])


def test_the_setting_kept_apart_is_the_one_farthest_from_where_it_joined() -> None:
    """A copy of a setting, a hair from it, is joined; the setting that moved off the voltage's level is kept."""
    test = life._life_test(TWO, TWO_PLANNING, (3000, "weibull", 0.1), ranges=True)
    coded = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.00001], [0.0, 0.0005]])
    kept, fractions, moved = life._joined(test, coded, np.array([0.5, 0.3, 0.15, 0.05]))
    assert kept.tolist() == [0, 1, 3]
    assert moved[kept].tolist() == [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    assert fractions == pytest.approx([0.5, 0.45, 0.05])


#: Four stresses, three of whose use is the lowest level, with planning values from a random search.
FOUR = {
    "temperature": {"relationship": "arrhenius", "use": 40, "low": 60, "high": 130},
    "voltage": {"relationship": "inverse_power", "use": 10, "low": 10, "high": 30},
    "humidity": {"relationship": "linear", "use": 40, "low": 40, "high": 95},
    "vibration": {"relationship": "linear", "use": 1, "low": 1, "high": 5},
}
FOUR_PLANNING = {
    "sigma": 1.38409,
    "temperature": -0.081438,
    "voltage": 4.24002,
    "humidity": -0.095793,
    "vibration": -0.392982,
}


def test_the_settings_that_estimate_the_stresses_in_use_stay_in_the_plan() -> None:
    """The quantile in use hardly depends on a stress whose use is its lowest level.

    The search gives the settings that estimate those stresses almost no units, and the rounding moves them next
    to another setting; they stay, with one unit each, so that the plan estimates every coefficient, and none is
    within the distance at which two settings are joined.
    """
    result = accelerated_life_test_plan(
        FOUR, {**FOUR_PLANNING, "life_at_use": 30_000}, 300, 111.837, distribution="lognormal", quantile=0.9
    )
    plan = result["plan"]
    assert len(plan) == 5
    assert plan["n_units"].sum() == 300
    assert (plan["n_units"] >= 1).all()
    test = life._life_test(FOUR, {**FOUR_PLANNING, "life_at_use": 30_000}, (111.837, "lognormal", 0.9), ranges=True)
    settings = np.column_stack(
        [life._transformed(n, r, plan[n]) for n, r in zip(test.stresses, test.relationships, strict=True)]
    )
    coded = (settings - test.low) / (test.high - test.low)
    gaps = np.abs(coded[:, None] - coded[None]).max(axis=-1) + np.eye(len(plan))
    assert gaps.min() >= life._SAME_SETTING
    # Only the bound's range: the quantile hardly depends on two coefficients, so the gain of a setting that
    # estimates them is large and moves with the last digits of BLAS. With more BLAS threads, or life_at_use
    # changed by 1e-12, the bound went from 0.45 to 0.99, and it was 0.86 on Windows, for plans whose variances
    # differ by under 1%.
    assert 0 < result["efficiency_lower_bound"] <= 1.0
    # Too few failures are expected even with every setting the model needs: refused for that, not for the joins.
    with pytest.raises(ValueError, match="failures by the censoring time"):
        accelerated_life_test_plan(
            FOUR, {**FOUR_PLANNING, "life_at_use": 30853735.67}, 300, 111.837, distribution="lognormal", quantile=0.9
        )


def test_exports() -> None:
    assert experiments.accelerated_life_test_plan is life.accelerated_life_test_plan
    assert experiments.evaluate_life_test_plan is life.evaluate_life_test_plan
    assert {"accelerated_life_test_plan", "evaluate_life_test_plan"} <= set(experiments.__all__)


# --- Refusals ----------------------------------------------------------------------------------


def _with(stress: dict) -> dict:
    return {"temperature": {**TEMPERATURE["temperature"], **stress}}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"criterion": "a_optimal"}, "criterion must be one of"),
        ({"stresses": [TEMPERATURE]}, "stresses is a mapping of 1 to 4"),
        ({"stresses": {}}, "stresses is a mapping of 1 to 4"),
        ({"stresses": dict.fromkeys("abcde", TEMPERATURE["temperature"])}, "stresses is a mapping of 1 to 4"),
        ({"stresses": {"sigma": TEMPERATURE["temperature"]}}, "cannot be named 'sigma'"),
        ({"stresses": {"n_units": TEMPERATURE["temperature"]}}, "cannot be named 'n_units'"),
        ({"distribution": "gamma"}, "distribution must be one of"),
        ({"censoring_time": 0}, "censoring_time must be a positive number"),
        ({"censoring_time": "5000"}, "censoring_time must be a positive number"),
        ({"censoring_time": True}, "censoring_time must be a positive number"),
        ({"censoring_time": math.inf}, "censoring_time must be a positive number"),
        ({"quantile": 0.0}, "quantile must be a number between 0 and 1"),
        ({"quantile": 1.0}, "quantile must be a number between 0 and 1"),
        ({"quantile": "0.1"}, "quantile must be a number between 0 and 1"),
        ({"stresses": {"temperature": "arrhenius"}}, "needs a 'relationship'"),
        ({"stresses": _with({"relationship": "eyring"})}, "needs a 'relationship'"),
        (
            {"stresses": {"temperature": {"relationship": "arrhenius", "use": 50, "high": 120}}},
            "needs a number for each of use, low, high",
        ),
        ({"stresses": _with({"low": "60"})}, "needs a number for each of use, low, high"),
        ({"stresses": _with({"low": 120})}, "needs 'low' below 'high'"),
        ({"stresses": _with({"use": -300})}, "a temperature above -273.15"),
        ({"stresses": _with({"relationship": "inverse_power", "use": 0})}, "a positive number"),
        (
            {"planning_values": {"life_at_use": 2e5, "sigma": 0.5}},
            "needs exactly these names: life_at_use, temperature, sigma",
        ),
        ({"planning_values": {**PLANNING, "voltage": 2.0}}, "needs exactly these names"),
        ({"planning_values": [2e5, 0.7, 0.5]}, "needs exactly these names"),
        ({"planning_values": pd.DataFrame({"life_at_use": [2e5], "sigma": [0.5]})}, "needs exactly these names"),
        ({"planning_values": {**PLANNING, "sigma": 0.0}}, "life_at_use and sigma must be positive"),
        ({"planning_values": {**PLANNING, "life_at_use": -1.0}}, "life_at_use and sigma must be positive"),
        (
            {"planning_values": {**PLANNING, "sigma": {"distribution": "normal", "mean": 0.5, "sd": 0.5}}},
            "life_at_use and sigma must be positive",
        ),
        ({"planning_values": {**PLANNING, "sigma": {"distribution": "gamma"}}}, "The prior of 'sigma'"),
        ({"n_units": 2}, "n_units must be a whole number of at least 3"),
        ({"n_units": 10.5}, "n_units must be a whole number of at least 3"),
        ({"n_units": True}, "n_units must be a whole number of at least 3"),
        ({"n_units": "100"}, "n_units must be a whole number of at least 3"),
        ({"planning_values": {**PLANNING, "sigma": 0.02}, "censoring_time": 30}, "cannot estimate every coefficient"),
        ({"n_units": 5, "censoring_time": 100}, "fewer than the 3 coefficients"),
    ],
)
def test_refusals(changes: dict, message: str) -> None:
    arguments = {"stresses": TEMPERATURE, "planning_values": PLANNING, "n_units": 100, "censoring_time": 5000}
    with pytest.raises(ValueError, match=message):
        accelerated_life_test_plan(**{**arguments, **changes})


@pytest.mark.parametrize(
    ("plan", "message"),
    [
        ({"temperature": [80, 120], "n_units": [50, 50]}.items(), "plan must be a DataFrame"),
        (pd.DataFrame({"temperature": [80, 120]}), "plan must be a DataFrame"),
        (pd.DataFrame({"temperature": [80, 120], "n_units": [5, 5], "voltage": [1, 2]}), "plan must be a DataFrame"),
        (pd.DataFrame({"temperature": [], "n_units": []}), "plan must be a DataFrame"),
        (pd.DataFrame({"temperature": [80, 120], "n_units": [50, 0]}), "whole number of at least 1"),
        (pd.DataFrame({"temperature": [80, 120], "n_units": [50, 2.5]}), "whole number of at least 1"),
        (pd.DataFrame({"temperature": [80, -280], "n_units": [50, 50]}), "a temperature above -273.15"),
        (pd.DataFrame({"temperature": [80, np.nan], "n_units": [50, 50]}), "a temperature above -273.15"),
        (pd.DataFrame({"temperature": [100], "n_units": [100]}), "needs at least 2 settings"),
        (pd.DataFrame({"temperature": [100, 100], "n_units": [50, 50]}), "needs at least 2 settings"),
        (pd.DataFrame({"temperature": [52, 55], "n_units": [5, 5]}), "fewer than the 3 coefficients"),
    ],
)
def test_refused_plans(plan: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_life_test_plan(plan, {"temperature": {"relationship": "arrhenius", "use": 50}}, PLANNING, 5000)


def test_a_refused_plan_shows_its_expected_failures() -> None:
    with pytest.raises(ValueError, match="expected_failures") as refusal:
        evaluate_life_test_plan(
            pd.DataFrame({"temperature": [100], "n_units": [100]}),
            {"temperature": {"relationship": "arrhenius", "use": 50}},
            PLANNING,
            5000,
        )
    assert "100.0" in str(refusal.value)


# The limit at Elfving's direction (#1554).


def largest_on_edges(test: life._LifeTest, weights: np.ndarray, n_points: int = 2001) -> float:
    """Return the largest gain over every edge of the test region, on a fine grid along each."""
    n_stresses = len(test.stresses)
    along = np.linspace(0.0, 1.0, n_points)
    edges = []
    for free in range(n_stresses):
        for corner in itertools.product((0.0, 1.0), repeat=n_stresses - 1):
            edge = np.tile(np.insert(np.array(corner), free, 0.0), (n_points, 1))
            edge[:, free] = along
            edges.append(edge)
    return float(life._gains(test.units(test.settings(np.vstack(edges))), weights).max())


def equal_linear_stresses(n_stresses: int, coefficient: float, location: float) -> tuple[dict, dict]:
    """Return linear stresses alike in every way, the region where the gain has two peaks on each edge."""
    stresses = {f"s{j}": {"relationship": "linear", "use": 0.0, "low": 0.0, "high": 1.0} for j in range(n_stresses)}
    planning = {"life_at_use": 1000 * math.exp(location), "sigma": 0.3, **dict.fromkeys(stresses, coefficient)}
    return stresses, planning


@pytest.mark.parametrize("nudge", [2, 3, 26])
def test_the_limit_at_elfving_s_direction_is_close_to_the_plan(nudge: int) -> None:
    """With life_at_use changed in its last digits the plan's own direction gave limits of 0.39 to 0.92.

    The limit is held to the plan's efficiency against the best plan known here, standard error 1.38414795: the
    limit can be no higher than that, and it should be close to it. Which plan the search reaches changes with the
    rounding of the linear algebra library (standard errors of 1.38415 to 1.38893 over its builds on Linux, and on
    macOS a limit of 0.976), so the plan's own efficiency is not what this test checks.
    """
    planning = {**FOUR_PLANNING, "life_at_use": 30_000 * (1 + nudge * 1e-12)}
    result = accelerated_life_test_plan(FOUR, planning, 300, 111.837, distribution="lognormal", quantile=0.9)
    at_most = (1.38414795 / result["quantile_standard_error"]) ** 2 * (1 + 1e-6)
    assert at_most - 0.01 < result["efficiency_lower_bound"] <= at_most


@pytest.mark.parametrize("nudge", [2, 6])
def test_a_large_test_gets_the_best_plan_whatever_the_last_digits(nudge: int) -> None:
    """The polish stopped at a plan of efficiency 0.83, and the rounding moves at most 20 of 100,000 units (#1554).

    With life_at_use changed in its last digits, the plan for 100,000 units had an efficiency of 0.970. The search
    now reaches above 0.999 on Linux and 0.9955 on macOS, whose linear algebra library rounds differently; the
    bound sits between that and the 0.970 it guards against.
    """
    planning = {**FOUR_PLANNING, "life_at_use": 30_000 * (1 + nudge * 1e-12)}
    result = accelerated_life_test_plan(FOUR, planning, 100_000, 111.837, distribution="lognormal", quantile=0.9)
    assert result["efficiency_lower_bound"] > 0.99


@pytest.mark.parametrize("n_sets", [1, 8])
def test_the_limit_is_no_higher_than_another_plan_allows(n_sets: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Over equal stresses the climbs from the lattice missed the top of the gain: the limit said 0.99995 (#1554).

    A plan over six other settings has a variance only 0.9972 times the chosen plan's, so no limit may pass that.
    With a prior of sets a millionth apart, the climbs missed it again until they started from the edges too.
    The search without its last step chooses that plan: the step now finds one as good as the six settings.
    """
    monkeypatch.setattr(life, "_MAX_REFINEMENTS", 0)
    stresses, planning = equal_linear_stresses(4, 3.0, 1.2)
    if n_sets > 1:
        rng = np.random.default_rng(0)
        planning = pd.DataFrame({k: v * np.exp(1e-6 * rng.standard_normal(n_sets)) for k, v in planning.items()})
    best = accelerated_life_test_plan(stresses, planning, 100, 1000.0, distribution="weibull", quantile=0.1)
    settings = [(0, 0, 0, 0.575), (0, 0, 0.575, 0), (0, 0.375, 0, 0), (0, 0.575, 0, 0), (0.375, 0, 0, 0), (1, 1, 1, 1)]
    plan = pd.DataFrame(settings, columns=list(stresses)).assign(n_units=[2076, 2076, 252, 1868, 2512, 1216])
    other = evaluate_life_test_plan(plan, stresses, planning, 1000.0, distribution="weibull", quantile=0.1)
    ceiling = other["quantile_standard_error"] ** 2 * plan["n_units"].sum() / best["quantile_standard_error"] ** 2 / 100
    assert ceiling < 0.998
    assert best["efficiency_lower_bound"] <= ceiling * (1 + 1e-9)


@pytest.mark.parametrize(("n_stresses", "coefficient", "location"), [(3, 4.0, 0.9), (4, 3.0, 1.2)])
def test_the_top_of_the_plan_s_own_gain_is_on_an_edge(n_stresses: int, coefficient: float, location: float) -> None:
    """From four lattice settings the climbs missed the top of the plan's own gain by up to 2.5% (#1554)."""
    stresses, planning = equal_linear_stresses(n_stresses, coefficient, location)
    test = life._life_test(stresses, planning, (1000.0, "lognormal", 0.01), ranges=True)
    coded, fractions = life._best_fractions(test, "quantile_variance")
    weights, _ = life._estimable(test, test.settings(coded), fractions).gain_weights("quantile_variance", 0.0)
    assert life._largest_gain(test, weights, coded, life._N_PEAKS)[0] >= largest_on_edges(test, weights) * (1 - 1e-9)


def test_the_top_of_elfving_s_gain_is_found() -> None:
    """The direction levels the gain over the candidates; the climbs still find its top, which lies on an edge."""
    test = life._life_test(FOUR, {**FOUR_PLANNING, "life_at_use": 30_000}, (111.837, "lognormal", 0.9), ranges=True)
    coded, fractions = life._best_fractions(test, "quantile_variance")
    precision = life._estimable(test, test.settings(coded), fractions)
    direction = life._elfving_direction(
        test, life._candidates(len(test.stresses)), precision.solved[0] / precision.variance
    )
    assert direction @ test.contrast == pytest.approx(1.0)
    # A solver that loses the direction gives none, and the plan's own limit stands.
    lost = optimize.OptimizeResult(x=np.full(len(direction) + 1, np.nan))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(life, "minimize", lambda *_, **__: lost)
        assert life._elfving_direction(test, coded, direction) is None
    weights = (direction[:, None] * direction[None, :])[None]
    largest = life._largest_gain(test, weights, coded, life._N_PEAKS)[0]
    assert largest >= largest_on_edges(test, weights) * (1 - 1e-9)
    # A direction is the best over every plan, so its limit is below the plan's variance.
    assert 1.0 / largest <= precision.variance


def test_a_lost_direction_leaves_the_plan_s_own_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    planning = {**FOUR_PLANNING, "life_at_use": 30_000}
    kept = accelerated_life_test_plan(FOUR, planning, 300, 111.837, distribution="lognormal", quantile=0.9)

    monkeypatch.setattr(life, "_elfving_direction", lambda *_: None)
    without = accelerated_life_test_plan(FOUR, planning, 300, 111.837, distribution="lognormal", quantile=0.9)
    assert 0 < without["efficiency_lower_bound"] <= kept["efficiency_lower_bound"]


@pytest.mark.parametrize(
    ("seed", "distribution", "censoring_time", "quantile"),
    [(0, "weibull", 5000, 0.1), (5, "weibull", 5000, 0.1), (5, "lognormal", 111.837, 0.9)],
)
def test_a_prior_takes_elfving_s_direction_too(
    seed: int, distribution: str, censoring_time: float, quantile: float
) -> None:
    """Four sets of planning values a millionth apart.

    The plan's own direction gave 0.65 and 0.37 for the Weibull life. For the lognormal life, climbs from the lattice
    alone missed the top of Elfving's gain, and the limit passed 0.9942, what the plan for one set gives (#1554).
    """
    rng = np.random.default_rng(seed)
    planning = {**FOUR_PLANNING, "life_at_use": 30_000}
    table = pd.DataFrame({name: value * np.exp(1e-6 * rng.standard_normal(4)) for name, value in planning.items()})
    options = {"distribution": distribution, "quantile": quantile}
    result = accelerated_life_test_plan(FOUR, table, 300, censoring_time, **options)
    other = accelerated_life_test_plan(FOUR, planning, 300, censoring_time, **options)["plan"][[*FOUR, "n_units"]]
    error = evaluate_life_test_plan(other, FOUR, table, censoring_time, **options)["quantile_standard_error"]
    ceiling = (error / result["quantile_standard_error"]) ** 2
    assert 0.99 < result["efficiency_lower_bound"] <= ceiling * (1 + 1e-9)


def test_the_d_optimal_limit_is_atwood_s() -> None:
    """Thirds at three settings on a line have a D-efficiency of (2/3)**(1/3); Atwood's limit says 6/7, not 0.846."""
    test = life._life_test(LOAD, {"life_at_use": 10.0, "sigma": 1.0, "load": 1.0}, (1e9, "lognormal", 0.1), ranges=True)
    coded, fractions = np.array([[0.0], [0.5], [1.0]]), np.full(3, 1 / 3)
    precision = life._estimable(test, test.settings(coded), fractions)
    bound = math.exp((precision.log_determinant - life._limit(test, coded, fractions, "d_optimal")) / 3)
    assert bound == pytest.approx(6 / 7, rel=1e-9)
    assert bound < (2 / 3) ** (1 / 3)
