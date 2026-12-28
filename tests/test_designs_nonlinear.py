# (c) Kevin Dunn, 2010-2026. MIT License.
"""Optimal designs for nonlinear models, checked against optima that follow from the model itself.

One design is a published one, Box and Lucas's (1959). Each other expected design is either the
solution of the criterion's stationarity condition, written out in the test, or the result of a
second, slower computation in this file: analytic derivatives, a grid over the region, and the
multiplicative algorithm for the best design measure.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

from process_improve.experiments import Factor
from process_improve.experiments import designs_nonlinear as nonlinear

MICHAELIS_MENTEN = "v_max * substrate / (k_m + substrate)"
LOGISTIC = "1 / (1 + exp(-(intercept + slope * dose)))"
SUBSTRATE = [Factor(name="substrate", low=0, high=10)]
DOSE = [Factor(name="dose", low=-10, high=10)]


def nonlinear_design(*args: object, **kwargs: object) -> dict:
    """Call the function with a seed unless the test gives one, so that no test depends on the starts drawn."""
    kwargs.setdefault("random_state", 0)
    return nonlinear.nonlinear_design(*args, **kwargs)  # type: ignore[arg-type]


def _support(result: dict) -> np.ndarray:
    return result["support_points"].drop(columns="n_runs").to_numpy()


def _log_determinant(rows: np.ndarray) -> float:
    """Return the log-determinant of the information of runs whose weighted derivatives are ``rows``."""
    return float(np.linalg.slogdet(rows.T @ rows)[1])


def _best_measure(rows: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return weights on candidate settings by the multiplicative algorithm, their criterion and its shortfall.

    ``rows[i, q]`` holds the weighted derivatives at candidate ``i`` for parameter value ``q``. Each weight is
    multiplied by its sensitivity over the number of parameters, 1000 times. The criterion of the best weights
    is above the one returned by at most the shortfall: the largest sensitivity less the number of parameters.
    """
    n_candidates, _, p = rows.shape
    weights = np.full(n_candidates, 1.0 / n_candidates)
    for _ in range(1000):
        information = np.einsum("n,nqi,nqj->qij", weights, rows, rows)
        sensitivity = np.einsum("nqi,qij,nqj->n", rows, np.linalg.inv(information), rows) / rows.shape[1]
        weights = weights * sensitivity / p
    return weights, float(np.linalg.slogdet(information)[1].mean()), float(sensitivity.max() - p)


# ---------------------------------------------------------------------------
# Locally D-optimal designs with a closed form
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rate", [0.05, 0.3, 2.0])
def test_exponential_decay_runs_sit_at_one_over_the_rate(rate: float) -> None:
    """For ``exp(-rate * time)`` the information is ``time**2 * exp(-2 * rate * time)``, largest at ``1 / rate``."""
    result = nonlinear_design("exp(-rate * time)", [Factor(name="time", low=0, high=40)], {"rate": rate}, n_runs=3)

    assert _support(result) == pytest.approx(np.array([[1 / rate]]), rel=1e-6)
    assert result["support_points"]["n_runs"].tolist() == [3]
    assert result["expected_log_determinant"] == pytest.approx(math.log(3 * (1 / rate) ** 2 * math.exp(-2)), abs=1e-9)
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize(("k_m", "high"), [(1.5, 10.0), (0.2, 3.0), (40.0, 25.0)])
def test_michaelis_menten_support(k_m: float, high: float) -> None:
    """Two runs estimate two parameters, so the determinant is the squared determinant of the 2 by 2 derivatives.

    With one run at ``high`` (the derivative with respect to ``v_max`` rises with the concentration), the
    determinant as a function of the other concentration ``s`` is proportional to
    ``s * (high - s) / (k_m + s)**2``, whose slope is zero at ``s = k_m * high / (2 * k_m + high)``.
    """
    result = nonlinear_design(
        MICHAELIS_MENTEN, [Factor(name="substrate", low=0, high=high)], {"v_max": 2.0, "k_m": k_m}, n_runs=6
    )

    assert _support(result) == pytest.approx(np.array([[k_m * high / (2 * k_m + high)], [high]]), rel=1e-6)
    assert result["support_points"]["n_runs"].tolist() == [3, 3]
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-9)


def test_the_two_reactions_of_box_and_lucas() -> None:
    """Box and Lucas (1959), "Design of experiments in non-linear situations", Biometrika 46, 77-90.

    A turns into B and B into C, each at a rate in proportion to what is left. The amount of B is measured,
    and for rates of 0.7 and 0.2 the published design has its runs at times 1.23 and 6.86.
    """
    result = nonlinear_design(
        "first / (first - second) * (exp(-second * time) - exp(-first * time))",
        [Factor(name="time", low=0, high=20)],
        {"first": 0.7, "second": 0.2},
        n_runs=4,
    )

    assert _support(result).ravel() == pytest.approx([1.23, 6.86], abs=0.005)
    assert result["support_points"]["n_runs"].tolist() == [2, 2]


def test_logistic_runs_sit_where_the_stationarity_condition_puts_them() -> None:
    """Two runs at logits ``-c`` and ``c`` have determinant ``(2 * c * w(c))**2``, with ``w = p * (1 - p)``.

    Its slope is zero where ``1 + c * (1 - 2 * p(c)) = 0``, which this test solves; the doses are those logits
    moved by the intercept and divided by the slope.
    """
    logit = brentq(lambda c: 1 + c * (1 - 2 / (1 + math.exp(-c))), 1.0, 2.0)
    intercept, slope = 0.7, 1.6

    result = nonlinear_design(
        LOGISTIC, DOSE, {"intercept": intercept, "slope": slope}, n_runs=4, response="binomial", random_state=1
    )

    assert logit == pytest.approx(1.5434, abs=1e-4)
    assert _support(result).ravel() == pytest.approx(
        [(-logit - intercept) / slope, (logit - intercept) / slope], abs=1e-6
    )
    assert result["support_points"]["n_runs"].tolist() == [2, 2]
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-9)


def test_poisson_runs_of_a_log_linear_model() -> None:
    """For ``exp(b0 + b1 * x)`` with two runs, at ``x1`` and ``x2``, the determinant is ``mu1 * mu2 * (x1 - x2)**2``.

    With a negative slope the mean is largest at the low end, so one run sits there; the other maximises
    ``exp(b1 * x) * x**2``, at ``x = -2 / b1``.
    """
    result = nonlinear_design(
        "exp(b0 + b1 * x)", [Factor(name="x", low=0, high=10)], {"b0": 1.0, "b1": -0.8}, n_runs=2, response="poisson"
    )

    assert _support(result).ravel() == pytest.approx([0.0, 2 / 0.8], abs=1e-6)
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-9)


def test_a_model_linear_in_its_parameters_gives_the_classical_design() -> None:
    """A quadratic in one factor has its D-optimal runs at the two ends and the centre, whatever the coefficients."""
    result = nonlinear_design(
        "b0 + b1 * x + b2 * x ** 2", [Factor(name="x", low=-1, high=1)], {"b0": 3.0, "b1": -2.0, "b2": 0.5}, n_runs=6
    )

    assert _support(result).ravel() == pytest.approx([-1.0, 0.0, 1.0], abs=1e-7)
    assert result["support_points"]["n_runs"].tolist() == [2, 2, 2]
    # det(X'X) for two runs at each of -1, 0, 1 is 2**3 times that of one run each, which is 4.
    assert result["expected_log_determinant"] == pytest.approx(math.log(32.0), abs=1e-9)


def test_two_factors() -> None:
    """A Poisson model with two factors: three runs whose determinant is checked against a grid of every triple."""
    factors = [Factor(name="x1", low=0, high=5), Factor(name="x2", low=0, high=5)]
    result = nonlinear_design("exp(a + b * x1 + c * x2)", factors, {"a": 2.0, "b": -1.0, "c": -0.5}, n_runs=3,
                              response="poisson", random_state=3)  # fmt: skip

    grid = np.linspace(0, 5, 6)
    points = np.array([(u, v) for u in grid for v in grid])
    mean = np.exp(2.0 - points[:, 0] - 0.5 * points[:, 1])
    rows = np.sqrt(mean)[:, None] * np.column_stack([np.ones(len(points)), points])
    best = max(
        _log_determinant(rows[[i, j, m]])
        for i in range(len(points))
        for j in range(i + 1, len(points))
        for m in range(j + 1, len(points))
        if abs(np.linalg.det(rows[[i, j, m]])) > 1e-12
    )

    # The grid holds the optimum's settings, (0, 0), (2, 0) and (0, 4): a run moved by 2 / |coefficient|.
    assert _support(result) == pytest.approx(np.array([[0, 0], [0, 4], [2, 0]]), abs=1e-6)
    assert result["expected_log_determinant"] == pytest.approx(best, abs=1e-9)


def test_a_constraint_on_one_factor_is_a_narrower_range() -> None:
    """``substrate <= 5`` leaves the range 0 to 5, so the runs are those of ``high=5``."""
    priors = {"v_max": 2.0, "k_m": 1.5}
    narrow = nonlinear_design(MICHAELIS_MENTEN, [Factor(name="substrate", low=0, high=5)], priors, n_runs=4)
    limited = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, priors, n_runs=4, constraints=["substrate <= 5"])

    assert _support(limited) == pytest.approx(np.array([[1.5 * 5 / (2 * 1.5 + 5)], [5.0]]), rel=1e-6)
    assert _support(limited) == pytest.approx(_support(narrow), rel=1e-9)
    assert limited["expected_log_determinant"] == pytest.approx(narrow["expected_log_determinant"], abs=1e-9)


def test_a_constraint_between_two_factors() -> None:
    """``x1 + x2 <= 3`` cuts off the run at (0, 4) of :func:`test_two_factors`: no triple inside does better."""
    factors = [Factor(name="x1", low=0, high=5), Factor(name="x2", low=0, high=5)]
    result = nonlinear_design("exp(a + b * x1 + c * x2)", factors, {"a": 2.0, "b": -1.0, "c": -0.5}, n_runs=3,
                              response="poisson", random_state=3, constraints=["x1 + x2 <= 3"])  # fmt: skip

    grid = np.linspace(0, 3, 13)
    points = np.array([(u, v) for u in grid for v in grid if u + v <= 3])
    mean = np.exp(2.0 - points[:, 0] - 0.5 * points[:, 1])
    rows = np.sqrt(mean)[:, None] * np.column_stack([np.ones(len(points)), points])
    triples = rows[np.array(list(itertools.combinations(range(len(points)), 3)))]
    best = float(np.linalg.slogdet(np.einsum("tri,trj->tij", triples, triples))[1].max())

    assert (result["design"].sum(axis=1) <= 3 + 1e-9).all()
    assert _support(result) == pytest.approx(np.array([[0, 0], [0, 3], [2, 0]]), abs=1e-6)
    assert result["expected_log_determinant"] >= best - 1e-9
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-6)


def test_a_curved_constraint_is_kept_and_fixed_runs_need_not_keep_it() -> None:
    """Runs inside a circle, added to a run outside it: every chosen run is inside, and the design is the best."""
    factors = [Factor(name="x1", low=0, high=5), Factor(name="x2", low=0, high=5)]
    fixed = pd.DataFrame({"x1": [5.0], "x2": [5.0]})
    result = nonlinear_design("exp(a + b * x1 + c * x2)", factors, {"a": 2.0, "b": -1.0, "c": -0.5}, n_runs=3,
                              response="poisson", fixed_runs=fixed, constraints=["x1**2 + x2**2 <= 9"])  # fmt: skip

    assert ((result["design"] ** 2).sum(axis=1) <= 9 + 1e-6).all()
    assert result["d_efficiency_lower_bound"] > 0.99


def test_a_constraint_in_other_units_gives_the_same_design() -> None:
    """The same region written in pascals or in bar is one region: the rounding allowed scales with the constraint.

    With the allowance in the constraint's own units, the polished runs of the larger form were refused for
    breaking it by 7e-7, rounding, and the design was left unpolished.
    """
    factors = [Factor(name="T", low=300, high=500), Factor(name="D", low=1, high=100)]
    designs = [
        nonlinear_design(
            "k * exp(-E / T) * D",
            factors,
            {"k": 50.0, "E": 1000.0},
            n_runs=4,
            random_state=seed,
            constraints=[f"{3 * size}*T + {5 * size}*D <= {1600 * size}"],
        )
        for size in (1, 1000, 100000)
        for seed in (0, 1)
    ]
    first = designs[0]["expected_log_determinant"]
    assert [d["expected_log_determinant"] for d in designs] == pytest.approx([first] * len(designs), abs=1e-6)


def test_a_small_region_and_small_units_are_kept() -> None:
    """A region of 4.5% of the box takes three runs; a limit of 5e-9 is kept to within 1e-9 of its own size."""
    factors = [Factor(name="speed", low=0, high=5), Factor(name="feed", low=0, high=5)]
    small = nonlinear_design("a * speed + b * feed", factors, {"a": 1.0, "b": 2.0}, n_runs=3, random_state=0,
                             constraints=["speed + feed <= 1.5"])  # fmt: skip
    assert (small["design"].sum(axis=1) <= 1.5 + 1e-8).all()

    tiny = nonlinear_design("a * exp(b * conc * 1e8)", [Factor(name="conc", low=0, high=1e-8)], {"a": 1.0, "b": 1.0},
                            n_runs=4, random_state=0, constraints=["conc <= 5e-9"])  # fmt: skip
    assert (tiny["design"]["conc"] <= 5e-9 * (1 + 1e-6)).all()


def test_a_constraint_not_defined_over_the_whole_box() -> None:
    """Below T = 350 the square root is not defined: those settings count as outside, and the runs are polished."""
    factors = [Factor(name="T", low=300, high=500), Factor(name="D", low=1, high=100)]
    result = nonlinear_design("k * exp(-E / T) * D", factors, {"k": 50.0, "E": 1000.0}, n_runs=4, random_state=0,
                              constraints=["sqrt(T - 350) + sqrt(D - 20) <= 14"])  # fmt: skip

    runs = result["design"]
    assert (runs["T"] >= 350).all()
    assert (runs["D"] >= 20).all()
    assert (np.sqrt(runs["T"] - 350) + np.sqrt(runs["D"] - 20) <= 14 + 1e-6).all()
    assert 0 < result["d_efficiency_lower_bound"] <= 1


@pytest.mark.parametrize(
    ("constraints", "message"),
    [
        (["x1 + x2 <= -1"], "too few to place runs in"),
        (["x1 + rate <= 3"], "Unknown name"),
        (["x1 + x2 == 3"], "only <, <=, >, >= are supported"),
        ("x1 <= 3", "wrap a single limit in a list"),
    ],
)
def test_constraints_that_are_refused(constraints: object, message: str) -> None:
    factors = [Factor(name="x1", low=0, high=5), Factor(name="x2", low=0, high=5)]
    with pytest.raises((ValueError, TypeError), match=message):
        nonlinear_design("exp(-rate * x1) * x2", factors, {"rate": 1.0}, n_runs=2, constraints=constraints)


# ---------------------------------------------------------------------------
# Designs for a prior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prior",
    [
        {"distribution": "uniform", "low": 0.1, "high": 0.9},
        {"distribution": "normal", "mean": 0.5, "sd": 0.1},
        {"distribution": "lognormal", "median": 0.5, "sd_log": 0.4},
    ],
)
def test_exponential_decay_for_a_prior_sits_at_one_over_the_mean_rate(prior: dict) -> None:
    """The expected log information is ``2 * log(time) - 2 * time * E[rate]``, largest at ``1 / E[rate]``.

    The mean is that of the 256 values the function integrates over. They reproduce the mean of each prior
    to the tolerance of the second assertion, which is the accuracy of the integration rule.
    """
    _, values = nonlinear._parameter_values({"rate": prior})
    exact_mean = 0.5 * math.exp(0.4**2 / 2) if prior["distribution"] == "lognormal" else 0.5

    result = nonlinear_design("exp(-rate * time)", [Factor(name="time", low=0, high=40)], {"rate": prior}, n_runs=2)

    assert values.shape == (256, 1)
    assert _support(result) == pytest.approx(np.array([[1 / values.mean()]]), rel=1e-6)
    assert values.mean() == pytest.approx(exact_mean, rel=1e-3)
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-9)


def test_the_parameter_values_have_the_moments_of_their_priors() -> None:
    """Three priors together: each column's mean and standard deviation, and no correlation between columns."""
    names, values = nonlinear._parameter_values(
        {
            "a": {"distribution": "normal", "mean": 2.0, "sd": 0.5},
            "fixed": 7,
            "b": {"distribution": "uniform", "low": -1.0, "high": 3.0},
            "c": {"distribution": "lognormal", "median": 4.0, "sd_log": 0.25},
        }
    )

    assert names == ["a", "fixed", "b", "c"]
    assert values.shape == (256, 4)
    assert values[:, 1].tolist() == [7.0] * 256
    assert values[:, [0, 2, 3]].mean(axis=0) == pytest.approx([2.0, 1.0, 4.0 * math.exp(0.25**2 / 2)], rel=2e-3)
    # The tails beyond the outermost of 256 values are left out, so a standard deviation is a little small.
    assert values[:, 0].std() == pytest.approx(0.5, rel=0.02)
    assert values[:, 2].std() == pytest.approx(4.0 / math.sqrt(12.0), rel=1e-3)
    assert np.median(np.log(values[:, 3])) == pytest.approx(math.log(4.0), abs=1e-3)
    assert np.abs(np.corrcoef(values[:, [0, 2, 3]], rowvar=False) - np.eye(3)).max() < 0.02
    assert (values[:, 2] > -1.0).all()
    assert (values[:, 2] < 3.0).all()


def test_a_table_of_parameter_values_is_the_prior_it_holds() -> None:
    """The same values, given as a table, give the same design as the prior that produced them."""
    prior = {
        "intercept": {"distribution": "normal", "mean": 0.0, "sd": 0.5},
        "slope": {"distribution": "uniform", "low": 0.8, "high": 2.0},
    }
    names, values = nonlinear._parameter_values(prior)

    from_prior = nonlinear_design(LOGISTIC, DOSE, prior, n_runs=5, response="binomial", random_state=4)
    from_table = nonlinear_design(
        LOGISTIC, DOSE, pd.DataFrame(values, columns=names), n_runs=5, response="binomial", random_state=4
    )

    pd.testing.assert_frame_equal(from_prior["design"], from_table["design"])
    assert from_table["parameters"] == ["intercept", "slope"]
    assert from_prior["expected_log_determinant"] == from_table["expected_log_determinant"]


@pytest.mark.slow
def test_the_design_for_a_prior_against_the_best_design_measure() -> None:
    """A logistic model with a wide prior: the criterion and its bound against a second computation.

    The second computation uses the model's analytic derivatives on a grid of 201 doses, and finds weights on
    the grid by the multiplicative algorithm. The design's D-efficiency against that measure is at least the
    bound the function reports, and at most 1 once the measure's own shortfall is allowed for.
    """
    prior = {
        "intercept": {"distribution": "uniform", "low": -2.0, "high": 2.0},
        "slope": {"distribution": "uniform", "low": 0.5, "high": 3.0},
    }
    _, values = nonlinear._parameter_values(prior)

    def rows(dose: np.ndarray) -> np.ndarray:
        probability = 1 / (1 + np.exp(-(values[None, :, 0] + values[None, :, 1] * dose[:, None])))
        weight = np.sqrt(probability * (1 - probability))
        return np.stack([weight, weight * dose[:, None]], axis=2)

    result = nonlinear_design(LOGISTIC, DOSE, prior, n_runs=10, response="binomial", random_state=0)
    chosen = rows(result["design"]["dose"].to_numpy())
    criterion = float(np.linalg.slogdet(np.einsum("nqi,nqj->qij", chosen, chosen))[1].mean())
    weights, best, shortfall = _best_measure(rows(np.linspace(-10, 10, 201)))
    # The measure has weights that sum to 1; ten runs have ten times its information, in each of 2 parameters.
    efficiency = math.exp((criterion - (best + 2 * math.log(10))) / 2)

    assert result["expected_log_determinant"] == pytest.approx(criterion, abs=1e-9)
    assert shortfall < 1e-3
    assert (weights > 1e-3).sum() > 2  # a wide prior needs more settings than the model has parameters
    assert len(result["support_points"]) > 2
    assert result["d_efficiency_lower_bound"] <= efficiency
    assert efficiency * math.exp(-shortfall / 2) <= 1
    assert result["d_efficiency_lower_bound"] > 0.99


@pytest.mark.slow
def test_the_bound_is_close_to_the_efficiency_when_the_best_design_needs_more_settings_than_runs() -> None:
    """Five runs of a logistic model with a wide prior, whose best design measure has more than five settings.

    The limits from the runs' own settings alone gave a bound of 0.23 here, against an efficiency of 0.98: the
    largest ``d`` over the region is far above its mean over five settings. Spread over a sample of the region,
    the fractions come close to the best measure, and the bound comes within a percent of the efficiency.
    """
    prior = {
        "intercept": {"distribution": "uniform", "low": -4.0, "high": 4.0},
        "slope": {"distribution": "uniform", "low": 0.3, "high": 3.0},
    }
    _, values = nonlinear._parameter_values(prior)

    def rows(dose: np.ndarray) -> np.ndarray:
        probability = 1 / (1 + np.exp(-(values[None, :, 0] + values[None, :, 1] * dose[:, None])))
        weight = np.sqrt(probability * (1 - probability))
        return np.stack([weight, weight * dose[:, None]], axis=2)

    result = nonlinear_design(LOGISTIC, DOSE, prior, n_runs=5, response="binomial", random_state=0)
    weights, best, shortfall = _best_measure(rows(np.linspace(-10, 10, 401)))
    efficiency = math.exp((result["expected_log_determinant"] - (best + 2 * math.log(5))) / 2)

    assert shortfall < 2e-3
    assert (weights > 1e-3).sum() > 5
    assert result["d_efficiency_lower_bound"] <= efficiency
    assert result["d_efficiency_lower_bound"] > efficiency - 0.01


@pytest.mark.slow
def test_the_bound_holds_in_a_constrained_region() -> None:
    """Four runs of a Poisson model in two factors with a wide prior, inside ``x1 + x2 <= 1.2``.

    The constraint cuts off the corner ``(1, 1)``, so the corners the bound takes in are fewer than the box has, and
    its fractions are spread over the region the constraint keeps. The bound stays below the efficiency against the
    best design measure over a grid of that region, which holds the cut's vertices ``(1, 0.2)`` and ``(0.2, 1)``.
    """
    two = [Factor(name="x1", low=0, high=1), Factor(name="x2", low=0, high=1)]
    prior = {
        "a": 0.0,
        "b": {"distribution": "uniform", "low": -3.0, "high": 3.0},
        "c": {"distribution": "uniform", "low": -3.0, "high": 3.0},
    }
    _, values = nonlinear._parameter_values(prior)
    result = nonlinear_design(
        "exp(a + b * x1 + c * x2)",
        two,
        prior,
        n_runs=4,
        response="poisson",
        constraints=["x1 + x2 <= 1.2"],
        random_state=0,
    )
    grid = np.array(list(itertools.product(np.linspace(0, 1, 21), repeat=2)))
    grid = grid[grid.sum(axis=1) <= 1.2 + 1e-12]
    settings = np.column_stack([np.ones(len(grid)), grid])
    root_mean = np.exp((settings @ values.T) / 2)  # the derivatives of a Poisson mean over its standard deviation
    _, best, shortfall = _best_measure(root_mean[:, :, None] * settings[:, None, :])
    efficiency = math.exp((result["expected_log_determinant"] - (best + 3 * math.log(4))) / 3)

    assert shortfall < 2e-3
    assert result["d_efficiency_lower_bound"] <= efficiency


def test_the_bound_is_below_the_efficiency_of_a_poor_design() -> None:
    """For exponential decay the efficiency of runs at ``time`` is ``(rate * time)**2 * exp(2 - 2 * rate * time)``."""
    names, low, high, levels = nonlinear._region([Factor(name="time", low=0, high=40)])
    mean = nonlinear._mean("exp(-rate * time)", names, ["rate"], levels)
    problem = nonlinear._with_exact_slopes(
        nonlinear._Problem(names, low, high, ["rate"], np.array([[0.25]]), mean, "normal")
    )
    rng = np.random.default_rng(0)

    for time in (1.0, 2.5, 4.0, 9.0):
        bound = nonlinear._efficiency_bound(problem, np.full((3, 1), time / 40), np.zeros((1, 1, 1)), rng)
        efficiency = (0.25 * time) ** 2 * math.exp(2 - 2 * 0.25 * time)

        assert bound <= efficiency + 1e-9
        assert (bound == pytest.approx(1.0, abs=1e-9)) == (time == 4.0)


def test_the_bound_of_runs_that_cannot_be_divided_evenly_is_their_efficiency() -> None:
    """Seven runs of a quadratic in one factor sit at -1, 0 and 1, divided 3, 2 and 2.

    With as many settings as parameters the determinant is proportional to the product of the fractions at
    the settings, which is largest when they are equal. The efficiency against equal fractions is therefore
    the cube root of ``27 * (3/7) * (2/7) * (2/7)``, and the bound reaches it.
    """
    result = nonlinear_design(
        "b0 + b1 * x + b2 * x ** 2", [Factor(name="x", low=-1, high=1)], {"b0": 3.0, "b1": -2.0, "b2": 0.5}, n_runs=7
    )

    assert _support(result).ravel() == pytest.approx([-1.0, 0.0, 1.0], abs=1e-7)
    assert sorted(result["support_points"]["n_runs"]) == [2, 2, 3]
    assert result["d_efficiency_lower_bound"] == pytest.approx((27 * 12 / 343) ** (1 / 3), abs=1e-9)


def _linear_problem(model: str, n_factors: int, low: float = 0.0) -> nonlinear._Problem:
    names, lows, highs, levels = nonlinear._region([Factor(name=f"x{i}", low=low, high=1) for i in range(n_factors)])
    mean = nonlinear._mean(model, names, ["b"], levels)
    return nonlinear._with_exact_slopes(
        nonlinear._Problem(names, lows, highs, ["b"], np.array([[2.0]]), mean, "normal")
    )


def test_the_corners_are_left_out_for_many_factors() -> None:
    """Eleven factors have 2048 corners, too many to add to the sample the bound is found over."""
    problem = _linear_problem(" + ".join(f"b * x{i}" for i in range(11)), 11)

    assert nonlinear._corner_rows(problem).shape == (0, 1, 1)
    assert nonlinear._corner_rows(_linear_problem("b * x0", 1)).shape == (2, 1, 1)


def test_a_corner_where_the_model_is_not_defined_is_left_out() -> None:
    """``b * log(x0) + x1`` has no value where ``x0`` is 0, so only the two corners where it is 1 remain."""
    rows = nonlinear._corner_rows(_linear_problem("b * log(x0) + x1", 2))

    assert rows.shape == (2, 1, 1)
    assert rows.ravel() == pytest.approx([0.0, 0.0])
    assert nonlinear._corner_rows(_linear_problem("b * log(x0)", 1, low=-1)).shape == (1, 1, 1)


# ---------------------------------------------------------------------------
# Runs that are made already
# ---------------------------------------------------------------------------


def test_fixed_runs_count_towards_the_information() -> None:
    """With runs at the highest concentration made already, the added runs go to the other support point."""
    fixed = pd.DataFrame({"substrate": [10.0, 10.0], "rate": [1.7, 1.8]})

    result = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, {"v_max": 2.0, "k_m": 1.5}, n_runs=2, fixed_runs=fixed)
    whole = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, {"v_max": 2.0, "k_m": 1.5}, n_runs=4)

    assert _support(result) == pytest.approx(np.array([[1.5 * 10 / 13]]), rel=1e-6)
    assert len(result["design"]) == 2
    assert result["expected_log_determinant"] == pytest.approx(whole["expected_log_determinant"], abs=1e-9)
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-9)


def test_fixed_runs_may_lie_outside_the_region_and_make_up_the_number() -> None:
    """One run made at a concentration above the range, and one run to add: two runs for two parameters.

    The added run maximises the determinant of the two derivative rows, which a grid confirms.
    """
    fixed = pd.DataFrame({"substrate": [25.0]})

    result = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, {"v_max": 2.0, "k_m": 1.5}, n_runs=1, fixed_runs=fixed)

    def row(s: np.ndarray) -> np.ndarray:
        return np.stack([s / (1.5 + s), -2.0 * s / (1.5 + s) ** 2], axis=-1)

    grid = np.linspace(0, 10, 100_001)
    determinant = np.abs(row(np.array(25.0))[0] * row(grid)[:, 1] - row(np.array(25.0))[1] * row(grid)[:, 0])
    assert _support(result)[0, 0] == pytest.approx(grid[np.argmax(determinant)], abs=2e-4)
    assert result["expected_log_determinant"] == pytest.approx(2 * math.log(determinant.max()), abs=1e-8)


def test_no_measure_beats_the_bound_when_runs_are_fixed() -> None:
    """Three runs made, three to add, a prior on both parameters: the bound against 4000 other choices.

    The bound says that no division of the three added runs over any settings has a criterion more than
    ``-2 * log(bound)`` above the design's. Each trial divides them over up to four random concentrations,
    in random fractions, and is scored with the model's analytic derivatives.
    """
    prior = {
        "v_max": {"distribution": "normal", "mean": 2.0, "sd": 0.2},
        "k_m": {"distribution": "lognormal", "median": 1.5, "sd_log": 0.8},
    }
    fixed = pd.DataFrame({"substrate": [0.2, 4.0, 7.0]})
    _, values = nonlinear._parameter_values(prior)

    def information(concentration: np.ndarray, weights: np.ndarray) -> np.ndarray:
        s, v, k = concentration[:, None], values[None, :, 0], values[None, :, 1]
        rows = np.stack([np.broadcast_to(s / (k + s), (len(s), len(values))), -v * s / (k + s) ** 2], axis=2)
        return np.einsum("n,nqi,nqj->qij", weights, rows, rows)

    made = information(fixed["substrate"].to_numpy(), np.ones(3))

    def criterion(concentration: np.ndarray, weights: np.ndarray) -> float:
        return float(np.linalg.slogdet(made + 3 * information(concentration, weights))[1].mean())

    result = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, prior, n_runs=3, fixed_runs=fixed, random_state=0)
    own = criterion(result["design"]["substrate"].to_numpy(), np.full(3, 1 / 3))
    rng = np.random.default_rng(1)
    others = [criterion(rng.uniform(0, 10, 4), rng.dirichlet(np.full(4, 0.5))) for _ in range(4000)]
    # The design's own settings with every division of the runs in steps of a tenth are tried too.
    support = result["support_points"]["substrate"].to_numpy()
    if len(support) == 2:
        others += [criterion(support, np.array([w, 1 - w])) for w in np.linspace(0.05, 0.95, 19)]

    assert result["expected_log_determinant"] == pytest.approx(own, abs=1e-9)
    assert 0.9 < result["d_efficiency_lower_bound"] <= 1
    assert max(others) <= own - 2 * math.log(result["d_efficiency_lower_bound"]) + 1e-9


# ---------------------------------------------------------------------------
# The model, its derivatives and what does not change the design
# ---------------------------------------------------------------------------


def test_a_callable_gives_the_design_of_the_expression() -> None:
    def rate(substrate: np.ndarray, v_max: np.ndarray, k_m: np.ndarray) -> np.ndarray:
        return v_max * substrate / (k_m + substrate)

    prior = {"v_max": 2.0, "k_m": {"distribution": "lognormal", "median": 1.5, "sd_log": 0.3}}
    from_text = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, prior, n_runs=4, random_state=5)
    from_callable = nonlinear_design(rate, SUBSTRATE, prior, n_runs=4, random_state=5)

    pd.testing.assert_frame_equal(from_text["design"], from_callable["design"])


@pytest.mark.parametrize(
    "model",
    [
        "v_max * substrate / abs(k_m + substrate)",
        lambda substrate, v_max, k_m: v_max * substrate / np.abs(k_m + substrate),
    ],
    ids=["abs in an expression", "abs in a callable"],
)
def test_a_model_that_does_not_take_complex_numbers_is_differenced(model: object) -> None:
    """``abs`` of a complex number is its modulus, so the complex-step derivative is wrong and is not used."""
    names, low, high, levels = nonlinear._region(SUBSTRATE)
    values = np.array([[2.0, 1.5]])
    mean = nonlinear._mean(model, names, ["v_max", "k_m"], levels)
    problem = nonlinear._with_exact_slopes(
        nonlinear._Problem(names, low, high, ["v_max", "k_m"], values, mean, "normal")
    )

    result = nonlinear_design(model, SUBSTRATE, {"v_max": 2.0, "k_m": 1.5}, n_runs=2)

    assert not problem.complex_step
    assert _support(result) == pytest.approx(np.array([[1.5 * 10 / 13], [10.0]]), rel=1e-5)


def test_a_callable_that_refuses_complex_numbers_is_differenced() -> None:
    def decay(time: np.ndarray, rate: np.ndarray) -> np.ndarray:
        if np.iscomplexobj(rate):
            raise TypeError("real numbers only")
        return np.exp(-rate * time)

    result = nonlinear_design(decay, [Factor(name="time", low=0, high=40)], {"rate": 0.25}, n_runs=1)

    assert _support(result) == pytest.approx(np.array([[4.0]]), rel=1e-5)


def test_the_two_derivatives_agree_with_the_analytic_one() -> None:
    """Michaelis-Menten: the derivatives are ``s / (k + s)`` and ``-v * s / (k + s)**2``; one parameter value is 0."""
    names, low, high, levels = nonlinear._region(SUBSTRATE)
    values = np.array([[2.0, 1.5], [0.0, 0.3], [-1.0, 40.0]])
    mean = nonlinear._mean(MICHAELIS_MENTEN, names, ["v_max", "k_m"], levels)
    plain = nonlinear._Problem(names, low, high, ["v_max", "k_m"], values, mean, "normal")
    exact = nonlinear._with_exact_slopes(plain)
    settings = np.array([[0.0], [0.7], [10.0]])
    s, v, k = settings, values[None, :, 0], values[None, :, 1]
    analytic = np.stack([np.broadcast_to(s / (k + s), (3, 3)), -v * s / (k + s) ** 2], axis=2)

    assert exact.complex_step
    assert not plain.complex_step
    assert exact.slopes(settings) == pytest.approx(analytic, rel=1e-14, abs=1e-300)
    assert plain.slopes(settings) == pytest.approx(analytic, rel=1e-7, abs=1e-12)


def test_the_design_does_not_depend_on_the_units_of_a_factor_or_a_parameter() -> None:
    """Concentration in other units, and the rate constant with it: the same runs, in the new units."""
    prior = {"v_max": 2.0, "k_m": {"distribution": "lognormal", "median": 1.5, "sd_log": 0.3}}
    scaled_prior = {"v_max": 2000.0, "k_m": {"distribution": "lognormal", "median": 1500.0, "sd_log": 0.3}}

    result = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, prior, n_runs=4, random_state=2)
    scaled = nonlinear_design(
        MICHAELIS_MENTEN, [Factor(name="substrate", low=0, high=10_000)], scaled_prior, n_runs=4, random_state=2
    )

    assert _support(scaled) == pytest.approx(1000 * _support(result), rel=1e-6)
    assert scaled["d_efficiency_lower_bound"] == pytest.approx(result["d_efficiency_lower_bound"], abs=1e-9)


def test_the_result() -> None:
    """The keys, the run count, the range of the runs, and the same design for the same seed."""
    prior = {"v_max": 2.0, "k_m": {"distribution": "uniform", "low": 0.5, "high": 4.0}}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, prior, n_runs=7, random_state=11)
    second = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, prior, n_runs=7, random_state=11)

    assert list(first) == [
        "design",
        "support_points",
        "expected_log_determinant",
        "d_efficiency_lower_bound",
        "parameters",
    ]
    assert first["design"].shape == (7, 1)
    assert first["design"]["substrate"].between(0, 10).all()
    assert first["support_points"]["n_runs"].sum() == 7
    assert sorted(first["design"]["substrate"]) == pytest.approx(
        np.repeat(first["support_points"]["substrate"], first["support_points"]["n_runs"]).tolist()
    )
    assert 0 < first["d_efficiency_lower_bound"] <= 1
    assert first["parameters"] == ["v_max", "k_m"]
    pd.testing.assert_frame_equal(first["design"], second["design"])


def test_a_search_from_a_singular_design_reports_it() -> None:
    factors = [Factor(name="x1", low=0, high=1), Factor(name="x2", low=0, high=1)]
    problem = nonlinear._problem("exp(-rate * x1) * x2", factors, ["rate"], np.array([[1.0]]), "normal")
    value, place = nonlinear._climbed(lambda _coded: -math.inf, np.array([[0.25, 0.5]]), problem)

    assert value == -math.inf
    assert place.tolist() == [[0.25, 0.5]]


def test_the_function_is_exported() -> None:
    from process_improve import experiments

    assert experiments.nonlinear_design is nonlinear.nonlinear_design
    assert "nonlinear_design" in experiments.__all__


def test_runs_that_end_at_one_place_are_one_support_point() -> None:
    coded = np.array([[0.2, 0.5], [0.9, 0.1], [0.2004, 0.5003], [0.2, 0.52]])

    support, counts = nonlinear._merged(coded, np.array([True, True]))

    assert support == pytest.approx(np.array([[0.2002, 0.50015], [0.9, 0.1], [0.2, 0.52]]))
    assert counts.tolist() == [2, 1, 1]


# ---------------------------------------------------------------------------
# Categorical factors
# ---------------------------------------------------------------------------

REACTOR = [Factor(name="time", low=0, high=40), Factor(name="catalyst", type="categorical", levels=["A", "B"])]
BY_CATALYST = "exp(-(rate_a * (catalyst == 'A') + rate_b * (catalyst == 'B')) * time)"
RATES = {"rate_a": 0.25, "rate_b": 0.1}


def _by_catalyst(time: np.ndarray, catalyst: np.ndarray, rate_a: np.ndarray, rate_b: np.ndarray) -> np.ndarray:
    return np.exp(-np.where(catalyst == "A", rate_a, rate_b) * time)


@pytest.mark.parametrize("model", [BY_CATALYST, _by_catalyst])
def test_each_level_of_a_categorical_factor_has_its_own_best_run(model: object) -> None:
    """The parameters of the two catalysts are told by their own runs, each best at the time one over its rate."""
    result = nonlinear_design(model, REACTOR, RATES, n_runs=4)

    assert result["support_points"].to_dict("list") == {
        "time": pytest.approx([4.0, 10.0], rel=1e-5),
        "catalyst": ["A", "B"],
        "n_runs": [2, 2],
    }
    assert sorted(result["design"]["catalyst"]) == ["A", "A", "B", "B"]
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-6)


def test_levels_that_are_numbers_and_three_of_them() -> None:
    lines = [Factor(name="time", low=0, high=40), Factor(name="line", type="categorical", levels=[1, 2, 3])]
    model = "exp(-(r1 * (line == 1) + r2 * (line == 2) + r3 * (line == 3)) * time)"

    result = nonlinear_design(model, lines, {"r1": 0.5, "r2": 0.25, "r3": 0.1}, n_runs=3)

    assert result["support_points"]["line"].tolist() == [1, 2, 3]
    assert _support(result)[:, 0].astype(float) == pytest.approx([2.0, 4.0, 10.0], rel=1e-5)


def test_fixed_runs_give_a_categorical_factor_by_its_level() -> None:
    """Two runs tell about catalyst A already, so the two added runs both tell about catalyst B."""
    made = pd.DataFrame({"time": [4.0, 4.0], "catalyst": ["A", "A"]})

    result = nonlinear_design(BY_CATALYST, REACTOR, RATES, n_runs=2, fixed_runs=made)

    assert result["support_points"].to_dict("list") == {
        "time": pytest.approx([10.0], rel=1e-5),
        "catalyst": ["B"],
        "n_runs": [2],
    }


def test_a_continuous_factor_keeps_to_a_constraint_beside_a_categorical_one() -> None:
    result = nonlinear_design(BY_CATALYST, REACTOR, RATES, n_runs=2, constraints=["time <= 8"])

    assert result["support_points"].to_dict("list") == {
        "time": pytest.approx([4.0, 8.0], rel=1e-5),
        "catalyst": ["A", "B"],
        "n_runs": [1, 1],
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"model": "exp(-rate_a * catalyst * time) * rate_b"}, "uses the categorical factor 'catalyst' as a number"),
        ({"model": "exp(-(rate_a * (catalyst == 'C') + rate_b) * time)"}, "'C', which is not one of its levels"),
        ({"model": "exp(-(rate_a * (catalyst != 'A') + rate_b) * time)"}, "write it as catalyst == 'A'"),
        ({"model": "exp(-(rate_a * (catalyst == rate_b)) * time)"}, "write it as catalyst == 'A'"),
        ({"fixed_runs": pd.DataFrame({"time": [4.0], "catalyst": [None]})}, "sets 'catalyst' to None, which is not"),
        ({"fixed_runs": pd.DataFrame({"time": [4.0], "catalyst": ["Z"]})}, "sets 'catalyst' to 'Z', which is not"),
        ({"constraints": ["catalyst <= 1"]}, "constraints may use the continuous factors"),
        ({"model": "2 * " + BY_CATALYST, "response": "binomial"}, r"time=\d.*, catalyst='[AB]' with the parameters"),
    ],
)
def test_what_a_categorical_factor_refuses(change: dict, message: str) -> None:
    arguments = {"model": BY_CATALYST, "factors": REACTOR, "parameter_priors": RATES, "n_runs": 2} | change

    with pytest.raises(ValueError, match=message):
        nonlinear_design(**arguments)


def test_a_design_of_categorical_factors_alone_has_a_run_at_each_level() -> None:
    """With nothing continuous to move, each start is scored as it is: one run at each of the three levels."""
    catalysts = [Factor(name="catalyst", type="categorical", levels=["A", "B", "C"])]
    model = "a * (catalyst == 'A') + b * (catalyst == 'B') + c"

    result = nonlinear_design(model, catalysts, {"a": 1.0, "b": 2.0, "c": 0.5}, n_runs=3)

    assert result["support_points"].to_dict("list") == {"catalyst": ["A", "B", "C"], "n_runs": [1, 1, 1]}
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-6)


def test_a_comparison_of_a_continuous_factor_beside_a_categorical_one_is_refused() -> None:
    model = BY_CATALYST + " * (time < 30)"

    with pytest.raises(ValueError, match="Unsupported syntax in the model: 'time < 30'"):
        nonlinear_design(model, REACTOR, RATES, n_runs=2)


def test_levels_written_either_side_and_with_a_sign_are_read_as_levels() -> None:
    lines = [Factor(name="time", low=0, high=10), Factor(name="line", type="categorical", levels=[-1, 0, 1])]
    model = "exp(-(k + d * (line == -1) + e * (1 == line)) * time)"

    result = nonlinear_design(model, lines, {"k": 0.2, "d": 0.1, "e": 0.3}, n_runs=6, random_state=0)

    assert sorted(result["support_points"]["line"]) == [-1, 0, 1]
    assert result["design"]["line"].dtype == np.int64, "numeric levels come back as numbers"


def test_a_callable_gets_numeric_levels_as_numbers() -> None:
    lines = [Factor(name="time", low=0, high=10), Factor(name="line", type="categorical", levels=[1, 2])]

    result = nonlinear_design(lambda time, line, r: np.exp(-r * line * time), lines, {"r": 0.2}, n_runs=2)

    assert result["support_points"].to_dict("list") == {
        "time": pytest.approx([2.5, 5.0], rel=1e-5),
        "line": [2, 1],
        "n_runs": [1, 1],
    }


def test_true_is_not_the_level_one() -> None:
    lines = [Factor(name="time", low=0, high=10), Factor(name="line", type="categorical", levels=[1, 2, 3])]
    made = pd.DataFrame({"time": [1.0], "line": [True]})

    with pytest.raises(ValueError, match="sets 'line' to True, which is not one of its levels: 1, 2, 3"):
        nonlinear_design("exp(-(k + d * (line == 1)) * time)", lines, {"k": 0.2, "d": 0.1}, n_runs=3, fixed_runs=made)


def test_a_parameter_for_each_of_eight_levels_is_told_apart_from_any_start() -> None:
    """Starts that miss a level are singular, which each level of the runs in turn avoids."""
    levels = [f"l{i}" for i in range(8)]
    model = "exp(-(" + " + ".join(f"r{i} * (c == '{v}')" for i, v in enumerate(levels)) + ") * time)"
    plant = [Factor(name="time", low=0, high=40), Factor(name="c", type="categorical", levels=levels)]

    result = nonlinear_design(model, plant, {f"r{i}": 0.1 * (i + 1) for i in range(8)}, n_runs=8, random_state=0)

    assert sorted(result["design"]["c"]) == levels
    assert result["d_efficiency_lower_bound"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("seed", [0, 2, 4])
def test_runs_fewer_than_the_levels_find_the_levels_the_model_needs(seed: int) -> None:
    """Three of twelve levels have a parameter, and three runs: a start that holds one of them is singular, and
    the exchange climbs out by a ridge that rises with the rank. These seeds were refused before.
    """
    plant = [
        Factor(name="time", low=0, high=40),
        Factor(name="c", type="categorical", levels=[f"l{i}" for i in range(12)]),
    ]
    model = "exp(-(a * (c == 'l3') + b * (c == 'l7') + d * (c == 'l9')) * time)"

    result = nonlinear_design(model, plant, {"a": 0.05, "b": 0.2, "d": 0.1}, n_runs=3, random_state=seed)

    assert sorted(result["design"]["c"]) == ["l3", "l7", "l9"]


def test_runs_at_two_levels_are_two_support_points_however_near() -> None:
    """A categorical factor of 2001 levels is coded in steps of 1/2000, nearer than the continuous tolerance."""
    coded = np.array([[0.2, 0.0], [0.2, 0.0005], [0.2003, 0.0]])

    support, counts = nonlinear._merged(coded, np.array([True, False]))

    assert support == pytest.approx(np.array([[0.20015, 0.0], [0.2, 0.0005]]))
    assert counts.tolist() == [2, 1]


# ---------------------------------------------------------------------------
# What is refused
# ---------------------------------------------------------------------------

_GOOD = {"v_max": 2.0, "k_m": 1.5}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"response": "gamma"}, "response must be one of 'normal', 'binomial', 'poisson'"),
        ({"factors": []}, "at least one factor"),
        ({"factors": [Factor(name="substrate", type="categorical", levels=["a", "b"])]}, "'substrate' as a number"),
        ({"factors": [Factor(name="substrate", low=0, high=10, levels=[0, 5, 10])]}, "neither a continuous factor"),
        ({"factors": [*SUBSTRATE, *SUBSTRATE]}, "the same name"),
        ({"factors": [Factor(name="substrate", low=0, high=10, min_when_used=5)]}, "has a min_when_used, which"),
        (
            {"factors": [Factor(name="n_runs", low=0, high=10)], "model": "v_max * n_runs / (k_m + n_runs)"},
            "No factor may be named 'n_runs'",
        ),
        ({"factors": [Factor(name="v_max", low=0, high=1)]}, "'v_max' names both a factor and a parameter"),
        ({"parameter_priors": {}}, "a mapping from each parameter's name"),
        ({"parameter_priors": [2.0, 1.5]}, "a mapping from each parameter's name"),
        ({"parameter_priors": {"v_max": 2.0, "k_m": "about 1.5"}}, "prior of 'k_m' must be a finite number or one of"),
        ({"parameter_priors": {"v_max": 2.0, "k_m": math.inf}}, "prior of 'k_m' must be a finite number or one of"),
        ({"parameter_priors": {"v_max": True, "k_m": 1.5}}, "prior of 'v_max' must be a finite number or one of"),
        ({"parameter_priors": {"v_max": 2.0, "k_m": {"distribution": "gamma"}}}, "prior of 'k_m' must be"),
        (
            {"parameter_priors": {"v_max": 2.0, "k_m": {"distribution": "normal", "mean": 1.5}}},
            "prior of 'k_m' must be",
        ),
        (
            {"parameter_priors": {"v_max": 2.0, "k_m": {"distribution": "normal", "mean": 1.5, "sd": "wide"}}},
            "prior of 'k_m' must be",
        ),
        (
            {"parameter_priors": {"v_max": 2.0, "k_m": {"distribution": "normal", "mean": 1.5, "sd": 0.0}}},
            "needs a positive spread",
        ),
        (
            {"parameter_priors": {"v_max": 2.0, "k_m": {"distribution": "lognormal", "median": -1.5, "sd_log": 0.2}}},
            "needs a positive spread",
        ),
        (
            {"parameter_priors": {"v_max": 2.0, "k_m": {"distribution": "uniform", "low": 2.0, "high": 2.0}}},
            "needs a positive spread",
        ),
        ({"parameter_priors": pd.DataFrame({"v_max": [], "k_m": []})}, "at least one row"),
        ({"parameter_priors": pd.DataFrame({"v_max": [2.0], "k_m": [np.nan]})}, "finite numbers only"),
        ({"parameter_priors": pd.DataFrame([[2.0, 1.5]], columns=["k_m", "k_m"])}, "a different name on each column"),
        ({"n_runs": 0}, "n_runs must be a whole number of at least 1"),
        ({"n_runs": 2.0}, "n_runs must be a whole number of at least 1"),
        ({"n_runs": True}, "n_runs must be a whole number of at least 1"),
        ({"n_runs": 1}, "1 runs cannot estimate 2 parameters; ask for at least 2 runs"),
        (
            {
                "n_runs": 1,
                "parameter_priors": {"v_max": 1.0, "k_m": 1.0, "extra": 1.0},
                "model": "v_max + k_m * substrate + extra",
                "fixed_runs": pd.DataFrame({"substrate": [1.0]}),
            },
            "2 runs cannot estimate 3 parameters; ask for at least 2 runs",
        ),
        ({"fixed_runs": pd.DataFrame({"dose": [1.0]})}, "fixed_runs has no column for 'substrate'"),
        ({"fixed_runs": pd.DataFrame({"substrate": [1.0, np.nan]})}, "missing or not finite"),
        ({"model": "v_max * substrate / (k_m + substrate"}, "is not a valid expression"),
        ({"model": "v_max * substrate / (k_m + substrat)"}, "uses 'substrat', which is not a factor (substrate)"),
        ({"model": "v_max * substrate"}, "does not use 'k_m'"),
        ({"model": "v_max * k_m"}, "does not use 'substrate'"),
        ({"model": "v_max * sin(substrate) / k_m"}, "uses 'sin', which is not a factor"),
        ({"model": "v_max * substrate if k_m else 0"}, "Unsupported syntax in the model"),
        ({"model": "v_max + k_m + substrate" + " + 1" * 200}, "longer than 500 characters"),
        ({"model": "v_max * k_m * substrate"}, "cannot tell the parameters v_max, k_m apart"),
        ({"model": "v_max * substrate + k_m * substrate"}, "cannot tell the parameters v_max, k_m apart"),
        ({"model": "v_max / (k_m - substrate)", "parameter_priors": {"v_max": 2.0, "k_m": 5.0}}, "at substrate=5 with"),
        (
            {"model": "v_max * log(substrate) + k_m"},
            "The model gives a mean of -inf at substrate=",
        ),
        ({"model": lambda **_: np.ones(3)}, "returned an array of shape (3,)"),
        ({"response": "binomial"}, "k_m=1.5. A binomial response needs a probability between 0 and 1. Change the"),
        (
            {"response": "binomial", "model": "v_max * substrate / (k_m + substrate) / 4"},
            "gives a mean of 0 at substrate=0 with",
        ),
        ({"response": "poisson"}, "k_m=1.5. A Poisson response needs a mean above 0. Change the"),
    ],
)
def test_what_is_refused(kwargs: dict, message: str) -> None:
    arguments = {"model": MICHAELIS_MENTEN, "factors": SUBSTRATE, "parameter_priors": _GOOD, "n_runs": 4} | kwargs

    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)").replace("*", r"\*")):
        nonlinear_design(**arguments)


def test_a_model_that_is_neither_text_nor_callable_is_refused() -> None:
    with pytest.raises(TypeError, match="as a string, or a callable"):
        nonlinear_design(3.0, SUBSTRATE, _GOOD, n_runs=4)  # type: ignore[arg-type]


def test_a_bad_random_state_is_refused() -> None:
    with pytest.raises(TypeError):
        nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, _GOOD, n_runs=4, random_state="seed")  # type: ignore[arg-type]


def test_a_model_without_a_finite_derivative_is_refused() -> None:
    """``sqrt(rate * time)`` is finite at a rate of 0; its derivative with respect to the rate is not."""
    with pytest.raises(ValueError, match="has no finite derivative at time="):
        nonlinear_design("sqrt(rate * time)", [Factor(name="time", low=1, high=4)], {"rate": 0.0}, n_runs=1)


_FULL_WIDTH_T = chr(0xFF34)


def test_names_that_differ_only_in_unicode_form_are_refused() -> None:
    with pytest.raises(ValueError, match="read as the same name"):
        nonlinear_design(
            f"{_FULL_WIDTH_T} * rate", [Factor(name=_FULL_WIDTH_T, low=0, high=1)], {"rate": 1.0, "T": 1.0}, n_runs=2
        )


def test_a_constraint_is_still_named_a_constraint() -> None:
    """The compiler names the expression it refuses; a constraint's refusal reads as before."""
    from process_improve.experiments.designs_constrained import parse_constraint

    with pytest.raises(ValueError, match="Unsupported syntax in constraint"):
        parse_constraint("(A if B else 1) <= 3", {"A", "B"})


# ---------------------------------------------------------------------------
# The prior's own information
# ---------------------------------------------------------------------------


#: A prior that varies for both parameters.
_VARYING = {
    "v_max": {"distribution": "normal", "mean": 2.0, "sd": 0.2},
    "k_m": {"distribution": "normal", "mean": 1.5, "sd": 0.3},
}


def test_the_prior_information_adds_to_that_of_the_runs() -> None:
    """``b * x``, b at 1 or 3 (a variance of 1), sigma 2: three runs at x = 1 give log(3 + 2 ** 2 / 1)."""
    prior = pd.DataFrame({"b": [1.0, 3.0]})
    found = nonlinear_design(
        "b * x", [Factor(name="x", low=0, high=1)], prior, n_runs=3, prior_information=True, sigma=2
    )
    assert _support(found) == pytest.approx(np.array([[1.0]]))
    assert found["expected_log_determinant"] == pytest.approx(math.log(7))
    assert found["d_efficiency_lower_bound"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("prior", "variance"),
    [
        ({"distribution": "lognormal", "median": 1.5, "sd_log": 1.5}, 1.5**2 * math.exp(1.5**2) * math.expm1(1.5**2)),
        ({"distribution": "uniform", "low": 0.0, "high": 6.0}, 3.0),
        ({"distribution": "normal", "mean": 1.0, "sd": 0.5}, 0.25),
    ],
)
def test_a_distribution_s_information_is_the_inverse_of_its_own_variance(prior: dict, variance: float) -> None:
    """Not of its 256 quadrature values: those hold about 0.57 of this lognormal prior's variance."""
    found = nonlinear_design(
        "b * x", [Factor(name="x", low=0, high=1)], {"b": prior}, n_runs=3, prior_information=True, sigma=10
    )
    assert found["expected_log_determinant"] == pytest.approx(math.log(3 + 100 / variance))


def test_with_the_prior_information_fewer_runs_than_parameters_can_be_asked_for() -> None:
    """One run for two parameters: the prior makes the information matrix regular."""
    with pytest.raises(ValueError, match="cannot estimate 2 parameters"):
        nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, _VARYING, n_runs=1)
    found = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, _VARYING, n_runs=1, prior_information=True, sigma=0.5)
    assert len(found["design"]) == 1
    assert math.isfinite(found["expected_log_determinant"])


def test_a_prior_that_tells_more_moves_the_runs_to_the_parameter_it_tells_least_about() -> None:
    """v_max known to within 0.2: as the response's spread grows, the runs leave the highest concentration."""
    prior = {
        "v_max": {"distribution": "normal", "mean": 2.0, "sd": 0.2},
        "k_m": {"distribution": "lognormal", "median": 1.5, "sd_log": 0.5},
    }
    without = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, prior, n_runs=4)
    close = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, prior, n_runs=4, prior_information=True, sigma=0.01)
    wide = nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, prior, n_runs=4, prior_information=True, sigma=0.5)
    assert _support(close) == pytest.approx(_support(without), abs=0.02)  # the runs tell far more than the prior
    assert 10.0 in _support(without)
    assert _support(wide).max() < 5


@pytest.mark.parametrize(
    ("prior", "kwargs", "message"),
    [
        ({"v_max": 2.0, "k_m": 1.5}, {"prior_information": True, "sigma": 0.5}, "'v_max' is taken as one value"),
        (_VARYING, {"prior_information": True}, "needs sigma"),
        (_VARYING, {"prior_information": True, "sigma": 0.0}, "sigma must be a finite number above 0"),
        (_VARYING, {"prior_information": True, "sigma": True}, "sigma must be a finite number above 0"),
        (_VARYING, {"sigma": 0.5}, "give it with prior_information=True"),
        (pd.DataFrame({"v_max": [1.0, 2, 3], "k_m": [2.0, 4, 6]}), {"prior_information": True, "sigma": 1}, "one line"),
    ],
)
def test_prior_information_that_is_refused(prior: object, kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, prior, n_runs=2, **kwargs)


def test_prior_information_is_true_or_false() -> None:
    with pytest.raises(TypeError, match="prior_information is True or False"):
        nonlinear_design(MICHAELIS_MENTEN, SUBSTRATE, _VARYING, n_runs=2, prior_information="no", sigma=0.5)


def test_sigma_is_refused_for_a_binomial_response() -> None:
    prior = {
        "intercept": {"distribution": "normal", "mean": 0, "sd": 1},
        "slope": {"distribution": "normal", "mean": 1, "sd": 0.3},
    }
    for wanted in (True, False):  # said first: giving prior_information would not help
        with pytest.raises(ValueError, match="sigma is for a normal response"):
            nonlinear_design(LOGISTIC, DOSE, prior, n_runs=4, response="binomial", prior_information=wanted, sigma=1)
    found = nonlinear_design(LOGISTIC, DOSE, prior, n_runs=4, response="binomial", prior_information=True)
    assert math.isfinite(found["expected_log_determinant"])
