"""Maximum entropy designs: the runs whose Gaussian correlation matrix has the largest determinant.

The criterion is Shewry and Wynn's (1987). The designs are checked against determinants worked by
hand for arrangements known from symmetry, against an independent search of the definition, against
the condition every optimum meets (no run has a better place), against the designs the method tends
to as its correlation weakens (Johnson, Moore and Ylvisaker 1990), and against the other methods.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize, minimize_scalar

from process_improve.experiments import designs_space_filling, generate_design
from process_improve.experiments._tools.generate_design import GenerateDesignInput, generate_design_tool
from process_improve.experiments.designs_space_filling import (
    _entropy_and_gradient,
    _RunsInASample,
    log_det_correlation,
    space_filling_design,
)
from process_improve.experiments.factor import Constraint, Factor
from process_improve.experiments.gaussian_process import fit_gaussian_process

METHOD = "maximum_entropy"
SLOW = pytest.mark.slow
#: The correlation of two runs a coded distance 2 apart in one factor, at theta = 1.
ENDS = np.exp(-4.0)


def box(k: int) -> list[Factor]:
    """``k`` continuous factors on ``[-1, 1]``."""
    return [Factor(name=f"x{i}", low=-1, high=1) for i in range(k)]


def correlation_from_the_definition(points: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Return exp(-sum_k theta_k (x_ik - x_jk)^2), pair by pair."""
    n = len(points)
    matrix = np.eye(n)
    for i, j in itertools.combinations(range(n), 2):
        matrix[i, j] = matrix[j, i] = np.exp(-float((theta * (points[i] - points[j]) ** 2).sum()))
    return matrix


def design(k: int, n: int, seed: int = 0, theta: float = 1.0) -> tuple[np.ndarray, dict]:
    """Return the maximum entropy design of ``n`` runs in ``k`` coded factors at ``theta``, sorted by row."""
    names = [f.name for f in box(k)]
    points, meta = space_filling_design(box(k), n, METHOD, random_state=seed, theta=dict.fromkeys(names, theta))
    return by_row(points), meta


def by_row(points: np.ndarray) -> np.ndarray:
    """Return ``points`` sorted by row, a coordinate within a millionth of another counting as equal."""
    return points[np.lexsort(np.round(points, 6).T[::-1])]


def variance_given(point: np.ndarray, runs: np.ndarray, theta: np.ndarray) -> float:
    """Return the variance of the response at ``point`` given the responses at ``runs``, from the definition."""
    to_runs = np.array([np.exp(-float((theta * (point - run) ** 2).sum())) for run in runs])
    return float(1.0 - to_runs @ np.linalg.solve(correlation_from_the_definition(runs, theta), to_runs))


# ---------------------------------------------------------------------------
# The criterion
# ---------------------------------------------------------------------------


def test_the_criterion_is_the_log_determinant_of_the_correlation_matrix():
    points = np.random.default_rng(1).uniform(-1, 1, (7, 3))
    theta = np.array([0.5, 1.0, 2.0])
    expected = np.log(np.linalg.det(correlation_from_the_definition(points, theta)))
    assert log_det_correlation(points, theta) == pytest.approx(expected, rel=1e-10)


def test_one_theta_serves_every_column():
    points = np.random.default_rng(2).uniform(-1, 1, (5, 2))
    assert log_det_correlation(points, 0.7) == pytest.approx(log_det_correlation(points, [0.7, 0.7]), rel=1e-12)


@pytest.mark.parametrize("theta", [0.25, 1.0, 3.0])
def test_two_runs_have_the_log_of_one_less_their_squared_correlation(theta):
    value = log_det_correlation(np.array([[-1.0], [1.0]]), theta)
    assert value == pytest.approx(np.log(1 - np.exp(-4 * theta) ** 2), rel=1e-12)


def test_two_runs_at_one_point_have_no_determinant():
    assert log_det_correlation(np.array([[0.2, 0.4], [0.2, 0.4], [1.0, 1.0]])) == -np.inf


def test_a_grid_has_the_sum_of_its_factors_log_determinants():
    # The correlation matrix of a grid is a Kronecker product, one matrix per factor.
    levels_a, levels_b = np.array([-1.0, 0.1, 1.0]), np.array([-0.8, -0.2, 0.3, 1.0])
    grid = np.array(list(itertools.product(levels_a, levels_b)))
    of_a = log_det_correlation(levels_a[:, None], 0.5)
    of_b = log_det_correlation(levels_b[:, None], 2.0)
    assert log_det_correlation(grid, [0.5, 2.0]) == pytest.approx(len(levels_b) * of_a + len(levels_a) * of_b, rel=1e-9)


@pytest.mark.parametrize("theta", [0.0, -1.0, np.inf, np.nan, [1.0, 0.0]])
def test_a_theta_that_is_not_positive_is_refused(theta):
    with pytest.raises(ValueError, match="theta must be positive and finite"):
        log_det_correlation(np.zeros((3, 2)), theta)


def test_the_gradient_agrees_with_central_differences():
    flat = np.random.default_rng(0).uniform(-1, 1, 12)
    theta = np.array([0.7, 1.3, 2.0])
    _, gradient = _entropy_and_gradient(flat, 4, 3, theta)
    step = 1e-6
    numeric = [
        (_entropy_and_gradient(flat + e, 4, 3, theta)[0] - _entropy_and_gradient(flat - e, 4, 3, theta)[0]) / (2 * step)
        for e in np.eye(12) * step
    ]
    assert gradient == pytest.approx(numeric, abs=1e-7)


def test_replacing_a_run_multiplies_the_determinant_by_the_ratio_of_the_two_variances():
    # The identity the exchange rests on: det R is det R(others) times the variance of the run given the others.
    rng = np.random.default_rng(4)
    runs, theta = rng.uniform(-1, 1, (6, 2)), np.array([0.8, 1.5])
    newcomer = np.array([0.3, -0.6])
    others = np.delete(runs, 2, axis=0)
    changed = runs.copy()
    changed[2] = newcomer
    gain = np.log(variance_given(newcomer, others, theta) / variance_given(runs[2], others, theta))
    assert log_det_correlation(changed, theta) - log_det_correlation(runs, theta) == pytest.approx(gain, rel=1e-9)


def test_the_runs_kept_up_to_date_are_those_computed_afresh():
    rng = np.random.default_rng(3)
    pool, theta = rng.uniform(-1, 1, (300, 3)), np.array([0.5, 1.0, 2.0])
    runs = rng.uniform(-1, 1, (6, 3))
    state = _RunsInASample(pool, theta, 6)
    for slot, run in enumerate(runs):
        state.put_in(slot, run)
    without_the_third = state.variance_without(2)
    state.take_out(2)
    assert state.variance == pytest.approx(without_the_third, abs=1e-12)
    the_other_five = np.delete(runs, 2, axis=0)
    assert state.variance[17] == pytest.approx(variance_given(pool[17], the_other_five, theta), abs=1e-9)
    state.put_in(2, pool[17])
    runs[2] = pool[17]
    afresh = _RunsInASample(pool, theta, 6)
    afresh.fill(runs)
    assert state.inverse == pytest.approx(np.linalg.inv(correlation_from_the_definition(runs, theta)), abs=1e-8)
    assert state.inverse == pytest.approx(afresh.inverse, abs=1e-8)
    assert state.weights == pytest.approx(afresh.weights, abs=1e-8)
    assert state.variance == pytest.approx(afresh.variance, abs=1e-9)
    assert state.variance[40] == pytest.approx(variance_given(pool[40], runs, theta), abs=1e-9)


# ---------------------------------------------------------------------------
# Designs known from symmetry, with their determinants worked by hand
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3])
def test_two_runs_are_opposite_corners(k):
    points, meta = space_filling_design(box(k), 2, METHOD, random_state=0)
    assert np.abs(points) == pytest.approx(np.ones((2, k)), abs=1e-9)
    assert points[0] == pytest.approx(-points[1], abs=1e-9)
    # The default theta is 1 / k per coded unit squared: the corners are 4 k apart, squared.
    assert meta["log_det_correlation"] == pytest.approx(np.log(1 - np.exp(-4.0) ** 2), rel=1e-9)


def test_three_runs_in_one_factor_are_the_ends_and_the_middle():
    points, meta = design(1, 3)
    assert points.ravel() == pytest.approx([-1, 0, 1], abs=1e-6)
    near = np.exp(-1.0)  # the middle run with either end
    assert meta["log_det_correlation"] == pytest.approx(
        np.log(1 + 2 * near**2 * ENDS - 2 * near**2 - ENDS**2), rel=1e-9
    )


def test_four_runs_in_one_factor_are_not_evenly_spaced():
    def entropy(inner: float) -> float:
        return log_det_correlation(np.array([[-1.0], [-inner], [inner], [1.0]]))

    inner = minimize_scalar(lambda a: -entropy(a), bounds=(0.05, 0.95), method="bounded").x
    points, meta = design(1, 4)
    assert inner == pytest.approx(0.36634, abs=1e-4)  # not 1 / 3
    assert points.ravel() == pytest.approx([-1, -inner, inner, 1], abs=1e-4)
    assert meta["log_det_correlation"] == pytest.approx(entropy(inner), abs=1e-8)
    assert meta["log_det_correlation"] > entropy(1 / 3) + 1e-3


def test_four_runs_in_two_factors_are_the_corners():
    points, meta = design(2, 4)
    assert points == pytest.approx(np.array(list(itertools.product([-1, 1], repeat=2))), abs=1e-9)
    assert meta["log_det_correlation"] == pytest.approx(4 * np.log(1 - ENDS**2), rel=1e-9)


def test_five_runs_in_two_factors_are_the_corners_and_the_center():
    points, meta = design(2, 5)
    expected = np.array([[-1, -1], [-1, 1], [0, 0], [1, -1], [1, 1]])
    assert points == pytest.approx(expected, abs=1e-6)
    assert meta["log_det_correlation"] == pytest.approx(log_det_correlation(expected), rel=1e-9)


def test_nine_runs_in_two_factors_are_the_three_by_three_grid():
    points, meta = design(2, 9)
    assert points == pytest.approx(np.array(list(itertools.product([-1, 0, 1], repeat=2))), abs=1e-6)
    three_levels = log_det_correlation(np.array([[-1.0], [0.0], [1.0]]))
    assert meta["log_det_correlation"] == pytest.approx(6 * three_levels, rel=1e-9)  # three levels, twice over


def test_eight_runs_in_three_factors_are_the_corners_of_the_cube():
    points, meta = design(3, 8)
    assert points == pytest.approx(np.array(list(itertools.product([-1, 1], repeat=3))), abs=1e-9)
    assert meta["log_det_correlation"] == pytest.approx(12 * np.log(1 - ENDS**2), rel=1e-9)


# ---------------------------------------------------------------------------
# Optimality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [6, 7])
def test_no_run_has_a_better_place(n):
    # At an optimum each run sits where the variance given the other runs is largest.
    points, _ = design(2, n)
    theta = np.ones(2)
    axis = np.linspace(-1, 1, 41)
    for i in range(n):
        others = np.delete(points, i, axis=0)
        best_elsewhere = max(variance_given(np.array(place), others, theta) for place in itertools.product(axis, axis))
        assert variance_given(points[i], others, theta) >= best_elsewhere - 1e-9


@pytest.mark.parametrize(
    ("k", "n", "best"), [(2, 6, -0.3682765), (3, 6, -0.0010279), (2, 7, -0.7681120), (3, 7, -0.0025270)]
)
def test_no_search_of_the_definition_does_better(k, n, best):
    def negative_entropy(flat: np.ndarray) -> float:
        value = -float(np.linalg.slogdet(correlation_from_the_definition(flat.reshape(n, k), np.ones(k)))[1])
        return value if np.isfinite(value) else 1e6  # two runs at one point

    rng = np.random.default_rng(5)
    bounds = [(-1.0, 1.0)] * (n * k)
    searches = (
        minimize(negative_entropy, rng.uniform(-1, 1, n * k), method="L-BFGS-B", bounds=bounds) for _ in range(12)
    )
    independent = -min(search.fun for search in searches)
    for seed in (0, 1, 2):
        ours = design(k, n, seed)[1]["log_det_correlation"]
        assert ours == pytest.approx(best, abs=1e-6)
        assert ours >= independent - 1e-7


@pytest.mark.parametrize(("k", "n", "best"), [(2, 12, -6.44326), pytest.param(3, 20, -3.07018, marks=SLOW)])
def test_every_seed_is_within_half_a_percent_of_the_best_design_known(k, n, best):
    # The best of 200 bounded searches from random starts, for 20 runs in 3 factors. The determinant has
    # several local optima close to it; efficiency is the ratio of determinants to the power 1 / n.
    for seed in (0, 1, 2):
        ours = design(k, n, seed)[1]["log_det_correlation"]
        assert ours <= best + 1e-4
        assert np.exp((ours - best) / n) > 0.995


@pytest.mark.parametrize(
    "other",
    ["maximin", "maximin_lhs", "maxpro", "sobol", "halton", "uniform", "latin_hypercube", "clustered_maxpro"],
)
def test_the_determinant_is_larger_than_that_of_every_other_method(other):
    _, meta = space_filling_design(box(3), 20, METHOD, random_state=0)
    theirs, _ = space_filling_design(box(3), 20, other, random_state=0)
    assert meta["log_det_correlation"] > log_det_correlation(theirs, list(meta["theta"].values())) + 1.0


# ---------------------------------------------------------------------------
# What theta does
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "packing"),
    [(6, np.sqrt(13) / 6), (7, 4 - 2 * np.sqrt(3)), (8, (np.sqrt(6) - np.sqrt(2)) / 2)],
)
def test_as_theta_grows_the_design_tends_to_the_maximin_design(n, packing):
    # Johnson, Moore and Ylvisaker (1990). ``packing`` is the largest smallest distance of n points in the
    # unit square, known in closed form for these n; the coded square is twice as wide.
    largest = 6.0 if n == 6 else 10.0  # beyond it no two of the runs are correlated, and the design is refused
    closeness = [design(2, n, theta=theta)[1]["min_distance"] / (2 * packing) for theta in (1.0, 4.0, largest)]
    assert closeness[0] <= closeness[1] + 1e-6
    assert closeness[1] < closeness[2] < 1 + 1e-9
    assert closeness[2] > 0.995


def test_a_factor_with_a_larger_theta_takes_more_levels():
    points, _ = space_filling_design(box(2), 8, METHOD, random_state=0, theta={"x0": 4.0, "x1": 0.25})
    levels = [len(np.unique(np.round(column, 2))) for column in points.T]
    assert levels == [6, 2]
    swapped, _ = space_filling_design(box(2), 8, METHOD, random_state=0, theta={"x0": 0.25, "x1": 4.0})
    assert [len(np.unique(np.round(column, 2))) for column in swapped.T] == [2, 6]


def test_theta_is_in_the_units_of_each_factor():
    # 100 degrees and 4 bar are each a coded range of 2: a theta of 1 per coded unit squared in both.
    actual = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
    in_units, meta = space_filling_design(actual, 7, METHOD, random_state=0, theta={"T": 1 / 50**2, "P": 1 / 2**2})
    coded, coded_meta = space_filling_design(box(2), 7, METHOD, random_state=0, theta={"x0": 1.0, "x1": 1.0})
    assert in_units == pytest.approx(coded, abs=1e-12)
    assert meta["log_det_correlation"] == pytest.approx(coded_meta["log_det_correlation"], rel=1e-12)
    assert meta["theta"] == pytest.approx({"T": 1 / 50**2, "P": 1 / 2**2})


@pytest.mark.parametrize("k", [1, 2, 5])
def test_the_default_theta_gives_runs_half_a_range_apart_in_every_factor_a_correlation_of_exp_minus_one(k):
    factors = [Factor(name=f"f{i}", low=10.0 * i, high=10.0 * i + 4.0 + i) for i in range(k)]
    _, meta = space_filling_design(factors, 2 * k + 2, METHOD, random_state=0)
    half_ranges = np.array([(f.high - f.low) / 2 for f in factors])
    assert np.exp(-(np.array(list(meta["theta"].values())) * half_ranges**2).sum()) == pytest.approx(np.exp(-1.0))
    assert list(meta["theta"]) == [f.name for f in factors]


def test_the_thetas_of_a_fitted_gaussian_process_make_the_next_design():
    factors = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
    first = generate_design(factors, design_type="maximin_lhs", budget=15, random_state=0).design_actual
    data = pd.DataFrame({"T": first["T"], "P": first["P"], "y": np.sin(first["T"] / 20) + 0.3 * first["P"]})
    fit = fit_gaussian_process(data, "y", ["T", "P"])
    theta = dict(zip(fit.inputs, fit.theta, strict=True))
    result = generate_design(factors, design_type=METHOD, budget=12, random_state=0, theta=theta)
    assert result.metadata["theta"] == pytest.approx(theta)
    runs = result.design_actual[["T", "P"]].to_numpy()
    assert result.metadata["log_det_correlation"] == pytest.approx(log_det_correlation(runs, fit.theta), rel=1e-6)


@SLOW
def test_in_many_factors_the_runs_lie_on_the_bounds():
    points, _ = space_filling_design(box(6), None, METHOD, random_state=0)
    assert (np.abs(points) > 0.999).mean() > 0.9


# ---------------------------------------------------------------------------
# Other regions
# ---------------------------------------------------------------------------


def test_a_constrained_region_holds_every_run_and_the_determinant_is_still_the_largest():
    inside = [Constraint(expression="x0 + x1 <= 0.4")]
    points, meta = space_filling_design(box(2), 10, METHOD, inside, random_state=0)
    assert (points.sum(axis=1) <= 0.4 + 1e-9).all()
    assert meta["constraints_enforced"]
    for other in ("maximin", "audze_eglais", "maxpro", "sobol"):
        theirs, _ = space_filling_design(box(2), 10, other, inside, random_state=0)
        assert meta["log_det_correlation"] > log_det_correlation(theirs, list(meta["theta"].values())) + 0.3


def blends(n: int, **limits: float) -> tuple[np.ndarray, dict]:
    components = [Factor(name=name, type="mixture", low=limits.get(name, 0.0), high=1.0) for name in "XYZ"]
    points, meta = space_filling_design(components, n, METHOD, random_state=0)
    return by_row(points), meta


def test_three_blends_are_the_pure_components():
    points, meta = blends(3)
    assert points == pytest.approx(np.eye(3)[::-1], abs=1e-9)
    # Proportions are the units: the default theta is 4 / (3 * 1^2), and two pure blends are 2 apart, squared.
    assert meta["theta"] == pytest.approx(dict.fromkeys("XYZ", 4 / 3))
    assert meta["log_det_correlation"] == pytest.approx(log_det_correlation(np.eye(3), 4 / 3), rel=1e-9)


def test_six_blends_are_the_simplex_lattice():
    points, _ = blends(6)
    lattice = np.array([p for p in itertools.product([0, 0.5, 1], repeat=3) if sum(p) == 1])
    # The continuous search reaches the edge midpoints to within its tolerance, not exactly.
    assert points == pytest.approx(lattice[np.lexsort(lattice.T[::-1])], abs=1e-7)


def test_blends_too_many_to_search_are_the_exchanges_own(monkeypatch):
    """Past the coordinates a continuous search takes, the blends are the pool's: the lattice, exactly."""
    monkeypatch.setattr(designs_space_filling, "_MOST_SEARCHED", 0)
    monkeypatch.setattr(designs_space_filling, "_minimize_within", lambda *_args: pytest.fail("searched"))
    points, _ = blends(6)
    lattice = np.array([p for p in itertools.product([0, 0.5, 1], repeat=3) if sum(p) == 1])
    np.testing.assert_array_equal(points, lattice[np.lexsort(lattice.T[::-1])])


def test_blends_sum_to_one_inside_their_limits():
    points, _ = blends(8, X=0.2, Y=0.1)
    assert points.sum(axis=1) == pytest.approx(np.ones(8))
    assert (points[:, 0] >= 0.2 - 1e-9).all()
    assert (points[:, 1] >= 0.1 - 1e-9).all()


# ---------------------------------------------------------------------------
# The public entry points
# ---------------------------------------------------------------------------


def test_the_design_is_in_actual_units_with_its_determinant_and_theta_in_the_metadata():
    factors = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
    result = generate_design(factors, design_type=METHOD, budget=9, random_state=0)
    assert sorted(result.design_actual["T"].round(3).unique()) == [100, 150, 200]
    assert sorted(result.design_actual["P"].round(3).unique()) == [1, 3, 5]
    assert result.metadata["theta"] == pytest.approx({"T": 4 / (2 * 100**2), "P": 4 / (2 * 4**2)})
    grid = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)))
    assert result.metadata["log_det_correlation"] == pytest.approx(log_det_correlation(grid, 0.5), rel=1e-9)


def test_the_same_seed_gives_the_same_design():
    first, _ = space_filling_design(box(3), 12, METHOD, random_state=7)
    second, _ = space_filling_design(box(3), 12, METHOD, random_state=7)
    assert np.array_equal(first, second)


def test_the_default_is_ten_runs_for_each_factor():
    assert len(space_filling_design(box(2), None, METHOD, random_state=0)[0]) == 20


def test_the_tool_makes_the_design():
    spec = GenerateDesignInput(
        factors=[{"name": "A", "low": 0, "high": 1}, {"name": "B", "low": 0, "high": 1}],
        design_type=METHOD,
        budget=5,
    )
    result = generate_design_tool(spec)
    assert result["n_runs"] == 5
    assert result["design_type"] == METHOD


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("other", ["maximin", "sobol", "latin_hypercube", "audze_eglais"])
def test_theta_with_another_space_filling_method_is_refused(other):
    with pytest.raises(ValueError, match="theta is the correlation parameter of 'maximum_entropy'"):
        space_filling_design(box(2), 6, other, theta={"x0": 1.0, "x1": 1.0})


@pytest.mark.parametrize("other", ["maximin", "d_optimal", "ccd", "full_factorial"])
def test_theta_with_another_design_type_is_refused(other):
    with pytest.raises(ValueError, match="theta is the correlation parameter of design_type='maximum_entropy'"):
        generate_design(box(2), design_type=other, budget=10, theta={"x0": 1.0, "x1": 1.0})


@pytest.mark.parametrize("theta", [{"x0": 1.0}, {"x0": 1.0, "x1": 1.0, "x2": 1.0}, {"x0": 1.0, "B": 1.0}])
def test_a_theta_that_does_not_name_the_factors_is_refused(theta):
    with pytest.raises(ValueError, match="theta must name every factor once"):
        space_filling_design(box(2), 6, METHOD, theta=theta)


@pytest.mark.parametrize("value", [0.0, -2.0, np.inf, np.nan])
def test_a_theta_that_is_not_positive_and_finite_is_refused(value):
    with pytest.raises(ValueError, match="Every theta must be positive and finite"):
        space_filling_design(box(2), 6, METHOD, theta={"x0": 1.0, "x1": value})


@pytest.mark.parametrize("theta", [1.0, [1.0, 1.0], "x0"])
def test_a_theta_that_is_not_a_mapping_is_refused(theta):
    with pytest.raises(TypeError, match="theta must give one value per factor by name"):
        space_filling_design(box(2), 6, METHOD, theta=theta)


def test_runs_too_strongly_correlated_to_rank_designs_are_refused():
    with pytest.raises(ValueError, match=r"the 6 runs are too strongly correlated .* Give a larger theta"):
        space_filling_design(box(1), 6, METHOD, random_state=0, theta={"x0": 0.01})


def test_runs_with_no_correlation_are_refused():
    with pytest.raises(ValueError, match=r"no two of the 5 runs are correlated .* or use 'maximin'"):
        space_filling_design(box(2), 5, METHOD, random_state=0, theta={"x0": 30.0, "x1": 30.0})


def test_a_categorical_factor_is_refused():
    catalyst = Factor(name="catalyst", type="categorical", levels=["A", "B"])
    with pytest.raises(ValueError, match="a categorical level has no distance"):
        space_filling_design([*box(2), catalyst], 8, METHOD)


def test_one_run_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        space_filling_design(box(2), 1, METHOD)
