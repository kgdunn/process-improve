# (c) Kevin Dunn, 2010-2026. MIT License.

"""Designs of least integrated mean squared prediction error (IMSE) for a Gaussian-process model.

The criterion is checked against its definition (the error variance of the prediction,
averaged over the box by quadrature in the test) and against the standard error the
fitted model reports. The designs are checked against the ones symmetry gives, against
independent searches, and against the other space-filling methods.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.special import erf
from scipy.stats import qmc

from process_improve.experiments import generate_design
from process_improve.experiments._tools.generate_design import GenerateDesignInput, generate_design_tool
from process_improve.experiments.designs_space_filling import (
    BOX_ONLY,
    SPACE_FILLING_METHODS,
    _imse_and_gradient,
    _imse_search,
    integrated_mse,
    space_filling_design,
)
from process_improve.experiments.factor import Constraint, Factor
from process_improve.experiments.gaussian_process import fit_gaussian_process

METHOD = "imse"


def box(k: int) -> list[Factor]:
    """Return ``k`` factors from -1 to 1, so that actual and coded units are the same."""
    return [Factor(name=f"x{i + 1}", low=-1, high=1) for i in range(k)]


def same(k: int, value: float) -> dict[str, float]:
    """Return ``value`` as the theta of each of the ``k`` factors of :func:`box`."""
    return {f"x{i + 1}": value for i in range(k)}


def by_row(points: np.ndarray) -> np.ndarray:
    """Return the runs in a fixed order, whatever order the search left them in."""
    rounded = np.round(points, 6) + 0.0  # no -0.0, which sorts apart from 0.0
    return rounded[np.lexsort(rounded.T[::-1])]


def quadrature(k: int, nodes: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Return the points and weights of a Gauss-Legendre rule for an average over ``[-1, 1]^k``."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    points = np.array(list(itertools.product(x, repeat=k)))
    weights = np.prod(np.array(list(itertools.product(w / 2.0, repeat=k))), axis=1)
    return points, weights


def error_variance(at: np.ndarray, runs: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Return the prediction's error variance at each row of ``at``, as a fraction of the process variance.

    The definition: ``1 - r' R^-1 r + (1 - 1' R^-1 r)^2 / (1' R^-1 1)``, with ``r`` a column per point.
    """
    theta = np.broadcast_to(theta, (runs.shape[1],))
    between = np.exp(-(((runs[:, None, :] - runs[None, :, :]) ** 2) * theta).sum(axis=2))
    to_runs = np.exp(-(((runs[:, None, :] - at[None, :, :]) ** 2) * theta).sum(axis=2))
    solved = np.linalg.solve(between, to_runs)
    explained = (to_runs * solved).sum(axis=0)
    return 1.0 - explained + (1.0 - solved.sum(axis=0)) ** 2 / np.linalg.solve(between, np.ones(len(runs))).sum()


def by_definition(runs: np.ndarray, theta: float | np.ndarray) -> float:
    """Return the average over the box of :func:`error_variance`, by quadrature."""
    at, weights = quadrature(runs.shape[1])
    return float(weights @ error_variance(at, runs, np.asarray(theta, dtype=float)))


def design(k: int, n: int, theta: float | None = 1.0, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Return the IMSE design of ``n`` runs in :func:`box` and its metadata."""
    return space_filling_design(box(k), n, METHOD, random_state=seed, theta=None if theta is None else same(k, theta))


# ---------------------------------------------------------------------------
# The criterion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "theta"),
    [(3, [1.0]), (3, [0.4]), (4, [1.0, 1.0]), (6, [0.5, 3.0]), (9, [2.0, 0.7]), (5, [0.7, 1.3, 2.0])],
)
def test_the_criterion_is_the_error_variance_averaged_over_the_box(n, theta):
    runs = np.random.default_rng(n).uniform(-1, 1, (n, len(theta)))
    assert integrated_mse(runs, theta) == pytest.approx(by_definition(runs, np.array(theta)), rel=1e-9)


@pytest.mark.parametrize("theta", [0.3, 1.0, 5.0])
def test_one_run_at_the_center_by_hand(theta):
    """One run at ``a`` leaves ``2 - 2 m(a)``, with ``m`` the average correlation of the box with the run.

    At the center of one factor ``m`` is ``sqrt(pi) erf(sqrt(theta)) / (2 sqrt(theta))``.
    """
    by_hand = 2.0 - np.sqrt(np.pi) * erf(np.sqrt(theta)) / np.sqrt(theta)
    assert integrated_mse(np.array([[0.0]]), theta) == pytest.approx(by_hand, rel=1e-12)
    assert integrated_mse(np.array([[0.0]]), 1.0) == pytest.approx(0.506352, abs=5e-7)


def test_it_is_the_squared_standard_error_the_fitted_model_reports():
    """The average over the box of ``std_error^2 / sigma2`` from ``predict``, at the fitted theta."""
    rng = np.random.default_rng(3)
    runs = 2.0 * qmc.LatinHypercube(d=2, rng=rng).random(9) - 1.0
    data = pd.DataFrame(runs, columns=["a", "b"])
    data["y"] = np.sin(3.0 * data["a"]) + np.cos(2.0 * data["b"]) * data["a"]
    fit = fit_gaussian_process(data, "y")
    at, weights = quadrature(2)
    reported = fit.predict(pd.DataFrame(at, columns=["a", "b"]))["std_error"].to_numpy()
    assert integrated_mse(runs, fit.theta) == pytest.approx(float(weights @ reported**2) / fit.sigma2, rel=1e-7)


def test_the_gradient_against_central_differences():
    theta = np.array([0.7, 1.3, 2.0])
    runs = np.random.default_rng(0).uniform(-1, 1, (5, 3))
    _, gradient = _imse_and_gradient(runs.ravel(), 5, 3, theta)
    steps = np.eye(15) * 1e-6
    numeric = [
        (_imse_and_gradient(runs.ravel() + h, 5, 3, theta)[0] - _imse_and_gradient(runs.ravel() - h, 5, 3, theta)[0])
        / 2e-6
        for h in steps
    ]
    assert gradient == pytest.approx(np.array(numeric), abs=1e-8)


def test_a_run_made_twice_counts_once():
    runs = np.array([[-0.5, 0.2], [0.4, -0.3], [0.1, 0.8]])
    assert integrated_mse(np.vstack([runs, runs[:1]]), 1.0) == pytest.approx(integrated_mse(runs, 1.0), rel=1e-12)


@pytest.mark.parametrize("n", [2, 5])
def test_runs_that_tell_nothing_leave_one_plus_one_over_n(n):
    """With a theta so large that the box is uncorrelated with the runs: 1 for the process, 1 / n for its mean."""
    runs = np.linspace(-0.8, 0.8, n)[:, None] * np.ones((1, 2))
    value = integrated_mse(runs, 1e5)
    assert value == pytest.approx(1.0 + 1.0 / n, abs=1e-3)
    assert value < 1.0 + 1.0 / n


def test_more_runs_lower_the_error():
    values = [design(2, n)[1]["integrated_mse"] for n in (4, 6, 9, 12)]
    assert values == sorted(values, reverse=True)


@pytest.mark.parametrize("theta", [0.0, -1.0, np.inf, [1.0, np.nan]])
def test_the_criterion_refuses_a_theta_that_is_not_positive(theta):
    with pytest.raises(ValueError, match="theta must be positive and finite"):
        integrated_mse(np.array([[0.0, 0.0], [0.5, 0.5]]), theta)


def test_the_criterion_refuses_runs_too_strongly_correlated_to_compute():
    """Ten runs in one factor at theta 1: in exact arithmetic 4e-9, in floating point a negative number."""
    with pytest.raises(ValueError, match="too strongly correlated at this theta to compute"):
        integrated_mse(np.linspace(-0.9, 0.9, 10)[:, None], 1.0)


# ---------------------------------------------------------------------------
# Designs that symmetry gives, each with its one distance found in the test
# ---------------------------------------------------------------------------


def best_distance(shape) -> tuple[float, float]:
    """Return the distance ``a`` at which ``shape(a)`` has the least IMSE at theta 1, and that IMSE."""
    found = minimize_scalar(
        lambda a: integrated_mse(shape(a), 1.0), bounds=(0.2, 1.0), method="bounded", options={"xatol": 1e-10}
    )
    return float(found.x), float(found.fun)


def square(a: float) -> np.ndarray:
    return np.array(list(itertools.product([-a, a], repeat=2)))


SHAPES = {
    "two runs in one factor": (1, 2, lambda a: np.array([[-a], [a]]), 0.547985, 0.10433805),
    "three runs in one factor": (1, 3, lambda a: np.array([[-a], [0.0], [a]]), 0.727614, 0.01493340),
    "four runs in two factors": (2, 4, square, 0.541907, 0.19163874),
    "five runs in two factors": (2, 5, lambda a: np.vstack([square(a), [[0.0, 0.0]]]), 0.586929, 0.13054405),
}


@pytest.mark.parametrize("name", SHAPES)
def test_the_designs_symmetry_gives(name):
    """A pair, a pair and the center, a square, a square and the center: none of them at the ends of the range."""
    k, n, shape, distance, value = SHAPES[name]
    found_distance, found_value = best_distance(shape)
    assert (found_distance, found_value) == pytest.approx((distance, value), abs=2e-6)
    points, meta = design(k, n)
    assert by_row(points) == pytest.approx(by_row(shape(distance)), abs=1e-4)
    assert meta["integrated_mse"] == pytest.approx(value, abs=1e-8)


def test_four_runs_in_one_factor_are_not_evenly_spaced():
    points, meta = design(1, 4)
    assert np.sort(points.ravel()) == pytest.approx([-0.8299, -0.3013, 0.3013, 0.8299], abs=1e-4)
    even = np.linspace(-0.8299, 0.8299, 4)[:, None]
    assert meta["integrated_mse"] == pytest.approx(0.00196798, abs=1e-8)
    assert meta["integrated_mse"] < integrated_mse(even, 1.0)


def test_nine_runs_in_two_factors_are_not_the_grid():
    """The best 3 by 3 grid has levels 0 and +/-0.7258 and an IMSE of 0.029173; the design does better."""
    distance, grid_value = best_distance(lambda a: np.array(list(itertools.product([-a, 0.0, a], repeat=2))))
    assert (distance, grid_value) == pytest.approx((0.725792, 0.02917323), abs=2e-6)
    values = [design(2, 9, seed=seed)[1]["integrated_mse"] for seed in range(3)]
    assert values == pytest.approx([0.02871884] * 3, abs=1e-8)
    assert max(values) < grid_value


def test_eight_runs_in_three_factors_are_two_tetrahedra_not_a_cube():
    """Four corners of a cube of half-side 0.5932, and the other four of a cube of half-side 0.4809.

    The best single cube has half-side 0.5370 and an IMSE of 0.267000; the two tetrahedra
    reach 0.266128.
    """
    cube = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    even = cube.prod(axis=1) > 0

    def two_tetrahedra(sides: np.ndarray) -> np.ndarray:
        return np.where(even[:, None], sides[0], sides[1]) * cube

    _, cube_value = best_distance(lambda a: a * cube)
    assert cube_value == pytest.approx(0.26699995, abs=1e-8)
    found = minimize(lambda sides: integrated_mse(two_tetrahedra(sides), 1.0), [0.6, 0.5], method="Nelder-Mead")
    assert found.fun == pytest.approx(0.2661279, abs=1e-7)

    points, meta = design(3, 8)
    assert meta["integrated_mse"] == pytest.approx(0.2661279, abs=1e-7)
    assert meta["integrated_mse"] < cube_value
    sides = np.abs(points)
    assert np.ptp(sides, axis=1) == pytest.approx(0.0, abs=1e-4)  # each run is a corner of some cube
    assert sorted(np.round(sides[:, 0], 3)) == pytest.approx([0.481] * 4 + [0.593] * 4, abs=2e-3)
    larger = sides[:, 0] > 0.54
    assert len({float(np.sign(row.prod())) for row in points[larger]}) == 1
    assert len({float(np.sign(row.prod())) for row in points[~larger]}) == 1
    assert np.sign(points[larger][0].prod()) != np.sign(points[~larger][0].prod())


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [6, 7])
def test_no_search_of_the_definition_does_better(n):
    """Bounded searches of the quadrature criterion, with a numerical gradient, from 12 random starts."""
    at, weights = quadrature(2, nodes=24)
    theta = np.ones(2)

    def objective(flat: np.ndarray) -> float:
        return float(weights @ error_variance(at, flat.reshape(n, 2), theta))

    rng = np.random.default_rng(n)
    found = min(
        minimize(objective, rng.uniform(-0.9, 0.9, 2 * n), method="L-BFGS-B", bounds=[(-1, 1)] * (2 * n)).fun
        for _ in range(12)
    )
    assert design(2, n)[1]["integrated_mse"] <= found + 1e-7


@pytest.mark.parametrize(("k", "n", "value"), [(2, 12, 0.0100142), (2, 20, 0.0007352), (3, 20, 0.0680083)])
def test_every_seed_reaches_the_same_error(k, n, value):
    """At the default theta, which is 1 in coded units."""
    values = [design(k, n, theta=None, seed=seed)[1]["integrated_mse"] for seed in range(4)]
    assert values == pytest.approx([value] * 4, abs=5e-8)


@pytest.mark.slow
@pytest.mark.parametrize(("k", "n", "value"), [(3, 30, 0.0277011), (4, 40, 0.1179086), (5, 50, 0.2686783)])
def test_every_seed_reaches_the_same_error_in_larger_designs(k, n, value):
    values = [design(k, n, theta=None, seed=seed)[1]["integrated_mse"] for seed in range(3)]
    assert values == pytest.approx([value] * 3, abs=5e-8)


def test_the_design_predicts_better_than_every_other_method():
    """Twenty runs in three factors. The designs with runs on the faces and corners predict worst."""
    factors = [Factor(name=name, low=0, high=10) for name in "ABC"]
    errors = {}
    for method in SPACE_FILLING_METHODS:
        if method == "fast_flexible_filling":  # its runs come from a sample of the region; compared in its own tests
            continue
        result = generate_design(factors, design_type=method, budget=20, random_state=0)
        coded = (result.design_actual[list("ABC")].to_numpy() - 5.0) / 5.0
        errors[method] = integrated_mse(coded, 1.0)
    assert errors[METHOD] == pytest.approx(0.0680, abs=5e-5)
    assert all(errors[METHOD] < 0.75 * error for method, error in errors.items() if method != METHOD)
    assert errors["maximin_lhs"] == pytest.approx(0.0933, abs=5e-4)
    assert min(errors["maximin"], errors["maximum_entropy"], errors["minimum_potential"]) > 2.5 * errors[METHOD]


@pytest.mark.parametrize(("k", "n"), [(1, 4), (2, 10), (3, 20), (5, 30)])
def test_the_runs_stay_off_the_faces_of_the_box(k, n):
    points, _ = design(k, n, theta=None)
    assert np.abs(points).max() < 0.96


def test_a_design_is_the_best_for_its_own_theta():
    """Made for a response that changes fast in the first factor, and for one that changes fast in the second."""
    fast_in_first, fast_in_second = {"x1": 4.0, "x2": 0.25}, {"x1": 0.25, "x2": 4.0}
    first, _ = space_filling_design(box(2), 8, METHOD, random_state=0, theta=fast_in_first)
    second, _ = space_filling_design(box(2), 8, METHOD, random_state=0, theta=fast_in_second)
    for made_for, other, theta in [(first, second, [4.0, 0.25]), (second, first, [0.25, 4.0])]:
        assert integrated_mse(made_for, theta) < 0.9 * integrated_mse(other, theta)
    assert integrated_mse(first, [4.0, 0.25]) == pytest.approx(integrated_mse(second, [0.25, 4.0]), rel=1e-6)


@pytest.mark.slow
def test_runs_gather_at_the_center_when_theta_is_small_in_many_factors():
    """Why such a theta is refused, and why the default theta does not shrink with the number of factors.

    Forty runs in ten factors at theta 0.05: a search from a Latin hypercube ends with
    every run within 0.15 of the center in every factor, at a lower integrated error than
    the hypercube's. Runs that close tell the response's slopes at the center, which
    predicts a very smooth response well, and which no experiment can measure.
    """
    theta = np.full(10, 0.05)
    start = 2.0 * qmc.LatinHypercube(d=10, rng=np.random.default_rng(0)).random(40) - 1.0
    end = _imse_search(start, theta, 1e-9)
    assert (
        _imse_and_gradient(end.ravel(), 40, 10, theta)[0] < 0.75 * _imse_and_gradient(start.ravel(), 40, 10, theta)[0]
    )
    assert np.abs(start).max() > 0.95
    assert np.abs(end).max() < 0.15
    with pytest.raises(ValueError, match=r"the 40 runs are too strongly correlated for 'imse'"):
        design(10, 40, theta=0.05)


# ---------------------------------------------------------------------------
# Through generate_design
# ---------------------------------------------------------------------------


def test_the_design_in_the_factors_own_units():
    factors = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
    result = generate_design(factors, design_type=METHOD, budget=9, random_state=0)
    sheet = result.design_actual
    assert len(sheet) == 9
    assert sheet["T"].between(100, 200).all()
    assert sheet["P"].between(1, 5).all()
    # the default: 4 / range^2, which is 1 in coded units
    assert result.metadata["theta"] == pytest.approx({"T": 4 / 100**2, "P": 4 / 4**2})
    assert result.metadata["integrated_mse"] == pytest.approx(0.02871884, abs=1e-8)
    assert result.metadata["method"] == METHOD


def test_theta_is_in_the_factors_own_units():
    """Half-ranges 50 and 2: a theta of 1 / 50^2 and 1 / 2^2 is 1 in coded units, the design of the unit box."""
    factors = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
    points, meta = space_filling_design(factors, 6, METHOD, random_state=0, theta={"T": 1 / 50**2, "P": 1 / 2**2})
    coded, coded_meta = design(2, 6)
    assert points == pytest.approx(coded, abs=1e-9)
    assert meta["integrated_mse"] == pytest.approx(coded_meta["integrated_mse"], rel=1e-12)
    assert meta["theta"] == pytest.approx({"T": 1 / 50**2, "P": 1 / 2**2})


def test_the_default_number_of_runs_is_ten_per_factor():
    result = generate_design(box(2), design_type=METHOD, random_state=0)
    assert len(result.design_actual) == 20


def test_the_same_seed_gives_the_same_design():
    first, _ = design(3, 12, seed=4)
    second, _ = design(3, 12, seed=4)
    assert np.array_equal(first, second)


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


def test_it_is_a_method_of_the_plain_box():
    assert METHOD in BOX_ONLY


def test_a_constrained_region_is_refused():
    factors = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
    with pytest.raises(ValueError, match="'imse' works on the plain factor box only"):
        generate_design(factors, design_type=METHOD, budget=8, constraints=[Constraint(expression="T + 20 * P <= 250")])


def test_mixture_components_are_refused():
    blends = [Factor(name=name, type="mixture", low=0, high=1) for name in ("a", "b", "c")]
    with pytest.raises(ValueError, match="plain factor box only"):
        space_filling_design(blends, 6, METHOD)
    with pytest.raises(ValueError, match="cannot give mixture proportions"):
        generate_design(blends, design_type=METHOD, budget=6)


def test_too_many_runs_for_this_theta_are_refused():
    """Ten runs in one factor at the default theta predict the response to 4e-9 of its variance."""
    with pytest.raises(ValueError, match=r"the 10 runs are too strongly correlated for 'imse'.* Give a larger theta"):
        generate_design(box(1), design_type=METHOD, random_state=0)


def test_a_theta_at_which_no_two_runs_are_correlated_is_refused():
    with pytest.raises(ValueError, match=r"no two of the 6 runs are correlated for 'imse'.* or use 'maximin'"):
        design(2, 6, theta=64.0)
    assert design(2, 6, theta=16.0)[1]["integrated_mse"] == pytest.approx(0.94804515, abs=1e-7)


def test_theta_must_name_the_factors():
    with pytest.raises(ValueError, match="theta must name every factor once"):
        space_filling_design(box(2), 6, METHOD, theta={"x1": 1.0})


def test_theta_is_refused_for_a_design_without_a_correlation():
    with pytest.raises(ValueError, match="theta is the correlation parameter of 'maximum_entropy' and 'imse'"):
        space_filling_design(box(2), 6, "maximin", theta=same(2, 1.0))
    with pytest.raises(ValueError, match="theta is the correlation parameter of design_type='maximum_entropy' and"):
        generate_design(box(2), design_type="sobol", budget=6, theta=same(2, 1.0))
