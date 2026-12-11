"""Audze-Eglais designs: the runs of least potential energy, the sum over pairs of ``1 / distance^2``.

The criterion is Audze and Eglais's (1977), as Bates, Sienz and Toropov (2004) state it. The designs
are checked against energies worked by hand for arrangements known from symmetry, against an
independent search, and against the other space-filling methods.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.distance import cdist

from process_improve.experiments import designs_space_filling, generate_design
from process_improve.experiments._tools.generate_design import GenerateDesignInput, generate_design_tool
from process_improve.experiments.designs_space_filling import (
    _energy_against,
    _potential_and_gradient,
    _repulsion,
    potential_energy,
    space_filling_design,
)
from process_improve.experiments.factor import Constraint, Factor

METHOD = "audze_eglais"
CATALYST = Factor(name="catalyst", type="categorical", levels=["A", "B"])


def box(k: int) -> list[Factor]:
    """``k`` continuous factors on ``[-1, 1]``."""
    return [Factor(name=f"x{i}", low=-1, high=1) for i in range(k)]


def energy_from_the_definition(points: np.ndarray) -> float:
    """Sum over the pairs of runs of 1 over their squared distance."""
    pairs = itertools.combinations(range(len(points)), 2)
    return float(sum(1 / ((points[i] - points[j]) ** 2).sum() for i, j in pairs))


def design(k: int, n: int, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Return the Audze-Eglais design of ``n`` runs in ``k`` factors, sorted by row, and its metadata."""
    points, meta = space_filling_design(box(k), n, METHOD, random_state=seed)
    return points[np.lexsort(points.T[::-1])], meta


# ---------------------------------------------------------------------------
# The criterion
# ---------------------------------------------------------------------------


def test_the_energy_is_the_sum_over_pairs_of_one_over_the_squared_distance():
    points = np.random.default_rng(1).uniform(-1, 1, (9, 3))
    assert potential_energy(points) == pytest.approx(energy_from_the_definition(points), rel=1e-12)


def test_two_runs_a_distance_two_apart_have_a_quarter():
    assert potential_energy(np.array([[-1.0], [1.0]])) == pytest.approx(0.25)


def test_two_runs_at_one_point_have_a_large_finite_energy():
    assert np.isfinite(potential_energy(np.zeros((2, 2))))
    assert potential_energy(np.zeros((2, 2))) > 1e9


def test_the_gradient_agrees_with_central_differences():
    rng = np.random.default_rng(2)
    flat, step = rng.uniform(-1, 1, 12), 1e-6
    value, gradient = _potential_and_gradient(flat, 4, 3)
    assert value == pytest.approx(energy_from_the_definition(flat.reshape(4, 3)))
    for i in range(12):
        shift = np.zeros(12)
        shift[i] = step
        slope = (_potential_and_gradient(flat + shift, 4, 3)[0] - _potential_and_gradient(flat - shift, 4, 3)[0]) / (
            2 * step
        )
        assert gradient[i] == pytest.approx(slope, rel=1e-6, abs=1e-8)


# ---------------------------------------------------------------------------
# Designs known from symmetry, each with its energy worked by hand
# ---------------------------------------------------------------------------


def energy_from_cdist(pool: np.ndarray, runs: np.ndarray) -> np.ndarray:
    """Each sample point's energy against each run, as the search made it before it was sped up."""
    return 1.0 / np.maximum(cdist(pool, runs, "sqeuclidean"), designs_space_filling._POTENTIAL_FLOOR)


@pytest.mark.parametrize("k", [1, 2, 5, 9])
def test_the_energy_against_one_point_is_cdists(k):
    pool = np.random.default_rng(k).uniform(-1, 1, (300, k))
    pool[7] = pool[3]  # a point against itself takes the floor
    for row in (3, 150):
        # The same sums in cdist's order: equal to the last bit on x86_64, but a build of SciPy that fuses the
        # multiply and the add (arm64) rounds once less.
        np.testing.assert_allclose(
            _repulsion(np.ascontiguousarray(pool.T), pool[row]), energy_from_cdist(pool, pool[[row]])[:, 0], rtol=1e-14
        )


def test_the_energy_against_the_runs_is_the_same_a_block_at_a_time(monkeypatch):
    pool = np.random.default_rng(0).uniform(-1, 1, (50, 3))
    expected = energy_from_cdist(pool, pool[:12]).sum(axis=1)
    monkeypatch.setattr(designs_space_filling, "_DISTANCE_BLOCK", 7)  # 50 points: seven blocks, the last of one
    assert np.array_equal(_energy_against(pool, pool[:12]), expected)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_two_runs_are_opposite_corners(k):
    points, meta = design(k, 2)
    assert np.abs(points).min() == pytest.approx(1.0)
    assert points[0] == pytest.approx(-points[1])
    assert meta["potential_energy"] == pytest.approx(1 / (4 * k))


def test_three_runs_in_one_factor_are_the_ends_and_the_middle():
    points, meta = design(1, 3)
    assert points.ravel() == pytest.approx([-1, 0, 1], abs=1e-6)
    assert meta["potential_energy"] == pytest.approx(1 + 1 + 1 / 4)


def test_four_runs_in_one_factor_are_not_evenly_spaced():
    """The ends, and two runs at +/- a: a = 0.3426 from a one-variable search here, not the 1/3 of even spacing."""

    def energy(a: float) -> float:
        return 2 / (1 - a) ** 2 + 2 / (1 + a) ** 2 + 1 / (2 * a) ** 2 + 1 / 4

    a = minimize_scalar(energy, bounds=(0.01, 0.99), method="bounded", options={"xatol": 1e-10}).x
    points, meta = design(1, 4)
    assert a == pytest.approx(0.3426, abs=1e-4)
    assert points.ravel() == pytest.approx([-1, -a, a, 1], abs=1e-5)
    assert meta["potential_energy"] == pytest.approx(energy(a))


def test_four_runs_in_two_factors_are_the_corners():
    points, meta = design(2, 4)
    assert points == pytest.approx(np.array(list(itertools.product([-1, 1], repeat=2))), abs=1e-6)
    assert meta["potential_energy"] == pytest.approx(4 / 4 + 2 / 8)  # 4 sides, 2 diagonals


def test_five_runs_in_two_factors_are_the_corners_and_the_center():
    points, meta = design(2, 5)
    assert points[2] == pytest.approx([0, 0], abs=1e-5)
    assert meta["potential_energy"] == pytest.approx(1.25 + 4 / 2)


def test_nine_runs_in_two_factors_are_the_three_by_three_grid():
    points, meta = design(2, 9)
    assert points == pytest.approx(np.array(list(itertools.product([-1, 0, 1], repeat=2))), abs=1e-5)
    # 12 pairs at distance 1, 8 at sqrt(2), 6 at 2, 8 at sqrt(5), 2 at sqrt(8)
    assert meta["potential_energy"] == pytest.approx(12 + 8 / 2 + 6 / 4 + 8 / 5 + 2 / 8)


def test_eight_runs_in_three_factors_are_the_corners_of_the_cube():
    points, meta = design(3, 8)
    assert np.abs(points) == pytest.approx(np.ones((8, 3)), abs=1e-6)
    assert meta["potential_energy"] == pytest.approx(12 / 4 + 12 / 8 + 4 / 12)  # edges, face and space diagonals


def test_a_ninth_run_in_three_factors_is_the_center_of_the_cube_or_of_a_face():
    """The two have one energy against the corners: 8 pairs at squared distance 3, or 4 at 2 and 4 at 6."""
    at_the_center, at_a_face = 8 / 3, 4 / 2 + 4 / 6
    assert at_the_center == pytest.approx(at_a_face)
    for seed in (0, 1, 2):
        points, meta = design(3, 9, seed)
        (extra,) = points[np.abs(points).min(axis=1) < 0.5]
        assert sorted(np.abs(extra).round(5)) in ([0, 0, 0], [0, 0, 1])
        assert meta["potential_energy"] == pytest.approx(12 / 4 + 12 / 8 + 4 / 12 + 8 / 3)


# ---------------------------------------------------------------------------
# Against an independent search, the other methods, and other seeds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("k", "n", "energy"), [(3, 6, 2.5), (3, 7, 3.625), (2, 6, 6.3)])
def test_no_search_of_the_definition_does_better(k, n, energy):
    """The best of 30 bounded searches of the energy as the test computes it does not go below the design's."""
    rng = np.random.default_rng(11)

    def objective(flat: np.ndarray) -> float:
        points = flat.reshape(n, k)
        pairs = itertools.combinations(range(n), 2)
        return sum(1 / max(((points[i] - points[j]) ** 2).sum(), 1e-9) for i, j in pairs)

    bounds = [(-1.0, 1.0)] * (n * k)
    searched = min(minimize(objective, rng.uniform(-1, 1, n * k), bounds=bounds).fun for _ in range(30))
    ours = design(k, n)[1]["potential_energy"]
    assert ours == pytest.approx(energy, abs=1e-5)
    assert ours <= searched + 1e-6


@pytest.mark.parametrize(("k", "n"), [(2, 12), (3, 20), (5, 50)])
def test_every_seed_reaches_the_same_energy(k, n):
    energies = [design(k, n, seed)[1]["potential_energy"] for seed in (0, 1, 2)]
    assert energies == pytest.approx([energies[0]] * 3, rel=1e-6)


@pytest.mark.parametrize("other", ["maximin", "maximin_lhs", "maxpro", "sobol", "uniform", "clustered_maxpro"])
def test_the_energy_is_lower_than_that_of_every_other_method(other):
    ours = design(3, 20)[1]["potential_energy"]
    theirs = potential_energy(space_filling_design(box(3), 20, other, random_state=0)[0])
    assert ours == pytest.approx(60.85)
    assert ours < theirs


# ---------------------------------------------------------------------------
# Other regions
# ---------------------------------------------------------------------------


def test_a_constrained_region_holds_every_run_and_the_energy_is_still_the_lowest():
    factors = [Factor(name="A", low=0, high=10), Factor(name="B", low=0, high=10)]
    limit = [Constraint(expression="A + B <= 12")]
    result = generate_design(factors, design_type=METHOD, budget=10, constraints=limit, random_state=0)
    actual = result.design_actual
    assert (actual["A"] + actual["B"] <= 12 + 1e-9).all()
    assert result.metadata["constraints_enforced"] is True
    ours = space_filling_design(factors, 10, METHOD, constraints=limit, random_state=0)[1]["potential_energy"]
    for other in ("maximin", "maxpro", "sobol"):
        points, _ = space_filling_design(factors, 10, other, constraints=limit, random_state=0)
        assert ours < potential_energy(points), other


def test_three_blends_are_the_pure_components():
    blend = [Factor(name=name, type="mixture", low=0.0, high=1.0) for name in "XYZ"]
    points, meta = space_filling_design(blend, 3, METHOD, random_state=0)
    assert np.sort(points, axis=None)[-3:] == pytest.approx([1, 1, 1])
    assert meta["potential_energy"] == pytest.approx(3 / 2)


def test_six_blends_are_the_simplex_lattice():
    """The pure components and the 50:50 blends: 3 pairs at squared distance 2, 9 at 1/2, 3 at 3/2."""
    blend = [Factor(name=name, type="mixture", low=0.0, high=1.0) for name in "XYZ"]
    points, meta = space_filling_design(blend, 6, METHOD, random_state=0)
    lattice = {(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)}
    assert {tuple(float(v) for v in row) for row in points.round(6)} == lattice
    assert meta["potential_energy"] == pytest.approx(3 / 2 + 9 * 2 + 3 / 1.5)


def test_blends_sum_to_one_inside_their_limits():
    blend = [Factor(name=name, type="mixture", low=0.1, high=0.7) for name in "XYZ"]
    points, _ = space_filling_design(blend, 8, METHOD, random_state=0)
    assert points.sum(axis=1) == pytest.approx(np.ones(8))
    assert points.min() >= 0.1 - 1e-9
    assert points.max() <= 0.7 + 1e-9


# ---------------------------------------------------------------------------
# The design generator, the tool, and what is refused
# ---------------------------------------------------------------------------


def test_the_design_is_in_actual_units_with_its_energy_in_the_metadata():
    factors = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
    result = generate_design(factors, design_type=METHOD, budget=4)
    assert sorted(result.design_actual["T"]) == pytest.approx([100, 100, 200, 200], abs=1e-4)
    assert result.metadata["potential_energy"] == pytest.approx(1.25)
    assert "maxpro_criterion" not in result.metadata


def test_the_default_is_ten_runs_for_each_factor():
    assert len(space_filling_design(box(2), None, METHOD, random_state=0)[0]) == 20


def test_the_tool_makes_the_design():
    spec = GenerateDesignInput(
        factors=[{"name": "T", "type": "continuous", "low": 100, "high": 200}],
        design_type=METHOD,
        budget=3,
    )
    out = generate_design_tool(spec)
    assert sorted(run["T"] for run in out["design_actual"]) == pytest.approx([100, 150, 200], abs=1e-4)


def test_a_categorical_factor_is_refused():
    with pytest.raises(ValueError, match="a categorical level has no distance"):
        space_filling_design([*box(2), CATALYST], 8, METHOD)


def test_one_run_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        space_filling_design(box(2), 1, METHOD)
