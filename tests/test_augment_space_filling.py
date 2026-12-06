"""Space-filling runs added to a design: the gaps the existing runs leave are filled, and those runs stay.

``"maximin"`` makes the smallest distance from a new run to any other run large (Johnson, Moore
and Ylvisaker 1990); ``"maxpro"`` minimizes the maximum projection criterion (Joseph, Gul and Ba
2015) over the pairs of runs that hold a new one. The tests compute both measures from their
definitions, and check the search against optima known from geometry, against a search over a
grid, and against an independent continuous search.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist

from process_improve.experiments import DesignRegion, Factor
from process_improve.experiments._tools.augment_design import AugmentDesignInput, augment_design_tool
from process_improve.experiments.augment import augment_design
from process_improve.experiments.designs_space_filling import (
    _log_maxpro_and_gradient,
    maxpro_criterion,
    smallest_distance,
    space_filling_runs,
)


def factorial(names: str) -> pd.DataFrame:
    return pd.DataFrame(list(itertools.product((-1.0, 1.0), repeat=len(names))), columns=list(names))


def added(design: pd.DataFrame, n: int, **kwargs) -> tuple[np.ndarray, dict]:
    """Return the new runs and the whole result of adding ``n`` space-filling runs to ``design``."""
    result = augment_design(design, "add_runs_space_filling", n_additional_runs=n, **kwargs)
    return pd.DataFrame(result["new_runs"])[list(design.columns)].to_numpy(float), result


def distance_from_the_definition(new: np.ndarray, existing: np.ndarray) -> float:
    """Return the smallest distance from a new run to any other run, pair by pair."""
    runs = np.vstack([existing, new])
    pairs = itertools.combinations(range(len(runs)), 2)
    return min(float(np.linalg.norm(runs[i] - runs[j])) for i, j in pairs if j >= len(existing))


def maxpro_from_the_definition(new: np.ndarray, existing: np.ndarray) -> float:
    """Return ``[mean over the pairs with a new run of 1 / prod (difference squared)] ** (1 / k)``."""
    runs = np.vstack([existing, new])
    pairs = [(i, j) for i, j in itertools.combinations(range(len(runs)), 2) if j >= len(existing)]
    terms = [1.0 / np.prod((runs[i] - runs[j]) ** 2) for i, j in pairs]
    return float(np.mean(terms) ** (1.0 / runs.shape[1]))


# ---------------------------------------------------------------------------
# The measures are those of their definitions, and the existing runs stay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["maximin", "maxpro"])
@pytest.mark.parametrize(("names", "n"), [("AB", 1), ("AB", 4), ("ABC", 6)])
def test_the_reported_measures_are_those_of_the_definitions(method, names, n):
    design = factorial(names)
    new, result = added(design, n, method=method)
    assert result["method"] == method
    assert result["min_distance"] == pytest.approx(distance_from_the_definition(new, design.to_numpy()), abs=1e-12)
    if method == "maxpro":
        expected = maxpro_from_the_definition(new, design.to_numpy())
        assert result["maxpro_criterion"] == pytest.approx(expected, rel=1e-9)
    else:
        assert "maxpro_criterion" not in result


@pytest.mark.parametrize("method", ["maximin", "maxpro"])
def test_the_existing_runs_stay_and_the_new_ones_follow(method):
    design = factorial("ABC")
    new, result = added(design, 5, method=method)
    augmented = pd.DataFrame(result["augmented_design"])
    pd.testing.assert_frame_equal(augmented.iloc[:8], design)
    assert augmented.iloc[8:].to_numpy() == pytest.approx(new)
    assert (result["n_runs_before"], result["n_runs_after"]) == (8, 13)
    assert np.abs(new).max() <= 1 + 1e-12
    assert "Existing runs were preserved" in result["explanation"]


def test_the_criterion_leaves_out_the_pairs_between_two_existing_runs():
    """Two runs of a factorial share a level, so their pair's term alone would be infinite."""
    design = factorial("AB").to_numpy()
    new = np.array([[0.3, -0.2], [-0.6, 0.5]])
    runs = np.vstack([design, new])
    assert maxpro_criterion(runs, 4) == pytest.approx(maxpro_from_the_definition(new, design), rel=1e-12)
    assert maxpro_criterion(runs) > 1e5  # every pair counted: the factorial's shared levels dominate
    assert maxpro_criterion(new) == pytest.approx(maxpro_from_the_definition(new, new[:0]), rel=1e-12)


def test_the_gradient_of_the_search_is_that_of_its_function():
    """Against central differences, with fixed runs and, as before, without."""
    n, k = 4, 3
    x = np.random.default_rng(0).uniform(-0.9, 0.9, n * k)
    for fixed in (factorial("ABC").to_numpy(), None):
        gradient = _log_maxpro_and_gradient(x, n, k, fixed)[1]
        steps = 1e-6 * np.eye(n * k)
        central = [
            (_log_maxpro_and_gradient(x + h, n, k, fixed)[0] - _log_maxpro_and_gradient(x - h, n, k, fixed)[0]) / 2e-6
            for h in steps
        ]
        assert gradient == pytest.approx(central, rel=1e-6, abs=1e-6)


# ---------------------------------------------------------------------------
# Maximin: optima known from geometry, and a search over a grid
# ---------------------------------------------------------------------------


def test_one_run_beside_a_factorial_is_the_center():
    for names in ("AB", "ABC"):
        new, result = added(factorial(names), 1)
        assert new == pytest.approx(np.zeros((1, len(names))), abs=1e-12)
        assert result["min_distance"] == pytest.approx(np.sqrt(len(names)))


def test_five_runs_beside_the_four_corners_give_the_three_by_three_grid():
    """Nine points in a square are farthest apart on the 3 by 3 grid, where the smallest distance is 1."""
    new, result = added(factorial("AB"), 5)
    assert result["min_distance"] == pytest.approx(1.0)
    expected = {(0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)}
    assert {tuple(row) for row in new.round(9) + 0.0} == expected


def test_six_runs_beside_the_corners_of_a_cube_are_the_centers_of_its_faces():
    """A face center is sqrt(2) from the four corners of its face and from each of the four faces beside it."""
    new, result = added(factorial("ABC"), 6)
    assert result["min_distance"] == pytest.approx(np.sqrt(2))
    faces = {tuple(sign * row) for row in np.eye(3) for sign in (-1.0, 1.0)}
    assert {tuple(row) for row in new.round(9) + 0.0} == faces


def test_runs_between_the_two_ends_of_one_factor_are_evenly_spaced():
    design = pd.DataFrame({"A": [-1.0, 1.0]})
    one, _ = added(design, 1)
    assert one.ravel() == pytest.approx([0.0], abs=1e-12)
    three, result = added(design, 3)
    assert sorted(three.ravel()) == pytest.approx([-0.5, 0.0, 0.5], abs=2e-3)
    assert result["min_distance"] == pytest.approx(0.5, abs=2e-3)


BOX = DesignRegion([Factor(name=name, low=-1, high=1) for name in "AB"])
BOX3 = DesignRegion([Factor(name=name, low=-1, high=1) for name in "ABC"])
SCATTERED = pd.DataFrame([[0.25, 0.79], [0.55, -0.55], [-0.4, 0.75], [-0.99, 0.64], [0.59, -0.06]], columns=["A", "B"])


def test_one_new_run_is_the_point_of_the_region_farthest_from_the_existing_runs():
    fine = np.array(list(itertools.product(np.linspace(-1, 1, 201), repeat=2)))
    farthest = cdist(fine, SCATTERED.to_numpy()).min(axis=1).max()
    _, result = added(SCATTERED, 1)
    assert farthest == pytest.approx(1.614001, abs=1e-6)
    assert result["min_distance"] == pytest.approx(farthest, abs=0.01)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_two_new_runs_do_as_well_as_the_best_pair_of_a_grid(seed):
    """Every pair of the 441 points of a 21 by 21 grid is tried; the best pair's smallest distance is 0.95."""
    existing = SCATTERED.to_numpy()
    grid = np.array(list(itertools.product(np.linspace(-1, 1, 21), repeat=2)))
    to_existing = cdist(grid, existing).min(axis=1)
    smallest = np.minimum(np.minimum(to_existing[:, None], to_existing[None, :]), cdist(grid, grid))
    np.fill_diagonal(smallest, 0.0)
    assert smallest.max() == pytest.approx(0.95)
    _, result = added(SCATTERED, 2, random_state=seed)
    assert result["min_distance"] >= smallest.max()


def test_the_new_runs_keep_away_from_the_existing_ones():
    """Without the existing runs in the criterion, a new run could sit on one of them."""
    design = factorial("ABC")
    new, result = added(design, 6)
    assert cdist(new, design.to_numpy()).min() >= result["min_distance"] - 1e-12
    alone, _ = space_filling_runs(BOX3, np.array([[9.0, 9.0, 9.0]]), 6, random_state=42)  # the existing run far off
    assert cdist(alone, design.to_numpy()).min() < 0.5


# ---------------------------------------------------------------------------
# MaxPro: an independent search, and the projections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("names", "n", "optimum"),
    [("AB", 3, 1.930784), pytest.param("ABC", 4, 2.138861, marks=pytest.mark.slow)],
)
def test_maxpro_does_as_well_as_an_independent_search(names, n, optimum):
    """The best of 40 bounded searches of the criterion as the definition gives it, each from random runs."""
    fixed, k = factorial(names).to_numpy(), len(names)
    rng = np.random.default_rng(0)

    def log_criterion(flat: np.ndarray) -> float:
        """Return the log of the criterion, with a squared difference of 0 taken as 1e-12 to keep it finite."""
        runs = np.vstack([fixed, flat.reshape(n, k)])
        pairs = [(i, j) for i, j in itertools.combinations(range(len(runs)), 2) if j >= len(fixed)]
        terms = [1.0 / np.prod(np.maximum((runs[i] - runs[j]) ** 2, 1e-12)) for i, j in pairs]
        return float(np.log(np.mean(terms)) / k)

    searches = [
        minimize(log_criterion, rng.uniform(-1, 1, n * k), method="L-BFGS-B", bounds=[(-1, 1)] * (n * k))
        for _ in range(40)
    ]
    best = float(np.exp(min(search.fun for search in searches)))
    assert best == pytest.approx(optimum, abs=1e-5)
    _, result = added(factorial(names), n, method="maxpro")
    assert result["maxpro_criterion"] <= best * (1 + 1e-6)


def test_maxpro_runs_use_levels_no_other_run_uses():
    """Maximin's runs beside a factorial sit at -1, 0 and 1; projected onto one factor, most of them coincide."""
    design = factorial("ABC")
    new, result = added(design, 6, method="maxpro")
    runs = np.vstack([design.to_numpy(), new])
    for column in runs.T:
        gaps = np.abs(column[8:, None] - column[None, :])
        gaps[np.arange(6), 8 + np.arange(6)] = np.inf  # a run against itself
        assert gaps.min() > 0.05
    spread, _ = added(design, 6, method="maximin")
    assert maxpro_criterion(np.vstack([design.to_numpy(), spread]), 8) > 10 * result["maxpro_criterion"]


# ---------------------------------------------------------------------------
# A constrained region, and blends
# ---------------------------------------------------------------------------

REACTOR = DesignRegion([Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)], ["3*T + 5*D <= 600"])


@pytest.mark.parametrize("method", ["maximin", "maxpro"])
def test_the_new_runs_keep_to_the_region(method):
    design = pd.DataFrame({"T": [-1.0, -1.0, 1.0, 0.0], "D": [-1.0, 1.0, -1.0, -1.0]})
    new, result = added(design, 6, method=method, region=REACTOR)
    actual_t, actual_d = 125 + 25 * new[:, 0], 40 + 20 * new[:, 1]
    assert (3 * actual_t + 5 * actual_d <= 600 + 1e-6).all()
    assert np.abs(new).max() <= 1 + 1e-12
    assert result["existing_runs_outside_region"] == []
    assert "The new runs keep to the region's limits: 3*T + 5*D <= 600." in result["explanation"]
    assert result["min_distance"] == pytest.approx(distance_from_the_definition(new, design.to_numpy()), abs=1e-12)


def test_an_existing_run_outside_the_region_stays_and_is_kept_away_from():
    design = pd.DataFrame({"T": [-1.0, 1.0, 1.0], "D": [-1.0, -1.0, 1.0]})  # the last breaks the limit
    with pytest.warns(UserWarning, match="lie outside the region"):
        new, result = added(design, 4, region=REACTOR)
    assert result["existing_runs_outside_region"] == [2]
    assert cdist(new, design.to_numpy()[[2]]).min() >= result["min_distance"] - 1e-12


def test_existing_runs_beyond_the_box_stay_and_the_new_ones_lie_inside():
    star = pd.DataFrame([[-1.414, 0.0], [1.414, 0.0], [0.0, -1.414], [0.0, 1.414]], columns=["A", "B"])
    design = pd.concat([factorial("AB"), star], ignore_index=True)
    new, result = added(design, 3)
    assert np.abs(new).max() <= 1 + 1e-12
    assert pd.DataFrame(result["augmented_design"]).iloc[:8].to_numpy() == pytest.approx(design.to_numpy())


def test_blends_beside_a_simplex_lattice_are_its_centroid_and_axial_check_blends():
    """Those four blends are sqrt(1/6) from their nearest run; the search chooses among sampled blends."""
    lattice = pd.DataFrame(np.vstack([np.eye(3), (1 - np.eye(3)) / 2]), columns=list("XYZ"))
    new, result = added(lattice, 4)
    assert new.sum(axis=1) == pytest.approx(1.0)
    assert new.min() >= 0
    assert result["min_distance"] >= 0.97 * np.sqrt(1 / 6)
    assert result["min_distance"] <= np.sqrt(1 / 6) + 1e-9
    centroid_and_axial = np.vstack([np.full(3, 1 / 3), 1 / 6 + np.eye(3) / 2])
    assert cdist(centroid_and_axial, new).min(axis=1).max() < 0.03
    assert "in proportions" in result["explanation"]


@pytest.mark.parametrize("method", ["maximin", "maxpro"])
def test_blends_with_lower_bounds_stay_in_the_simplex_they_span(method):
    low = np.array([0.2, 0.1, 0.1])
    lattice = pd.DataFrame(low + 0.6 * np.vstack([np.eye(3), (1 - np.eye(3)) / 2]), columns=list("XYZ"))
    new, result = added(lattice, 5, method=method)
    assert new.sum(axis=1) == pytest.approx(1.0)
    assert (new >= low - 1e-9).all()
    assert result["min_distance"] == pytest.approx(distance_from_the_definition(new, lattice.to_numpy()), abs=1e-12)


def test_blends_that_do_not_span_a_simplex_are_refused():
    blends = pd.DataFrame([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.3, 0.3, 0.4]], columns=list("XYZ"))
    with pytest.raises(ValueError, match="do not reach every vertex of the simplex they span"):
        added(blends, 2)


# ---------------------------------------------------------------------------
# Beside the other arguments
# ---------------------------------------------------------------------------


def test_the_new_runs_can_be_a_block_of_their_own():
    _, result = added(factorial("AB"), 3, new_runs_block=True)
    blocks = pd.DataFrame(result["augmented_design"])["Block"].tolist()
    assert blocks == [1, 1, 1, 1, 2, 2, 2]


@pytest.mark.parametrize("method", ["maximin", "maxpro"])
def test_the_same_seed_gives_the_same_runs(method):
    first, _ = added(factorial("ABC"), 4, method=method, random_state=3)
    second, _ = added(factorial("ABC"), 4, method=method, random_state=3)
    default_a, _ = added(factorial("ABC"), 4, method=method)
    default_b, _ = added(factorial("ABC"), 4, method=method)
    assert np.array_equal(first, second)
    assert np.array_equal(default_a, default_b)


def test_the_tool_adds_space_filling_runs():
    spec = AugmentDesignInput(
        existing_design=factorial("AB").to_dict(orient="records"),
        augmentation_type="add_runs_space_filling",
        n_additional_runs=3,
        method="maxpro",
    )
    result = augment_design_tool(spec)
    assert result["n_runs_after"] == 7
    assert result["method"] == "maxpro"
    assert result["maxpro_criterion"] == pytest.approx(1.930784, abs=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_additional_runs": None}, "n_additional_runs is required for add_runs_space_filling"),
        ({"method": "sobol"}, "placed by 'maximin' or 'maxpro'; got 'sobol'"),
        ({"augmentation_type": "add_runs_optimal", "method": "maximin"}, "method is for 'add_runs_space_filling' only"),
        ({"augmentation_type": "replicate", "method": "maxpro"}, "method is for 'add_runs_space_filling' only"),
    ],
)
def test_requests_that_cannot_be_met_are_refused(kwargs, message):
    asked = {"augmentation_type": "add_runs_space_filling", "n_additional_runs": 3} | kwargs
    with pytest.raises(ValueError, match=message):
        augment_design(factorial("AB"), **asked)


def test_a_categorical_factor_is_refused():
    design = factorial("AB").assign(K=["x", "y", "x", "y"])
    with pytest.raises(ValueError, match="needs numeric factors"):
        augment_design(design, "add_runs_space_filling", n_additional_runs=2)


@pytest.mark.parametrize(
    ("existing", "n_runs", "message"),
    [
        (np.empty((0, 2)), 2, "one row or more of the region's 2 factor"),
        (np.zeros((3, 3)), 2, r"got an array of shape \(3, 3\)"),
        (np.zeros(2), 2, r"got an array of shape \(2,\)"),
        (np.zeros((1, 2)), 0, "whole number, 1 or more; got 0"),
        (np.zeros((1, 2)), 2.5, "whole number, 1 or more; got 2.5"),
        (np.zeros((1, 2)), True, "whole number, 1 or more; got True"),
    ],
)
def test_space_filling_runs_refuses_what_it_cannot_place(existing, n_runs, message):
    with pytest.raises(ValueError, match=message):
        space_filling_runs(BOX, existing, n_runs)


def test_space_filling_runs_refuses_a_categorical_factor():
    region = DesignRegion([Factor(name="A", low=-1, high=1), Factor(name="K", type="categorical", levels=["x", "y"])])
    with pytest.raises(ValueError, match="a categorical level has no distance"):
        space_filling_runs(region, np.zeros((1, 2)), 2)


def test_smallest_distance_counts_only_the_pairs_with_a_new_run():
    fixed = np.array([[0.0, 0.0], [0.0, 0.1]])  # 0.1 apart, which no new run changes
    new = np.array([[1.0, 0.0], [1.0, 1.0]])
    assert smallest_distance(new, fixed) == pytest.approx(1.0)
    assert smallest_distance(new, fixed[:0]) == pytest.approx(pdist(new).min())
    assert smallest_distance(new[:1], fixed[:0]) == np.inf
