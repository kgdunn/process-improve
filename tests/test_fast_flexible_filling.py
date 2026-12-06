"""Fast flexible filling: one run from each cluster of a sample of the region, by the MaxPro criterion.

The criterion with categorical factors is equation 9 of Joseph, Gul and Ba (2020), "Designing computer
experiments with multiple types of factors: the MaxPro approach", Journal of Quality Technology 52(4).
The tests rebuild the sample and its clusters from the same seed, so "one run per cluster" and "the best
set of runs" are checked against values computed here, not against the library's own.
"""

from __future__ import annotations

import collections
import itertools

import numpy as np
import pytest
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist

from process_improve.experiments import designs_space_filling, generate_design
from process_improve.experiments._tools.generate_design import GenerateDesignInput, generate_design_tool
from process_improve.experiments.designs_space_filling import maxpro_criterion, space_filling_design
from process_improve.experiments.factor import Constraint, Factor
from process_improve.experiments.region import DesignRegion

METHOD = "fast_flexible_filling"
SLOW = pytest.mark.slow
T = Factor(name="T", low=100, high=200)
P = Factor(name="P", low=1, high=5)
CATALYST = Factor(name="catalyst", type="categorical", levels=["A", "B", "C"])
SOLVENT = Factor(name="solvent", type="categorical", levels=["X", "Y"])
REACTOR = [T, P, CATALYST]
CODES = {"A": -1.0, "B": 0.0, "C": 1.0}


def box(k: int) -> list[Factor]:
    """``k`` continuous factors on ``[-1, 1]``."""
    return [Factor(name=f"x{i}", low=-1, high=1) for i in range(k)]


def criterion_from_the_definition(points: np.ndarray, n_levels: list[int]) -> float:
    """Equation 9 of Joseph, Gul and Ba (2020), pair by pair: 0 levels marks a continuous factor."""
    n, k = points.shape
    total = 0.0
    for i, j in itertools.combinations(range(n), 2):
        product = 1.0
        for column, levels in enumerate(n_levels):
            if levels:
                product *= ((points[i, column] != points[j, column]) + 1 / levels) ** 2
            else:
                product *= (points[i, column] - points[j, column]) ** 2
        total += 1 / product
    return float((total / (n * (n - 1) / 2)) ** (1 / k))


def sample_and_clusters(factors: list[Factor], n: int, seed: int, size: int = 2000) -> tuple[np.ndarray, list]:
    """Return the sample the library draws for this seed (levels as codes) and its ``n`` Ward clusters."""
    frame = DesignRegion(factors).sample_frame(size, np.random.default_rng(seed))
    columns = [frame[f.name].map(CODES) if f.type == "categorical" else frame[f.name] for f in factors]
    pool = np.column_stack(columns).astype(float)
    continuous = [f.type != "categorical" for f in factors]
    cluster = cut_tree(linkage(pool[:, continuous], "ward"), n_clusters=n).ravel()
    return pool, [np.flatnonzero(cluster == c) for c in range(n)]


# ---------------------------------------------------------------------------
# The criterion with categorical factors
# ---------------------------------------------------------------------------


def test_two_runs_at_different_levels_give_the_value_worked_by_hand():
    """One continuous factor a distance 1 apart, one two-level factor: 1 / (1 * 1.5^2), to the power 1/2."""
    points = np.array([[0.0, -1.0], [1.0, 1.0]])
    assert maxpro_criterion(points, n_levels=[0, 2]) == pytest.approx(2 / 3)


def test_two_runs_at_one_level_count_as_the_levels_plus_one_squared():
    """Sharing a level puts ``(1/L)^2`` in the product, not ``(1 + 1/L)^2``: ``(L + 1)^2`` times the term."""
    apart = np.array([[0.0, -1.0], [1.0, 1.0]])
    together = np.array([[0.0, 1.0], [1.0, 1.0]])
    for levels in (2, 3, 5):
        ratio = maxpro_criterion(together, n_levels=[0, levels]) / maxpro_criterion(apart, n_levels=[0, levels])
        assert ratio**2 == pytest.approx((levels + 1) ** 2)


@pytest.mark.parametrize("n_levels", [[0, 0, 3], [0, 3, 2], [2, 0, 0, 4]])
def test_the_criterion_is_the_papers_equation(n_levels):
    rng = np.random.default_rng(5)
    columns = [rng.integers(levels, size=9) if levels else rng.uniform(-1, 1, 9) for levels in n_levels]
    points = np.column_stack(columns).astype(float)
    assert maxpro_criterion(points, n_levels=n_levels) == pytest.approx(
        criterion_from_the_definition(points, n_levels), rel=1e-12
    )


def test_no_categorical_factor_gives_the_criterion_for_continuous_factors():
    points = np.random.default_rng(2).uniform(-1, 1, (8, 3))
    assert maxpro_criterion(points, n_levels=[0, 0, 0]) == maxpro_criterion(points)


def test_the_papers_unit_scale_changes_the_criterion_by_a_constant():
    """The paper has continuous factors on [0, 1]; coded [-1, 1] divides by 4 for each, to the power 1/k."""
    rng = np.random.default_rng(3)
    coded = np.column_stack([rng.uniform(-1, 1, (7, 2)), rng.integers(3, size=7)])
    unit = coded.copy()
    unit[:, :2] = (coded[:, :2] + 1) / 2
    ratio = maxpro_criterion(coded, n_levels=[0, 0, 3]) / maxpro_criterion(unit, n_levels=[0, 0, 3])
    assert ratio == pytest.approx(4 ** (-2 / 3))


# ---------------------------------------------------------------------------
# One run from each cluster, and the best set of them
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("factors", "n"), [(box(2), 10), (REACTOR, 12), (box(4), 25)])
def test_each_run_is_a_sample_point_from_a_cluster_of_its_own(factors, n):
    points, _ = space_filling_design(factors, n, METHOD, random_state=4)
    pool, members = sample_and_clusters(factors, n, seed=4)
    rows = [int(np.flatnonzero(np.abs(pool - point).sum(axis=1) < 1e-12)[0]) for point in points]
    owner = {row: c for c, own in enumerate(members) for row in own}
    assert sorted(owner[row] for row in rows) == list(range(n))


def test_the_runs_do_better_than_the_points_nearest_the_cluster_means():
    """The means' neighbours fill the space but share levels in a projection; the exchange is what separates them."""
    factors, n = box(3), 20
    points, meta = space_filling_design(factors, n, METHOD, random_state=1)
    pool, members = sample_and_clusters(factors, n, seed=1)
    nearest = [own[np.argmin(((pool[own] - pool[own].mean(axis=0)) ** 2).sum(axis=1))] for own in members]
    assert meta["maxpro_criterion"] == pytest.approx(maxpro_criterion(points))
    assert meta["maxpro_criterion"] < 0.2 * maxpro_criterion(pool[nearest])


@pytest.mark.parametrize(("n_seeds", "reached"), [(8, 8), pytest.param(20, 19, marks=SLOW)])
def test_a_small_sample_gives_the_best_set_of_all(monkeypatch, n_seeds, reached):
    """With 24 sample points in 4 clusters every set of one point per cluster can be listed: 19 of 20 seeds reach it."""
    monkeypatch.setattr(designs_space_filling, "_FFF_SAMPLE", (24, 24))
    ratios = []
    for seed in range(n_seeds):
        points, _ = space_filling_design(REACTOR, 4, METHOD, random_state=seed)
        pool, members = sample_and_clusters(REACTOR, 4, seed, size=24)
        best = min(maxpro_criterion(pool[list(rows)], n_levels=[0, 0, 3]) for rows in itertools.product(*members))
        ratios.append(maxpro_criterion(points, n_levels=[0, 0, 3]) / best)
    assert min(ratios) == pytest.approx(1.0)
    assert sum(ratio < 1 + 1e-9 for ratio in ratios) >= reached
    assert max(ratios) < 1.2


@pytest.mark.parametrize(("k", "n"), [(2, 10), (3, 20), pytest.param(5, 50, marks=SLOW)])
def test_the_runs_are_further_apart_in_projection_than_a_latin_hypercubes_or_a_sequences(k, n):
    """Lower on the MaxPro criterion than a maximin Latin hypercube, a Sobol' sequence and a random Latin hypercube."""
    for seed in (0, 1):
        ours = maxpro_criterion(space_filling_design(box(k), n, METHOD, random_state=seed)[0])
        for other in ("maximin_lhs", "sobol", "latin_hypercube"):
            assert ours < maxpro_criterion(space_filling_design(box(k), n, other, random_state=seed)[0]), other


def test_no_two_runs_share_a_setting_of_a_continuous_factor():
    points, _ = space_filling_design(box(4), 40, METHOD, random_state=0)
    assert all(len(np.unique(points[:, j])) == 40 for j in range(4))


# ---------------------------------------------------------------------------
# Categorical factors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "slack", "n_seeds"), [(12, 1, 3), pytest.param(12, 1, 8, marks=SLOW), pytest.param(30, 2, 8, marks=SLOW)]
)
def test_the_levels_are_used_nearly_equally_often(n, slack, n_seeds):
    """Nothing forces equal counts: the criterion favours them, and the search gets within 1 or 2 runs."""
    for seed in range(n_seeds):
        points, _ = space_filling_design(REACTOR, n, METHOD, random_state=seed)
        counts = collections.Counter(points[:, 2])
        assert set(counts) == {-1.0, 0.0, 1.0}
        assert max(abs(count - n / 3) for count in counts.values()) <= slack


def test_the_runs_at_one_level_are_spread_over_the_other_factors():
    """Each level's runs cover both halves of each continuous factor."""
    points, _ = space_filling_design(REACTOR, 30, METHOD, random_state=0)
    for code in (-1.0, 0.0, 1.0):
        own = points[points[:, 2] == code, :2]
        assert (own.min(axis=0) < -0.5).all()
        assert (own.max(axis=0) > 0.5).all()


def test_a_design_with_a_categorical_factor_holds_its_levels():
    result = generate_design(REACTOR, design_type=METHOD, budget=12, random_state=1)
    design = result.design_actual
    assert len(design) == 12
    assert set(design["catalyst"]) == {"A", "B", "C"}
    assert design["T"].between(100, 200).all()
    assert design["P"].between(1, 5).all()
    assert result.metadata["method"] == METHOD


def test_a_rule_on_the_levels_is_followed():
    rule = Constraint(expression="not (catalyst == 'B' and T > 150)")
    result = generate_design(REACTOR, design_type=METHOD, budget=20, constraints=[rule], random_state=2)
    design = result.design_actual
    assert (design.loc[design["catalyst"] == "B", "T"] <= 150).all()
    assert (design.loc[design["catalyst"] != "B", "T"] > 150).any()
    assert result.metadata["constraints_enforced"] is True


def test_a_forbidden_combination_of_two_factors_is_never_run():
    rule = Constraint(expression="not (catalyst == 'C' and solvent == 'Y')")
    factors = [T, CATALYST, SOLVENT]
    design = generate_design(factors, design_type=METHOD, budget=24, constraints=[rule], random_state=0).design_actual
    combinations = set(zip(design["catalyst"], design["solvent"], strict=True))
    assert ("C", "Y") not in combinations
    assert len(combinations) == 5


def test_the_distances_are_over_the_continuous_factors():
    points, meta = space_filling_design(REACTOR, 12, METHOD, random_state=1)
    assert meta["min_distance"] == pytest.approx(pdist(points[:, :2]).min())
    assert "centered_l2_discrepancy" not in meta
    assert meta["maxpro_criterion"] == pytest.approx(criterion_from_the_definition(points, [0, 0, 3]))


def test_the_default_is_ten_runs_for_each_factor():
    assert len(space_filling_design(REACTOR, None, METHOD, random_state=0)[0]) == 30


# ---------------------------------------------------------------------------
# Other regions, seeds, the tool
# ---------------------------------------------------------------------------


def test_a_constrained_region_holds_every_run():
    factors = [Factor(name="A", low=0, high=10), Factor(name="B", low=0, high=10)]
    limits = [Constraint(expression="A + B <= 12"), Constraint(expression="A * B >= 4")]
    design = generate_design(factors, design_type=METHOD, budget=15, constraints=limits, random_state=0).design_actual
    assert (design["A"] + design["B"] <= 12 + 1e-9).all()
    assert (design["A"] * design["B"] >= 4 - 1e-9).all()


def test_blends_sum_to_one_inside_their_limits():
    blend = [Factor(name=name, type="mixture", low=0.1, high=0.7) for name in "XYZ"]
    points, meta = space_filling_design(blend, 10, METHOD, random_state=0)
    assert points.sum(axis=1) == pytest.approx(np.ones(10))
    assert points.min() >= 0.1 - 1e-9
    assert points.max() <= 0.7 + 1e-9
    assert "centered_l2_discrepancy" not in meta


def test_the_plain_box_reports_its_discrepancy():
    assert "centered_l2_discrepancy" in space_filling_design(box(2), 10, METHOD, random_state=0)[1]


def test_one_seed_gives_one_design_and_another_seed_another():
    first, _ = space_filling_design(REACTOR, 12, METHOD, random_state=7)
    again, _ = space_filling_design(REACTOR, 12, METHOD, random_state=7)
    other, _ = space_filling_design(REACTOR, 12, METHOD, random_state=8)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_many_runs_use_one_random_set_and_still_come_from_separate_clusters():
    """At 250 runs the sample has 5000 points, 20 to a cluster, and the search has the fewest sets."""
    points, meta = space_filling_design(box(2), 250, METHOD, random_state=0)
    assert len(np.unique(points, axis=0)) == 250
    assert meta["min_distance"] > 0


def test_the_tool_makes_the_design():
    spec = GenerateDesignInput(
        factors=[
            {"name": "T", "type": "continuous", "low": 100, "high": 200},
            {"name": "catalyst", "type": "categorical", "levels": ["A", "B"]},
        ],
        design_type=METHOD,
        budget=8,
        random_state=1,
    )
    out = generate_design_tool(spec)
    assert out["n_runs"] == 8
    assert {run["catalyst"] for run in out["design_actual"]} == {"A", "B"}


# ---------------------------------------------------------------------------
# What is refused
# ---------------------------------------------------------------------------


def test_categorical_factors_alone_are_refused():
    with pytest.raises(ValueError, match=r"all 2 factor\(s\) here are categorical"):
        space_filling_design([CATALYST, SOLVENT], 6, METHOD)


def test_more_than_a_thousand_runs_are_refused():
    with pytest.raises(ValueError, match="places 1000 runs at most"):
        space_filling_design(box(2), 1001, METHOD)


@pytest.mark.parametrize("method", ["maximin", "maxpro", "sobol", "latin_hypercube"])
def test_the_other_methods_still_refuse_a_categorical_factor_and_name_this_one(method):
    with pytest.raises(ValueError, match="'fast_flexible_filling' places categorical factors"):
        space_filling_design(REACTOR, 12, method)


def test_components_beside_other_factors_are_refused():
    blend = [Factor(name=name, type="mixture", low=0.0, high=1.0) for name in "XYZ"]
    with pytest.raises(ValueError, match="fill a box or a simplex, not both"):
        space_filling_design([*blend, CATALYST], 12, METHOD)


def test_one_run_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        space_filling_design(REACTOR, 1, METHOD)
