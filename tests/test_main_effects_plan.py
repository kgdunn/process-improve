# (c) Kevin Dunn, 2010-2026. MIT License.

"""Main-effects plans for factors of several level counts.

The chi-square measure is checked against scipy's. The search's criterion is checked against
its definition, pair of runs by pair of runs, and against the chi-square it stands for. The
designs are checked three ways: an orthogonal array is found where one is known to exist (and
its balance is counted in the test); where the number of runs rules one out, the design reaches
a lower bound worked out in the test; and where no array exists for another reason, the test
proves that by listing every candidate column.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import chi2_contingency

from process_improve.experiments import _mixed_arrays, evaluate_design, generate_design
from process_improve.experiments import designs_main_effects as module
from process_improve.experiments._finite_fields import _field_tables
from process_improve.experiments._tools.generate_design import GenerateDesignInput, generate_design_tool
from process_improve.experiments.designs_main_effects import (
    _agreement,
    _interchanged,
    _j2_excess,
    _least_cost,
    _least_sum,
    least_chi_square,
    least_runs,
    main_effects_plan,
    pairwise_chi_square,
)
from process_improve.experiments.factor import Factor

TYPE = "main_effects_plan"


def factors_of(n_levels: list[int]) -> list[Factor]:
    """Return one categorical factor for each level count."""
    return [
        Factor(name=f"F{i + 1}", type="categorical", levels=[f"L{level}" for level in range(count)])
        for i, count in enumerate(n_levels)
    ]


def levels_of(coded: np.ndarray) -> np.ndarray:
    """Return each column's levels as whole numbers from 0."""
    return np.column_stack([np.unique(column, return_inverse=True)[1] for column in coded.T])


def is_orthogonal(coded: np.ndarray) -> bool:
    """Whether every two columns show every combination of their levels, each equally often."""
    levels = levels_of(coded)
    for a, b in itertools.combinations(range(levels.shape[1]), 2):
        _, counts = np.unique(levels[:, [a, b]], axis=0, return_counts=True)
        if len(counts) != (levels[:, a].max() + 1) * (levels[:, b].max() + 1) or len(set(counts)) != 1:
            return False
    return True


def weighted_agreement(levels: np.ndarray) -> np.ndarray:
    """Return delta from its definition, for each two runs (a run and itself too).

    It is the sum, over the factors they agree on, of ``n`` over the number of runs at their level: the level
    count, for a balanced column.
    """
    n = len(levels)
    delta = np.zeros((n, n))
    for i, j in itertools.product(range(n), repeat=2):
        delta[i, j] = sum(n / np.sum(column == column[i]) for column in levels.T if column[i] == column[j])
    return delta


def random_balanced(n: int, n_levels: list[int], rng: np.random.Generator) -> np.ndarray:
    """Return ``n`` runs in which each column uses its levels as equally often as it can, in random order."""
    return np.column_stack([rng.permutation(np.sort(np.arange(n) % count)) for count in n_levels])


def least_chi_square_of_a_pair(n: int, s: int, t: int) -> float:
    """Return the least chi-square two columns of ``s`` and ``t`` levels can have in ``n`` runs.

    The statistic is a convex function of the ``s t`` counts, which add up to ``n``, so it is least
    when the counts are as equal as whole numbers can be: 0 when ``n`` is a multiple of ``s t``.
    """
    low, extra = divmod(n, s * t)
    expected = n / (s * t)
    return (extra * (low + 1 - expected) ** 2 + (s * t - extra) * (low - expected) ** 2) / expected


# ---------------------------------------------------------------------------
# The measure
# ---------------------------------------------------------------------------


def test_the_chi_square_is_scipys():
    rng = np.random.default_rng(0)
    design = np.column_stack([rng.integers(0, count, 40) for count in (2, 3, 4, 5)])
    ours = pairwise_chi_square(design)
    for a, b in itertools.combinations(range(4), 2):
        table = np.zeros((design[:, a].max() + 1, design[:, b].max() + 1))
        np.add.at(table, (design[:, a], design[:, b]), 1)
        assert ours[a, b] == pytest.approx(chi2_contingency(table, correction=False)[0], rel=1e-12)
    assert np.array_equal(ours, ours.T)
    assert not ours.diagonal().any()


def test_the_chi_square_by_hand():
    """Two two-level columns in 12 runs that agree in 8: counts 4, 2, 2, 4 against 3 expected in each cell."""
    first = np.repeat([0, 1], 6)
    second = np.array([0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1])
    assert pairwise_chi_square(np.column_stack([first, second]))[0, 1] == pytest.approx(4 / 3)


def test_the_chi_square_is_zero_for_a_full_factorial_and_takes_labels():
    design = np.array(list(itertools.product("abc", ["low", "high"], "xy")))
    assert not pairwise_chi_square(design).any()


def test_the_chi_square_is_zero_when_unequal_counts_are_in_proportion():
    """Orthogonal without balance: 2 of each ``b`` level at one ``a`` level, 4 of each at the other."""
    design = np.array([(a, b) for a, copies in ((0, 1), (1, 2)) for b in (0, 0, 1, 1) for _ in range(copies)])
    assert pairwise_chi_square(design)[0, 1] == 0


@pytest.mark.parametrize("design", [np.arange(4), np.empty((0, 3)), np.zeros((2, 2, 2))])
def test_the_chi_square_takes_a_table_of_runs(design):
    with pytest.raises(ValueError, match="two-dimensional"):
        pairwise_chi_square(design)


# ---------------------------------------------------------------------------
# The search's criterion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "n_levels"),
    [
        (12, [3, 2, 2, 2]),
        (12, [4, 3, 2, 2]),
        (24, [6, 4, 3, 2, 2]),
        (18, [3, 3, 3, 2]),
        (10, [4, 3, 2]),
        (7, [3, 2, 2]),
    ],
)
def test_j2_above_its_bound_is_the_runs_times_the_chi_square(n, n_levels):
    """The identity the search rests on, for random columns, with delta from its definition.

    The last two sizes are no multiple of some level counts, so those columns use their levels unequally.
    """
    rng = np.random.default_rng(n)
    for _ in range(5):
        levels = random_balanced(n, n_levels, rng)
        excess = _j2_excess(weighted_agreement(levels), n_levels)
        assert excess == pytest.approx(n * np.triu(pairwise_chi_square(levels)).sum(), rel=1e-12)


def test_j2_is_at_its_bound_for_an_orthogonal_array():
    full = np.array(list(itertools.product(range(4), range(3), range(2))))
    assert _j2_excess(weighted_agreement(full), [4, 3, 2]) == 0


def cost_of(delta: np.ndarray, column: np.ndarray) -> float:
    """Return the cost of a column from its definition.

    It is the sum, over the pairs of runs at one of its levels (a run and itself too), of the weight of that
    level times the pair's agreement on the other columns.
    """
    weight = len(column) / np.bincount(column)[column]
    return float((delta * (column[:, None] == column[None, :]) * weight[:, None]).sum())


@pytest.mark.parametrize(
    ("n", "n_levels"), [(12, [4, 3, 2, 2]), (18, [6, 3, 2]), (24, [6, 4, 3, 2]), (30, [5, 3, 2, 2])]
)
def test_a_columns_cost_is_its_least_plus_its_chi_squares(n, n_levels):
    """The cost from its definition, for random balanced columns, against the chi-squares with the others."""
    rng = np.random.default_rng(n)
    levels = random_balanced(n, n_levels, rng)
    chi_square = pairwise_chi_square(levels)
    for j, count in enumerate(n_levels):
        cost = cost_of(weighted_agreement(np.delete(levels, j, axis=1)), levels[:, j])
        least = sum(least_chi_square_of_a_pair(n, count, other) for k, other in enumerate(n_levels) if k != j)
        above = n * (chi_square[j].sum() - least)
        assert cost - _least_cost(n, n_levels, j) == pytest.approx(above, abs=1e-6)
        assert above >= -1e-9


@pytest.mark.parametrize("n", [6, 8, 10, 12, 18, 20, 24, 30, 36, 60])
def test_the_least_chi_square_is_that_of_counts_as_equal_as_can_be(n):
    n_levels = [count for count in (2, 2, 3, 4, 5, 6) if n % count == 0]
    by_pairs = sum(least_chi_square_of_a_pair(n, s, t) for s, t in itertools.combinations(n_levels, 2))
    assert least_chi_square(n, n_levels) == pytest.approx(by_pairs, abs=1e-12)


@pytest.mark.parametrize("sizes", [[1], [4], [3, 3], [2, 5], [1, 2, 7], [6, 6, 6, 1], [5, 4, 3, 2, 1, 9, 7]])
def test_the_least_sum_is_that_of_adding_one_unit_at_a_time(sizes):
    """The units are added where each adds least, from none: the sum the library finds from its start near the end."""
    for at in [*range(40), 97, 1000, 4321]:
        counts = [0] * len(sizes)
        for _ in range(at):
            v = min(range(len(sizes)), key=lambda v: Fraction(2 * counts[v] + 1, sizes[v]))
            counts[v] += 1
        assert _least_sum(at, np.array(sizes)) == sum(Fraction(x * x, s) for x, s in zip(counts, sizes, strict=True))


def test_the_least_chi_square_of_a_million_runs_is_found_at_once():
    """Two columns of 2 and 3 levels in a million runs: the value found when the units were added one at a time."""
    assert least_chi_square(10**6, [2, 3]) == pytest.approx(6.000006000006e-06, rel=1e-12)


def test_no_two_columns_of_six_runs_go_under_the_least_chi_square():
    """Every pair of a balanced 3-level and a balanced 2-level column, and of two 2-level columns, in 6 runs."""
    threes = set(itertools.permutations([0, 0, 1, 1, 2, 2]))
    twos = set(itertools.permutations([0, 0, 0, 1, 1, 1]))
    for first, second, n_levels in ((threes, twos, [3, 2]), (twos, twos, [2, 2])):
        found = min(pairwise_chi_square(np.column_stack([a, b]))[0, 1] for a in first for b in second)
        assert found == pytest.approx(least_chi_square(6, n_levels))
    assert least_chi_square(6, [3, 2]) == 0
    assert least_chi_square(6, [2, 2]) == pytest.approx(2 / 3)


def test_the_agreement_of_a_column():
    """Two runs at level 0 of four, two at each of levels 1 and 2 alone: weights 4/2 and 4/1, a run with itself too."""
    assert _agreement(np.array([0, 1, 0, 2]), 3).tolist() == [[2, 0, 2, 0], [0, 4, 0, 0], [2, 0, 2, 0], [0, 0, 0, 4]]


@pytest.mark.parametrize(
    ("n", "others", "count"),
    [(12, [3, 2, 2], 2), (12, [5, 2], 3), (10, [3, 4, 2], 3), (11, [2, 3], 4)],
    ids=["balanced", "balanced beside unequal", "10", "11"],
)
def test_an_interchange_lowers_the_cost_and_none_is_left(n, others, count):
    """The cost from its definition; no interchange of two runs lowers it at the end; J2 falls with it.

    In 10 and 11 runs the columns use their levels unequally, so the weights differ from level to level. A
    column that uses its levels equally takes a shorter sum, here beside a column that does not.
    """
    rng = np.random.default_rng(3)
    levels = random_balanced(n, others, rng)
    delta = weighted_agreement(levels)
    start = rng.permutation(np.sort(np.arange(n) % count))

    def excess(column: np.ndarray) -> float:
        return _j2_excess(weighted_agreement(np.column_stack([levels, column])), [*others, count])

    column, reported = _interchanged(delta, start, count)
    assert reported == pytest.approx(cost_of(delta, column))
    assert cost_of(delta, column) <= cost_of(delta, start)
    assert sorted(column) == sorted(start)
    # J2 moves with the cost: the excess, half of J2 less its bound, by the change in cost
    assert excess(start) - excess(column) == pytest.approx(cost_of(delta, start) - cost_of(delta, column))
    for a, b in itertools.combinations(range(n), 2):
        swapped = column.copy()
        swapped[[a, b]] = swapped[[b, a]]
        assert cost_of(delta, swapped) >= cost_of(delta, column) - 1e-9


# ---------------------------------------------------------------------------
# The number of runs
# ---------------------------------------------------------------------------


def columns_of(n: int, t: int) -> list[np.ndarray]:
    """Return every column of ``n`` runs with as many runs at each of ``t`` levels as ``np.arange(n) % t`` has."""
    counts = np.bincount(np.arange(n) % t)
    columns = [np.zeros(n, dtype=np.int64)]
    for level in range(1, t):
        grown = []
        for column in columns:
            for runs in itertools.combinations(np.flatnonzero(column == 0), counts[level]):
                placed = column.copy()
                placed[list(runs)] = level
                grown.append(placed)
        columns = grown
    return columns


@pytest.mark.parametrize(("n", "s", "t"), [(5, 3, 2), (7, 2, 2), (7, 3, 3), (10, 3, 2), (10, 4, 3), (11, 3, 2)])
def test_the_bound_is_the_least_chi_square_of_columns_that_use_their_levels_unequally(n, s, t):
    """Every arrangement of the second column beside the first: the least chi-square is the bound (#1594).

    Each column puts its runs at its levels as equally as it can, the first levels one run more.
    """
    first = np.sort(np.arange(n) % s)
    found = min(pairwise_chi_square(np.column_stack([first, b]))[0, 1] for b in columns_of(n, t))
    assert found == pytest.approx(least_chi_square(n, [s, t]), abs=1e-12)
    assert found > 0


@pytest.mark.parametrize(
    ("n_levels", "n_runs"), [([3, 2], 5), ([3, 2, 2], 7), ([4, 3, 2, 2], 10), ([6, 2, 2, 2], 15), ([3, 3, 3, 3], 10)]
)
def test_runs_that_are_no_multiple_of_the_level_counts_give_the_nearest_design_to_orthogonal(n_levels, n_runs):
    """Each factor uses its levels as equally often as the runs allow, and the design reaches the bound (#1594).

    Before, a number of runs that was no multiple of every level count was refused.
    """
    coded, metadata = main_effects_plan(factors_of(n_levels), n_runs, random_state=0)
    assert len(coded) == n_runs
    for column, count in zip(levels_of(coded).T, n_levels, strict=True):
        runs = np.bincount(column, minlength=count)
        assert runs.max() - runs.min() == (n_runs % count > 0)
    assert metadata["chi_square"] == pytest.approx(np.triu(pairwise_chi_square(coded)).sum())
    assert metadata["chi_square"] == pytest.approx(metadata["chi_square_lower_bound"], abs=1e-9)
    assert metadata["chi_square_lower_bound"] > 0


@pytest.mark.parametrize(
    ("n_levels", "runs"),
    [
        ([2], 2),
        ([2] * 7, 8),  # 8 parameters, and a multiple of 4
        ([2] * 8, 12),
        ([3] * 4, 9),
        ([3] * 5, 18),  # 11 parameters, and a multiple of 9
        ([3, 2], 6),
        ([5, 3, 2], 30),
        ([4, 6, *[2] * 11], 24),  # the multiple of 24 that holds the 20 parameters
        ([4, 6, *[2] * 15], 24),  # 24 parameters
        ([4, 6, *[2] * 16], 48),  # 25 parameters
    ],
)
def test_the_fewest_runs_that_can_be_orthogonal(n_levels, runs):
    assert least_runs(n_levels) == runs


def test_the_default_is_the_fewest_runs_that_can_be_orthogonal():
    coded, _ = main_effects_plan(factors_of([4, 3, 2, 2]), random_state=0)
    assert len(coded) == least_runs([4, 3, 2, 2]) == 24


# ---------------------------------------------------------------------------
# Orthogonal arrays that are known to exist
# ---------------------------------------------------------------------------

#: Runs and level counts for which the package stores no array. That one exists is shown by finding it.
KNOWN_ARRAYS = [
    (8, [4, 2, 2, 2, 2]),
    (12, [3, 2, 2, 2, 2]),
    (12, [6, 2, 2]),
    (16, [4, 4, 4, 2, 2, 2, 2, 2, 2]),
    (16, [4, *[2] * 12]),
    (20, [5, *[2] * 8]),
    (24, [4, 6, *[2] * 11]),
    (24, [12, *[2] * 12]),
    (24, [6, *[2] * 14]),
    (24, [4, 3, *[2] * 13]),
    (27, [9, *[3] * 9]),
]


@pytest.mark.parametrize(("n", "n_levels"), KNOWN_ARRAYS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_an_orthogonal_array_is_found_where_one_exists(n, n_levels, seed, monkeypatch):
    monkeypatch.setattr(module, "constructed_array", lambda *_: None)  # the search, not a construction
    coded, metadata = main_effects_plan(factors_of(n_levels), n, random_state=seed)
    assert coded.shape == (n, len(n_levels))
    assert is_orthogonal(coded)  # counted here, not read from the metadata
    assert metadata["orthogonal"] is True
    assert metadata["chi_square"] == 0
    assert metadata["pairs_not_orthogonal"] == []
    assert "orthogonal_array" not in metadata


@pytest.mark.slow
def test_the_issues_example_has_full_d_efficiency_where_the_d_optimal_design_does_not():
    """One 4-level, one 6-level and eleven 2-level factors in 24 runs (#1594)."""
    factors = factors_of([4, 6, *[2] * 11])
    ours = generate_design(factors, design_type=TYPE, budget=24, random_state=0)
    optimal = generate_design(factors, design_type="d_optimal", model_type="main_effects", budget=24, random_state=0)
    assert evaluate_design(ours, model="main_effects")["d_efficiency"] == pytest.approx(100.0)
    assert evaluate_design(optimal, model="main_effects")["d_efficiency"] < 99.0


# ---------------------------------------------------------------------------
# Where no orthogonal array can exist
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "n_levels", "least"),
    [
        (6, [3, 2, 2], 2 / 3),
        (6, [3, 2, 2, 2], 2.0),
        (10, [5, 2, 2, 2], 1.2),
        (12, [4, 3, 2, 2, 2], 4.0),
        (12, [4, 3, 2, 2, 2, 2], 16 / 3),
        (14, [7, 2, 2, 2], 6 / 7),
        (18, [6, 3, 2, 2], 38 / 9),
        (20, [5, 4, 2, 2, 2], 2.4),
        (30, [5, 3, 2, 2, 2], 0.4),
    ],
)
def test_the_design_reaches_the_least_chi_square_the_number_of_runs_allows(n, n_levels, least):
    """Each pair of columns has the least chi-square it could have alone, so no design has a smaller total."""
    bound = sum(least_chi_square_of_a_pair(n, s, t) for s, t in itertools.combinations(n_levels, 2))
    assert bound == pytest.approx(least)
    for seed in (0, 1):
        coded, metadata = main_effects_plan(factors_of(n_levels), n, random_state=seed)
        assert metadata["chi_square"] == pytest.approx(bound)
        assert metadata["chi_square_lower_bound"] == pytest.approx(bound)
        assert metadata["orthogonal"] is False
        assert np.triu(pairwise_chi_square(coded)).sum() == pytest.approx(bound)


def most_orthogonal_two_level_columns(n: int, first_levels: int) -> int:
    """Return the most two-level columns an ``n``-run orthogonal array can have beside one of ``first_levels``.

    By listing: the balanced two-level columns orthogonal to the first column, and then the largest
    set of them that are orthogonal to each other.
    """
    block = n // first_levels
    in_a_block = [c for c in itertools.product((0, 1), repeat=block) if sum(c) * 2 == block]
    columns = np.array([np.concatenate(choice) for choice in itertools.product(in_a_block, repeat=first_levels)])
    signs = 2 * columns - 1
    orthogonal = (signs @ signs.T) == 0

    def largest(chosen: list[int], candidates: np.ndarray) -> int:
        if not len(candidates):
            return len(chosen)
        best = len(chosen)
        for position, column in enumerate(candidates):
            later = candidates[position + 1 :]
            best = max(best, largest([*chosen, column], later[orthogonal[column, later]]))
        return best

    # Every array can be put in a form with a given first two-level column, so one start is enough.
    return largest([0], np.flatnonzero(orthogonal[0]))


@pytest.mark.parametrize(
    ("first_levels", "most", "asked", "pairs"),
    [
        (3, 4, 5, 1),  # one more than the most: at least one pair is not orthogonal
        (3, 4, 6, 2),  # two more: with one such pair only, dropping one of its columns would leave five orthogonal
        (6, 2, 3, 1),
        (6, 2, 4, 2),
    ],
)
def test_twelve_runs_with_more_two_level_columns_than_an_array_holds(first_levels, most, asked, pairs):
    """The design has the fewest pairs that are not orthogonal, each at the least a pair can have, 4/3.

    A pair of balanced two-level columns in 12 runs that is not orthogonal has a chi-square of 4/3 or
    more, and a two-level column not orthogonal to the first column has more than that.
    """
    assert most_orthogonal_two_level_columns(12, first_levels) == most
    _, metadata = main_effects_plan(factors_of([first_levels, *[2] * asked]), 12, random_state=0)
    assert metadata["chi_square"] == pytest.approx(pairs * 4 / 3)
    assert metadata["chi_square_lower_bound"] == 0  # not reached: 12 is a multiple of each pair's combinations
    assert [value for _, _, value in metadata["pairs_not_orthogonal"]] == pytest.approx([4 / 3] * pairs)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_saturated_design_of_twelve_runs_is_what_the_search_finds(seed):
    """One 3-level and nine 2-level factors: 12 parameters in 12 runs. Pinned, not proven to be the least.

    No orthogonal array holds them (four two-level columns at most, see above). The search ends at a
    total of 28/3 from every seed, in a design that estimates every main effect.
    """
    coded, metadata = main_effects_plan(factors_of([3, *[2] * 9]), 12, random_state=seed)
    assert metadata["chi_square"] == pytest.approx(28 / 3)
    assert metadata["orthogonal"] is False
    assert np.linalg.matrix_rank(np.column_stack([np.ones(12), coded[:, 0] ** 2, coded])) == 12


# ---------------------------------------------------------------------------
# Arrays the package holds
# ---------------------------------------------------------------------------


def test_a_stored_array_of_that_size_is_used():
    """One 2-level and seven 3-level factors in 18 runs: Taguchi's L18, with no search."""
    factors = factors_of([2, *[3] * 7])
    coded, metadata = main_effects_plan(factors, 18)
    taguchi = generate_design(factors, design_type="taguchi").metadata
    assert metadata["orthogonal_array"] == taguchi["orthogonal_array"] == "L18(6^1 3^6)"
    assert metadata["columns"] == taguchi["columns"]
    assert metadata["orthogonal"] is True
    assert is_orthogonal(coded)


def test_two_level_factors_take_a_hadamard_matrix():
    """Nineteen two-level factors in 20 runs: no stored array has 20 runs."""
    coded, metadata = main_effects_plan([Factor(name=f"x{i}", low=0, high=1) for i in range(19)], 20)
    assert set(np.unique(coded)) == {-1.0, 1.0}
    assert (coded.T @ coded == 20 * np.eye(19)).all()
    assert metadata["orthogonal"] is True
    assert "construction" in metadata


@pytest.mark.parametrize(("k", "n"), [(5, 7), (60, 99)])
def test_two_level_factors_in_one_run_fewer_than_a_hadamard_matrix_take_it_less_a_run(k, n):
    """Each pair of columns is then as near equal as the runs allow: the design reaches the bound, unsearched."""
    coded, metadata = main_effects_plan(factors_of([2] * k), n, random_state=0)
    assert coded.shape == (n, k)
    assert metadata["chi_square"] == pytest.approx(metadata["chi_square_lower_bound"])
    assert "construction" in metadata
    assert np.linalg.matrix_rank(np.column_stack([np.ones(n), coded])) == k + 1


def test_two_level_factors_in_a_number_of_runs_that_is_no_multiple_of_four_are_searched():
    coded, metadata = main_effects_plan(factors_of([2] * 5), 6, random_state=0)
    assert coded.shape == (6, 5)
    assert metadata["chi_square"] == pytest.approx(10 * least_chi_square_of_a_pair(6, 2, 2))


# ---------------------------------------------------------------------------
# Arrays built from difference schemes
# ---------------------------------------------------------------------------


def group_difference(a: np.ndarray, b: np.ndarray, s: int) -> np.ndarray:
    """Return ``a - b`` in the additive group of GF(s)."""
    return _field_tables(s)[1][a, b]


@pytest.mark.parametrize("n", range(4, 101))
def test_every_difference_scheme_has_balanced_differences_and_develops_into_an_orthogonal_array(n):
    for name, scheme, s in _mixed_arrays.difference_schemes(n):
        r, c = scheme.shape
        assert r * s == n, name
        for a, b in itertools.combinations(range(c), 2):
            counts = np.bincount(group_difference(scheme[:, a], scheme[:, b], s), minlength=s)
            assert (counts == r // s).all(), name
        array = _mixed_arrays.developed(scheme, s)
        assert array.shape == (n, c + 1)
        assert is_orthogonal(array), name


def test_the_stored_array_of_28_runs_is_orthogonal():
    array = _mixed_arrays._table(_mixed_arrays._SEVEN_AND_TWELVE_TWOS)
    assert array.shape == (28, 13)
    assert list(array.max(axis=0) + 1) == [7, *[2] * 12]
    assert is_orthogonal(array)


#: Sizes the search missed (#1594): its worst total chi-square over 10 seeds is in the comment.
MISSED_BY_THE_SEARCH = [
    (28, [7, *[2] * 12]),  # 2.29
    (32, [8, *[4] * 8]),  # 64.0
    (32, [*[4] * 5, *[2] * 16]),  # 52.5
    (36, [4, *[3] * 13]),  # 46.0
    (36, [12, *[3] * 12]),  # 75.5
    (40, [5, 4, *[2] * 20]),  # 17.8
    (48, [12, *[4] * 4, *[2] * 4]),  # 7.0
    (50, [10, *[5] * 10]),  # 272.0
]


@pytest.mark.parametrize(("n", "n_levels"), MISSED_BY_THE_SEARCH)
def test_an_array_the_search_missed_is_built(n, n_levels, monkeypatch):
    def no_search(*args, **kwargs):
        raise AssertionError("searched")

    monkeypatch.setattr(module, "_search", no_search)
    coded, metadata = main_effects_plan(factors_of(n_levels), n, random_state=0)
    assert coded.shape == (n, len(n_levels))
    assert [len(np.unique(column)) for column in coded.T] == n_levels
    assert is_orthogonal(coded)  # counted here, not read from the metadata
    assert metadata["orthogonal"] is True
    assert metadata["chi_square"] == 0
    assert metadata["construction"]
    again, _ = main_effects_plan(factors_of(n_levels), n, random_state=1)
    assert np.array_equal(coded, again)


def test_a_column_is_replaced_by_a_full_factorial_and_levels_are_merged():
    levels, construction = _mixed_arrays.constructed_array(40, [5, 4, *[2] * 20])
    assert construction == (
        "D(20, 20, 2) from a Hadamard matrix; 1 column of 20 levels replaced by the 4 x 5 full factorial"
    )
    assert is_orthogonal(levels)
    # Two-level factors on the four-level columns of D(12, 12, 4): each column's levels merged in pairs.
    levels, construction = _mixed_arrays.constructed_array(48, [12, *[4] * 4, *[2] * 4])
    assert construction == "D(12, 12, 4); the levels of 4 columns merged"
    assert [int(column.max()) + 1 for column in levels.T] == [12, *[4] * 4, *[2] * 4]
    assert is_orthogonal(levels)


@pytest.mark.parametrize(("n", "s"), [(64, 8), (81, 9)])
def test_the_multiplication_table_of_a_field_of_prime_power_order_is_developed(n, s):
    levels, construction = _mixed_arrays.constructed_array(n, [s] * (s + 1))
    assert construction == f"D({s}, {s}, {s}) from multiplication in GF({s})"
    assert is_orthogonal(levels)


@pytest.mark.parametrize("n", [16, 24, 28, 32, 36, 40, 48, 50, 64, 72, 81])
def test_any_columns_of_an_array_here_are_built_orthogonal(n):
    """Factors taken from the columns of any array here, levels merged and order shuffled, are built."""
    rng = np.random.default_rng(n)
    for _, parent in _mixed_arrays._parents(n):
        for array, _ in itertools.islice(_mixed_arrays._replaced(parent), 6):
            column_levels = array.max(axis=0) + 1
            columns = rng.choice(len(column_levels), size=rng.integers(1, len(column_levels) + 1), replace=False)
            n_levels = [int(rng.choice([t for t in range(2, s + 1) if s % t == 0])) for s in column_levels[columns]]
            built = _mixed_arrays.constructed_array(n, n_levels)
            assert built is not None, n_levels
            assert [len(np.unique(column)) for column in built[0].T] == n_levels
            assert is_orthogonal(built[0]), (n_levels, built[1])


def test_the_ways_to_write_a_number_as_a_product():
    assert _mixed_arrays._factorizations(12) == [(12,), (2, 6), (2, 2, 3), (3, 4)]
    assert _mixed_arrays._factorizations(7) == [(7,)]


def test_no_array_is_built_for_factors_no_array_here_fits():
    """One 4-level, one 6-level and eleven 2-level factors in 24 runs: no array here holds a 4 and a 6."""
    assert _mixed_arrays.constructed_array(24, [4, 6, *[2] * 11]) is None
    assert _mixed_arrays.constructed_array(12, [3, 2, 2, 2, 2]) is None
    assert _mixed_arrays.constructed_array(6, [3, 2]) is None


# ---------------------------------------------------------------------------
# Through generate_design
# ---------------------------------------------------------------------------

MIXED = [
    Factor(name="T", low=100, high=200, levels=[100, 120, 200]),
    Factor(name="catalyst", type="categorical", levels=["a", "b", "c", "d"]),
    Factor(name="P", low=1, high=5),
]


def test_the_runs_are_in_the_factors_own_units_and_levels():
    design = generate_design(MIXED, design_type=TYPE, budget=12, random_state=0)
    sheet = design.design_actual
    assert len(sheet) == 12
    assert sheet["T"].value_counts().to_dict() == {100.0: 4, 120.0: 4, 200.0: 4}
    assert sheet["catalyst"].value_counts().to_dict() == dict.fromkeys("abcd", 3)
    assert sheet["P"].value_counts().to_dict() == {1.0: 6, 5.0: 6}
    # 12 runs are no multiple of the 8 that a 4-level and a 2-level factor take
    assert design.metadata["pairs_not_orthogonal"] == [("catalyst", "P", pytest.approx(4 / 3))]
    assert design.metadata["chi_square"] == design.metadata["chi_square_lower_bound"] == pytest.approx(4 / 3)


def test_a_continuous_factors_levels_are_coded_from_its_range():
    coded, _ = main_effects_plan(MIXED, 12, random_state=0)
    assert sorted(set(coded[:, 0])) == pytest.approx([-1.0, -0.6, 1.0])
    assert sorted(set(coded[:, 2])) == [-1.0, 1.0]


def test_the_same_seed_gives_the_same_design_and_another_seed_another():
    factors = factors_of([4, 6, 2, 2, 2])
    first = generate_design(factors, design_type=TYPE, random_state=5).design_actual
    again = generate_design(factors, design_type=TYPE, random_state=5).design_actual
    other = generate_design(factors, design_type=TYPE, random_state=6).design_actual
    assert first.equals(again)
    assert not first.equals(other)


def test_replicates_repeat_the_design():
    design = generate_design(factors_of([3, 2, 2]), design_type=TYPE, budget=24, n_replicates=2, random_state=0)
    assert len(design.design_actual) == 24
    assert design.metadata["orthogonal"] is True


def test_the_tool_makes_the_design():
    spec = GenerateDesignInput(
        factors=[
            {"name": "A", "type": "categorical", "levels": ["p", "q", "r"]},
            {"name": "B", "low": 0, "high": 1},
            {"name": "C", "low": 0, "high": 1},
        ],
        design_type=TYPE,
        budget=12,
    )
    result = generate_design_tool(spec)
    assert result["n_runs"] == 12
    assert result["design_type"] == TYPE


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("budget", "said"),
    [
        (6, r"at least 8 runs, one for each parameter .*; got 6\. The fewest in which they can be orthogonal are 24\."),
        (12.5, "whole number"),
        (True, "whole number"),
        (108, "No orthogonal array of 108 runs .* the search is made for up to 100 runs"),
        (float("inf"), "whole number"),
        (float("nan"), "whole number"),
        (260, "made for up to 256 runs; 260 were asked for"),
        (2**40, "made for up to 256 runs"),  # refused before any array of that order is tried
    ],
)
def test_a_number_of_runs_that_cannot_be_used_is_refused(budget, said):
    with pytest.raises(ValueError, match=said):
        main_effects_plan(factors_of([4, 3, 2, 2]), budget)


def test_two_level_factors_in_a_multiple_of_four_runs_with_no_hadamard_matrix_are_refused():
    """No Hadamard matrix of order 236 is built here, and the search stops at 100 runs."""
    with pytest.raises(ValueError, match="No orthogonal array of 236 runs"):
        main_effects_plan(factors_of([2] * 3), 236)


def test_too_many_factors_for_the_largest_plan_are_refused():
    with pytest.raises(ValueError, match="256 runs; 260 are the fewest in which these factors can be orthogonal"):
        main_effects_plan(factors_of([2] * 256))


def test_a_factor_of_more_levels_than_runs_has_a_finite_bound():
    """Five levels in three runs: two levels have no run, and count for nothing."""
    assert least_chi_square(3, [5, 2]) == least_chi_square(3, [3, 2])


def test_fewer_runs_than_parameters_are_refused():
    with pytest.raises(
        ValueError, match=r"at least 12 runs.*got 8\. The fewest in which they can be orthogonal are 12"
    ):
        generate_design(factors_of([2] * 11), design_type=TYPE, budget=8)


@pytest.mark.parametrize(
    ("n_levels", "n_runs", "construction"),
    [([2] * 127, 128, "classical"), ([16] * 17, None, "D(16, 16, 16) from multiplication in GF(16)")],
    ids=["Hadamard", "difference scheme"],
)
def test_an_array_of_more_runs_than_the_search_takes_is_used(n_levels, n_runs, construction):
    """The 100-run limit is the search's: a Hadamard or built array of more runs is returned."""
    design, metadata = main_effects_plan(factors_of(n_levels), n_runs)
    assert (len(design), metadata["construction"], metadata["orthogonal"]) == (n_runs or 256, construction, True)


def test_a_mixture_component_is_refused():
    blend = [Factor(name="A", type="mixture", low=0, high=1), Factor(name="B", type="mixture", low=0, high=1)]
    with pytest.raises(ValueError, match="mixture"):
        main_effects_plan(blend)


def test_center_points_are_refused():
    with pytest.raises(ValueError, match="does not add center points"):
        generate_design(factors_of([3, 2, 2]), design_type=TYPE, n_center_points=2)


def test_a_search_that_estimates_no_main_effect_says_so(monkeypatch):
    monkeypatch.setattr(module, "_estimates_every_main_effect", lambda *_: False)
    with pytest.raises(ValueError, match="No design of 6 runs was found"):
        main_effects_plan(factors_of([3, 2, 2]), 6, random_state=0)


def test_main_effects_that_cannot_all_be_estimated_are_seen():
    """Two columns that are the same up to their labels leave the model one short of full rank."""
    twice = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
    crossed = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    assert not module._estimates_every_main_effect(twice, [2, 2])
    assert module._estimates_every_main_effect(crossed, [2, 2])
