"""Tests for Xu, Cheng and Wu's 27-run three-level screening design (Box and Draper 2007, Section 15.5, Table 15.10)."""

import itertools
import warnings
from collections import Counter

import numpy as np
import pytest

from process_improve.experiments import Factor, generate_design
from process_improve.experiments.designs_three_level_screening import (
    _XU_CHENG_WU_27,
    dispatch_three_level_screening,
    quadratic_projection,
)

TABLE = dispatch_three_level_screening([Factor(name=f"x{i + 1}", low=0, high=1) for i in range(13)])[0]


def factors_of(k: int) -> list[Factor]:
    """Return ``k`` continuous factors, each with its own range."""
    return [Factor(name=f"x{i + 1}", low=10.0 * i, high=10.0 * i + 4) for i in range(k)]


def full_quadratic(runs: np.ndarray) -> np.ndarray:
    """Return the model matrix of the full quadratic model in the columns of ``runs``."""
    pairs = itertools.combinations(range(runs.shape[1]), 2)
    return np.column_stack([np.ones(len(runs)), runs, runs**2, *(runs[:, i] * runs[:, j] for i, j in pairs)])


def test_the_stored_table_is_box_and_drapers_27_runs_in_13_factors_at_three_levels():
    assert TABLE.shape == (27, 13)
    assert {len(row) for row in _XU_CHENG_WU_27} == {13}
    assert set(np.unique(TABLE)) == {-1.0, 0.0, 1.0}
    assert TABLE[0].tolist() == [-1, -1, -1, -1, -1, 0, 1, -1, -1, -1, -1, -1, -1]  # Table 15.10's first run


def test_every_pair_of_columns_holds_each_pair_of_levels_three_times():
    """An orthogonal array of strength 2: every main effect is estimated independently of every other."""
    for i, j in itertools.combinations(range(13), 2):
        _, counts = np.unique(TABLE[:, [i, j]], axis=0, return_counts=True)
        assert counts.tolist() == [3] * 9, (i, j)


def test_every_choice_of_five_factors_fits_the_full_quadratic_model():
    """All 1287 projections: 21 terms in 27 runs, at full rank."""
    for chosen in itertools.combinations(range(13), 5):
        assert np.linalg.matrix_rank(full_quadratic(TABLE[:, list(chosen)])) == 21, chosen


@pytest.mark.parametrize("k", range(1, 14))
def test_generate_design_gives_the_first_k_columns_in_27_runs(k):
    design = generate_design(factors_of(k), design_type="three_level_screening", random_state=1)
    runs = design.design[design.factor_names].to_numpy(dtype=float)
    assert sorted(map(tuple, runs)) == sorted(map(tuple, TABLE[:, :k]))
    assert design.metadata["construction"] == "xu_cheng_wu_2004"
    assert design.metadata["quadratic_projection"] == min(k, 5)


def test_a_replicated_design_repeats_every_run():
    design = generate_design(factors_of(4), design_type="three_level_screening", n_replicates=2, random_state=1)
    runs = design.design[design.factor_names].to_numpy(dtype=float)
    assert Counter(Counter(map(tuple, runs)).values()) == {2: 27}
    assert design.metadata["quadratic_projection"] == 4


def test_the_projections_are_counted_from_the_table():
    assert quadratic_projection(TABLE) == 5
    assert quadratic_projection(TABLE[:, :3]) == 3
    one_block_per_level = TABLE[:, 0]  # the first factor's square is then the blocks' means
    assert quadratic_projection(TABLE, one_block_per_level) == 0


def projection_beside_blocks(runs: np.ndarray, blocks: np.ndarray) -> int:
    """Count, independently of the library, the most factors (up to 5) whose every choice fits beside the blocks."""
    means = (blocks[:, None] == np.unique(blocks)[None, :]).astype(float)
    for size in range(5, 0, -1):
        models = (
            np.column_stack([means, full_quadratic(runs[:, list(c)])[:, 1:]])
            for c in itertools.combinations(range(runs.shape[1]), size)
        )
        if all(m.shape[0] >= m.shape[1] and np.linalg.matrix_rank(m) == m.shape[1] for m in models):
            return size
    return 0


@pytest.mark.parametrize(("n_blocks", "random_state"), [(2, 1), (3, 1), (3, 42), (9, 1)])
def test_a_blocked_design_counts_its_projections_again_and_warns_when_the_blocks_lose_some(n_blocks, random_state):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        design = generate_design(
            factors_of(13), design_type="three_level_screening", n_blocks=n_blocks, random_state=random_state
        )
    runs, blocks = design.design[design.factor_names].to_numpy(dtype=float), design.design["Block"].to_numpy()
    kept = projection_beside_blocks(runs, blocks)
    assert design.metadata["quadratic_projection"] == kept
    assert any("blocks" in str(w.message) for w in caught) == (kept < 5)
    if n_blocks == 9:  # 20 terms and 9 block means need 29 runs: five factors cannot fit, whatever the blocks
        assert kept < 5


@pytest.mark.parametrize(
    ("factors", "options", "said"),
    [
        (factors_of(14), {}, "has 13 columns; got 14 factors"),
        (factors_of(6), {"n_center_points": 2}, "does not add center points"),
        (factors_of(6), {"budget": 20}, "more than budget=20"),
        ([*factors_of(2), Factor(name="b", type="categorical", levels=["p", "q", "r"])], {}, "categorical"),
    ],
)
def test_what_a_three_level_screening_design_cannot_take_is_refused(factors, options, said):
    with pytest.raises(ValueError, match=said):
        generate_design(factors, design_type="three_level_screening", **options)
