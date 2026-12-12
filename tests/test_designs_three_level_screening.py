"""Tests for Xu, Cheng and Wu's 27-run three-level screening design (Box and Draper 2007, Section 15.5, Table 15.10)."""

import itertools

import numpy as np
import pytest

from process_improve.experiments import Factor, generate_design
from process_improve.experiments.designs_three_level_screening import _XU_CHENG_WU_27, dispatch_three_level_screening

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
    assert len(design.design) == 54


@pytest.mark.parametrize(
    ("factors", "options", "said"),
    [
        (factors_of(14), {}, "has 13 columns; got 14 factors"),
        (factors_of(6), {"n_center_points": 2}, "does not add center points"),
        (factors_of(6), {"n_blocks": 3}, "Build it in one block"),
        (factors_of(6), {"budget": 20}, "more than budget=20"),
        ([*factors_of(2), Factor(name="b", type="categorical", levels=["p", "q", "r"])], {}, "categorical"),
    ],
)
def test_what_a_three_level_screening_design_cannot_take_is_refused(factors, options, said):
    with pytest.raises(ValueError, match=said):
        generate_design(factors, design_type="three_level_screening", **options)
