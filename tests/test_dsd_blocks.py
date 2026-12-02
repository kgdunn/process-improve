"""Blocks of a definitive screening design: whole fold-over pairs, and a center run in each block."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, analyze_omars, generate_design
from process_improve.experiments._finite_fields import conference_matrix

NAMES = list("ABCDEF")
FACTORS = [Factor(name=name, low=-1, high=1) for name in NAMES]


def _design(seed: int = 1, factors: list[Factor] = FACTORS, **options: object) -> pd.DataFrame:
    """Return the runs of a blocked definitive screening design, with their ``Block``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = generate_design(factors, design_type="dsd", random_state=seed, **{"n_blocks": 2, **options})
    return pd.DataFrame(design.design).reset_index(drop=True)


def _fake_factors(runs: pd.DataFrame, order: int = 8) -> np.ndarray:
    """Return each run's settings of the columns of the conference matrix that the six factors do not use."""
    conference = conference_matrix(order)[0].astype(float)
    folded = np.vstack([conference, -conference])
    fake = np.zeros((len(runs), order - len(NAMES)))
    for i, row in enumerate(runs[NAMES].to_numpy(dtype=float)):
        match = np.flatnonzero((folded[:, : len(NAMES)] == row).all(axis=1))
        assert len(match) <= 1  # a run of the design is one row of the fold-over, or a center run
        if len(match):
            fake[i] = folded[match[0], len(NAMES) :]
    return fake


def _block_contrasts(runs: pd.DataFrame) -> np.ndarray:
    """Return the indicator columns of the blocks: a column that sums to zero in each block is orthogonal to them."""
    return pd.get_dummies(runs["Block"]).to_numpy(dtype=float)


@pytest.mark.parametrize("seed", range(12))
def test_blocks_are_orthogonal_to_every_main_effect_and_fake_factor(seed: int) -> None:
    """Eight fold-over pairs, six factors: seeds 3 and 10 gave |r| = 0.88 between the block and a fake factor."""
    runs = _design(seed, budget=17, n_center_points=2)
    x = runs[NAMES].to_numpy(dtype=float)
    contrasts = _block_contrasts(runs)
    assert np.abs(x.T @ contrasts).max() == 0
    assert np.abs(_fake_factors(runs).T @ contrasts).max() == 0
    assert runs["Block"].value_counts().tolist() == [9, 9]
    assert sorted(runs.loc[(x == 0).all(axis=1), "Block"]) == [1, 2]  # a center run in each block


@pytest.mark.parametrize("seed", range(6))
def test_each_run_shares_a_block_with_its_mirror_image(seed: int) -> None:
    """Every run that is not a center run has its fold-over in the same block."""
    runs = _design(seed, budget=17, n_center_points=2)
    x = runs[NAMES].to_numpy(dtype=float)
    for i, row in enumerate(x):
        if row.any():
            (mirror,) = np.flatnonzero((x == -row).all(axis=1))
            assert runs["Block"][mirror] == runs["Block"][i]


def test_the_fake_factors_still_give_the_error_of_the_staged_analysis() -> None:
    """With the block clear of the fake factors, the analysis keeps their two degrees of freedom for error."""
    runs = _design(3, budget=17, n_center_points=2)  # one of the seeds that lost one before
    y = np.random.default_rng(2).normal(size=len(runs)) + 20.0 * (runs["Block"] == 2)
    result = analyze_omars(runs[[*NAMES, "Block"]], y)
    assert result.success
    assert result.initial_error_df == 2
    assert result.initial_rmse < 3  # the block difference of 20 is not in the error


def test_a_blocked_design_takes_a_center_run_for_each_block_by_default() -> None:
    """Six factors in two blocks: 2 * 6 + 2 runs, and every square can be estimated beside the blocks."""
    runs = _design()
    x = runs[NAMES].to_numpy(dtype=float)
    assert len(runs) == 14
    assert sorted(runs.loc[(x == 0).all(axis=1), "Block"]) == [1, 2]
    beside_blocks = np.column_stack([np.ones(14), runs["Block"] == 2, x**2]).astype(float)
    assert np.linalg.matrix_rank(beside_blocks) == 8


def test_one_center_run_for_two_blocks_is_honored_and_loses_a_square() -> None:
    """Asked for, the single center run stands: the six squares are then not all estimable beside the blocks."""
    runs = _design(n_center_points=1)
    x = runs[NAMES].to_numpy(dtype=float)
    assert len(runs) == 13
    assert np.abs(x.T @ _block_contrasts(runs)).max() == 0
    assert np.linalg.matrix_rank(np.column_stack([np.ones(13), runs["Block"] == 2, x**2]).astype(float)) == 7


def test_three_blocks_share_the_pairs_and_the_center_runs() -> None:
    """Eight pairs in three blocks: three, three and two pairs, and a center run each."""
    runs = _design(budget=17, n_blocks=3)
    x = runs[NAMES].to_numpy(dtype=float)
    assert sorted(runs["Block"].value_counts().tolist()) == [5, 7, 7]
    assert sorted(runs.loc[(x == 0).all(axis=1), "Block"]) == [1, 2, 3]
    assert np.abs(x.T @ _block_contrasts(runs)).max() == 0
    assert np.abs(_fake_factors(runs).T @ _block_contrasts(runs)).max() == 0


def test_replicates_keep_their_pairs_together() -> None:
    """Two replicates of the 12 fold-over runs: 12 pairs, six to a block."""
    runs = _design(n_replicates=2)
    x = runs[NAMES].to_numpy(dtype=float)
    assert len(runs) == 26
    assert np.abs(x.T @ _block_contrasts(runs)).max() == 0
    assert sorted(runs.loc[(x == 0).all(axis=1), "Block"]) == [1, 2]


def test_more_blocks_than_pairs_is_refused() -> None:
    """A block needs a fold-over pair."""
    with pytest.raises(ValueError, match="between 2 and the 6 fold-over pairs"):
        _design(n_blocks=7)


def test_the_blocking_is_recorded_and_repeats_with_its_seed() -> None:
    """The metadata names the method, and one seed gives one design."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = generate_design(FACTORS, design_type="dsd", n_blocks=2, random_state=5)
    assert design.metadata["blocking"]["method"] == "foldover_pairs"
    pd.testing.assert_frame_equal(_design(5), _design(5))
    assert not _design(5).equals(_design(6))


def test_a_design_with_a_categorical_factor_is_blocked_by_exchange_as_before() -> None:
    """The pairs of a design with a two-level categorical factor are not all mirror images: it keeps the exchange."""
    factors = [*FACTORS[:5], Factor(name="F", type="categorical", levels=["x", "y"])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = generate_design(factors, design_type="dsd", n_blocks=2, random_state=1)
    assert design.metadata["blocking"]["method"] == "exchange"


def test_a_blocked_design_with_no_error_left_says_so() -> None:
    """A center run in each block and no fake factor: the staged analysis, which fits the blocks, has no error."""
    with pytest.warns(UserWarning, match="second-order model and the blocks are fitted.*n_center_points=3"):
        generate_design(FACTORS, design_type="dsd", n_blocks=2, random_state=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a third center run repeats one within a block: one degree of freedom
        design = generate_design(FACTORS, design_type="dsd", n_blocks=2, random_state=1, n_center_points=3)
    runs = pd.DataFrame(design.design)
    y = np.random.default_rng(3).normal(size=len(runs))
    assert analyze_omars(runs[[*NAMES, "Block"]], y).initial_error_df == 1
