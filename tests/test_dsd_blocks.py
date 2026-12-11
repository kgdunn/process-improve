"""Blocks of a definitive screening design: whole fold-over pairs, and a center run in each block."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, analyze_omars, generate_design
from process_improve.experiments._blocking import foldover_center_pairs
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
    runs = _design(seed, budget=18, n_center_points=2)
    x = runs[NAMES].to_numpy(dtype=float)
    contrasts = _block_contrasts(runs)
    assert np.abs(x.T @ contrasts).max() == 0
    assert np.abs(_fake_factors(runs).T @ contrasts).max() == 0
    assert runs["Block"].value_counts().tolist() == [9, 9]
    assert sorted(runs.loc[(x == 0).all(axis=1), "Block"]) == [1, 2]  # a center run in each block


@pytest.mark.parametrize("seed", range(6))
def test_each_run_shares_a_block_with_its_mirror_image(seed: int) -> None:
    """Every run that is not a center run has its fold-over in the same block."""
    runs = _design(seed, budget=18, n_center_points=2)
    x = runs[NAMES].to_numpy(dtype=float)
    for i, row in enumerate(x):
        if row.any():
            (mirror,) = np.flatnonzero((x == -row).all(axis=1))
            assert runs["Block"][mirror] == runs["Block"][i]


def test_the_fake_factors_still_give_the_error_of_the_staged_analysis() -> None:
    """With the block clear of the fake factors, the analysis keeps their two degrees of freedom for error."""
    runs = _design(3, budget=18, n_center_points=2)  # one of the seeds that lost one before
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
    runs = _design(budget=19, n_blocks=3)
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


CATEGORICAL = [*FACTORS[:5], Factor(name="F", type="categorical", levels=["x", "y"])]


def _coded(runs: pd.DataFrame, names: list[str] = NAMES) -> np.ndarray:
    """Return the runs' settings, the categorical factor F coded -1 and +1."""
    return runs[names].replace({"x": -1, "y": 1}).to_numpy(dtype=float)


def _fake_factors_of(x: np.ndarray, order: int = 8, n_numeric: int = 5) -> np.ndarray:
    """Like ``_fake_factors``, for runs whose categorical columns replaced the conference matrix's zeros."""
    conference = conference_matrix(order)[0].astype(float)
    folded = np.vstack([conference, -conference])
    k = x.shape[1]
    wildcard = (folded[:, :k] == 0) & (np.arange(k) >= n_numeric)
    fake = np.zeros((len(x), order - k))
    for i, row in enumerate(x):
        match = np.flatnonzero((wildcard | (folded[:, :k] == row)).all(axis=1))
        assert len(match) <= 1
        if len(match):
            fake[i] = folded[match[0], k:]
    return fake


@pytest.mark.parametrize("method", ["dsd", "orth"])
@pytest.mark.parametrize("seed", range(20))
def test_a_categorical_factor_keeps_the_blocks_clear_of_every_main_effect_and_fake_factor(
    seed: int, method: str
) -> None:
    """Five numeric and one categorical factor, 18 runs: seeds 5 and 10 gave |r| = 0.88 with a fake factor (#1599)."""
    runs = _design(seed, factors=CATEGORICAL, budget=18, categorical_method=method)
    x = _coded(runs)
    contrasts = _block_contrasts(runs) - _block_contrasts(runs).mean(axis=0)
    assert np.abs(_fake_factors_of(x).T @ contrasts).max() < 1e-12
    assert np.abs(x.T @ contrasts).max() < 1e-12  # the categorical main effect too
    assert len(runs) == 18
    assert sorted(runs["Block"].value_counts().tolist()) == [8, 10]  # the center runs cancel together


@pytest.mark.parametrize(("n_blocks", "n_runs"), [(2, 18), (4, 18), (5, 20), (6, 22)])
def test_center_pairs_are_added_only_when_the_squares_need_them(n_blocks: int, n_runs: int) -> None:
    """Up to four blocks the 18 runs estimate every square beside the blocks; each block beyond takes a center pair."""
    for seed in range(5):
        runs = _design(seed, factors=CATEGORICAL, budget=n_runs, n_blocks=n_blocks)
        x = _coded(runs)
        assert len(runs) == n_runs
        beside_blocks = np.column_stack([_block_contrasts(runs), x, x[:, :5] ** 2])
        assert np.linalg.matrix_rank(beside_blocks) == n_blocks + 11
        assert np.abs(x.T @ (_block_contrasts(runs) - _block_contrasts(runs).mean(axis=0))).max() < 1e-12


@pytest.mark.parametrize(
    ("factors", "n_blocks", "budget", "n_runs", "order"),
    [(FACTORS, 2, 17, 14, 6), (CATEGORICAL, 6, 22, 22, 8), (CATEGORICAL, 6, 23, 22, 8), (CATEGORICAL, 6, 24, 24, 10)],
    ids=["order 8 needs 18 runs", "order 10 needs 24 runs", "a run to spare", "order 10 fits"],
)
def test_the_largest_design_that_fits_with_its_blocks_center_runs_is_built(
    factors: list[Factor], n_blocks: int, budget: int, n_runs: int, order: int
) -> None:
    """The center runs that the blocks add count against the budget, so a design they push over it is a size smaller."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = generate_design(factors, design_type="dsd", n_blocks=n_blocks, budget=budget, random_state=0)
    assert (len(design.design), design.metadata["conference_order"]) == (n_runs, order)


def test_a_budget_that_even_the_smallest_design_overruns_with_its_blocks_is_refused() -> None:
    """Five blocks need 3 center pairs beside the 14 runs of the smallest design: 20 runs in all."""
    with pytest.raises(ValueError, match=r"gives 20 runs .* more than budget=19"):
        _design(0, factors=CATEGORICAL, budget=19, n_blocks=5)


def test_center_runs_asked_for_are_not_added_to() -> None:
    """With ``n_center_points`` given, no center pair is added, even when the squares then need one."""
    runs = _design(1, factors=CATEGORICAL, budget=18, n_blocks=5, n_center_points=2)
    assert len(runs) == 18


def test_no_center_pair_is_added_when_none_would_make_the_effects_estimable() -> None:
    """Two numeric columns that are the same column stay confounded however many center pairs are added."""
    first = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1], [1, 1, 0], [-1, -1, 0]], dtype=float)
    numeric = np.array([True, True, False])
    assert foldover_center_pairs(np.vstack([first, -first]), half=6, n_blocks=2, numeric=numeric) == 0


def test_a_design_with_a_categorical_factor_is_blocked_by_its_fold_over_pairs() -> None:
    """The metadata names the method; with no numeric factor there are no pairs, and the exchange stays."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = generate_design(CATEGORICAL, design_type="dsd", n_blocks=2, random_state=1)
        no_numeric = [Factor(name=n, type="categorical", levels=["x", "y"]) for n in "FGH"]
        exchanged = generate_design(no_numeric, design_type="dsd", n_blocks=2, random_state=1)
    assert design.metadata["blocking"]["method"] == "foldover_pairs"
    assert exchanged.metadata["blocking"]["method"] == "exchange"


@pytest.mark.parametrize("method", ["dsd", "orth"])
@pytest.mark.parametrize(("n_blocks", "n_replicates"), [(2, 1), (3, 1), (2, 2)])
def test_one_numeric_factor_is_blocked_by_its_fold_over_pairs(n_blocks: int, n_replicates: int, method: str) -> None:
    """Its pair at 0 is a fold-over pair (#1631): the blocks stay clear of every main effect and fake factor."""
    factors = [FACTORS[0], *(Factor(name=n, type="categorical", levels=["x", "y"]) for n in ("F", "G"))]
    for seed in range(5):
        result = generate_design(
            factors,
            design_type="dsd",
            categorical_method=method,
            n_blocks=n_blocks,
            n_replicates=n_replicates,
            random_state=seed,
        )
        runs = result.design
        assert result.metadata["blocking"]["method"] == "foldover_pairs"
        conference = conference_matrix(result.metadata["conference_order"])[0].astype(float)
        folded = np.vstack([conference, -conference])
        # Each run's row in the design before randomizing: the fold-over copies first, then the center runs.
        position = np.asarray(result.run_order) - 1
        paired = position < n_replicates * len(folded)
        x = _coded(runs, ["A", "F", "G"])
        np.testing.assert_array_equal(x[paired, 0], folded[position[paired] % len(folded), 0])
        assert not x[~paired, 0].any()
        fake = np.where(paired[:, None], folded[position % len(folded), 3:], 0.0)  # every fake factor
        contrasts = _block_contrasts(runs) - _block_contrasts(runs).mean(axis=0)
        assert np.abs(np.column_stack([x, fake]).T @ contrasts).max() < 1e-12
        assert np.linalg.matrix_rank(np.column_stack([_block_contrasts(runs), x, x[:, 0] ** 2])) == n_blocks + 4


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
