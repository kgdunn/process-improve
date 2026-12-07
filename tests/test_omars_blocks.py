"""analyze_omars on a design run in blocks: the blocks are fitted, so their difference is not error or an effect."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import Factor, analyze_omars, generate_design
from process_improve.tool_spec import execute_tool_call

NAMES = list("ABCDEF")


def _blocked_design(**options: int) -> pd.DataFrame:
    """Return a definitive screening design of six factors in two blocks, with its ``Block`` column."""
    factors = [Factor(name=name, low=-1, high=1) for name in NAMES]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = generate_design(factors, design_type="dsd", n_blocks=2, random_state=1, **options)
    return pd.DataFrame(design.design)[[*NAMES, "Block"]].reset_index(drop=True)


@pytest.fixture(scope="module")
def eighteen_runs() -> pd.DataFrame:
    """Eighteen runs: 16 of the fold-over, two fake factors, and a center run in each block."""
    return _blocked_design(budget=18, n_center_points=2)


def _response(design: pd.DataFrame, seed: int, block_difference: float = 0.0) -> np.ndarray:
    """Return a response with A, C, A:C and A^2 active, noise of sd 1, and a difference between the blocks."""
    x = design[NAMES].to_numpy(dtype=float)
    noise = np.random.default_rng(seed).normal(0, 1, len(design))
    signal = 50 + 8 * x[:, 0] - 5 * x[:, 2] + 6 * x[:, 0] * x[:, 2] + 4 * x[:, 0] ** 2
    return signal + noise + block_difference * (design["Block"].to_numpy() == 2)


def _full_model_by_least_squares(design: pd.DataFrame, y: np.ndarray) -> tuple[float, int, np.ndarray]:
    """Fit intercept, block, main effects and every second-order column: the RMSE, its df, the main effects' p."""
    x = design[NAMES].to_numpy(dtype=float)
    second = np.column_stack([x[:, i] * x[:, j] for i in range(6) for j in range(i, 6)])
    full = np.column_stack([np.ones(len(y)), design["Block"] == 2, x, second]).astype(float)
    residual = y - full @ np.linalg.lstsq(full, y, rcond=None)[0]
    df = len(y) - int(np.linalg.matrix_rank(full))
    rmse = float(np.sqrt(residual @ residual / df))
    lengths = (x**2).sum(axis=0)
    t_values = (x.T @ y / lengths) / (rmse / np.sqrt(lengths))  # each main effect is orthogonal to the rest
    return rmse, df, 2 * stats.t.sf(np.abs(t_values), df)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_error_and_the_main_effect_tests_are_those_of_the_full_model_with_blocks(
    eighteen_runs: pd.DataFrame, seed: int
) -> None:
    """The error is what least squares leaves of the full second-order model with the block in it."""
    y = _response(eighteen_runs, seed, block_difference=25.0)
    rmse, df, p_values = _full_model_by_least_squares(eighteen_runs, y)
    result = analyze_omars(eighteen_runs, y)
    assert result.success
    assert result.initial_error_df == df == 2  # the two fake factors
    assert result.initial_rmse == pytest.approx(rmse, abs=1e-6)
    assert list(result.main_effect_p_values.values()) == pytest.approx(p_values, abs=1e-6)
    assert result.details["n_blocks"] == 2
    assert result.details["design_structure"]["main_effects_clear_of_blocks"]


def test_a_shift_of_one_block_changes_no_result(eighteen_runs: pd.DataFrame) -> None:
    """Every response of block 2 moved by 25 sigma: the same error, tests and model, to the last digit reported."""
    still = analyze_omars(eighteen_runs, _response(eighteen_runs, seed=7))
    moved = analyze_omars(eighteen_runs, _response(eighteen_runs, seed=7, block_difference=25.0))
    assert dataclasses.asdict(moved) == dataclasses.asdict(still)
    assert moved.active_main_effects == ["A", "C"]
    assert moved.active_interactions == ["A:C"]
    assert moved.active_quadratics == ["A^2"]


def test_without_the_blocks_their_difference_hides_the_main_effects(eighteen_runs: pd.DataFrame) -> None:
    """The same runs with the blocks left out: the error is ten times too large and A and C are not found."""
    y = _response(eighteen_runs, seed=7, block_difference=25.0)
    ignored = analyze_omars(eighteen_runs[NAMES], y)
    fitted = analyze_omars(eighteen_runs[NAMES], y, blocks=eighteen_runs["Block"])
    assert ignored.initial_error_df == 3  # the center runs' difference is counted as error
    assert ignored.initial_rmse > 10 * fitted.initial_rmse
    assert ignored.active_main_effects == []
    assert fitted.active_main_effects == ["A", "C"]


def test_the_block_column_and_the_blocks_argument_give_the_same_result(eighteen_runs: pd.DataFrame) -> None:
    """A ``Block`` column is not a factor; labels of any kind name the blocks."""
    y = _response(eighteen_runs, seed=7, block_difference=25.0)
    by_column = analyze_omars(eighteen_runs, y)
    by_argument = analyze_omars(eighteen_runs[NAMES], y, blocks=eighteen_runs["Block"].map({1: "lot 1", 2: "lot 2"}))
    assert by_column == by_argument
    assert "Block" not in by_column.main_effect_p_values
    with pytest.raises(ValueError, match="Give the blocks once"):
        analyze_omars(eighteen_runs, y, blocks=eighteen_runs["Block"])


def test_a_term_the_blocks_take_whole_is_not_searched_for(eighteen_runs: pd.DataFrame) -> None:
    """Blocks made of the sign of A times B: A:B is one value in each block, so nothing of it is left to find."""
    product = eighteen_runs["A"] * eighteen_runs["B"]
    blocks = np.sign(product).astype(int)  # -1, 0 and +1: three blocks, orthogonal to every main effect
    x = eighteen_runs[NAMES].to_numpy(dtype=float)
    y = 50 + 8 * x[:, 0] + 12 * product + 6 * x[:, 2] ** 2 + np.random.default_rng(3).normal(0, 1, 18)
    result = analyze_omars(eighteen_runs[NAMES], y, blocks=blocks, alpha_second_overall=0.5, alpha_second_subset=0.5)
    assert result.details["n_blocks"] == 3
    assert result.details["design_structure"]["main_effects_clear_of_blocks"]
    assert result.details["candidate_terms"] == 20  # the 21 second-order terms less A:B
    assert "A:B" not in result.active_interactions


def test_one_block_is_no_blocks(eighteen_runs: pd.DataFrame) -> None:
    """Every run in one block: the analysis of the design without blocks."""
    y = _response(eighteen_runs, seed=7)
    assert analyze_omars(eighteen_runs[NAMES], y, blocks=[1] * 18) == analyze_omars(eighteen_runs[NAMES], y)


def test_a_center_run_in_each_block_alone_leaves_no_error() -> None:
    """Fourteen runs, no fake factor: the two center runs differ by the blocks, so nothing is left for error."""
    design = _blocked_design(n_center_points=2)
    assert len(design) == 14
    y = np.random.default_rng(4).normal(size=14)
    result = analyze_omars(design, y)
    assert result.success
    assert result.initial_error_df == 0
    assert result.active_main_effects == []  # pure noise
    assert result.details["no_main_effect_p_value"] > 0.05
    assert analyze_omars(design[NAMES], y).initial_error_df == 1  # what was read as error before: the block difference


def test_without_error_the_blocks_are_still_fitted() -> None:
    """The analysis by the size of the main effects finds them, and no result changes with the block difference."""
    design = _blocked_design(n_center_points=2)
    plain, shifted = (analyze_omars(design, _response(design, seed=2, block_difference=d)) for d in (0.0, 25.0))
    assert plain.initial_error_df == 0
    assert plain.active_main_effects == ["A", "C"]
    assert plain.details["full_second_order_rank"] == 14 - 1 - 1 - 6  # less the mean, the block and the main effects
    assert repr(plain) == repr(shifted)  # as text: the error estimate of step 2 is nan in both


def test_main_effects_that_are_not_orthogonal_to_the_blocks_warn(eighteen_runs: pd.DataFrame) -> None:
    """Blocks that follow factor A break the structure the staged analysis needs, and the warning says so."""
    y = _response(eighteen_runs, seed=7)
    with pytest.warns(RuntimeWarning, match="main effects clear of blocks"):
        result = analyze_omars(eighteen_runs[NAMES], y, blocks=eighteen_runs["A"] > 0)
    assert not result.details["design_structure"]["main_effects_clear_of_blocks"]


@pytest.mark.parametrize(("blocks", "message"), [([1, 2], "blocks has 2 values"), ([1.0] * 17 + [np.nan], "missing")])
def test_blocks_that_do_not_fit_the_runs_are_refused(eighteen_runs: pd.DataFrame, blocks: list, message: str) -> None:
    """One block for each run, none of them missing."""
    with pytest.raises(ValueError, match=message):
        analyze_omars(eighteen_runs[NAMES], _response(eighteen_runs, seed=7), blocks=blocks)


@pytest.mark.slow
def test_main_effect_tests_hold_their_level_beside_a_block_difference(eighteen_runs: pd.DataFrame) -> None:
    """Nothing active and a block difference of five sigma: each main effect is flagged 5% of the time."""
    rng = np.random.default_rng(21)
    shift = 5.0 * (eighteen_runs["Block"].to_numpy() == 2)
    flagged = sum(
        len(analyze_omars(eighteen_runs, rng.normal(size=18) + shift, second_order=False).active_main_effects)
        for _ in range(3000)
    )
    # The six tests of one analysis share an error estimate on 2 df, so the count per analysis has sd 0.89.
    assert flagged / (6 * 3000) == pytest.approx(0.05, abs=0.01)


def test_the_tool_reads_the_block_column(eighteen_runs: pd.DataFrame) -> None:
    """The tool hands the ``Block`` column on, so an agent's analysis of a blocked design fits the blocks."""
    y = _response(eighteen_runs, seed=7, block_difference=25.0)
    rows = eighteen_runs.assign(y=y).to_dict("records")
    out = execute_tool_call("analyze_omars", {"design_matrix": rows, "response_column": "y"})
    assert out["details"]["n_blocks"] == 2
    assert out["active_main_effects"] == ["A", "C"]
    assert out["factor_names"] == NAMES
