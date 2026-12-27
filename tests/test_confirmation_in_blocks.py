"""Confirmation runs of a study in blocks: made in a block of their own, they differ by its shift (EX5-20, #1969)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments.analysis import analyze_experiment
from process_improve.tool_spec import execute_tool_call
from tests._rates import assert_rate

CUBE = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
#: Three runs at one setting.
NEW = pd.DataFrame({"A": [1.0] * 3, "B": [1.0] * 3, "C": [-1.0] * 3})


def _study(n_blocks: int, rng: np.random.Generator, between: float = 1.0) -> tuple[pd.DataFrame, list[float]]:
    """Return a 2^3 run once in each block and three later runs, by a true model with runs that vary by 0.5."""
    runs = pd.concat([CUBE] * n_blocks, ignore_index=True).assign(Block=np.repeat(range(1, n_blocks + 1), 8))
    shifts = rng.normal(0, between, n_blocks + 1)
    runs["y"] = 50 + 3 * runs["A"] + 2 * runs["B"] + shifts[runs["Block"] - 1] + rng.normal(0, 0.5, len(runs))
    later = 50 + 3 * NEW["A"] + 2 * NEW["B"] + shifts[-1] + rng.normal(0, 0.5, 3)
    return runs, later.tolist()


def _confirm(runs: pd.DataFrame, later: list[float], new: pd.DataFrame = NEW, **options: object) -> dict:
    options = {"model": "main_effects", "analysis_type": "confirmation_test"} | options
    return analyze_experiment(runs, response_column="y", new_points=new, observed_at_new=later, **options)


@pytest.mark.slow
@pytest.mark.parametrize("n_blocks", [3, 6])
def test_a_true_model_is_confirmed_by_runs_of_a_new_block_at_the_rate_stated(n_blocks):
    """It failed to confirm in half of the draws: the interval left out the shift of the new block."""
    rate = assert_rate(
        lambda rng: not _confirm(*_study(n_blocks, rng, between=5.0))["confirmation_test"]["confirmed"],
        0.05,
        draws=500,
    )
    assert rate > 0


@pytest.mark.slow
def test_a_true_model_is_not_refused_more_often_than_stated_where_the_blocks_hardly_differ():
    """The interval errs on the wide side there, and is not so wide that it confirms every model."""
    draws = np.random.default_rng(3)
    failed = [not _confirm(*_study(4, draws, between=0.0))["confirmation_test"]["confirmed"] for _ in range(150)]
    assert np.mean(failed) < 0.05
    runs, later = _study(4, np.random.default_rng(1), between=0.0)
    wrong = _confirm(runs, [value + 3.0 for value in later])["confirmation_test"]
    assert wrong["confirmed"] is False


def test_the_interval_for_a_new_block_is_worked_by_hand_from_the_block_means():
    """In a study balanced over its blocks the shifts are the block means about their mean, each of 8 runs."""
    runs, later = _study(4, np.random.default_rng(7))
    test = _confirm(runs, later)["confirmation_test"]
    centered = runs["y"] - runs.groupby("Block")["y"].transform("mean")
    slopes = {name: float((centered * runs[name]).mean()) for name in "ABC"}
    residual = centered - sum(slopes[name] * runs[name] for name in "ABC")
    s2 = float((residual**2).sum()) / (32 - 7)
    spread = float(runs.groupby("Block")["y"].mean().var(ddof=1))  # estimates s_b^2 + s^2 / 8
    predicted = runs["y"].mean() + slopes["A"] + slopes["B"] - slopes["C"]
    for n_runs, given in ((3, test["mean_tests"][0]), (1, test["results"][0])):
        # The shift of a new block beside the average of 4, then the runs' own error and that of the 3 slopes.
        within = s2 * (1 / n_runs + 4 / 32 - (1 + 1 / 4) / 8)
        half = np.sqrt(stats.t.ppf(0.975, 3) ** 2 * (1 + 1 / 4) * spread + stats.t.ppf(0.975, 25) ** 2 * within)
        assert given["predicted"] == pytest.approx(predicted)
        assert (given["pi_low"], given["pi_high"]) == pytest.approx((predicted - half, predicted + half))
    assert test["note"].startswith("The new runs that name no block of the study are taken to be made in one new block")


def test_two_blocks_give_no_verdict_and_the_result_says_why():
    runs, later = _study(2, np.random.default_rng(2))
    test = _confirm(runs, later)["confirmation_test"]
    assert test["confirmed"] is test["all_within_PI"] is None
    assert "The study has 2 blocks, too few to say how much blocks differ" in test["note"]
    tool = execute_tool_call(
        "analyze_experiment",
        {"design_matrix": runs.to_dict("records"), "response_column": "y", "model": "main_effects",
         "analysis_type": "confirmation_test", "new_points": NEW.to_dict("records"), "observed_at_new": later},
    )["confirmation_test"]  # fmt: skip
    assert (tool["confirmed"], tool["mean_tests"][0]["pi_low"]) == (None, None)


def test_a_block_that_changes_the_effects_gives_no_verdict_either():
    runs, later = _study(4, np.random.default_rng(2))
    test = _confirm(runs, later, model="y ~ Block * A + B + C")["confirmation_test"]
    assert test["confirmed"] is None
    assert "the effects of the factors differ from block to block too" in test["note"]


def test_blocks_aliased_with_a_term_give_no_verdict():
    """Blocks of four corners each, two of them at A low and two at A high: A is a difference between blocks."""
    runs = CUBE.assign(Block=[1, 1, 2, 2, 3, 3, 4, 4])
    runs = pd.concat([runs] * 2, ignore_index=True)
    runs["y"] = 50 + 3 * runs["A"] + np.random.default_rng(1).normal(size=16)
    test = _confirm(runs, [53.0, 53.5, 52.0])["confirmation_test"]
    assert test["confirmed"] is None
    assert "aliased with the blocks" in test["note"]


def test_a_run_in_a_block_of_the_study_is_judged_there_as_before():
    """Beside a run that names no block, which alone is judged as one of a new block."""
    runs, later = _study(4, np.random.default_rng(9))
    named = _confirm(runs, later, NEW.assign(Block=2))["confirmation_test"]
    assert "note" not in named
    known = analyze_experiment(
        runs, response_column="y", model="main_effects", analysis_type="prediction", new_points=NEW.assign(Block=2)
    )
    assert "prediction_note" not in known
    one = known["predictions"][0]
    assert (named["results"][0]["pi_low"], named["results"][0]["pi_high"]) == (one["pi_low"], one["pi_high"])
    mixed = _confirm(runs, later, NEW.assign(Block=[2, None, None]))["confirmation_test"]
    assert mixed["results"][0] == named["results"][0]
    widths = [row["pi_high"] - row["pi_low"] for row in mixed["results"]]
    assert widths[1] > 1.5 * widths[0]
    assert [row["n_runs"] for row in mixed["mean_tests"]] == [1, 2]


def test_a_prediction_for_the_average_block_says_what_its_interval_leaves_out():
    runs, _ = _study(3, np.random.default_rng(9))
    found = analyze_experiment(
        runs, response_column="y", model="main_effects", analysis_type="prediction", new_points=NEW
    )
    assert "the shift of that block, which the interval does not hold" in found["prediction_note"]
    without = analyze_experiment(
        runs.drop(columns="Block"),
        response_column="y",
        model="main_effects",
        analysis_type="prediction",
        new_points=NEW,
    )
    assert "prediction_note" not in without


def test_contrasts_given_by_the_caller_name_the_block():
    runs, later = _study(3, np.random.default_rng(9))
    given = _confirm(runs, later, NEW.assign(Block1=1.0, Block2=0.0))["confirmation_test"]
    assert given == _confirm(runs, later, NEW.assign(Block=1))["confirmation_test"] | {
        "mean_tests": given["mean_tests"]
    }
