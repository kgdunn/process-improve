"""Which runs share their settings: equal to rounding, in whatever unit the factors are (EX5-11, #1969)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments._analyses._shared import as_settings
from process_improve.experiments._analyses.lack_of_fit import pure_error
from process_improve.experiments._analyses.prediction import _groups_of_settings
from process_improve.experiments.analysis import analyze_experiment

UNITS = [1e-9, 1e-3, 1.0, 3.0, 7.0, 1e9]
RUNS = pd.DataFrame({"P": [1.0, 1.0, 3.0, 3.0, 3.0, 5.0, 5.0], "y": [1.0, 2.0, 5.0, 5.5, 6.0, 9.0, 8.0]})


@pytest.mark.parametrize("unit", UNITS)
def test_the_pure_error_does_not_depend_on_the_unit_of_a_factor(unit):
    """By hand: 0.5 at 1, 0.5 at 3 and 0.5 at 5, on 1 + 2 + 1. At 1e-9 it was 50.9 on 6, all runs one setting."""
    assert pure_error(RUNS.assign(P=RUNS["P"] * unit), "y", ["P"]) == (pytest.approx(1.5), 4)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("center", [0.0, 300.0])
def test_settings_that_come_back_from_coding_with_other_last_digits_are_replicates(unit, center):
    coded = np.array([-1.0, -1.0, -1 / 3, -1 / 3, 0.7, 0.7, 1.0, 1.0])
    actual = unit * (center + 0.1 * coded)
    back = unit * center + unit * 0.1 * ((actual - unit * center) / (unit * 0.1))
    runs = pd.DataFrame({"P": np.where(np.arange(8) % 2, back, actual), "y": np.arange(8.0)})
    assert pure_error(runs, "y", ["P"]) == (pytest.approx(2.0), 4)


@pytest.mark.parametrize("unit", UNITS)
def test_new_runs_at_settings_of_any_size_are_grouped_by_setting(unit):
    """0.1 + 0.2 and 0.3 are one setting; the two pressures of 1e-9 and 2e-9 were one too."""
    points = pd.DataFrame({"P": unit * np.array([0.1 + 0.2, 0.3, 0.6, 0.6]), "L": ["a", "a", "a", "b"]})
    assert _groups_of_settings(points, points.iloc[:0]) == [[0, 1], [2], [3]]


def test_new_runs_at_one_setting_take_the_range_from_the_runs_of_the_study():
    points = pd.DataFrame({"P": [40.0, 40.0 + 1e-7, 40.0]})
    assert _groups_of_settings(points, pd.DataFrame({"P": [0.0, 100.0]})) == [[0, 1, 2]]
    assert _groups_of_settings(points, points.iloc[:0]) == [[0, 2], [1]]


def test_a_missing_setting_and_a_whole_number_are_left_as_they_are():
    frame = pd.DataFrame(
        {"P": [np.nan, 1.0, 1.0 + 1e-12, 4.0], "n": [1, 2, 2, 3], "L": ["a", "b", "b", "c"], "Q": [np.nan] * 4}
    )
    found = as_settings(frame)
    assert found["P"].isna().tolist() == [True, False, False, False]
    assert found["P"].iloc[1] == found["P"].iloc[2] == 1.0
    pd.testing.assert_frame_equal(found[["n", "L", "Q"]], frame[["n", "L", "Q"]])


@pytest.mark.parametrize("unit", [1e-9, 1e9])
def test_the_lack_of_fit_test_is_the_same_in_either_unit(unit):
    """In bar it blamed "another column the model uses"; the F ratio is worked here from the means at each setting."""
    options = {"response_column": "y", "model": "y ~ P", "analysis_type": "lack_of_fit"}
    found = analyze_experiment(RUNS.assign(P=RUNS["P"] * unit), **options)["lack_of_fit"]
    slope, start = np.polyfit(RUNS["P"], RUNS["y"], 1)
    means = RUNS.groupby("P")["y"].agg(["mean", "size"])
    lack = float((means["size"] * (means["mean"] - start - slope * means.index) ** 2).sum())
    assert (found["df_lack_of_fit"], found["df_pure_error"]) == (1, 4)
    assert found["f_statistic"] == pytest.approx(lack / (1.5 / 4), rel=1e-6)


def test_confirmation_runs_at_two_settings_are_two_means_whatever_the_unit():
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=2)) * 2, columns=["A", "B"]) * 1e-10
    runs["y"] = np.random.default_rng(0).normal(10, 1, 8)
    new = pd.DataFrame({"A": [1e-10, 1e-10, -1e-10], "B": [0.0, 0.0, 0.0]})
    found = analyze_experiment(
        runs, response_column="y", model="main_effects", analysis_type="confirmation_test", new_points=new,
        observed_at_new=[10.0, 10.0, 10.0],
    )["confirmation_test"]  # fmt: skip
    assert [test["n_runs"] for test in found["mean_tests"]] == [2, 1]
