"""The main-effects plot says where an average of the runs also holds the effects of the other factors."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from process_improve.experiments.visualization.plots import create_plot

CUBE = pd.DataFrame(list(itertools.product([-1, 1], repeat=3)), columns=list("ABC"))
CUBE["y"] = 10.0 + 5.0 * CUBE["B"]
NOTE = "not balanced: an average also holds those factors' effects, so a slope need not be the factor's own"


def _spec(runs: pd.DataFrame, **options):
    return create_plot("main_effects", design_data=runs.to_dict("records"), response_column="y", **options).to_spec()


def test_a_lost_run_is_named_on_each_panel_and_the_averages_stay_those_of_the_runs() -> None:
    """Without the run (+, +, +) the raw averages of A fall from 10 to 8.33, though only B has an effect."""
    runs = CUBE.iloc[:7]
    effects = np.linalg.lstsq(np.column_stack([np.ones(7), runs[list("ABC")]]), runs["y"], rcond=None)[0]
    np.testing.assert_allclose(effects, [10, 0, 5, 0], atol=1e-12)
    spec = _spec(runs)
    line = next(layer for layer in spec.panels[0].layers if layer.name == "A")
    raw = [runs.loc[runs["A"] == level, "y"].mean() for level in (-1, 1)]
    np.testing.assert_allclose([point["mean_response"] for point in line.data], raw)
    np.testing.assert_allclose(raw, [10, 25 / 3])
    assert spec.metadata["not_balanced_with"] == {"A": ["B", "C"], "B": ["A", "C"], "C": ["A", "B"]}
    assert spec.panels[0].x_title == "(not balanced with B, C)"
    assert spec.title == f"Main Effects Plot ({NOTE})"


def test_a_balanced_design_has_no_note() -> None:
    spec = _spec(CUBE)
    assert (spec.title, spec.metadata["not_balanced_with"]) == ("Main Effects Plot", {})
    assert {panel.x_title for panel in spec.panels} == {""}


def test_a_factor_of_labels_is_balanced_by_how_often_each_label_is_run() -> None:
    runs = CUBE.assign(C=["low", "high"] * 4)
    assert _spec(runs).metadata["not_balanced_with"] == {}
    runs.loc[0, "C"] = "high"
    assert _spec(runs).metadata["not_balanced_with"] == {"A": ["C"], "B": ["C"], "C": ["A", "B"]}


def test_a_run_without_a_result_is_a_lost_run_and_a_constant_factor_holds_nothing() -> None:
    runs = CUBE.assign(D=1)
    runs.loc[7, "y"] = np.nan
    assert _spec(runs).metadata["not_balanced_with"]["A"] == ["B", "C"]


def test_one_panel_keeps_its_factor_s_name_and_a_long_list_is_counted() -> None:
    runs = pd.DataFrame(np.random.default_rng(0).choice([-1, 1], size=(9, 6)), columns=list("ABCDEF")).assign(y=1.0)
    spec = _spec(runs, factor_labels={"B": "Time"})
    assert spec.panels[0].x_title == "(not balanced with Time, C, D and 2 more)"
    alone = _spec(CUBE.iloc[:7][["A", "B", "y"]], factors_to_plot=["A"])
    assert alone.panels[0].x_title == "A", "the plot was told of one factor, and knows no other"


def test_one_factor_of_a_fit_is_judged_against_every_factor_of_the_fit() -> None:
    runs = CUBE.iloc[:7]
    fit = {"model_summary": {"formula": "y ~ A + B + C"}}
    spec = _spec(runs, factors_to_plot=["A"], analysis_results=fit)
    assert spec.metadata["not_balanced_with"] == {"A": ["B", "C"]}
    assert spec.panels[0].x_title == "A (not balanced with B, C)"
