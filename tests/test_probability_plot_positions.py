"""The plots of effects and the plot of residuals place the i-th of n values at one position, (i - 1/2) / n."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import analyze_experiment
from process_improve.experiments.effect_estimates import normal_plot_line
from process_improve.experiments.visualization.plots import create_plot

#: The eight residuals of a two-factor model, and Anderson and Whitcomb's (2007, page 65) probabilities for eight.
RESIDUALS = [1.2, -0.4, 0.1, -2.0, 0.9, -0.6, 0.3, 0.5]
PERCENT = [6.25, 18.75, 31.25, 43.75, 56.25, 68.75, 81.25, 93.75]


def _points(spec, x: str, y: str) -> tuple[list[float], list[float]]:
    rows = spec.panels[0].layers[0].data
    return [row[x] for row in rows], [row[y] for row in rows]


def test_the_residuals_are_at_the_published_positions_with_their_least_squares_line() -> None:
    results = {"residual_diagnostics": {"residuals": RESIDUALS}}
    spec = create_plot("normal_probability", analysis_results=results).to_spec()
    quantiles, ordered = _points(spec, "theoretical", "ordered")
    assert quantiles == pytest.approx(stats.norm.ppf(np.array(PERCENT) / 100))
    assert ordered == sorted(RESIDUALS)
    slope, intercept = np.polyfit(quantiles, ordered, 1)
    line = spec.panels[0].layers[1].data
    assert [end["ordered"] for end in line] == pytest.approx([intercept + slope * end["theoretical"] for end in line])
    library = normal_plot_line(RESIDUALS)
    assert (library["slope"], library["intercept"]) == pytest.approx((slope, intercept))


def test_the_effects_are_at_the_same_positions() -> None:
    effects = {f"E{i}": value for i, value in enumerate(RESIDUALS)}
    daniel = create_plot("daniel", analysis_results={"effects": effects}).to_spec()
    assert _points(daniel, "quantile", "effect")[0] == pytest.approx(stats.norm.ppf(np.array(PERCENT) / 100))
    half = create_plot("half_normal", analysis_results={"effects": effects}).to_spec()
    assert _points(half, "quantile", "abs_effect")[0] == pytest.approx(stats.halfnorm.ppf(np.array(PERCENT) / 100))


def test_the_raw_residuals_are_drawn_whatever_studentized_says() -> None:
    runs = pd.DataFrame(list(itertools.product([-1, 1], repeat=3)), columns=list("ABC"))
    runs["y"] = 10 + 2 * runs["A"] + RESIDUALS
    fit = analyze_experiment(runs, response_column="y", model="A + B", analysis_type="residual_diagnostics")
    matrix = np.column_stack([np.ones(8), runs["A"], runs["B"]])
    raw = runs["y"] - matrix @ np.linalg.lstsq(matrix, runs["y"], rcond=None)[0]
    spec = create_plot("normal_probability", analysis_results=fit, studentized=True).to_spec()
    assert _points(spec, "theoretical", "ordered")[1] == pytest.approx(sorted(raw))


def test_one_residual_is_a_point_on_a_flat_line() -> None:
    spec = create_plot("normal_probability", analysis_results={"residual_diagnostics": {"residuals": [0.5]}}).to_spec()
    assert _points(spec, "theoretical", "ordered") == ([0.0], [0.5])
    assert [end["ordered"] for end in spec.panels[0].layers[1].data] == [0.5, 0.5]
