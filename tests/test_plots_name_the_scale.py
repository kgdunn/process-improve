"""A plot of a fit on a transformed response names the scale that its numbers are on."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import analyze_experiment, optimize_responses
from process_improve.experiments.visualization.plots import create_plot

RUNS = pd.DataFrame(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)), columns=["A", "B"])
#: exp(3 + A + B/2), with a little noise: from 4.5 to 90, and from 1.5 to 4.5 on the log scale.
RUNS["y"] = np.exp(3 + RUNS["A"] + RUNS["B"] / 2 + 0.01 * (np.arange(9) % 4))
ROWS = RUNS.to_dict("records")


def _fit(transform: str | None) -> dict[str, Any]:
    kinds = ["coefficients", "residual_diagnostics"]
    return analyze_experiment(RUNS, response_column="y", model="A + B", transform=transform, analysis_type=kinds)


def _spec(kind: str, transform: str | None, **options: Any) -> Any:  # noqa: ANN401
    options = {"analysis_results": _fit(transform), "design_data": ROWS, "response_column": "y", **options}
    return create_plot(kind, **options).to_spec()


def _words(spec: Any) -> dict[str, Any]:  # noqa: ANN401
    panel = spec.panels[0]
    first = panel.layers[0]
    return {"title": spec.title, "x": panel.x_title, "y": panel.y_title, "z": panel.z_title, "layer": first.name}


#: For each plot, where the scale is written: with the transform, and without one.
PLACES = {
    "contour": [("title", "Contour Plot of log(y): A x B", "Contour Plot: A x B"), ("layer", "log(y)", "Response")],
    "surface_3d": [("z", "log(y)", "Response")],
    "square_plot": [("title", "Square Plot of log(y): A x B", "Square Plot: A x B")],
    "perturbation": [("y", "Predicted log(y)", "Predicted Response")],
    "residuals_vs_fitted": [("x", "Fitted log(y)", "Fitted y"), ("y", "Residuals of log(y)", "Residuals")],
    "residuals_vs_order": [("y", "Residuals of log(y)", "Residuals")],
    "normal_probability": [("y", "Ordered Residuals of log(y)", "Ordered Residuals")],
    "ridge_trace": [("y", "Predicted log(y)", "Predicted Response"), ("layer", "log(y)", "Response")],
    "steepest_ascent_path": [("y", "log(y)", "Response")],
}


@pytest.mark.parametrize("kind", PLACES)
def test_the_labels_name_the_transformed_scale_and_only_that(kind: str) -> None:
    logged, plain = _words(_spec(kind, "log")), _words(_spec(kind, None))
    for place, on_the_log, as_measured in PLACES[kind]:
        assert logged[place] == on_the_log
        assert plain[place] == as_measured


def test_the_numbers_drawn_are_the_fit_s_on_the_log_scale() -> None:
    """The labels follow the numbers, which did not move: least squares of log(y), written out."""
    matrix = np.column_stack([np.ones(9), RUNS["A"], RUNS["B"]])
    beta = np.linalg.lstsq(matrix, np.log(RUNS["y"].to_numpy()), rcond=None)[0]
    surface = np.array(_spec("contour", "log").panels[0].layers[0].style["z_matrix"])
    assert surface[-1, -1] == pytest.approx(beta.sum())
    assert surface[0, 0] == pytest.approx(beta[0] - beta[1] - beta[2])


def test_the_cube_says_which_number_is_a_prediction_of_the_log_and_which_was_measured() -> None:
    runs = pd.DataFrame(list(itertools.product([-1, 1], repeat=3)), columns=list("ABC"))
    runs["y"] = np.exp(3 + runs["A"])
    fit = analyze_experiment(
        runs, response_column="y", model="A + B + C", transform="log", analysis_type="coefficients"
    )
    rows = runs.to_dict("records")
    spec = create_plot("cube_plot", analysis_results=fit, design_data=rows, response_column="y").to_spec()
    _, corners, points = spec.panels[0].layers
    assert spec.title == "Cube Plot of log(y): A x B x C"
    assert corners.data[0]["text"] == "2"
    assert points.data[0]["hover"].endswith(f"mean response, as measured: {np.exp(2):.4g}")


def test_an_optimizer_s_response_is_drawn_under_the_scale_the_result_names() -> None:
    goal = {"response": "y", "goal": "maximize", "low": 2.0, "high": 4.0}
    found = optimize_responses([_fit("log")], [goal], method="desirability")
    assert found["prediction_scale"] == {"y": "log of the response"}
    overlay = create_plot("overlay", analysis_results=found).to_spec()
    assert "y, log of the response" in [layer.name for layer in overlay.panels[0].layers]
    assert list(overlay.metadata["specification_limits"]) == ["y"], "a key stays the response's name"
    profiler = create_plot("profiler", analysis_results=found).to_spec()
    assert profiler.panels[0].y_title.startswith("y, log of the response = ")
    assert list(profiler.metadata["predicted"]) == ["y"]


def test_a_blend_s_plots_name_the_scale_of_the_fit_and_keep_the_run_s_own_result() -> None:
    blends = pd.DataFrame(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], columns=list("ABC")
    )
    result = np.exp(blends @ [1.0, 2.0, 3.0])
    options = {"model": "scheffe_linear", "transform": "log", "analysis_type": ["coefficients", "effects"]}
    fit = analyze_experiment(blends.assign(y=result), response_column="y", **options)
    asked = {"analysis_results": fit, "design_data": blends.assign(y=result).to_dict("records"), "response_column": "y"}
    assert create_plot("cox_trace", **asked).to_spec().panels[0].y_title == "Fitted log(y)"
    ternary = create_plot("ternary", **asked).to_spec()
    assert ternary.title.startswith("Fitted log(y) over the blends")
    assert ternary.panels[0].layers[-1].data[0]["hover"].endswith(f": y {np.exp(1):.4g}")
