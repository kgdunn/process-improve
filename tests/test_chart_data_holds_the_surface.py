"""``visualize_doe(...)["data"]`` holds the surface of a plot that draws one, and not only its runs."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

from process_improve.experiments.visualization import visualize_doe
from process_improve.tool_spec import execute_tool_call

GRID = [{"A": float(a), "B": float(b)} for a, b in itertools.product([-1, 0, 1], repeat=2)]
FIT = {
    "coefficients": [
        {"term": term, "coefficient": value} for term, value in (("Intercept", 10.0), ("A", 1.0), ("B", 4.0))
    ],
    "model_summary": {"formula": "y ~ A + B"},
}


def _grid(kind: str, **options: Any) -> dict[str, Any]:  # noqa: ANN401
    data = visualize_doe(plot_type=kind, analysis_results=FIT, design_data=GRID, **options)["data"]
    return data["panels"][0]["layers"][0]["grid"]


@pytest.mark.parametrize("kind", ["contour", "surface_3d", "overlay"])
def test_the_grid_holds_the_fitted_response(kind: str) -> None:
    grid = _grid(kind)
    x, y = np.meshgrid(grid["x"], grid["y"])
    assert (grid["x"][0], grid["x"][-1]) == (-1, 1)
    np.testing.assert_allclose(grid["z"], 10 + x + 4 * y, atol=1e-12)


def test_each_axis_of_the_grid_is_its_own_factor_s() -> None:
    """A runs from -1 to 1 and B from -2 to 2, so ``x`` and ``y`` taken for each other would show."""
    runs = [{"A": float(a), "B": float(b)} for a, b in itertools.product([-1, 0, 1], [-2, 0, 2])]
    data = visualize_doe(plot_type="contour", analysis_results=FIT, design_data=runs)["data"]
    grid = data["panels"][0]["layers"][0]["grid"]
    assert (grid["x"][0], grid["x"][-1], grid["y"][0], grid["y"][-1]) == (-1, 1, -2, 2)
    x, y = np.meshgrid(grid["x"], grid["y"])
    np.testing.assert_allclose(grid["z"], 10 + x + 4 * y, atol=1e-12)


def test_the_grid_of_the_prediction_variance_is_the_one_of_the_design() -> None:
    """``n x' (X'X)^-1 x`` of a 3 by 3 factorial with a plane: 1 + 1.5 (A^2 + B^2)."""
    grid = _grid("prediction_variance")
    x, y = np.meshgrid(grid["x"], grid["y"])
    np.testing.assert_allclose(grid["z"], 1 + 1.5 * (x**2 + y**2), atol=1e-10)


def test_a_layer_of_rows_has_no_grid_and_the_tool_returns_the_surface_too() -> None:
    asked = {"plot_type": "contour", "analysis_results": FIT, "design_data": GRID, "backend": "plotly"}
    found = execute_tool_call("visualize_doe", asked)
    surface, runs = found["data"]["panels"][0]["layers"]
    assert (surface["data"], len(runs["data"])) == ([], 9)
    assert "grid" not in runs
    assert surface["grid"]["z"] == found["plotly"]["data"][0]["z"]
