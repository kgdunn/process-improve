"""The plots of a design's quality read its factors, and its settings, as the analysis does."""

from __future__ import annotations

import itertools

import pytest

from process_improve.experiments.visualization.plots import create_plot

#: A strip-plot design: A is set by the row, B and C by the column.
STRIP = [
    {"RunOrder": 4 * i + j + 1, "Row": i + 1, "Column": j + 1, "A": a, "B": b, "C": c, "y": float(i + j)}
    for i, a in enumerate([-1, 1, -1, 1])
    for j, (b, c) in enumerate(itertools.product([-1, 1], repeat=2))
]
#: A split-split-plot design: A is set by the whole plot, B by the subplot.
SPLIT = [
    {"WholePlot": w + 1, "SubPlot": 2 * w + s + 1, "A": a, "B": b, "C": c, "y": 1.0}
    for w, a in enumerate([-1, 1, -1, 1])
    for s, b in enumerate([-1, 1])
    for c in (-1, 1)
]


@pytest.mark.parametrize("rows", [STRIP, SPLIT])
def test_the_columns_that_label_plots_are_no_factors(rows: list[dict]) -> None:
    asked = {"design_data": rows, "response_column": "y"}
    points = create_plot("design_points", **asked).to_spec()
    assert points.metadata["factors"] == ["A", "B", "C"]
    fds = create_plot("fds_plot", model="main_effects", n_samples=2000, **asked).to_spec()
    assert fds.metadata["n_factors"] == 3
    power = create_plot("power_curve", model="main_effects", **asked).to_spec()
    assert (power.metadata["n_terms"], power.metadata["residual_df"]) == (4, 12)
    variance = create_plot("prediction_variance", model="main_effects", **asked).to_spec()
    assert variance.metadata["model"] == "main_effects"
    # n x'(X'X)^-1 x of 16 orthogonal runs at the corner A = B = 1, C = 0.
    assert variance.panels[0].layers[0].style["z_matrix"][-1][-1] == pytest.approx(3.0)


def test_columns_of_those_names_that_label_no_plots_stay_factors() -> None:
    rows = [{"Row": a, "Column": b, "A": c} for a, b, c in itertools.product([-1, 1], repeat=3)]
    assert create_plot("design_points", design_data=rows).to_spec().metadata["factors"] == ["Row", "Column", "A"]
