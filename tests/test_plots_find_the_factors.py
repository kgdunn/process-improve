# (c) Kevin Dunn, 2010-2026. MIT License.
"""Without ``factors_to_plot`` a plot draws the design's factors, not the columns a design carries beside them."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, analyze_experiment, generate_design
from process_improve.experiments.visualization.plots import create_plot


@pytest.fixture
def runs() -> pd.DataFrame:
    """Return a generated 2^3 in two blocks with a result for each run, and a whole-plot label beside it."""
    design = generate_design([Factor(name=n, low=-1, high=1) for n in "ABC"], design_type="full_factorial", n_blocks=2)
    frame = pd.DataFrame(design.design).assign(WholePlot=1)
    assert {"RunOrder", "Block", "WholePlot"} <= set(frame.columns)
    return frame.assign(y=np.arange(float(len(frame))))


@pytest.mark.parametrize(
    ("kind", "title"),
    [
        ("interaction", "Interaction Plot: A x B"),
        ("cube_plot", "Cube Plot: A x B x C"),
        ("square_plot", "Square Plot: A x B"),
    ],
)
def test_the_columns_a_design_carries_are_not_factors(runs: pd.DataFrame, kind: str, title: str) -> None:
    drawn = create_plot(kind, design_data=runs.to_dict("records"), response_column="y").to_spec()
    assert drawn.title == title


def test_a_formula_over_the_blocks_names_no_block_as_a_factor(runs: pd.DataFrame) -> None:
    fit = analyze_experiment(
        runs.drop(columns="WholePlot"), response_column="y", model="C(Block) + A + B", analysis_type="coefficients"
    )
    rows = runs.to_dict("records")
    assert create_plot("contour", analysis_results=fit, design_data=rows).to_spec().metadata["factors"] == ["A", "B"]


def test_a_function_in_the_formula_is_not_a_factor() -> None:
    """Without the runs, the names come from the analysis: ``C(Cat)`` holds the factor Cat, and none called C."""
    rng = np.random.default_rng(0)
    runs = pd.DataFrame({"Cat": list("uvw") * 6, "A": rng.uniform(-1, 1, 18), "B": rng.uniform(-1, 1, 18)})
    runs["y"] = rng.normal(size=18)
    fit = analyze_experiment(runs, response_column="y", model="C(Cat) + A + B", analysis_type="coefficients")
    assert create_plot("contour", analysis_results=fit).to_spec().metadata["factors"] == ["A", "B"]


@pytest.mark.parametrize("kind", ["interaction", "square_plot", "main_effects"])
def test_the_plots_of_a_two_way_split_plot_design_are_not_factors(kind: str) -> None:
    """The analysis sets ``Row`` and ``Column`` aside as a pair, and ``SubPlot`` beside ``WholePlot``."""
    runs = pd.DataFrame([(r, c) for r in range(1, 5) for c in range(1, 5)], columns=["Row", "Column"])
    runs = runs.assign(A=np.where(runs["Row"] % 2, -1.0, 1.0), B=np.where(runs["Column"] % 2, -1.0, 1.0))
    nested = pd.DataFrame({"WholePlot": np.repeat([1, 2, 3, 4], 4), "SubPlot": np.repeat(range(1, 9), 2)})
    nested = nested.assign(A=runs["A"], B=np.tile([-1.0, -1.0, 1.0, 1.0], 4))
    for frame in (runs, nested):
        rows = frame.assign(y=np.arange(16.0)).to_dict("records")
        spec = create_plot(kind, design_data=rows, response_column="y").to_spec()
        drawn = [panel.title.strip(" *") for panel in spec.panels] if kind == "main_effects" else spec.title
        assert drawn == ["A", "B"] if kind == "main_effects" else drawn.endswith(": A x B")


def test_a_factor_of_the_users_called_row_is_a_factor() -> None:
    runs = pd.DataFrame([(r, b) for r in (-1.0, 1.0) for b in (-1.0, 1.0)] * 2, columns=["Row", "B"])
    rows = runs.assign(y=np.arange(8.0)).to_dict("records")
    assert create_plot("interaction", design_data=rows, response_column="y").to_spec().title.endswith("Row x B")
