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
