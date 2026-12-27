"""The plots of a design's quality read its factors, and its settings, as the analysis does."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import DesignRegion, Factor, analyze_experiment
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


#: A 3 by 3 factorial, coded and in the units of its two factors: 190 to 210 and 45 to 55.
CODED = pd.DataFrame(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)), columns=["T", "P"])
OWN = pd.DataFrame({"T": 200 + 10 * CODED["T"], "P": 50 + 5 * CODED["P"]})
QUADRATIC = "T + P + T:P + I(T ** 2) + I(P ** 2)"


def _numbers(kind: str, runs: pd.DataFrame, **options):
    """Return the numbers a plot of these runs draws."""
    options = {"model": QUADRATIC, **({"n_samples": 3000} if kind == "fds_plot" else {}), **options}
    spec = create_plot(kind, design_data=runs.to_dict("records"), **options).to_spec()
    if kind == "correlation_map":
        return np.array(spec.metadata["matrix"], dtype=float)
    y = "spv" if kind == "fds_plot" else "power"
    return np.array([[row[y] for row in layer.data] for layer in spec.panels[0].layers])


@pytest.mark.parametrize("kind", ["fds_plot", "power_curve", "correlation_map"])
def test_runs_in_the_factors_own_units_are_the_same_design(kind: str) -> None:
    fit = analyze_experiment(
        OWN, pd.Series(np.arange(9.0) ** 1.5, name="y"), model=QUADRATIC, analysis_type="coefficients"
    )
    region = DesignRegion([Factor(name="T", low=190, high=210), Factor(name="P", low=45, high=55)])
    coded = _numbers(kind, CODED)
    for known in ({"analysis_results": fit}, {"region": region}):
        np.testing.assert_allclose(_numbers(kind, OWN, **known), coded, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(_numbers(kind, CODED, **known), coded, rtol=1e-8, atol=1e-8)


def test_the_median_variance_of_runs_in_their_own_units_is_that_of_the_region() -> None:
    """``n x'(X'X)^-1 x`` over the square, written out in numpy for the plane 1, T, P: ``1 + 1.5 (t^2 + p^2)``."""
    region = DesignRegion([Factor(name="T", low=190, high=210), Factor(name="P", low=45, high=55)])
    asked = {"design_data": OWN.to_dict("records"), "model": "T + P", "region": region}
    found = create_plot("fds_plot", **asked).to_spec().metadata["median_spv"]
    t, p = np.meshgrid(np.linspace(-1, 1, 801), np.linspace(-1, 1, 801))
    assert found == pytest.approx(np.median(1 + 1.5 * (t**2 + p**2)), rel=0.03)


def test_runs_whose_ranges_nothing_gives_warn() -> None:
    with pytest.warns(UserWarning, match="beyond 3 coded units"):
        _numbers("power_curve", OWN, model="T + P")


def test_numbers_that_the_model_takes_as_categories_have_no_coded_units() -> None:
    """Machines numbered 1 to 5 are five labels: nothing about them is 5 coded units from the center."""
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], [1, 2, 3, 4, 5])), columns=["A", "M"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        create_plot("power_curve", design_data=runs.to_dict("records"), model="A + C(M)").to_spec()
