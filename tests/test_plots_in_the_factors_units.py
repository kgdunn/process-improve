# (c) Kevin Dunn, 2010-2026. MIT License.
"""A plot of a fitted model does not depend on the units its factors, its fit or its runs are in.

The plots draw a model over the coded range of its factors. The coefficients of a fit in actual units
(``coding="actual"``), and the runs as they were analyzed, are read through the fit's ``factor_coding``.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from process_improve.experiments import analyze_experiment
from process_improve.experiments.visualization.plots import create_plot
from tests._invariance import assert_unchanged, scale_column, shift_column

MODEL = "Temp * Time + I(Temp ** 2)"
#: Every plot that draws a model over the coded range of its factors.
KINDS = [
    "contour",
    "surface_3d",
    "square_plot",
    "perturbation",
    "desirability_contour",
    "overlay",
    "steepest_ascent_path",
    "prediction_variance",
]


def _runs() -> pd.DataFrame:
    """Return a replicated face-centered design in Temp (150 to 200) and Time (10 to 30)."""
    runs = pd.DataFrame(
        list(itertools.product((150.0, 175.0, 200.0), (10.0, 20.0, 30.0))) * 2, columns=["Temp", "Time"]
    )
    x, z = (runs["Temp"] - 175) / 25, (runs["Time"] - 20) / 10
    noise = np.random.default_rng(5).normal(0, 0.5, len(runs))
    return runs.assign(y=50 + 6 * x + 3 * z + 2 * x * z - 4 * x**2 + noise)


def _coded(runs: pd.DataFrame) -> pd.DataFrame:
    return runs.assign(Temp=(runs["Temp"] - 175) / 25, Time=(runs["Time"] - 20) / 10)


def _spec(
    kind: str,
    analyzed: pd.DataFrame,
    coding: str = "auto",
    drawn: pd.DataFrame | None = None,
    **options: Any,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    analysis = analyze_experiment(
        analyzed, response_column="y", model=MODEL, analysis_type="coefficients", coding=coding
    )
    options = {"factors_to_plot": ["Temp", "Time"], **options}
    runs = (analyzed if drawn is None else drawn).to_dict("records")
    return create_plot(kind, analysis_results=analysis, design_data=runs, response_column="y", **options).to_spec()


def _numbers(spec: Any) -> np.ndarray:  # noqa: ANN401
    """Return every number a figure draws, layer after layer."""
    found: list[float] = []
    for layer in (layer for panel in spec.panels for layer in panel.layers):
        for key in ("x_grid", "y_grid", "z_matrix"):
            found += np.ravel(layer.style.get(key, [])).tolist()
        found += [v for row in layer.data for v in row.values() if isinstance(v, float)]
    return np.array(found)


@pytest.mark.parametrize("kind", KINDS)
def test_the_figure_is_the_same_on_every_scale(kind: str) -> None:
    """The analyzed runs or the coded ones, on coefficients per coded unit or per actual unit: one figure."""
    runs = _runs()
    expected = _numbers(_spec(kind, _coded(runs)))
    assert expected.size > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # each of these says all that the plot needs
        for coding, drawn in itertools.product(("auto", "actual"), (runs, _coded(runs))):
            np.testing.assert_allclose(_numbers(_spec(kind, runs, coding, drawn)), expected, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("coding", ["auto", "actual"])
def test_the_units_of_a_factor_change_no_number_drawn(kind: str, coding: str) -> None:
    for changed in (scale_column(_runs(), "Temp", 0.001), shift_column(_runs(), "Time", -20.0)):
        assert_unchanged(lambda runs: _spec(kind, runs, coding), _runs(), changed, read=_numbers, rtol=1e-7, atol=1e-8)


def test_a_fit_in_actual_units_is_drawn_over_the_actual_range() -> None:
    drawn = _spec("contour", _runs(), "actual", units="actual").panels[0].layers[0].style
    assert (drawn["x_grid"][0], drawn["x_grid"][-1]) == pytest.approx((150.0, 200.0))
    x, y = np.meshgrid(drawn["x_grid"], drawn["y_grid"])
    oracle = smf.ols(f"y ~ {MODEL}", _runs()).fit()
    expected = oracle.predict(pd.DataFrame({"Temp": x.ravel(), "Time": y.ravel()}))
    np.testing.assert_allclose(np.ravel(drawn["z_matrix"]), expected, rtol=1e-8)


def test_labels_in_a_fit_in_actual_units() -> None:
    """Two labels are a treatment contrast in actual units and a -1/+1 column coded; the figures agree."""
    runs = _runs()
    runs["Cat"] = np.where(np.arange(len(runs)) % 2, "new", "old")
    runs["y"] += 5.0 * (runs["Cat"] == "new") * (runs["Temp"] - 170) / 25
    for held in ({}, {"Cat": "new"}, {"Cat": "old"}, {"Cat": 1.0}):
        coded, actual = (
            create_plot(
                "contour",
                analysis_results=analyze_experiment(
                    runs, response_column="y", model="Temp * Cat + Time", analysis_type="coefficients", coding=coding
                ),
                factors_to_plot=["Temp", "Time"],
                hold_values=held,
            ).to_spec()
            for coding in ("auto", "actual")
        )
        np.testing.assert_allclose(_numbers(actual), _numbers(coded), rtol=1e-9)


@pytest.mark.parametrize("coding", ["auto", "actual"])
def test_a_number_fitted_as_a_category_is_held_at_its_coded_setting(coding: str) -> None:
    runs = _runs()
    analysis = analyze_experiment(
        runs, response_column="y", model="Temp + C(Time)", analysis_type="coefficients", coding=coding
    )
    oracle = smf.ols("y ~ Temp + C(Time)", runs).fit()
    for held, time in ((-1.0, 10.0), (0, 20.0), (1, 30.0)):
        trace = create_plot(
            "perturbation",
            analysis_results=analysis,
            design_data=runs.to_dict("records"),
            factors_to_plot=["Temp"],
            hold_values={"Time": held},
        ).to_spec()
        expected = float(oracle.predict(pd.DataFrame({"Temp": [200.0], "Time": [time]})).iloc[0])
        assert trace.panels[0].layers[0].data[-1]["predicted"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("ends", [(0.0, 2.0), (-20.0, 20.0), (0.001, 0.002), (1.0, 5.0)])
@pytest.mark.parametrize("reach", [1.0, 1.414, 2.0])
def test_the_runs_are_told_apart_from_the_coded_design(ends: tuple[float, float], reach: float) -> None:
    """With a range near the coded one, and with axial runs beyond the range the fit was coded by."""
    low, high = ends
    coded = pd.DataFrame({"Temp": [-1, 1, -1, 1, -reach, reach, 0, 0], "Time": [-1, -1, 1, 1, 0, 0, -reach, reach]})
    own = coded.assign(Temp=(low + high) / 2 + (high - low) / 2 * coded["Temp"], Time=20 + 10 * coded["Time"])
    results = {
        "coefficients": [{"term": "Intercept", "coefficient": 1.0}, {"term": "Temp", "coefficient": 2.0}],
        "factor_coding": {"Temp": {"low": low, "high": high}, "Time": {"low": 10.0, "high": 30.0}},
    }
    for runs in (coded, own):
        spec = create_plot(
            "contour",
            analysis_results=results,
            design_data=runs.astype(float).to_dict("records"),
            factors_to_plot=["Temp", "Time"],
        ).to_spec()
        assert spec.metadata["extent"] == pytest.approx({"Temp": reach, "Time": reach})
        drawn = [(row["x"], row["y"]) for row in spec.panels[0].layers[-1].data]
        placed = coded.drop_duplicates()
        np.testing.assert_allclose(sorted(drawn), sorted(placed.itertuples(index=False, name=None)), atol=0.021)


def test_the_run_is_named_in_the_units_it_was_given_in() -> None:
    hover = _spec("contour", _runs()).panels[0].layers[-1].data[0]["hover"]
    assert "Temp *: 150" in hover


def test_the_corners_of_a_square_and_a_cube_find_the_runs_in_their_own_units() -> None:
    region = {
        "kind": "box",
        "factors": [
            {"name": n, "type": "continuous", "low": lo, "high": hi}
            for n, lo, hi in (("P", 1, 5), ("Q", 2, 9), ("R", 0, 2))
        ],
    }
    runs = pd.DataFrame(list(itertools.product((1.0, 5.0), (2.0, 9.0), (0.0, 2.0))), columns=list("PQR"))
    runs["y"] = np.arange(8.0)
    options = {"design_data": runs.to_dict("records"), "response_column": "y", "region": region}
    cube = create_plot("cube_plot", factors_to_plot=list("PQR"), **options).to_spec()
    assert [corner["value"] for corner in cube.metadata["vertices"]] == list(range(8))
    square = create_plot("square_plot", factors_to_plot=["P", "Q"], **options).to_spec()
    assert [corner["value"] for corner in square.metadata["vertices"]] == [0.5, 2.5, 4.5, 6.5]


def test_the_canonical_axes_of_a_fit_in_actual_units_are_refused() -> None:
    with pytest.raises(ValueError, match="in actual units"):
        _spec("contour", _runs(), "actual", overlays=["stationary_point"])


def test_a_linear_blend_is_refused_beside_the_crossed_one() -> None:
    blends = pd.DataFrame({"A": [1, 0, 0, 0.5, 0.5, 0.0], "B": [0, 1, 0, 0.5, 0, 0.5], "C": [0, 0, 1, 0, 0.5, 0.5]})
    blends["y"] = [1.0, 2.0, 3.0, 1.6, 2.1, 2.4]
    analysis = analyze_experiment(blends, response_column="y", model="scheffe_linear", analysis_type="coefficients")
    with pytest.raises(ValueError, match="model of a blend"):
        create_plot("contour", analysis_results=analysis, factors_to_plot=["A", "B"]).to_spec()


@pytest.mark.parametrize("kind", ["contour", "prediction_variance", "cube_plot", "square_plot"])
def test_runs_in_units_that_nothing_explains_warn(kind: str) -> None:
    runs = pd.DataFrame(
        list(itertools.product((150.0, 200.0), (10.0, 30.0), (1.0, 3.0))), columns=["Temp", "Time", "pH"]
    )
    results = {"coefficients": [{"term": "Temp", "coefficient": 1.0}]} if kind == "contour" else None
    options = {"analysis_results": results, "response_column": "y", "factors_to_plot": ["Temp", "Time", "pH"]}
    with pytest.warns(UserWarning, match=r"they reach \{'Temp': 200\.0.*If they are in actual units"):
        create_plot(kind, design_data=runs.assign(y=1.0).to_dict("records"), **options).to_spec()
