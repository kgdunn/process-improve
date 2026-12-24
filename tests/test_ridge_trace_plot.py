# (c) Kevin Dunn, 2010-2026. MIT License.
"""The ridge trace draws the maximum of the fitted model on each sphere, with the other factors where they are held."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import analyze_experiment, optimize_responses
from process_improve.experiments.visualization.plots import create_plot


def _trace(terms: dict[str, float], factors: list[str], **options: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # noqa: ANN401
    """Return the radii, the response traced, and each factor's settings along the ridge, a column a factor."""
    results = {"coefficients": [{"term": term, "coefficient": value} for term, value in terms.items()]}
    spec = create_plot("ridge_trace", analysis_results=results, factors_to_plot=factors, **options).to_spec()
    return _read(spec)


def _read(spec: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # noqa: ANN401
    response, settings = spec.panels
    along = response.layers[0].data
    levels = np.array([[row["coded_level"] for row in layer.data] for layer in settings.layers]).T
    return np.array([row["radius"] for row in along]), np.array([row["response"] for row in along]), levels


@pytest.mark.parametrize("scale", [1.0, 1e-14, 1e14])
def test_a_first_order_ridge_is_the_path_of_steepest_ascent(scale: float) -> None:
    """On a sphere of radius r the maximum of b0 + b'x is b0 + r |b|, at x = r b / |b|, in any units of the response."""
    terms = {"Intercept": 10 * scale, "A": 3 * scale, "B": 4 * scale}
    radii, response, levels = _trace(terms, ["A", "B"])
    np.testing.assert_allclose(response, (10 + 5 * radii) * scale, rtol=1e-9)
    np.testing.assert_allclose(levels, np.outer(radii, [0.6, 0.8]), atol=1e-9)
    assert response[-1] == pytest.approx(17.5 * scale)


SECOND_ORDER = {
    "Intercept": 40.0,
    "A": 1.0,
    "B": -2.0,
    "C": 6.0,
    "A:B": 1.5,
    "A:C": -2.5,
    "I(A ** 2)": -3.0,
    "I(B ** 2)": -2.0,
    "I(C ** 2)": -1.0,
}


@pytest.mark.parametrize("held", [{}, {"C": 1.0}, {"C": -0.5}])
def test_the_ridge_is_the_maximum_with_the_other_factors_held(held: dict[str, float]) -> None:
    radii, response, levels = _trace(SECOND_ORDER, ["A", "B"], hold_values=held)
    np.testing.assert_allclose(np.linalg.norm(levels, axis=1), radii, atol=1e-9)

    def model(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        c = held.get("C", 0.0)
        return 40 + a - 2 * b + 6 * c + 1.5 * a * b - 2.5 * a * c - 3 * a**2 - 2 * b**2 - c**2

    np.testing.assert_allclose(response, model(levels[:, 0], levels[:, 1]), rtol=1e-12)
    angle = np.linspace(0, 2 * np.pi, 20_001)
    scanned = [model(r * np.cos(angle), r * np.sin(angle)).max() for r in radii]
    np.testing.assert_allclose(response, scanned, rtol=1e-7)


def test_the_ridge_of_a_fit_in_actual_units_is_the_coded_fits() -> None:
    runs = pd.DataFrame(
        list(itertools.product((150.0, 175.0, 200.0), (10.0, 20.0, 30.0), ("new", "old"))),
        columns=["Temp", "Time", "Cat"],
    )
    x, z = (runs["Temp"] - 175) / 25, (runs["Time"] - 20) / 10
    runs["y"] = 50 + 6 * x + 3 * z + 2 * x * z - 4 * x**2 - z**2 + 5 * x * (runs["Cat"] == "new")
    runs["y"] += np.random.default_rng(5).normal(0, 0.5, len(runs))
    model = "Temp * Time + Temp * Cat + I(Temp ** 2) + I(Time ** 2)"
    coded, actual = (
        _read(
            create_plot(
                "ridge_trace",
                analysis_results=analyze_experiment(
                    runs, response_column="y", model=model, analysis_type="coefficients", coding=coding
                ),
                factors_to_plot=["Temp", "Time"],
                hold_values={"Cat": "new"},
            ).to_spec()
        )
        for coding in ("auto", "actual")
    )
    for one, other in zip(coded, actual, strict=True):
        np.testing.assert_allclose(other, one, atol=1e-7)


def test_the_title_says_which_ridge_and_the_metadata_where_the_others_are_held() -> None:
    results = {"coefficients": [{"term": term, "coefficient": value} for term, value in SECOND_ORDER.items()]}
    spec = create_plot(
        "ridge_trace", analysis_results=results, factors_to_plot=["A", "B"], hold_values={"C": 1.0}
    ).to_spec()
    assert spec.title == "Ridge Trace of the Maximum Response"
    assert spec.metadata["hold_values"] == {"C": 1.0}


def test_a_term_beyond_second_order_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"second-order model.*I\(A \*\* 3\)"):
        _trace({"Intercept": 1.0, "A": 2.0, "I(A ** 3)": 1.0}, ["A"])


def test_a_categorical_factor_is_refused_as_the_ridge_analysis_refuses_it() -> None:
    """The catalyst was drawn at 0.47, between "new" and "old". Left out of the factors plotted, it is held at one."""
    runs = pd.DataFrame({"T": np.tile([-1.0, 0.0, 1.0], 8), "catalyst": np.repeat(["new", "old"], 12)})
    side = np.where(runs["catalyst"] == "old", 1.0, -1.0)
    runs["y"] = 50 + 3 * runs["T"] - 1.5 * runs["T"] ** 2 + 5 * side + runs["T"] * side
    fit = analyze_experiment(
        runs, response_column="y", model="y ~ T * catalyst + I(T ** 2)", analysis_type="coefficients"
    )
    words = "'catalyst' is 'new' at -1 and 'old' at \\+1, with no setting between them, and 'ridge_analysis' moves"
    with pytest.raises(ValueError, match=words):
        create_plot("ridge_trace", analysis_results=fit).to_spec()
    with pytest.raises(ValueError, match=words):
        optimize_responses([fit], method="ridge_analysis")
    options = {"factors_to_plot": ["T"], "hold_values": {"catalyst": 1.0}}
    radii, response, _ = _read(create_plot("ridge_trace", analysis_results=fit, **options).to_spec())
    np.testing.assert_allclose(response, 55 + 4 * radii - 1.5 * radii**2, rtol=1e-9)
