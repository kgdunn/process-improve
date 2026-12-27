"""The plots of one fit take one option in one way, and draw nothing where a value is missing."""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from process_improve.experiments.visualization.plots import create_plot

ROWS = [{"A": a, "B": b, "y": 10.0 + a + 4 * b} for a, b in itertools.product([-1, 0, 1], repeat=2)]
LABELS = {"A": "Temperature [degC]", "B": "Time [h]"}


def _fit(intercept: float = 10.0, a: float = 1.0, b: float = 4.0) -> dict[str, Any]:
    terms = [("Intercept", intercept), ("A", a), ("B", b)]
    return {
        "coefficients": [{"term": term, "coefficient": value} for term, value in terms],
        "model_summary": {"formula": "y ~ A + B"},
    }


def _spec(kind: str, **options: Any) -> Any:  # noqa: ANN401
    options = {"analysis_results": _fit(), "design_data": ROWS, "response_column": "y", **options}
    return create_plot(kind, **options).to_spec()


@pytest.mark.parametrize(
    "kind", ["surface_3d", "prediction_variance", "desirability_contour", "overlay", "square_plot"]
)
def test_a_plot_over_two_factors_names_its_axes_by_their_labels(kind: str) -> None:
    (panel,) = _spec(kind, factor_labels=LABELS).panels
    assert (panel.x_title, panel.y_title) == (LABELS["A"], LABELS["B"])
    (plain,) = _spec(kind).panels
    assert (plain.x_title, plain.y_title) == ("A", "B")


@pytest.mark.parametrize("kind", ["perturbation", "ridge_trace", "steepest_ascent_path"])
def test_a_line_for_each_factor_is_named_by_its_label(kind: str) -> None:
    lines = [layer.name for layer in _spec(kind, factor_labels={"A": LABELS["A"]}).panels[-1].layers]
    assert lines == [LABELS["A"], "B"]


def test_the_interaction_plot_names_its_factors_and_leaves_out_a_run_without_a_result() -> None:
    rows = [*ROWS, {"A": 2, "B": 1, "y": None}]
    spec = _spec("interaction", design_data=rows, factor_labels=LABELS)
    (panel,) = spec.panels
    assert spec.title == "Interaction Plot: Temperature [degC] x Time [h]"
    assert panel.x_title == LABELS["B"]
    assert [layer.name for layer in panel.layers] == [f"{LABELS['A']} = {level}" for level in (-1, 0, 1)]


def test_a_small_response_is_written_at_the_corners_of_the_square_as_on_the_cube() -> None:
    """Corners of 0.0007 to 0.0017 were all written 0.00."""
    spec = _spec("square_plot", analysis_results=_fit(0.0012, 0.0001, 0.0004), design_data=None)
    assert [row["text"] for row in spec.panels[0].layers[2].data] == ["0.0007", "0.0015", "0.0009", "0.0017"]
    larger = _spec("square_plot", analysis_results=_fit(1234.5, 0.0, 1234.5), design_data=None)
    assert [row["text"] for row in larger.panels[0].layers[2].data] == ["0.00", "2469.00", "0.00", "2469.00"]
