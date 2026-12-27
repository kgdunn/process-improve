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


def test_a_step_without_a_prediction_is_a_gap_in_the_line_and_not_a_zero() -> None:
    steps = [
        {"step": 0, "coded": {"A": 0.0}, "predicted_response": 10.0},
        {"step": 1, "coded": {"A": 0.5}},
        {"step": 2, "coded": {}, "predicted_response": 12.0},
    ]
    response, settings = (
        create_plot("steepest_ascent_path", analysis_results={"steepest_path": {"steps": steps}}).to_spec().panels
    )
    assert [row["predicted"] for row in response.layers[0].data] == [10.0, None, 12.0]
    assert [row["coded_level"] for row in settings.layers[0].data] == [0.0, 0.5, None]


@pytest.mark.parametrize(
    ("limits", "used"),
    [
        ({"low": 8.0}, (8.0, 15.0)),  # the surface runs from 5 to 15
        ({"high": 12.0}, (5.0, 12.0)),
        ({"low": 20.0}, (20.0, 30.0)),
        ({"high": 1.0}, (-9.0, 1.0)),
        ({}, (5.0, 15.0)),
    ],
)
def test_a_limit_that_is_given_stands_and_the_other_is_the_model_s(limits: dict, used: tuple[float, float]) -> None:
    """A response to maximize scores (y - low) / (high - low), held between 0 and 1."""
    response = {**_fit(), "name": "y", "goal": "maximize", **limits}
    found = {"optimization": {"responses": [response]}, "factor_names": ["A", "B"]}
    spec = create_plot("desirability_contour", analysis_results=found).to_spec()
    assert spec.metadata["limits"] == {"y": pytest.approx(list(used))}
    low, high = used
    corner = 10.0 + 1 + 4
    drawn = spec.panels[0].layers[0].style["z_matrix"][-1][-1]
    assert drawn == pytest.approx(min(max((corner - low) / (high - low), 0.0), 1.0))


@pytest.mark.parametrize("at", [-1.0, 0.0, 0.5])
def test_the_steepest_path_goes_the_way_the_model_rises_where_the_others_are_held(at: float) -> None:
    """Of y = 1 + A + B + 2 A C the slopes are 1 + 2 C along A and 1 along B."""
    terms = [("Intercept", 1.0), ("A", 1.0), ("B", 1.0), ("A:C", 2.0)]
    fit = {
        "coefficients": [{"term": term, "coefficient": value} for term, value in terms],
        "model_summary": {"formula": "y ~ A + B + A:C"},
    }
    asked = {"analysis_results": fit, "factors_to_plot": ["A", "B"], "hold_values": {"C": at}}
    spec = create_plot("steepest_ascent_path", **asked).to_spec()
    slopes = {"A": 1 + 2 * at, "B": 1.0}
    assert spec.metadata["direction_vector"] == pytest.approx(slopes)
    size = (slopes["A"] ** 2 + slopes["B"] ** 2) ** 0.5
    last = [layer.data[-1]["coded_level"] for layer in spec.panels[1].layers]
    assert last == pytest.approx([5 * slope / size for slope in slopes.values()]), "ten steps of half a coded unit"
    assert spec.panels[0].layers[0].data[-1]["predicted"] == pytest.approx(1 + 5 * size)


def test_the_ridge_marks_where_it_passes_the_furthest_run() -> None:
    """The corners of a 3 by 3 factorial are the square root of 2 from its center, and the ridge goes to 1.5."""
    spec = _spec("ridge_trace")
    assert spec.metadata["furthest_run_radius"] == pytest.approx(2**0.5)
    assert [[line.value for line in panel.annotations] for panel in spec.panels] == [[pytest.approx(2**0.5)]] * 2
    wide = _spec("ridge_trace", design_data=[{"A": 0, "B": 0, "y": 1}, {"A": 1.6, "B": 0, "y": 1}])
    assert [panel.annotations for panel in wide.panels] == [[], []], "every radius drawn is within the runs"
    without = _spec("ridge_trace", design_data=None)
    assert (without.metadata["furthest_run_radius"], without.panels[0].annotations) == (None, [])
    assert _spec("ridge_trace", design_data=[{"A": "x", "B": 0}]).metadata["furthest_run_radius"] is None
    planned = [{"A": 0, "B": 0, "y": 1}, {"A": 1, "B": 0, "y": 2}, {"A": 1.4, "B": 0, "y": None}]
    assert _spec("ridge_trace", design_data=planned).metadata["furthest_run_radius"] == 1, "no result at 1.4"
