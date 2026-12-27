"""A square plot writes the response at each corner of the design, drawn by either adapter.

The points alone were drawn: the values were in the chart's data and in no text, so a reader of the
figure could not read the four responses the plot is for.
"""

from __future__ import annotations

from typing import Any

import pytest

from process_improve.experiments.visualization.plots import create_plot
from process_improve.visualization.adapters.echarts_adapter import EChartsAdapter
from process_improve.visualization.adapters.plotly_adapter import PlotlyAdapter

#: The response at each corner (A, B) of a 2^2 design, different at every corner.
CORNERS = {(-1, -1): 52.0, (1, -1): 74.0, (-1, 1): 62.0, (1, 1): 80.0}


def _written_by_plotly(spec: Any) -> dict[tuple[float, float], tuple[str, str]]:  # noqa: ANN401
    """Return, for each point of a trace that draws text, the text and where it sits beside the point."""
    (trace,) = [trace for trace in PlotlyAdapter().render(spec)["data"] if "text" in trace["mode"]]
    points = zip(trace["x"], trace["y"], strict=True)
    return dict(zip(points, zip(trace["text"], trace["textposition"], strict=True), strict=True))


def _written_by_echarts(spec: Any) -> dict[tuple[float, float], str]:  # noqa: ANN401
    """Return the label shown at each point of the series that shows labels."""
    (series,) = [series for series in EChartsAdapter().render(spec)["series"] if series.get("label", {}).get("show")]
    return {tuple(point["value"]): point["name"] for point in series["data"]}


@pytest.fixture
def spec() -> Any:  # noqa: ANN401
    runs = [{"A": a, "B": b, "y": y} for (a, b), y in CORNERS.items()]
    return create_plot("square_plot", design_data=runs, response_column="y").to_spec()


def test_each_corner_has_its_response_written_beside_it(spec: Any) -> None:  # noqa: ANN401
    plotly = _written_by_plotly(spec)
    assert {corner: float(text) for corner, (text, _) in plotly.items()} == CORNERS
    assert {corner: float(text) for corner, text in _written_by_echarts(spec).items()} == CORNERS


def test_a_value_is_written_inside_the_square(spec: Any) -> None:  # noqa: ANN401
    """Text above a top corner, or beside an outer edge, is cut off by the axes: each value sits towards the center."""
    inside = {(-1, -1): "top right", (1, -1): "top left", (-1, 1): "bottom right", (1, 1): "bottom left"}
    assert {corner: position for corner, (_, position) in _written_by_plotly(spec).items()} == inside


def test_the_values_are_not_a_second_entry_of_the_legend(spec: Any) -> None:  # noqa: ANN401
    (trace,) = [trace for trace in PlotlyAdapter().render(spec)["data"] if "text" in trace["mode"]]
    assert trace["showlegend"] is False
