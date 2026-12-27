"""A layer whose encoding asks for a log scale is drawn on a log axis by both adapters."""

from __future__ import annotations

from typing import Any

import pytest

from process_improve.visualization.adapters import EChartsAdapter, PlotlyAdapter
from process_improve.visualization.spec import Annotation, ChartSpec, Encoding, LayerSpec, PanelSpec
from process_improve.visualization.types import AnnotationType, MarkType, ScaleType

LOG = ScaleType.log
ROWS = [{"dose": 1.0, "count": 20.0}, {"dose": 10.0, "count": 300.0}, {"dose": 100.0, "count": 4000.0}]
ADAPTERS = (PlotlyAdapter, EChartsAdapter)


def _panel(rows: list[dict[str, Any]] = ROWS, mark: MarkType = MarkType.line, **options: Any) -> PanelSpec:  # noqa: ANN401
    x = Encoding("dose", scale=options.pop("x_scale", LOG), domain=options.pop("domain", None))
    y = Encoding("count", scale=options.pop("y_scale", LOG))
    layer = LayerSpec(mark, rows, x, y, name="Counts", style=options.pop("style", {}))
    return PanelSpec([layer], x_title="Dose", y_title="Count", **options)


def _line(value: float, axis: str = "y") -> Annotation:
    return Annotation(AnnotationType.reference_line, axis=axis, value=value, label="limit")


def test_both_axes_are_log_axes_and_the_data_stay_as_they_are() -> None:
    figure = PlotlyAdapter().render(ChartSpec([_panel()]))
    assert [figure["layout"][axis]["type"] for axis in ("xaxis", "yaxis")] == ["log", "log"]
    assert list(figure["data"][0]["y"]) == [20.0, 300.0, 4000.0]
    option = EChartsAdapter().render(ChartSpec([_panel()]))
    assert [option[axis]["type"] for axis in ("xAxis", "yAxis")] == ["log", "log"]
    assert option["series"][0]["data"] == [[1.0, 20.0], [10.0, 300.0], [100.0, 4000.0]]


def test_one_axis_alone_is_a_log_axis() -> None:
    panel = _panel(x_scale=ScaleType.linear)
    figure, option = PlotlyAdapter().render(ChartSpec([panel])), EChartsAdapter().render(ChartSpec([panel]))
    assert (figure["layout"]["xaxis"].get("type"), figure["layout"]["yaxis"]["type"]) == (None, "log")
    assert (option["xAxis"]["type"], option["yAxis"]["type"]) == ("value", "log")


def test_a_fixed_range_is_the_one_asked_for() -> None:
    """Plotly takes the range of a log axis in powers of ten, and ECharts takes it as it is."""
    spec = ChartSpec([_panel(domain=(0.1, 1000.0))])
    assert PlotlyAdapter().render(spec)["layout"]["xaxis"]["range"] == pytest.approx([-1, 3])
    axis = EChartsAdapter().render(spec)["xAxis"]
    assert (axis["min"], axis["max"]) == (0.1, 1000.0)


def test_a_line_and_its_label_are_at_their_value() -> None:
    """Plotly places a line at its value and a label at its power of ten; a line past the data widens ECharts' axis."""
    region = Annotation(
        AnnotationType.constraint_region, style={"x_min": 10.0, "x_max": 100.0, "y_min": 1.0, "y_max": 1e3}
    )
    spec = ChartSpec([_panel(annotations=[_line(1e5), _line(10.0, "x"), region])])
    layout = PlotlyAdapter().render(spec)["layout"]
    assert layout["shapes"][0]["y0"] == 1e5
    labels = layout["annotations"]
    assert [labels[0]["y"], labels[1]["x"], labels[2]["x"], labels[3]["y"]] == pytest.approx([5, 1, 2, 3])
    axis = EChartsAdapter().render(spec)["yAxis"]
    assert (axis["min"], axis["max"]) == pytest.approx((1.0, 1e5))
    within = EChartsAdapter().render(ChartSpec([_panel(annotations=[_line(300.0)])]))["yAxis"]
    assert "min" not in within, "a line among the data leaves the range to ECharts"


def test_panels_that_share_a_log_axis_share_its_decades() -> None:
    panels = [_panel(backend_hints={"share_y": True}), _panel([ROWS[0]], backend_hints={"share_y": True})]
    spec = ChartSpec(panels, layout="row")
    assert [PlotlyAdapter().render(spec)["layout"][axis]["type"] for axis in ("yaxis", "yaxis2", "xaxis2")] == [
        "log"
    ] * 3
    axes = EChartsAdapter().render(spec)["yAxis"]
    assert [(axis["type"], axis["min"], axis["max"]) for axis in axes] == [("log", 10.0, 10000.0)] * 2
    alone = _panel([{"dose": 1.0, "count": 100.0}], backend_hints={"share_y": True})
    axes = EChartsAdapter().render(ChartSpec([alone, alone], layout="row"))["yAxis"]
    assert (axes[0]["min"], axes[0]["max"]) == (100.0, 1000.0), "one value has a decade of room"


def test_the_second_axis_can_be_the_log_one() -> None:
    panel = _panel(y_scale=ScaleType.linear, secondary_y=True)
    second = LayerSpec(MarkType.line, ROWS, Encoding("dose"), Encoding("count", scale=LOG), style={"secondary_y": True})
    panel.layers.append(second)
    layout = PlotlyAdapter().render(ChartSpec([panel]))["layout"]
    assert (layout["yaxis"].get("type"), layout["yaxis2"]["type"]) == (None, "log")
    assert [axis["type"] for axis in EChartsAdapter().render(ChartSpec([panel]))["yAxis"]] == ["value", "log"]


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    ("panel", "what"),
    [
        (_panel([*ROWS, {"dose": 0.0, "count": 1.0}]), "The x axis 'Dose' .* layer 'Counts' has 0"),
        (_panel([*ROWS, {"dose": 1.0, "count": -2.5}]), "The y axis 'Count' .* layer 'Counts' has -2.5"),
        (_panel(annotations=[_line(0.0)]), "The y axis 'Count' .* a line or band has 0"),
        (_panel(domain=(0.0, 10.0)), "The x axis 'Dose' .* layer 'Counts' has 0"),
        (_panel(mark=MarkType.bar, style={"error_y": [30.0, None, 1.0]}), "layer 'Counts' has -10"),
        (
            _panel([{"dose": 1.0, "count": 1.0, "group": "a", "q_stats": [0, 1, 2, 3, 4]}], mark=MarkType.boxplot),
            "layer 'Counts' has 0",
        ),
    ],
)
def test_a_number_that_a_log_axis_cannot_place_is_refused_by_name(adapter: Any, panel: PanelSpec, what: str) -> None:  # noqa: ANN401
    with pytest.raises(ValueError, match=what):
        adapter().render(ChartSpec([panel]))


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("mark", [MarkType.contour, MarkType.surface])
def test_a_grid_on_a_log_scale_is_refused(adapter: Any, mark: MarkType) -> None:  # noqa: ANN401
    grid = {"x_grid": [1.0, 10.0], "y_grid": [1.0, 10.0], "z_matrix": [[1.0, 2.0], [3.0, 4.0]]}
    with pytest.raises(NotImplementedError, match=f"not implemented for a {mark.value} layer"):
        adapter().render(ChartSpec([_panel([], mark=mark, style=grid)]))
