"""Tests for the generic boxplot visualization tool."""

from __future__ import annotations

import json

import numpy as np
import pytest

from process_improve.tool_spec import execute_tool_call, get_tool_specs
from process_improve.visualization.charts.boxplot import BoxPlot, BoxStats
from process_improve.visualization.tools import BoxplotInput
from process_improve.visualization.tools import boxplot as _boxplot


def boxplot(**kwargs):
    """Test-local convenience wrapper: build the pydantic input from kwargs.

    Lets the existing kwarg-style test call sites work unchanged after the
    ENG-04 / ENG-10 migration to ``input_model=`` on @tool_spec.
    """
    return _boxplot(BoxplotInput(**kwargs))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def grouped_data() -> list[dict]:
    """Two groups A (with outlier 50) and B (no outliers)."""
    return [{"row_id": f"obs_{i}", "lot": "A", "y": v} for i, v in enumerate([10, 11, 12, 13, 14, 15, 50])] + [
        {"row_id": f"obs_{i + 100}", "lot": "B", "y": v} for i, v in enumerate([5, 6, 7, 8, 9])
    ]


# ---------------------------------------------------------------------------
# Tool-registration
# ---------------------------------------------------------------------------


def test_boxplot_registered() -> None:
    """The boxplot tool is discovered by the global registry."""
    names = {s["name"] for s in get_tool_specs()}
    assert "boxplot" in names


def test_boxplot_dispatchable_via_execute_tool_call(grouped_data: list[dict]) -> None:
    """execute_tool_call routes to the boxplot function."""
    result = execute_tool_call(
        "boxplot",
        {"data": grouped_data, "value_columns": ["y"], "group_by": "lot"},
    )
    assert result["plot_type"] == "boxplot"


# ---------------------------------------------------------------------------
# Return shape
# ---------------------------------------------------------------------------


def test_return_shape(grouped_data: list[dict]) -> None:
    res = boxplot(
        data=grouped_data,
        value_columns=["y"],
        group_by="lot",
        id_column="row_id",
        link_group="L1",
    )
    assert set(res.keys()) == {
        "plot_type",
        "title",
        "data",
        "plotly",
        "echarts",
        "link_group",
        "point_ids",
    }
    assert res["plot_type"] == "boxplot"
    assert res["link_group"] == "L1"
    assert isinstance(res["data"]["quartiles"], list)
    assert isinstance(res["data"]["outliers"], list)


def test_output_json_serialisable(grouped_data: list[dict]) -> None:
    res = boxplot(data=grouped_data, value_columns=["y"], group_by="lot")
    json.dumps(res)  # raises if any non-JSON-safe objects slipped through


# ---------------------------------------------------------------------------
# Quartile math
# ---------------------------------------------------------------------------


def test_quartiles_match_numpy_percentile() -> None:
    """Quartiles must agree with numpy.percentile to machine epsilon."""
    values = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    data = [{"y": v} for v in values]
    res = boxplot(data=data, value_columns=["y"])
    qs = res["data"]["quartiles"][0]["q_stats"]
    expected_q1, expected_med, expected_q3 = np.percentile(values, [25, 50, 75])
    assert qs[1] == pytest.approx(float(expected_q1))
    assert qs[2] == pytest.approx(float(expected_med))
    assert qs[3] == pytest.approx(float(expected_q3))


def test_outliers_flagged_beyond_1p5_iqr() -> None:
    """Values beyond 1.5*IQR are flagged; inliers are not."""
    values = [10, 11, 12, 13, 14, 15, 50]  # 50 is an outlier
    data = [{"row_id": f"r{i}", "y": v} for i, v in enumerate(values)]
    res = boxplot(data=data, value_columns=["y"], id_column="row_id")
    outliers = res["data"]["outliers"]
    assert len(outliers) == 1
    assert outliers[0]["value"] == 50.0
    assert outliers[0]["id"] == "r6"
    # Whiskers fall on the inlier extrema.
    lower, _q1, _med, _q3, upper = res["data"]["quartiles"][0]["q_stats"]
    assert lower == 10.0
    assert upper == 15.0


def test_a_missing_value_is_left_out_of_the_box() -> None:
    """One missing value made every quartile NaN, so the box drew as nothing (#513); now it is skipped."""
    values = [10, None, 11, 12, 13, 14, 15, 50]
    data = [{"row_id": f"r{i}", "y": v} for i, v in enumerate(values)]
    res = boxplot(data=data, value_columns=["y"], id_column="row_id")
    present = [v for v in values if v is not None]
    q1, median, q3 = np.percentile(present, [25, 50, 75])
    assert res["data"]["quartiles"][0]["q_stats"] == pytest.approx([10.0, q1, median, q3, 15.0])
    # The outlier keeps its own id: dropping the missing row does not shift the ids along.
    assert res["data"]["outliers"] == [{"group": "y", "value": 50.0, "id": "r7"}]


def test_a_column_with_every_value_missing_returns_error() -> None:
    """A box needs at least one value; an all-missing column is refused by name rather than drawn empty."""
    res = boxplot(data=[{"y": None, "z": 1.0}, {"y": None, "z": 2.0}], value_columns=["y", "z"])
    assert res == {"error": "'y' has no values to plot: every value is missing."}


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------


def test_grouped_emits_one_box_per_group(grouped_data: list[dict]) -> None:
    res = boxplot(data=grouped_data, value_columns=["y"], group_by="lot")
    groups = [q["group"] for q in res["data"]["quartiles"]]
    assert groups == ["A", "B"]  # insertion order preserved


def test_ungrouped_emits_one_box_per_column() -> None:
    data = [
        {"x": 1, "z": 10},
        {"x": 2, "z": 20},
        {"x": 3, "z": 30},
    ]
    res = boxplot(data=data, value_columns=["x", "z"])
    groups = [q["group"] for q in res["data"]["quartiles"]]
    assert groups == ["x", "z"]


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def test_backend_echarts_omits_plotly(grouped_data: list[dict]) -> None:
    res = boxplot(
        data=grouped_data,
        value_columns=["y"],
        group_by="lot",
        backend="echarts",
    )
    assert res["plotly"] is None
    assert res["echarts"] is not None


def test_backend_plotly_omits_echarts(grouped_data: list[dict]) -> None:
    res = boxplot(
        data=grouped_data,
        value_columns=["y"],
        group_by="lot",
        backend="plotly",
    )
    assert res["echarts"] is None
    assert res["plotly"] is not None


def test_both_backends_render_one_chart_spec(grouped_data: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool builds the ChartSpec once and renders it twice, rather than once per backend plus once (#513)."""
    built = []
    to_spec = BoxPlot.to_spec

    def counting(chart: BoxPlot):
        built.append(chart)
        return to_spec(chart)

    monkeypatch.setattr(BoxPlot, "to_spec", counting)
    res = boxplot(data=grouped_data, value_columns=["y"], group_by="lot", backend="both")
    assert len(built) == 1
    assert res["plotly"]["data"][0]["type"] == "box"
    assert res["echarts"]["series"][0]["type"] == "boxplot"


# ---------------------------------------------------------------------------
# Rendered ECharts / Plotly shape
# ---------------------------------------------------------------------------


def test_echarts_has_boxplot_and_scatter_series(grouped_data: list[dict]) -> None:
    res = boxplot(
        data=grouped_data,
        value_columns=["y"],
        group_by="lot",
        id_column="row_id",
        show_points=True,
    )
    types = [s["type"] for s in res["echarts"]["series"]]
    assert "boxplot" in types
    assert "scatter" in types  # outlier overlay
    box_series = next(s for s in res["echarts"]["series"] if s["type"] == "boxplot")
    # ECharts boxplot data is the raw five-number summary per category.
    assert box_series["data"] == [[10.0, 11.5, 13.0, 14.5, 15.0], [5.0, 6.0, 7.0, 8.0, 9.0]]


def test_echarts_x_axis_uses_group_categories(grouped_data: list[dict]) -> None:
    res = boxplot(data=grouped_data, value_columns=["y"], group_by="lot")
    x_axis = res["echarts"]["xAxis"]
    assert x_axis["type"] == "category"
    assert x_axis["data"] == ["A", "B"]


def test_plotly_is_box_trace(grouped_data: list[dict]) -> None:
    res = boxplot(data=grouped_data, value_columns=["y"], group_by="lot")
    assert res["plotly"]["data"][0]["type"] == "box"


# ---------------------------------------------------------------------------
# Linking metadata
# ---------------------------------------------------------------------------


def test_link_group_injects_brush_and_marker(grouped_data: list[dict]) -> None:
    res = boxplot(
        data=grouped_data,
        value_columns=["y"],
        group_by="lot",
        id_column="row_id",
        link_group="lots",
    )
    option = res["echarts"]
    assert option["__link_group"] == "lots"
    assert "brush" in option
    assert "brush" in option["toolbox"]["feature"]


def test_link_group_point_ids_carry_outlier_id(grouped_data: list[dict]) -> None:
    res = boxplot(
        data=grouped_data,
        value_columns=["y"],
        group_by="lot",
        id_column="row_id",
        link_group="lots",
    )
    assert res["point_ids"] == ["obs_6"]


def test_no_link_group_no_brush(grouped_data: list[dict]) -> None:
    res = boxplot(data=grouped_data, value_columns=["y"], group_by="lot")
    option = res["echarts"]
    assert "__link_group" not in option
    assert "brush" not in option
    assert res["point_ids"] == []


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_empty_data_returns_error() -> None:
    assert "error" in boxplot(data=[], value_columns=["y"])


def test_empty_value_columns_returns_error() -> None:
    res = boxplot(data=[{"y": 1}], value_columns=[])
    assert "error" in res
    assert "value_columns" in res["error"]


def test_missing_value_column_returns_error() -> None:
    res = boxplot(data=[{"x": 1}], value_columns=["nope"])
    assert "error" in res
    assert "nope" in res["error"]


def test_missing_id_column_returns_error() -> None:
    res = boxplot(data=[{"y": 1}], value_columns=["y"], id_column="missing")
    assert "error" in res
    assert "missing" in res["error"]


def test_missing_group_by_returns_error() -> None:
    res = boxplot(data=[{"y": 1}], value_columns=["y"], group_by="missing")
    assert "error" in res
    assert "missing" in res["error"]


def test_rows_without_a_group_label_leave_nothing_to_plot() -> None:
    """Grouping drops rows whose label is missing; when that is every row, the tool says so."""
    res = boxplot(data=[{"g": None, "y": 1.0}, {"g": None, "y": 2.0}], value_columns=["y"], group_by="g")
    assert res == {"error": "no non-empty groups to plot"}


def test_non_numeric_values_return_error() -> None:
    """A value column that cannot be read as numbers comes back as the tool's error, not an exception."""
    res = boxplot(data=[{"y": "x"}, {"y": "z"}], value_columns=["y"])
    assert res == {"error": "could not convert string to float: 'x'"}


# ---------------------------------------------------------------------------
# Chart class direct usage
# ---------------------------------------------------------------------------


def test_chart_class_round_trip() -> None:
    """BoxPlot is usable directly from notebooks without the tool wrapper."""
    chart = BoxPlot(
        boxes=[
            BoxStats(group="A", q_stats=[1, 2, 3, 4, 5]),
            BoxStats(group="B", q_stats=[2, 3, 4, 5, 6]),
        ],
        title="demo",
        y_title="y",
        x_title="group",
    )
    spec = chart.to_spec()
    assert spec.plot_type == "boxplot"
    assert len(spec.panels) == 1
    # Rendering works without raising.
    assert chart.to_echarts()["series"][0]["type"] == "boxplot"
    assert chart.to_plotly()["data"][0]["type"] == "box"


def test_each_box_says_what_its_whiskers_leave_out() -> None:
    """The whiskers of these values end at 2 and 9; the group runs from 2 to 40."""
    values = [2.0, 4.0, 5.0, 6.0, 7.0, 9.0, 40.0, None]
    rows = [{"lot": "a", "w": value} for value in values] + [{"lot": None, "w": 1.0}]
    asked = {"data": rows, "value_columns": ["w"], "group_by": "lot", "show_points": False}
    data = execute_tool_call("boxplot", asked)["data"]
    (box,) = data["quartiles"]
    ordered = sorted(value for value in values if value is not None)
    # The quartiles by linear interpolation: at places 0.25 (n - 1) and 0.75 (n - 1) of the ordered values, from 0.
    q1, q3 = (ordered[1] + ordered[2]) / 2, (ordered[4] + ordered[5]) / 2
    inside = [value for value in ordered if q1 - 1.5 * (q3 - q1) <= value <= q3 + 1.5 * (q3 - q1)]
    assert box["q_stats"] == pytest.approx([inside[0], q1, 6.0, q3, inside[-1]])
    assert (box["minimum"], box["maximum"]) == (2.0, 40.0)
    assert (box["n_values"], box["n_missing"], box["n_beyond_whiskers"]) == (7, 1, 1)
    assert "numpy.percentile" in data["quartile_method"]
    assert (data["n_not_drawn"], data["n_without_a_group"]) == (1, 1)
    drawn = execute_tool_call("boxplot", {**asked, "show_points": True})["data"]
    assert drawn["n_not_drawn"] == 0


def test_the_tool_does_not_call_the_whisker_ends_a_five_number_summary() -> None:
    (told,) = [spec["description"] for spec in get_tool_specs() if spec["name"] == "boxplot"]
    assert "five-number" not in told
    assert "lower whisker end" in told
