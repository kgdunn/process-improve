"""What the chart adapters set on an axis and on a chart (#1616).

The ECharts adapter fits a value axis to its data and widens it to the lines drawn on it, writes its titles beside
the axes, names the layers in a legend, draws a contour as a heat map with a color scale, and draws a 3D surface and
a wireframe's lines. Both adapters honour an ``Encoding.domain``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import analyze_experiment
from process_improve.experiments.visualization.plots.registry import create_plot
from process_improve.visualization.adapters.echarts_adapter import EChartsAdapter, _grid_labels, _grid_place, _round_out
from process_improve.visualization.adapters.plotly_adapter import PlotlyAdapter
from process_improve.visualization.colors import CANNOT_RUN_FILL, ECHARTS_VISUAL_MAP_COLORS
from process_improve.visualization.spec import (
    Annotation,
    ChartSpec,
    Encoding,
    LayerSpec,
    PanelSpec,
    constraint_region,
    significance_threshold,
)
from process_improve.visualization.types import AnnotationType, MarkType, ScaleType


def _layer(mark: MarkType, ys: list, *, name: str = "", xs: list | None = None, **style: object) -> LayerSpec:
    """Return a layer of points at ``xs`` (0, 1, ... by default) and ``ys``."""
    xs = list(range(len(ys))) if xs is None else xs
    return LayerSpec(
        mark=mark,
        data=[{"x": x, "y": y} for x, y in zip(xs, ys, strict=True)],
        x=Encoding(field="x"),
        y=Encoding(field="y"),
        name=name,
        style=dict(style),
    )


def _echarts(*layers: LayerSpec, annotations: list[Annotation] | None = None, **panel: object) -> dict:
    """Render one panel of the layers in ECharts."""
    spec = PanelSpec(layers=list(layers), annotations=annotations or [], x_title="X", y_title="Y", **panel)
    return EChartsAdapter().render(ChartSpec(panels=[spec]))


# ---------------------------------------------------------------------------
# A value axis: fitted to the data, widened to its lines, from zero for bars
# ---------------------------------------------------------------------------


class TestValueAxis:
    def test_a_threshold_beyond_the_bars_widens_the_axis_to_round_numbers(self) -> None:
        option = _echarts(_layer(MarkType.bar, [0.39, 0.2, 0.1]), annotations=[significance_threshold(1.272)])
        assert (option["yAxis"]["min"], option["yAxis"]["max"]) == (0.0, 1.4)
        assert "scale" not in option["yAxis"]  # bars start at zero

    def test_an_axis_is_rounded_out_by_less_than_a_tenth_of_its_span(self) -> None:
        """A tenth of the span's power of ten: half of it doubled 0 to 10.71 into 0 to 15."""
        assert _round_out(-0.05, 1.05) == (-0.1, 1.1)
        assert _round_out(0.0, 10.71) == (0.0, 11.0)
        assert _round_out(14.3, 24.4) == (14.0, 25.0)
        for low, high in [(0.0012, 0.0099), (-3.7, 95.2), (12345.0, 12999.0)]:
            new_low, new_high = _round_out(low, high)
            assert 0 <= low - new_low < (high - low) / 10
            assert 0 <= new_high - high < (high - low) / 10

    def test_a_line_below_the_points_widens_the_axis_down(self) -> None:
        line = Annotation(annotation_type=AnnotationType.reference_line, axis="y", value=10.0)
        option = _echarts(_layer(MarkType.scatter, [40.0, 50.0, 56.0]), annotations=[line])
        assert option["yAxis"]["scale"] is True
        assert option["yAxis"]["min"] <= 10.0 - 0.05 * 46
        assert option["yAxis"]["max"] >= 56.0

    def test_lines_within_the_data_leave_the_range_to_echarts(self) -> None:
        line = Annotation(annotation_type=AnnotationType.reference_line, axis="x", value=1.0)
        option = _echarts(_layer(MarkType.scatter, [40.0, 50.0, 56.0]), annotations=[line])
        assert {"min", "max"}.isdisjoint(option["xAxis"])
        assert {"min", "max"}.isdisjoint(option["yAxis"])
        assert option["xAxis"]["scale"] is True

    def test_a_band_and_a_region_count_as_lines(self) -> None:
        band = Annotation(annotation_type=AnnotationType.reference_band, axis="y", value=60.0, value_end=70.0)
        option = _echarts(_layer(MarkType.line, [40.0, 50.0]), annotations=[band, constraint_region(x_min=-5, x_max=0)])
        assert option["yAxis"]["max"] >= 70.0
        assert option["xAxis"]["min"] <= -5.0

    def test_error_bars_and_boxes_are_part_of_the_data(self) -> None:
        bars = _layer(MarkType.bar, [1.0, 2.0], error_y=[0.5, None])
        option = _echarts(bars, annotations=[significance_threshold(0.1)])
        assert {"min", "max"}.isdisjoint(option["yAxis"])  # the line is within the bars, which start at zero
        box = LayerSpec(mark=MarkType.boxplot, data=[{"group": "a", "q_stats": [1.0, 2.0, 3.0, 4.0, 9.0]}])
        line = Annotation(annotation_type=AnnotationType.reference_line, axis="y", value=8.0)
        assert {"min", "max"}.isdisjoint(_echarts(box, annotations=[line])["yAxis"])

    def test_the_second_y_axis_is_fitted_to_its_own_layers(self) -> None:
        bars = _layer(MarkType.bar, [3.0, 2.0])
        cumulative = _layer(MarkType.line, [60.0, 100.0], secondary_y=True)
        option = _echarts(bars, cumulative, annotations=[significance_threshold(5.0)], secondary_y=True)
        first, second = option["yAxis"]
        assert "scale" not in first
        assert first["max"] >= 5.0
        assert second["scale"] is True
        assert {"min", "max"}.isdisjoint(second)

    def test_the_issue_s_pareto_chart_shows_both_margins(self) -> None:
        """No effect is significant: the bars end near 0.39, the margins at 0.63 and 1.27 (#1616)."""

        runs = [(a, b, c, d) for d in (-1, 1) for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)]
        frame = pd.DataFrame(runs, columns=list("ABCD")).astype(float)
        frame["y"] = [50.3, 49.6, 50.9, 50.1, 49.8, 50.4, 50.0, 49.7, 50.2, 49.9, 50.6, 50.1, 49.5, 50.3, 50.2, 49.9]
        found = analyze_experiment(
            frame, response_column="y", model="y ~ A*B*C*D", analysis_type=["effects", "lenth_method"]
        )
        option = create_plot("pareto", analysis_results=found).to_echarts()
        margins = [item["yAxis"] for item in option["series"][0]["markLine"]["data"] if "yAxis" in item]
        assert option["yAxis"][0]["min"] == 0.0
        assert max(margins) < option["yAxis"][0]["max"]

    def test_panels_that_share_a_response_axis_end_at_round_numbers(self) -> None:
        def panel(values: list[float]) -> PanelSpec:
            return PanelSpec(layers=[_layer(MarkType.line, values)], backend_hints={"share_y": "response"})

        option = EChartsAdapter().render(ChartSpec(panels=[panel([37.9, 44.0]), panel([48.0, 54.1])], columns=2))
        assert [(axis["min"], axis["max"]) for axis in option["yAxis"]] == [(37.0, 55.0)] * 2

    def test_a_shared_axis_takes_in_the_lines_and_leaves_a_domain(self) -> None:
        line = Annotation(annotation_type=AnnotationType.reference_line, axis="y", value=70.0)
        fixed = _layer(MarkType.line, [48.0, 54.1])
        fixed.y = Encoding(field="y", domain=(0.0, 100.0))
        panels = [
            PanelSpec(layers=[_layer(MarkType.line, [37.9, 44.0])], annotations=[line], backend_hints={"share_y": 1}),
            PanelSpec(layers=[_layer(MarkType.line, [48.0, 54.1])], backend_hints={"share_y": 1}),
            PanelSpec(layers=[fixed], backend_hints={"share_y": 1}),
        ]
        option = EChartsAdapter().render(ChartSpec(panels=panels, columns=3))
        assert [(axis["min"], axis["max"]) for axis in option["yAxis"]] == [(36.0, 72.0)] * 2 + [(0.0, 100.0)]


# ---------------------------------------------------------------------------
# Encoding.domain, in both adapters
# ---------------------------------------------------------------------------


class TestDomain:
    @staticmethod
    def _panel(**panel: object) -> PanelSpec:
        layer = _layer(MarkType.scatter, [1.0, 2.0])
        layer.x = Encoding(field="x", domain=(-2.0, 5.0))
        layer.y = Encoding(field="y", domain=(0.0, 10.0))
        line = Annotation(annotation_type=AnnotationType.reference_line, axis="y", value=50.0)
        return PanelSpec(layers=[layer], annotations=[line], **panel)

    def test_echarts_takes_the_domain_over_the_data_and_the_lines(self) -> None:
        option = EChartsAdapter().render(ChartSpec(panels=[self._panel()]))
        assert (option["xAxis"]["min"], option["xAxis"]["max"]) == (-2.0, 5.0)
        assert (option["yAxis"]["min"], option["yAxis"]["max"]) == (0.0, 10.0)

    def test_echarts_in_a_figure_of_several_panels(self) -> None:
        option = EChartsAdapter().render(ChartSpec(panels=[self._panel(), self._panel()], columns=2))
        assert [(axis["min"], axis["max"]) for axis in option["yAxis"]] == [(0.0, 10.0)] * 2

    def test_plotly_fixes_the_range(self) -> None:
        figure = PlotlyAdapter().render(ChartSpec(panels=[self._panel()]))
        assert list(figure["layout"]["xaxis"]["range"]) == [-2.0, 5.0]
        assert list(figure["layout"]["yaxis"]["range"]) == [0.0, 10.0]

    def test_plotly_on_the_first_of_two_y_axes_and_in_a_figure_of_several(self) -> None:
        figure = PlotlyAdapter().render(ChartSpec(panels=[self._panel(secondary_y=True)]))
        assert list(figure["layout"]["yaxis"]["range"]) == [0.0, 10.0]
        assert "range" not in figure["layout"].get("yaxis2", {})
        several = PlotlyAdapter().render(ChartSpec(panels=[self._panel(), self._panel()], columns=2))
        assert list(several["layout"]["yaxis2"]["range"]) == [0.0, 10.0]

    def test_a_layer_on_the_second_axis_does_not_fix_the_first(self) -> None:
        layer = _layer(MarkType.line, [1.0, 2.0], secondary_y=True)
        layer.y = Encoding(field="y", domain=(0.0, 100.0))
        option = _echarts(_layer(MarkType.bar, [3.0, 4.0]), layer, secondary_y=True)
        assert {"min", "max"}.isdisjoint(option["yAxis"][0])
        assert {"min", "max"}.isdisjoint(option["yAxis"][1])

    def test_without_a_domain_plotly_leaves_the_range_to_itself(self) -> None:
        """Plotly's autorange takes in the lines, which are shapes on the axes."""
        layer = _layer(MarkType.bar, [0.4])
        figure = PlotlyAdapter().render(ChartSpec(panels=[PanelSpec(layers=[layer])]))
        assert "range" not in figure["layout"]["yaxis"]


# ---------------------------------------------------------------------------
# Titles beside the axes, and a legend
# ---------------------------------------------------------------------------


class TestTitlesAndLegend:
    def test_the_titles_are_centered_beside_the_axes_past_their_labels(self) -> None:
        option = _echarts(_layer(MarkType.scatter, [1000.5, 2000.25]))
        assert option["xAxis"]["nameLocation"] == option["yAxis"]["nameLocation"] == "middle"
        assert option["yAxis"]["nameGap"] >= 7 * len("2e+03")

    def test_the_title_clears_ticks_written_to_more_places_than_the_ends(self) -> None:
        """An axis from 0 to 1 is labelled 0.2, 0.4, ...: three characters, where its ends are one."""
        layer = _layer(MarkType.scatter, [0.3, 0.7])
        layer.y = Encoding(field="y", domain=(0.0, 1.0))
        assert _echarts(layer)["yAxis"]["nameGap"] >= 7 * len("0.2") + 14
        assert _echarts(_layer(MarkType.scatter, [12000.0, 25000.0]))["yAxis"]["nameGap"] >= 7 * len("25,000") + 14

    def test_a_slanted_category_label_moves_the_title_down(self) -> None:
        terms = [f"A·B·{i}" for i in range(12)]
        layer = _layer(MarkType.bar, [1.0] * 12, xs=terms)
        layer.x = Encoding(field="x", scale=ScaleType.category)
        option = _echarts(layer, backend_hints={"label_every_category": "x"})
        assert option["xAxis"]["axisLabel"]["rotate"] == 45
        assert option["xAxis"]["nameGap"] > 30

    def test_two_named_layers_are_named_in_a_legend(self) -> None:
        option = _echarts(_layer(MarkType.bar, [1.0], name="Positive"), _layer(MarkType.line, [2.0], name="Total"))
        assert option["legend"]["data"] == ["Positive", "Total"]

    def test_a_legend_shows_each_layer_in_its_own_color_and_the_plot_starts_below_it(self) -> None:
        """A series' color at its own level is its legend's: each point's, or the line's, was not."""
        blue = "#2563EB"
        option = _echarts(
            _layer(MarkType.scatter, [1.0, 2.0], name="Residuals", colors=[blue, blue]),
            _layer(MarkType.bar, [1.0, 2.0], name="Effects", colors=["#111111", "#222222"]),
            _layer(MarkType.line, [1.0, 2.0], name="Limit"),
        )
        points, bars, line = option["series"]
        assert points["itemStyle"]["color"] == blue
        assert bars["itemStyle"]["color"] == "#111111"
        assert line["itemStyle"]["color"] == line["lineStyle"]["color"]
        assert option["grid"]["top"] == 84  # below the legend, with room for a vertical line's label
        assert "top" not in _echarts(_layer(MarkType.line, [1.0, 2.0]))["grid"]

    def test_one_name_needs_no_legend(self) -> None:
        hidden = _layer(MarkType.scatter, [1.0], name="labels", show_legend=False)
        assert "legend" not in _echarts(
            _layer(MarkType.line, [2.0], name="Total"), hidden, _layer(MarkType.line, [3.0])
        )

    def test_the_layers_of_one_name_in_several_panels_are_one_entry(self) -> None:
        def panel() -> PanelSpec:
            return PanelSpec(
                layers=[_layer(MarkType.scatter, [1.0], name="Runs"), _layer(MarkType.line, [1.0], name="Fit")]
            )

        option = EChartsAdapter().render(ChartSpec(panels=[panel(), panel()], columns=2))
        assert option["legend"]["data"] == ["Runs", "Fit"]
        assert option["grid"][0]["top"] == "12.0%"  # room for the legend below the title

    def test_the_legend_s_room_is_taken_once_not_from_every_row(self) -> None:
        """Five rows of panels: each was 12% of the height down and 20% short, which left none of them any."""
        panels = [
            PanelSpec(layers=[_layer(MarkType.scatter, [1.0], name="Runs"), _layer(MarkType.line, [1.0], name="Fit")])
        ]
        option = EChartsAdapter().render(ChartSpec(panels=panels * 5, columns=1))
        assert [float(grid["height"][:-1]) for grid in option["grid"]] == pytest.approx([3.2] * 5)
        assert [float(grid["top"][:-1]) for grid in option["grid"]] == pytest.approx([12.0, 31.2, 50.4, 69.6, 88.8])


# ---------------------------------------------------------------------------
# A contour, drawn as a heat map on the grid's categories
# ---------------------------------------------------------------------------


class TestContour:
    @staticmethod
    def _option(*extra: LayerSpec, annotations: list[Annotation] | None = None) -> dict:
        grid = np.linspace(-1.0, 1.0, 5).tolist()
        z = [[x + y for x in grid] for y in grid]
        contour = LayerSpec(
            mark=MarkType.contour, data=[], name="Response", style={"x_grid": grid, "y_grid": grid, "z_matrix": z}
        )
        return _echarts(contour, *extra, annotations=annotations)

    def test_a_contour_has_a_color_scale_on_its_own_series(self) -> None:
        mask = LayerSpec(
            mark=MarkType.contour,
            data=[],
            name="Cannot be run",
            style={
                "x_grid": [-1.0, 1.0],
                "y_grid": [-1.0, 1.0],
                "z_matrix": [[1.0, -1.0], [-1.0, -1.0]],
                "contours": {"type": "constraint", "operation": "<=", "value": 0},
            },
        )
        option = self._option(mask)
        assert (option["visualMap"]["min"], option["visualMap"]["max"]) == (-2.0, 2.0)
        assert option["visualMap"]["seriesIndex"] == 0
        assert option["visualMap"]["inRange"]["color"] == ECHARTS_VISUAL_MAP_COLORS
        assert option["series"][1]["itemStyle"]["color"] == CANNOT_RUN_FILL
        assert option["series"][1]["data"] == [[0.0, 0.0, 1]]  # the mask's cell at (-1, -1), by index on the grid

    def test_the_grid_is_labelled_to_the_places_its_step_needs(self) -> None:
        option = self._option()
        assert option["xAxis"]["type"] == option["yAxis"]["type"] == "category"
        assert option["xAxis"]["data"] == ["-1.0", "-0.5", "0.0", "0.5", "1.0"]
        assert option["series"][0]["data"][:2] == [[0.0, 0.0, -2.0], [1.0, 0.0, -1.5]]

    def test_runs_and_lines_are_placed_by_their_index_on_the_grid(self) -> None:
        runs = _layer(MarkType.scatter, [0.0, None], xs=[0.25, 1.0], name="Runs", hover_field="x")
        line = Annotation(annotation_type=AnnotationType.reference_line, axis="x", value=0.0)
        band = Annotation(annotation_type=AnnotationType.reference_band, axis="y", value=-1.0, value_end=0.5)
        option = self._option(runs, annotations=[line, band])
        assert [item["value"] for item in option["series"][1]["data"]] == [[2.5, 2.0], [4.0, None]]
        assert option["series"][0]["markLine"]["data"][0]["xAxis"] == 2.0
        assert [end["yAxis"] for end in option["series"][0]["markArea"]["data"][0]] == [0.0, 3.0]

    def test_runs_beyond_the_grid_are_kept_by_the_zoom(self) -> None:
        """The toolbox's zoom left out each run jittered past the grid's first or last point."""
        runs = _layer(MarkType.scatter, [-1.1, 0.0], xs=[1.05, 0.0], name="Runs")
        option = self._option(runs)
        assert option["toolbox"]["feature"]["dataZoom"] == {"filterMode": "none"}
        assert option["series"][1]["data"] == [[4.1, -0.2], [2.0, 2.0]]

    def test_a_bar_on_a_grid_keeps_its_values(self) -> None:
        assert self._option(_layer(MarkType.bar, [1.0, 2.0], name="Bars"))["series"][1]["data"] == [1.0, 2.0]

    def test_grid_labels_are_within_a_quarter_step_and_differ(self) -> None:
        assert _grid_labels([0.5, 1.5, 2.5, 3.5]) == ["0.5", "1.5", "2.5", "3.5"]  # not 0, 2, 2, 4
        assert _grid_labels([-0.45, -0.35, -0.25, -0.15]) == ["-0.45", "-0.35", "-0.25", "-0.15"]
        assert _grid_labels(np.linspace(-1.0, 1.0, 50).tolist())[:3] == ["-1.00", "-0.96", "-0.92"]
        assert _grid_labels([0.37]) == ["0.37"]

    def test_a_contour_of_lines_without_limits_draws_eight_levels(self) -> None:
        """Levels at 1/9 to 8/9 of the way along a grid of tenths: each is drawn at the grid point nearest to it."""
        grid = np.linspace(0.0, 1.0, 11).tolist()
        style = {"x_grid": grid, "y_grid": [0.0, 1.0], "z_matrix": [grid, grid], "contours_coloring": "lines"}
        option = _echarts(LayerSpec(mark=MarkType.contour, data=[], name="y", color="#123456", style=style))
        assert sorted({x for x, _, _ in option["series"][0]["data"]}) == [1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0]
        assert option["series"][0]["itemStyle"]["color"] == "#123456"
        assert "visualMap" not in option
        missing = {**style, "z_matrix": [[None] * 11] * 2}
        assert _echarts(LayerSpec(mark=MarkType.contour, data=[], style=missing))["series"][0]["data"] == []

    def test_a_heatmap_of_names_keeps_them(self) -> None:
        heatmap = LayerSpec(
            mark=MarkType.heatmap,
            data=[],
            style={"x_grid": ["A", "B"], "y_grid": ["temperature", "B"], "z_matrix": [[1.0, 0.5], [0.5, 1.0]]},
        )
        option = _echarts(heatmap)
        assert option["yAxis"]["data"] == ["temperature", "B"]
        assert option["yAxis"]["nameGap"] >= 7 * len("temperature")
        assert option["series"][0]["data"][0] == ["A", "temperature", 1.0]

    def test_the_issue_s_contour_plot_has_a_color_scale(self) -> None:
        fit = {
            "coefficients": [
                {"term": "Intercept", "coefficient": 50.0},
                {"term": "A", "coefficient": 5.0},
                {"term": "B", "coefficient": -3.0},
                {"term": "I(A ** 2)", "coefficient": -4.0},
            ]
        }
        option = create_plot("contour", analysis_results=fit, factors_to_plot=["A", "B"]).to_echarts()
        assert [series["type"] for series in option["series"]] == ["heatmap"]
        assert option["visualMap"]["seriesIndex"] == 0


# ---------------------------------------------------------------------------
# 3D: a surface over its grid, and a wireframe's lines and labels
# ---------------------------------------------------------------------------


class TestGridPlaces:
    """A grid's cells by their index, and a run or a line between the two grid points it lies between (#1749)."""

    @staticmethod
    def _heatmap(x_grid: list, y_grid: list, **style: object) -> LayerSpec:
        z_matrix = [[float(i * len(x_grid) + j) for j in range(len(x_grid))] for i in range(len(y_grid))]
        return LayerSpec(
            mark=MarkType.heatmap, data=[], style={"x_grid": x_grid, "y_grid": y_grid, "z_matrix": z_matrix, **style}
        )

    def test_an_uneven_grid_draws_each_cell_once_and_places_runs_between_its_points(self) -> None:
        option = _echarts(self._heatmap([1, 2, 10], [0, 1]), _layer(MarkType.scatter, [0, 1], xs=[2.0, 6.0]))
        cells, runs = option["series"][0]["data"], option["series"][1]["data"]
        assert sorted(x for x, _, _ in cells) == [0, 0, 1, 1, 2, 2], "x = 2 is the second category, not empty"
        assert [x for x, _ in runs] == [1.0, 1.5], "6 is halfway from 2 to 10"

    def test_a_grid_with_a_value_twice_draws_each_cell_once(self) -> None:
        option = _echarts(self._heatmap([1, 2, 2, 3], [0, 1]))
        assert sorted(x for x, _, _ in option["series"][0]["data"]) == [0, 0, 1, 1, 2, 2, 3, 3]

    def test_a_falling_grid_places_runs_by_its_own_order(self) -> None:
        option = _echarts(self._heatmap([0, 1], [30, 20, 0]), _layer(MarkType.scatter, [25.0, 10.0, 40.0]))
        assert [y for _, y in option["series"][1]["data"]] == [0.5, 1.5, -1.0], "beyond the ends the end steps go on"

    def test_names_beside_numbers_leave_the_names_and_place_the_numbers(self) -> None:
        runs = _layer(MarkType.scatter, [30.0], xs=["B"])
        option = _echarts(self._heatmap(["A", "B"], [10, 20, 40]), runs)
        assert option["xAxis"]["data"] == ["A", "B"]
        assert option["yAxis"]["data"] == ["10", "20", "40"]
        assert option["series"][0]["data"][0] == ["A", 0, 0.0]
        assert option["series"][1]["data"] == [["B", 1.5]]

    def test_a_second_grid_on_other_points_is_placed_on_the_first(self) -> None:
        """Lines over part of a shaded grid: the cell at x = 5 of the lines is at the shaded grid's x = 5."""
        lines = self._heatmap([4, 5, 6], [4, 5, 6], contours={"coloring": "lines", "start": 0.5, "end": 8.5})
        lines = LayerSpec(mark=MarkType.contour, data=[], style=lines.style)
        option = _echarts(self._heatmap(list(range(11)), list(range(11))), lines)
        assert {(x, y) for x, y, _ in option["series"][1]["data"]} <= {
            (float(x), float(y)) for x in (4, 5, 6) for y in (4, 5, 6)
        }
        assert option["series"][1]["data"], "the lines are drawn"
        assert option["series"][0]["data"][12][:2] == [1, 1], "the first grid keeps its indices"

    @pytest.mark.parametrize(
        ("value", "grid", "place"),
        [(4, [1, 2, 3, 3], 3.0), (0, [1, 1, 2, 3], 0.0), (4, [3, 3, 2, 1], 0.0), (2, [1, 2, 2, 3], 1.0)],
    )
    def test_a_point_given_twice_at_an_end_puts_a_value_beyond_it_at_the_edge(self, value, grid, place) -> None:
        assert _grid_place(value, grid) == place

    def test_numpy_numbers_are_placed(self) -> None:
        assert _grid_place(np.float32(1.5), [1, 2]) == 0.5
        assert _grid_place(np.int64(2), [1, 2, 3]) == 1.0

    def test_a_contour_of_far_too_many_levels_stops_at_plotly_s_limit(self) -> None:
        contour = self._heatmap(
            [0, 1, 2], [0, 1, 2], contours={"coloring": "lines", "start": 0.0, "end": 1e9, "size": 1e-3}
        )
        contour = LayerSpec(mark=MarkType.contour, data=[], style=contour.style)
        option = _echarts(contour)
        assert option["series"][0]["data"], "the lines of the first levels are drawn"


class TestThreeD:
    def test_a_surface_is_its_grid_s_points_colored_by_height(self) -> None:
        surface = LayerSpec(
            mark=MarkType.surface,
            data=[],
            style={"x_grid": [0.0, 1.0, 2.0], "y_grid": [10.0, 20.0], "z_matrix": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]},
        )
        option = _echarts(surface)
        assert option["series"][0]["data"][:4] == [
            [0.0, 10.0, 1.0],
            [1.0, 10.0, 2.0],
            [2.0, 10.0, 3.0],
            [0.0, 20.0, 4.0],
        ]
        assert (option["visualMap"]["min"], option["visualMap"]["max"], option["visualMap"]["dimension"]) == (
            1.0,
            6.0,
            2,
        )
        assert option["zAxis3D"]["scale"] is True

    def test_a_cube_has_twelve_edges_and_labelled_corners(self) -> None:
        coefficients = [{"term": "Intercept", "coefficient": 50.0}, {"term": "A", "coefficient": 5.0}]
        runs = [{"A": a, "B": b, "C": c, "y": 50.0 + a} for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        plot = create_plot(
            "cube_plot",
            analysis_results={"coefficients": coefficients},
            design_data=runs,
            response_column="y",
            factors_to_plot=["A", "B", "C"],
        )
        option = plot.to_echarts()
        edges = [series for series in option["series"] if series["type"] == "line3D"]
        assert len(edges) == 12
        assert all(len(edge["data"]) == 2 and edge["name"] == "Edges" for edge in edges)
        vertices, runs_drawn = (series for series in option["series"] if series["type"] == "scatter3D")
        assert vertices["label"]["show"] is True
        assert sorted(item["name"] for item in vertices["data"]) == ["45", "45", "45", "45", "55", "55", "55", "55"]
        assert runs_drawn["tooltip"] == {"formatter": "{b}"}
        assert runs_drawn["itemStyle"]["borderColor"] == "#1a1a1a"
        assert option["legend"]["data"] == ["Edges", "Vertices", "Runs"]
        assert "visualMap" not in option

    def test_a_wireframe_of_points_and_lines_unsaid_is_drawn_as_points(self) -> None:
        layer = LayerSpec(
            mark=MarkType.wireframe,
            data=[{"x": 1, "y": 2, "z": 3}, {"x": None, "y": None, "z": None}],
            x=Encoding(field="x"),
            y=Encoding(field="y"),
            z=Encoding(field="z"),
        )
        series = _echarts(layer)["series"]
        assert [(item["type"], len(item["data"])) for item in series] == [("scatter3D", 2)]

    def test_a_row_of_nan_breaks_a_line_as_a_row_of_none_does(self) -> None:
        rows = [{"x": 0, "y": 0, "z": 0}, {"x": 1, "y": 1, "z": 1}, {"x": np.nan, "y": np.nan, "z": np.nan}]
        layer = LayerSpec(
            mark=MarkType.wireframe,
            data=[*rows, {"x": 2, "y": 2, "z": 2}, {"x": 3, "y": 3, "z": 3}],
            x=Encoding(field="x"),
            y=Encoding(field="y"),
            z=Encoding(field="z"),
            style={"width": 2, "size": 0},
        )
        assert [len(item["data"]) for item in _echarts(layer)["series"]] == [2, 2]
