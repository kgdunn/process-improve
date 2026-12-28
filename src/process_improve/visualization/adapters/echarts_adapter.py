"""ECharts backend adapter: ChartSpec → ECharts option dict.

Produces raw Python dicts that match the `ECharts option specification
<https://echarts.apache.org/en/option.html>`_.  No pyecharts dependency
- dicts are JSON-serializable and can be passed directly to
``echarts.setOption()`` on the SvelteKit frontend.
"""

from __future__ import annotations

import itertools
import math
from numbers import Real
from typing import Any

import numpy as np

from process_improve.visualization.adapters.base import (
    AbstractAdapter,
    axis_domain,
    category_order,
    is_log_axis,
    refusal_lines,
)
from process_improve.visualization.colors import (
    CANNOT_RUN_FILL,
    DOE_PALETTE,
    ECHARTS_VISUAL_MAP_COLORS,
)
from process_improve.visualization.spec import (
    Annotation,
    ChartSpec,
    LayerSpec,
    PanelSpec,
)
from process_improve.visualization.types import AnnotationType, MarkType


def _every_category(n_categories: int, *, slant: bool) -> dict[str, Any]:
    """Return an axis label that names every category: ECharts leaves out those it finds no room for.

    On an axis across the page (``slant``), many names are written at a slant so that they fit.
    """
    return {"interval": 0, "rotate": 45 if slant and n_categories > 8 else 0}


def _on_a_category(item: object, named: frozenset[str] | set[str] = frozenset({"xAxis", "yAxis"})) -> bool:
    """Report whether a mark line's item is drawn: on an axis of numbers, or on a whole category of one in *named*."""
    if not isinstance(item, dict):
        return True
    axis = "xAxis" if "xAxis" in item else "yAxis"
    place = item.get(axis)
    return axis not in named or not isinstance(place, float) or place.is_integer()


class EChartsAdapter(AbstractAdapter):
    """Translate a :class:`ChartSpec` to an ECharts option dict."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self, spec: ChartSpec) -> dict[str, Any]:
        """Convert the full chart spec to an ECharts option dict.

        Parameters
        ----------
        spec : ChartSpec
            The backend-agnostic chart specification.

        Returns
        -------
        dict
            ECharts option dict with ``title``, ``xAxis``, ``yAxis``,
            ``series``, etc.
        """
        n = len(spec.panels)
        if n == 0:
            title, reason = ("\n".join(lines) for lines in refusal_lines(spec))
            option: dict[str, Any] = {"title": {"text": title, "subtext": reason, "left": "center"}, "series": []}
        elif n == 1:
            option = self._single_panel(spec.panels[0], spec.title)
        else:
            option = self._multi_panel(spec)

        if spec.link_group:
            self._inject_brush(option, spec.link_group)
        return option

    def render_panel(self, panel: PanelSpec) -> dict[str, Any]:
        """Convert a single panel to an ECharts option dict.

        Parameters
        ----------
        panel : PanelSpec
            One chart panel.

        Returns
        -------
        dict
            ECharts option dict.
        """
        return self._single_panel(panel, panel.title)

    # ------------------------------------------------------------------
    # Single-panel rendering
    # ------------------------------------------------------------------

    def _single_panel(self, panel: PanelSpec, title: str = "") -> dict[str, Any]:
        series: list[dict[str, Any]] = []
        has_3d = False

        for layer in panel.layers:
            s, is_3d = self._layer_to_series(layer)
            if is_3d:
                has_3d = True
            if panel.secondary_y and layer.style.get("secondary_y"):
                s["yAxisIndex"] = 1  # the second of the two y-axes built below
            if s["type"] == "bar" and panel.backend_hints.get("bar_mode") == "overlay":
                s["barGap"] = "-100%"  # bar layers that share a category are drawn in the same place
            series += _split_at_gaps(s)

        # Collect annotations as markLines / markAreas on the first series
        self._attach_annotations(series, panel.annotations)

        option: dict[str, Any] = {
            "title": {"text": title or panel.title, "left": "center"},
            "tooltip": {"trigger": "axis" if not has_3d else "item"},
            "series": series,
            "toolbox": {
                "feature": {
                    "saveAsImage": {},
                    "dataZoom": {},
                    "restore": {},
                },
            },
        }

        if legend := _legend(panel.layers):
            option["legend"] = legend

        if has_3d:
            self._axes_3d(option, panel)
        else:
            option["xAxis"] = self._build_x_axis(panel)
            y_axes = [_value_axis(panel, "y", panel.y_title)]
            if panel.secondary_y:
                y_axes.append({**_value_axis(panel, "y", panel.secondary_y_title, second=True), "position": "right"})
            option["yAxis"] = y_axes if panel.secondary_y else y_axes[0]

            # A legend sits where a vertical line writes its label, above the plot: the plot starts below both.
            option["grid"] = {"containLabel": True, **({"top": 84} if legend else {})}
            # A contour is drawn as a heatmap: ECharts has no contour series.
            if any(layer.mark in (MarkType.heatmap, MarkType.contour) for layer in panel.layers):
                self._heatmap_axes(option, panel.layers, panel.backend_hints.get("label_every_category", ""))
            if panel.backend_hints.get("own_frame"):
                self._own_frame(option, panel)
            _titles_beside(option, panel)

        return option

    def _axes_3d(self, option: dict[str, Any], panel: PanelSpec) -> None:
        """Give a 3D panel its axes, fitted to the data as Plotly's are, and a surface its color scale.

        From zero, a response far from it would be a flat sheet at the top of the box. A surface is colored by its
        height, in the library's scale, as in Plotly.
        """
        is_log_axis(panel, "x")  # refuses a log scale, which no axis here has
        option["xAxis3D"] = {"name": panel.x_title, "scale": True}
        option["yAxis3D"] = {"name": panel.y_title, "scale": True}
        option["zAxis3D"] = {"name": panel.z_title, "scale": True}
        option["grid3D"] = {}
        surface = next((s for s in option["series"] if s["type"] == "surface"), None)
        if surface is None:
            return
        heights = _numbers(point[2] for point in surface["data"])
        option["visualMap"] = {
            "min": min(heights, default=0.0),
            "max": max(heights, default=1.0),
            "dimension": 2,
            "seriesIndex": option["series"].index(surface),
            "calculable": True,
            "right": 0,
            "top": "middle",
            "inRange": {"color": ECHARTS_VISUAL_MAP_COLORS},
        }

    def _own_frame(self, option: dict[str, Any], panel: PanelSpec) -> None:
        """Hide the axes of a panel that draws its own frame, and give its x and y one scale.

        Such a panel's x and y are places on the page (a triangle of blends). Each axis
        spans the panel's points, and the grid is sized so that a unit of x is as long as a
        unit of y, centered across the panel. A tooltip is then of one item, not of an axis.
        """
        spans = []
        for axis in ("x", "y"):
            values = [
                row[encoding.field]
                for layer in panel.layers
                if (encoding := getattr(layer, axis)) is not None
                for row in layer.data
                if row.get(encoding.field) is not None
            ]
            spans.append((min(values, default=0.0), max(values, default=1.0)))
        (x_low, x_high), (y_low, y_high) = spans
        top, margin = 60, 20  # pixels: the title above, and the room around
        per_unit = min(
            (panel.width - 2 * margin) / max(x_high - x_low, 1e-12),
            (panel.height - top - margin) / max(y_high - y_low, 1e-12),
        )
        width, height = per_unit * (x_high - x_low), per_unit * (y_high - y_low)
        option["xAxis"] = {"type": "value", "show": False, "min": x_low, "max": x_high}
        option["yAxis"] = {"type": "value", "show": False, "min": y_low, "max": y_high}
        option["grid"] = {"left": (panel.width - width) / 2, "top": top, "width": width, "height": height}
        option["tooltip"] = {"trigger": "item"}

    def _heatmap_axes(self, option: dict[str, Any], layers: list[LayerSpec], every: str) -> None:
        """Give a panel of grids category axes from its first grid, and the color scale ECharts needs to draw one.

        The scale is that of the first grid drawn in colors (:func:`_in_colors`), and colors its series only, so
        that a shaded constraint and a contour's lines keep their own color. ``zmin`` and ``zmax`` in its style fix
        the scale; otherwise it spans the values. ``colorscale`` gives its colors, as it does in Plotly. ``every``
        names the axes that label each category.

        A grid of numbers (a contour's) is labelled to the places its step needs, and every series of the panel is
        moved onto the grid's categories: ECharts reads a number on a category axis as the category's index.
        """
        style = next(layer for layer in layers if layer.mark in (MarkType.heatmap, MarkType.contour)).style
        grids = [list(style.get("x_grid", [])), list(style.get("y_grid", []))]
        # Each axis by itself: a grid of names beside a grid of numbers leaves the numbers as numbers (#1749).
        numbers = [grid if len(_numbers(grid)) == len(grid) else None for grid in grids]
        for key, grid, numeric in zip(("xAxis", "yAxis"), grids, numbers, strict=True):
            title = {name: value for name, value in option[key].items() if name.startswith("name")}
            option[key] = {"type": "category", "data": _grid_labels(grid) if numeric else grid, **title}
            if key[0] in every:
                option[key]["axisLabel"] = _every_category(len(option[key]["data"]), slant=key == "xAxis")
        option["xAxis"]["nameGap"] = _title_gap_below(option["xAxis"])
        option["tooltip"] = {"trigger": "item"}
        # The toolbox's zoom leaves out each point beyond its axes' ends, which on categories are the grid's first and
        # last points: a run jittered past the edge of the grid was dropped.
        option["toolbox"]["feature"]["dataZoom"] = {"filterMode": "none"}
        colored = next((index for index, layer in enumerate(layers) if _in_colors(layer)), None)
        if colored is not None:
            scale = layers[colored].style
            values = _numbers(v for row in scale.get("z_matrix", []) for v in row)
            option["visualMap"] = {
                "min": scale.get("zmin", min(values, default=0.0)),
                "max": scale.get("zmax", max(values, default=1.0)),
                "calculable": True,
                "orient": "horizontal",
                "left": "center",
                "bottom": 0,
                "seriesIndex": colored,
                # The layer's colors, or the library's surface scale, as in Plotly. Its stops are at even steps.
                "inRange": {
                    "color": [colour for _, colour in scale.get("colorscale", [])] or ECHARTS_VISUAL_MAP_COLORS
                },
            }
        # shortcut: ECharts rounds a place on a category axis to a whole category, so a run or a line is drawn
        # at the grid's nearest point, at most half a step away; draw on value axes if a grid is ever coarse.
        # Each grid layer, and no other, is drawn as one heatmap series, in the layers' order.
        grids_drawn = [series for series in option["series"] if series["type"] == "heatmap"]
        grid_layers = [layer for layer in layers if layer.mark in (MarkType.heatmap, MarkType.contour)]
        for layer, series in zip(grid_layers, grids_drawn, strict=True):
            _onto_first_grid(series, layer.style, numbers)
        for series in option["series"]:
            _onto_grid(series, *numbers)
        if all(numbers):
            return
        # On an axis of names a line between two categories would be drawn through the middle of one.
        # shortcut: such a line is left out; draw it as a graphic element, placed in pixels, when a chart needs it.
        named = {key for key, grid in zip(("xAxis", "yAxis"), numbers, strict=True) if grid is None}
        for series in option["series"]:
            if "markLine" in series:
                kept = [item for item in series["markLine"]["data"] if _on_a_category(item, named)]
                series["markLine"]["data"] = kept

    # ------------------------------------------------------------------
    # Multi-panel rendering
    # ------------------------------------------------------------------

    def _multi_panel(self, spec: ChartSpec) -> dict[str, Any]:
        n = len(spec.panels)
        cols = min(spec.columns, n)
        rows = (n + cols - 1) // cols

        grids: list[dict] = []
        x_axes: list[dict] = []
        y_axes: list[dict] = []
        all_series: list[dict] = []

        legend = _legend([layer for panel in spec.panels for layer in panel.layers])
        head = 4 if legend else 0  # percent of the height for the legend, below the title and above the first row
        panel_width = 100.0 / cols
        panel_height = (100.0 - head) / rows

        for idx, panel in enumerate(spec.panels):
            row = idx // cols
            col = idx % cols

            grid = {
                "left": f"{col * panel_width + 5}%",
                "top": f"{head + row * panel_height + 8}%",
                "width": f"{panel_width - 10}%",
                "height": f"{panel_height - 16}%",
            }
            grids.append(grid)

            x_axis = self._build_x_axis(panel)
            x_axis["gridIndex"] = idx
            x_axes.append(x_axis)

            y_axes.append({**_value_axis(panel, "y", panel.y_title), "gridIndex": idx})

            # Build this panel's own series first, then attach this panel's
            # annotations to them (never to a previous panel's series).
            panel_series: list[dict[str, Any]] = []
            for layer in panel.layers:
                s, _ = self._layer_to_series(layer)
                panel_series.append(s)

            self._attach_annotations(panel_series, panel.annotations)

            for s in panel_series:
                s["xAxisIndex"] = idx
                s["yAxisIndex"] = idx
            all_series.extend(panel_series)

        _share_y_axes(spec.panels, y_axes)

        option = {
            "title": {"text": spec.title, "left": "center"},
            "tooltip": {"trigger": "axis"},
            "grid": grids,
            "xAxis": x_axes,
            "yAxis": y_axes,
            "series": all_series,
            "toolbox": {"feature": {"saveAsImage": {}, "restore": {}}},
        }
        if legend:
            option["legend"] = legend
        return option

    # ------------------------------------------------------------------
    # Layer → ECharts series
    # ------------------------------------------------------------------

    def _layer_to_series(self, layer: LayerSpec) -> tuple[dict[str, Any], bool]:  # noqa: PLR0911
        """Convert a :class:`LayerSpec` to an ECharts series dict.

        Returns
        -------
        tuple[dict, bool]
            The series dict and whether it is a 3D chart.

        Raises
        ------
        NotImplementedError
            If the layer uses :attr:`MarkType.area`, which is declared in
            the spec vocabulary but not implemented here.
        """
        mark = layer.mark if isinstance(layer.mark, MarkType) else MarkType(layer.mark)

        if mark == MarkType.area:
            msg = "MarkType.area is declared in the spec vocabulary but not implemented in the ECharts adapter."
            raise NotImplementedError(msg)

        if mark == MarkType.bar:
            return self._bar_series(layer), False

        if mark == MarkType.line:
            return self._line_series(layer), False

        if mark == MarkType.scatter:
            return self._scatter_series(layer), False

        if mark in (MarkType.contour, MarkType.heatmap):
            return self._grid_series(layer), False

        if mark == MarkType.surface:
            return self._surface_series(layer), True

        if mark == MarkType.wireframe:
            return self._wireframe_series(layer), True

        if mark == MarkType.text:
            return self._text_series(layer), False

        if mark == MarkType.boxplot:
            return self._boxplot_series(layer), False

        # Every MarkType member is handled above; a member added later renders as a scatter.
        return self._scatter_series(layer), False  # pragma: no cover - no MarkType member reaches here

    def _bar_series(self, layer: LayerSpec) -> dict[str, Any]:
        data = [row[layer.y.field] for row in layer.data] if layer.y else []
        series: dict[str, Any] = {
            "type": "bar",
            "name": layer.name,
            "data": data,
        }
        colors = layer.style.get("colors")
        if colors:
            _check_per_point_style(layer, "colors", colors, len(data))
            series["itemStyle"] = {"color": layer.color or colors[0]}  # the legend's icon: each bar has its own
            series["data"] = [{"value": v, "itemStyle": {"color": c}} for v, c in zip(data, colors, strict=True)]
        elif layer.color:
            series["itemStyle"] = {"color": layer.color}

        error_y = layer.style.get("error_y")
        if error_y and layer.x:
            _check_per_point_style(layer, "error_y", error_y, len(data))
            categories = [row[layer.x.field] for row in layer.data]
            mark_data: list[list[dict[str, Any]]] = []
            for cat, value, err in zip(categories, data, error_y, strict=True):
                if err is None:
                    continue
                err_abs = abs(float(err))
                if err_abs <= 0:
                    continue
                low = max(0.0, float(value) - err_abs)
                high = float(value) + err_abs
                mark_data.append(
                    [
                        {"coord": [cat, low], "symbol": "none"},
                        {"coord": [cat, high], "symbol": "none"},
                    ]
                )
            if mark_data:
                series["markLine"] = {
                    "silent": True,
                    "symbol": ["none", "none"],
                    "lineStyle": {"color": "#333", "width": 1.5, "type": "solid"},  # a mark line is dashed unless told
                    "data": mark_data,
                }
        return series

    def _line_series(self, layer: LayerSpec) -> dict[str, Any]:
        data = self._paired_data(layer)
        color = layer.color or DOE_PALETTE["primary"]
        return {
            "type": "line",
            "name": layer.name,
            "data": data,
            "smooth": layer.style.get("smooth", False),
            "itemStyle": {"color": color},  # the points' and the legend's color: ECharts' palette otherwise
            "lineStyle": {
                "color": color,
                "type": _echarts_dash(layer.style.get("dash", "solid")),
                "width": layer.style.get("width", 2),
            },
            "symbol": "none" if not layer.style.get("show_points", False) else "circle",
            # A line that is part of a frame takes no tooltip, as in the Plotly adapter.
            **({"silent": True, "tooltip": {"show": False}} if layer.style.get("hoverinfo") == "skip" else {}),
        }

    def _scatter_series(self, layer: LayerSpec) -> dict[str, Any]:
        data = self._paired_data(layer)
        size = layer.style.get("size", 8)
        colors = layer.style.get("colors")
        series: dict[str, Any] = {
            "type": "scatter",
            "name": layer.name,
            "data": data,
            "symbolSize": size,
        }
        if str(layer.style.get("symbol", "")).startswith("line-ew"):  # Plotly's tick across: ECharts has no such symbol
            series |= {"symbol": "rect", "symbolSize": [size, 2]}
        if colors:
            _check_per_point_style(layer, "colors", colors, len(data))
            series["data"] = [{"value": d, "itemStyle": {"color": c}} for d, c in zip(data, colors, strict=True)]
            series["itemStyle"] = {"color": layer.color or colors[0]}  # the legend's icon: each point has its own
        elif layer.color:
            series["itemStyle"] = {"color": layer.color}
        edge_color = layer.style.get("edge_color")
        if edge_color is not None:
            series.setdefault("itemStyle", {}).update(
                borderColor=edge_color, borderWidth=layer.style.get("edge_width", 1)
            )
        hover_field = layer.style.get("hover_field")
        if hover_field:
            # Each point's own text as its tooltip: the point's name, which ``{b}`` shows.
            items = [item if isinstance(item, dict) else {"value": item} for item in series["data"]]
            series["data"] = [
                {**item, "name": str(row.get(hover_field, ""))} for item, row in zip(items, layer.data, strict=True)
            ]
            series["tooltip"] = {"formatter": "{b}"}
        elif layer.style.get("hoverinfo") == "skip":
            series["silent"] = True
            series["tooltip"] = {"show": False}
        return series

    def _text_series(self, layer: LayerSpec) -> dict[str, Any]:
        """Build the series of a text layer: each text at its point, with no symbol.

        ``position`` in the layer's style puts a text beside its point, as in the Plotly
        adapter: one position, or one for each text.
        """
        positions = layer.style.get("position", "middle center")
        if isinstance(positions, str):
            positions = [positions] * len(layer.data)
        return {
            "type": "scatter",
            "name": layer.name,
            "symbolSize": 0,
            "silent": True,
            "tooltip": {"show": False},
            # ECharts' own text color: without it a label takes its series' color from the palette.
            "label": {"show": True, "formatter": "{b}", "fontSize": layer.style.get("size", 12), "color": "#333"},
            "data": [
                {"value": pair, "name": str(row.get("text", "")), "label": {"position": _LABEL_POSITIONS[position]}}
                for pair, row, position in zip(self._paired_data(layer), layer.data, positions, strict=True)
            ],
        }

    def _heatmap_series(self, layer: LayerSpec, *, at_values: bool = False) -> dict[str, Any]:
        """Build an ECharts heatmap series from grid-style layer data: a cell at its indices on a grid of numbers.

        With ``at_values`` (a 3D surface's points), each cell is at its x and y.

        Raises
        ------
        ValueError
            If ``style['z_matrix']`` does not have exactly one row per
            ``y_grid`` entry and one value per ``x_grid`` entry. A ragged
            matrix would otherwise silently plot missing cells as 0.
        """
        z_matrix = layer.style.get("z_matrix", [])
        x_grid = layer.style.get("x_grid", [])
        y_grid = layer.style.get("y_grid", [])

        if len(z_matrix) != len(y_grid) or any(len(row) != len(x_grid) for row in z_matrix):
            msg = (
                f"style['z_matrix'] on layer {layer.name!r} must have shape "
                f"({len(y_grid)}, {len(x_grid)}) to match y_grid and x_grid; "
                f"got {len(z_matrix)} rows of lengths {[len(row) for row in z_matrix]}."
            )
            raise ValueError(msg)

        # [x, y, value] for each cell, row by row. On the category axes a heat map is drawn on, a number would be read
        # as a category's index, so a grid of numbers places each cell by its index: that holds on an uneven grid and
        # on one with a value twice (#1749). A grid of names keeps them, which ECharts matches to its categories.
        x_at, y_at = ((at_values or len(_numbers(grid)) < len(grid)) for grid in (x_grid, y_grid))
        data = [
            [x_val if x_at else j, y_val if y_at else i, z_matrix[i][j]]
            for i, y_val in enumerate(y_grid)
            for j, x_val in enumerate(x_grid)
        ]

        return {
            "type": "heatmap",
            "name": layer.name,
            "data": data,
            "emphasis": {"itemStyle": {"shadowBlur": 10}},
        }

    def _grid_series(self, layer: LayerSpec) -> dict[str, Any]:
        """Build the series of a grid layer: a masked heatmap for a constraint contour, its lines' cells for a
        contour of lines, else a heatmap.
        """
        if layer.style.get("contours", {}).get("type") == "constraint":
            return self._constraint_series(layer)
        if _as_lines(layer):
            return self._contour_line_series(layer)
        return self._heatmap_series(layer)

    def _contour_line_series(self, layer: LayerSpec) -> dict[str, Any]:
        """Build the cells a contour's lines pass through, in the layer's color: ECharts draws no contour line.

        The levels are ``contours``' ``start`` to ``end`` by ``size``, else ``ncontours`` (8) even steps within the
        values. Of two neighbouring cells on either side of a level, the one nearer to it is drawn, so that each
        line is one cell wide. The series is silent, as its lines are in Plotly's hover.

        Raises
        ------
        ValueError
            If ``style['z_matrix']`` does not match ``x_grid`` and ``y_grid``, as for :meth:`_heatmap_series`.
        """
        cells = self._heatmap_series(layer)["data"]
        style = layer.style
        heights = np.array(style["z_matrix"], dtype=float)  # None is NaN
        finite = np.isfinite(heights)
        contours = style.get("contours", {})
        # At most _MOST_LEVELS levels, counted before any is made: a size far below the range asks for billions.
        if "start" in contours and "end" in contours:
            step = contours.get("size") or 1.0
            count = math.ceil((contours["end"] - contours["start"]) / step + 0.5)  # start to end, by step
            levels = contours["start"] + step * np.arange(min(max(count, 0), _MOST_LEVELS))
        else:
            values = heights[finite]
            low, high = (values.min(), values.max()) if values.size else (0.0, 1.0)
            levels = np.linspace(low, high, min(style.get("ncontours", 8), _MOST_LEVELS) + 2)[1:-1]
        drawn = np.zeros(heights.shape, dtype=bool)
        for level in levels:
            above = heights >= level
            for first, second in (
                ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
            ):
                crosses = (above[first] != above[second]) & finite[first] & finite[second]
                nearer_first = np.abs(heights[first] - level) <= np.abs(heights[second] - level)
                drawn[first] |= crosses & nearer_first
                drawn[second] |= crosses & ~nearer_first
        return {
            "type": "heatmap",
            "name": layer.name,
            "data": [[x, y, 1] for (x, y, _), on in zip(cells, drawn.ravel(), strict=True) if on],
            "itemStyle": {"color": layer.color or DOE_PALETTE["primary"]},
            "silent": True,
            "tooltip": {"show": False},
        }

    def _constraint_series(self, layer: LayerSpec) -> dict[str, Any]:
        """Build a masked heatmap: the cells a constraint contour excludes, in its fill color.

        ECharts has no constraint contour, so the cells on the side of
        ``contours.value`` that ``contours.operation`` does not keep are drawn, one
        ``[x, y, 1]`` per cell, and the cells kept are left out. The grid is the one a
        contour's response is drawn on (see :meth:`_heatmap_series`), so the mask covers
        the response cell for cell; drawn after it, it sits on top. The fill color is the
        series' own, and the series is silent, without a tooltip.

        Raises
        ------
        ValueError
            If ``style['z_matrix']`` does not match ``x_grid`` and ``y_grid`` (as for
            :meth:`_heatmap_series`), or the operation is not one of ``<``, ``<=``,
            ``>`` and ``>=``.
        """
        contours = layer.style.get("contours", {})
        value = float(contours.get("value", 0.0))
        operation = contours.get("operation", "<=")
        keeps = {
            "<": lambda z: z < value,
            "<=": lambda z: z <= value,
            ">": lambda z: z > value,
            ">=": lambda z: z >= value,
        }
        if operation not in keeps:
            msg = f"A constraint contour on layer {layer.name!r} has operation {operation!r}; use <, <=, > or >=."
            raise ValueError(msg)
        kept = keeps[operation]
        cells = self._heatmap_series(layer)["data"]
        return {
            "type": "heatmap",
            "name": layer.name,
            "data": [[x, y, 1] for x, y, z in cells if z is not None and math.isfinite(z) and not kept(z)],
            "itemStyle": {"color": layer.style.get("fillcolor", CANNOT_RUN_FILL)},
            "silent": True,
            "tooltip": {"show": False},
        }

    def _surface_series(self, layer: LayerSpec) -> dict[str, Any]:
        """Build a 3D surface: an ``[x, y, z]`` point for each value, row by row of the grid, x rising in each row.

        ECharts reads the grid's shape from where x falls back, so the points are in the heatmap's order.

        Raises
        ------
        ValueError
            If ``style['z_matrix']`` does not match ``x_grid`` and ``y_grid``, as for :meth:`_heatmap_series`.
        """
        return {
            "type": "surface",
            "name": layer.name,
            "data": self._heatmap_series(layer, at_values=True)["data"],
            "shading": "color",
        }

    def _boxplot_series(self, layer: LayerSpec) -> dict[str, Any]:
        """Build an ECharts boxplot series.

        Each row in ``layer.data`` must provide ``q_stats`` as
        ``[lower whisker end, Q1, median, Q3, upper whisker end]`` (the order
        ECharts expects, which names the two ends ``min`` and ``max``).  The category axis is picked up from
        :meth:`_build_x_axis` via ``layer.x`` with ``ScaleType.category``.
        """
        data = [list(row["q_stats"]) for row in layer.data]
        series: dict[str, Any] = {
            "type": "boxplot",
            "name": layer.name,
            "data": data,
        }
        if layer.color:
            series["itemStyle"] = {"color": layer.color}
        return series

    def _wireframe_series(self, layer: LayerSpec) -> dict[str, Any]:
        """Build a 3D series from a wireframe layer: lines (``line3D``) or points (``scatter3D``), as its style says.

        A layer whose style gives lines of a ``width`` and points of no ``size`` is drawn as lines, a row of None
        ending one; any other is drawn as points, of its ``size``. Each point's ``text``, where any has some, is
        written beside it, and a ``hover_field`` names its tooltip, as in the Plotly adapter.

        Raises
        ------
        KeyError
            If a data row is missing an encoded field, matching the
            Plotly adapter's behavior for the same layer.
        """
        data = []
        for row in layer.data:
            point: list[Any] = []
            if layer.x:
                point.append(row[layer.x.field])
            if layer.y:
                point.append(row[layer.y.field])
            if layer.z:
                point.append(row[layer.z.field])
            data.append(point)

        color = layer.color or DOE_PALETTE["primary"]
        style = layer.style
        if style.get("width", 0) > 0 and style.get("size", 0) == 0:
            return {
                "type": "line3D",
                "name": layer.name,
                "data": data,
                "lineStyle": {"color": color, "width": style["width"]},
            }

        series: dict[str, Any] = {
            "type": "scatter3D",
            "name": layer.name,
            "data": data,
            "symbolSize": style.get("size") or 8,
            "itemStyle": {"color": color},
        }
        if style.get("edge_color") is not None:
            series["itemStyle"] |= {"borderColor": style["edge_color"], "borderWidth": style.get("edge_width", 1)}
        texts = [str(row.get("text", "")) for row in layer.data]
        hover_field = style.get("hover_field")
        if any(texts):  # the text is the point's name, which the label writes
            series["data"] = [{"value": point, "name": text} for point, text in zip(data, texts, strict=True)]
            series["label"] = {"show": True, "formatter": "{b}", "position": "top", "textStyle": {"color": "#333"}}
        elif hover_field:  # the tooltip's text is the point's name, which ``{b}`` shows
            series["data"] = [
                {"value": point, "name": str(row.get(hover_field, ""))}
                for point, row in zip(data, layer.data, strict=True)
            ]
            series["tooltip"] = {"formatter": "{b}"}
        return series

    # ------------------------------------------------------------------
    # Annotations → markLine / markArea
    # ------------------------------------------------------------------

    def _collect_annotations(  # noqa: C901, PLR0912
        self,
        annotations: list[Annotation],
    ) -> tuple[list[dict], list[list[dict]]]:
        """Convert annotations to ECharts markLine and markArea data.

        Raises
        ------
        NotImplementedError
            If an annotation uses :attr:`AnnotationType.label`, which is
            declared in the spec vocabulary but not implemented here.
        """
        mark_lines: list[dict[str, Any]] = []
        mark_areas: list[list[dict[str, Any]]] = []

        for ann in annotations:
            at = AnnotationType(ann.annotation_type)

            color = ann.style.get("color", DOE_PALETTE["threshold_me"])
            dash = ann.style.get("dash", "solid")

            if at in (AnnotationType.reference_line, AnnotationType.significance_threshold):
                if ann.value is None:
                    continue
                line_item: dict[str, Any] = {
                    "lineStyle": {
                        "color": color,
                        "type": _echarts_dash(dash),
                        "width": ann.style.get("width", 2),
                    },
                    "label": {"formatter": ann.label, "position": "end"},
                }
                if ann.axis == "y":
                    line_item["yAxis"] = ann.value
                    # Above the line's right end, inside the panel, where Plotly writes it: a label beyond the end
                    # is cut off at the edge of the figure when it is long.
                    line_item["label"]["position"] = "insideEndTop"
                else:
                    line_item["xAxis"] = ann.value
                mark_lines.append(line_item)

            elif at == AnnotationType.reference_band:
                if ann.value is None or ann.value_end is None:
                    continue
                fill = ann.style.get("fill_color", "rgba(37, 99, 235, 0.1)")
                if ann.axis == "y":
                    mark_areas.append(
                        [
                            {"yAxis": ann.value, "itemStyle": {"color": fill}},
                            {"yAxis": ann.value_end},
                        ]
                    )
                else:
                    mark_areas.append(
                        [
                            {"xAxis": ann.value, "itemStyle": {"color": fill}},
                            {"xAxis": ann.value_end},
                        ]
                    )

            elif at == AnnotationType.constraint_region:
                fill = ann.style.get("color", "rgba(220, 38, 38, 0.15)")
                x_min = ann.style.get("x_min")
                x_max = ann.style.get("x_max")
                y_min = ann.style.get("y_min")
                y_max = ann.style.get("y_max")
                if x_min is not None and x_max is not None:
                    mark_areas.append(
                        [
                            {"xAxis": x_min, "itemStyle": {"color": fill}},
                            {"xAxis": x_max},
                        ]
                    )
                if y_min is not None and y_max is not None:
                    mark_areas.append(
                        [
                            {"yAxis": y_min, "itemStyle": {"color": fill}},
                            {"yAxis": y_max},
                        ]
                    )

            else:  # AnnotationType.label, the one member without an ECharts rendering
                msg = (
                    f"AnnotationType.{at.name} is declared in the spec vocabulary but not implemented "
                    "in the ECharts adapter."
                )
                raise NotImplementedError(msg)

        return mark_lines, mark_areas

    # ------------------------------------------------------------------
    # Cross-chart linking
    # ------------------------------------------------------------------

    def _inject_brush(self, option: dict[str, Any], link_group: str) -> None:
        """Attach a ``brush`` component and record the link group key.

        The frontend link coordinator reads ``__link_group`` to decide
        which charts belong to the same brushing group.
        """
        option["__link_group"] = link_group

        toolbox = option.setdefault("toolbox", {})
        feature = toolbox.setdefault("feature", {})
        feature.setdefault("brush", {})

        option.setdefault(
            "brush",
            {
                "toolbox": ["rect", "polygon", "clear"],
                "xAxisIndex": "all",
                "throttleType": "debounce",
                "throttleDelay": 100,
            },
        )

    # ------------------------------------------------------------------
    # Axis builders
    # ------------------------------------------------------------------

    def _build_x_axis(self, panel: PanelSpec) -> dict[str, Any]:
        """Build the x axis: of categories when the first layer's x holds them, else of values.

        Its title is centered below it, as Plotly writes it: at the end of the axis, a long title is cut off.
        """
        first = panel.layers[0] if panel.layers else None
        if first is not None and first.x and first.x.scale.value == "category":
            axis: dict[str, Any] = {"name": panel.x_title, "type": "category"}
            axis["data"] = category_order(panel)  # each once: a layer of runs repeats them
            if "x" in panel.backend_hints.get("label_every_category", ""):
                axis["axisLabel"] = _every_category(len(axis["data"]), slant=True)
        else:
            axis = _value_axis(panel, "x", panel.x_title)
        return axis | {"nameLocation": "middle", "nameGap": _title_gap_below(axis)}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _merge_mark_lines(
        self,
        series: dict[str, Any],
        new_lines: list[dict[str, Any]],
    ) -> None:
        """Append annotation markLines to a series, preserving any existing
        per-series markLines (e.g. bar-layer error bars).
        """
        existing = series.setdefault("markLine", {})
        if "data" in existing:
            existing["data"] = list(existing["data"]) + list(new_lines)
        else:
            existing["data"] = list(new_lines)
            existing.setdefault("silent", True)
            existing.setdefault("symbol", "none")

    def _paired_data(self, layer: LayerSpec) -> list[list]:
        """Build ECharts ``[[x, y], ...]`` paired data from a layer.

        Raises
        ------
        KeyError
            If a data row is missing the encoded x or y field, matching
            the Plotly adapter's behavior for the same layer.
        """
        if not layer.x or not layer.y:
            return []
        return [[row[layer.x.field], row[layer.y.field]] for row in layer.data]

    def _attach_annotations(
        self,
        series: list[dict[str, Any]],
        annotations: list[Annotation],
    ) -> None:
        """Attach a panel's annotations to a series belonging to that panel.

        The single-panel and multi-panel paths both call this with only the
        current panel's series, so annotations can never end up on another
        panel. When the panel has annotations but no layers, an empty,
        invisible line series is created to carry them.

        Parameters
        ----------
        series : list[dict]
            The series built for the current panel; may be extended in place.
        annotations : list[Annotation]
            The panel's annotations.
        """
        mark_lines, mark_areas = self._collect_annotations(annotations)
        if not (mark_lines or mark_areas):
            return

        if series:
            target = series[0]
        else:
            target = {"type": "line", "name": "", "data": [], "silent": True}
            series.append(target)

        if mark_lines:
            self._merge_mark_lines(target, mark_lines)
        if mark_areas:
            target.setdefault("markArea", {})
            target["markArea"]["data"] = mark_areas
            target["markArea"]["silent"] = True


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


#: The ECharts label position for each Plotly ``textposition``, which says where the text is from its point.
#: ECharts has no such position for a corner. Its ``inside...`` ones name the corner of the symbol the text
#: is tucked into, so on a symbol of no size the text spreads away from that corner: above and to the left
#: of the point is ``insideBottomRight``.
_LABEL_POSITIONS = {
    "middle center": "inside",
    "middle left": "left",
    "middle right": "right",
    "top center": "top",
    "bottom center": "bottom",
    "top left": "insideBottomRight",
    "top right": "insideBottomLeft",
    "bottom left": "insideTopRight",
    "bottom right": "insideTopLeft",
}


#: The marks Plotly leaves out of its legend unless told: a grid of values is told by its color scale.
_GRID_MARKS = (MarkType.contour, MarkType.heatmap, MarkType.surface)

#: The most levels a contour of lines draws: Plotly stops adding levels once it has more than 1000.
_MOST_LEVELS = 1001


def _legend(layers: list[LayerSpec]) -> dict[str, Any] | None:
    """Return a legend of the layers' names, below the title, when there are two or more, as Plotly shows one.

    A layer without a name, a grid of colors (a contour's lines and a shaded constraint are in it, as in Plotly),
    and a layer whose style sets ``show_legend`` false are not in it; the layers of one name, in several panels,
    are one entry.
    """
    names = [
        layer.name
        for layer in layers
        if layer.name
        and (layer.mark not in _GRID_MARKS or (layer.mark == MarkType.contour and not _in_colors(layer)))
        and layer.style.get("show_legend") is not False
    ]
    names = list(dict.fromkeys(names))
    return {"data": names, "type": "scroll", "top": 36} if len(names) > 1 else None


def _share_y_axes(panels: list[PanelSpec], y_axes: list[dict[str, Any]]) -> None:
    """Give the panels of one ``share_y`` hint one response axis, so that their slopes compare.

    It holds their data and the lines drawn on them, and ends at round numbers; a panel whose ``domain`` fixes its
    axis keeps it.
    """
    groups: dict[Any, list[int]] = {}  # the panels that share a response axis, by the hint's value
    for idx, panel in enumerate(panels):
        if group := panel.backend_hints.get("share_y"):
            groups.setdefault(group, []).append(idx)
    for shared in groups.values():
        values = [
            value
            for idx in shared
            for value in _axis_data(_on_axis(panels[idx], "y"), "y") + _marks_on(panels[idx].annotations, "y")
        ]
        if values:
            low, high = min(values), max(values)
            pad = 0.05 * (high - low) or 1.0
            low, high = _round_out(low - pad, high + pad)
            ends = {"min": low, "max": high}
            if any(y_axes[idx]["type"] == "log" for idx in shared):
                ends = _whole_decades(values)
            for idx in shared:
                if axis_domain(panels[idx], "y") is None:
                    y_axes[idx].update(ends)


def _split_at_gaps(series: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a 3D line as one series for each run of its points between gaps: ``line3D`` draws one unbroken line.

    A point with a None or NaN in it is a gap, as in Plotly. The parts keep the layer's name, so the legend shows and
    hides them together. Any other series is returned as it is.
    """
    if series["type"] != "line3D":
        return [series]
    parts: list[list[Any]] = [[]]
    for point in series["data"]:
        if len(_numbers(point)) < len(point):
            parts.append([])
        else:
            parts[-1].append(point)
    return [{**series, "data": part} for part in parts if part]


def _as_lines(layer: LayerSpec) -> bool:
    """Report whether Plotly draws a contour layer as its lines alone: its coloring is ``lines`` or ``none``."""
    coloring = layer.style.get("contours_coloring") or layer.style.get("contours", {}).get("coloring")
    return layer.mark == MarkType.contour and coloring in ("lines", "none")


def _in_colors(layer: LayerSpec) -> bool:
    """Report whether a layer is a grid drawn in colors: a heatmap, or a filled contour that is no constraint."""
    if layer.mark == MarkType.heatmap:
        return True
    return (
        layer.mark == MarkType.contour
        and layer.style.get("contours", {}).get("type") != "constraint"
        and not _as_lines(layer)
    )


def _grid_labels(grid: list[float]) -> list[str]:
    """Write a grid's numbers to the fewest decimal places that put each within a quarter of its smallest step.

    No two then read the same: 0.5 and 1.5 are not both written 2. A grid of one point is written as it is.
    """
    steps = [abs(b - a) for a, b in itertools.pairwise(grid) if b != a]
    if not steps:
        return [f"{value:g}" for value in grid]
    step = min(steps)
    places = max(0, -math.floor(math.log10(step)))
    while places < 17 and any(abs(round(value, places) - value) > step / 4 for value in grid):
        places += 1
    return [f"{round(value, places) + 0.0:.{places}f}" for value in grid]  # + 0.0: no "-0.00"


def _grid_place(value: Any, grid: list[float] | None) -> Any:  # noqa: ANN401
    """Return a number's place on a grid's categories, between the two grid points it lies between.

    The grid may be uneven, rising or falling. Beyond its ends the first or last step carries on, so a run just past
    the edge is drawn at the edge. Anything but a number, or any value on an axis of names (``grid`` None), is left.
    """
    if grid is None or not _numbers([value]):
        return value
    if len(grid) < 2 or grid[-1] == grid[0]:  # a grid of one point: its one category
        return 0.0
    points, places = np.asarray(grid, dtype=float), np.arange(len(grid), dtype=float)
    if points[0] > points[-1]:
        points, places = points[::-1], places[::-1]
    inner = int(np.clip(np.searchsorted(points, value) - 1, 0, len(points) - 2))
    step = points[inner + 1] - points[inner]
    if step == 0:  # a grid point given twice at an end: the edge, on the side the value is
        return float(places[inner + 1] if value > points[inner] else places[inner])
    return round(float(places[inner] + (value - points[inner]) / step * (places[inner + 1] - places[inner])), 3)


def _onto_first_grid(series: dict[str, Any], style: dict[str, Any], numbers: list[list[float] | None]) -> None:
    """Move a grid's cells from the indices of its own grid of numbers to their places on the panel's first grid.

    A second grid on other points (a contour's lines over part of a shaded grid) would otherwise be drawn at the
    first grid's points with its indices.
    """
    own = [list(style.get("x_grid", [])), list(style.get("y_grid", []))]
    moved = [
        grid if first is not None and grid != first and len(_numbers(grid)) == len(grid) else None
        for grid, first in zip(own, numbers, strict=True)
    ]
    for cell in series["data"] if any(moved) else []:
        for axis, (grid, first) in enumerate(zip(moved, numbers, strict=True)):
            if grid is not None:
                cell[axis] = _grid_place(grid[cell[axis]], first)


def _onto_grid(series: dict[str, Any], x_grid: list[float] | None, y_grid: list[float] | None) -> None:
    """Move a series' points, and its lines and areas, from the grid's numbers to their places on its categories.

    An axis whose grid is None is of names, and left as it is. A heat map's cells are already at their places.
    """

    def place(point: Any) -> Any:  # noqa: ANN401
        if not isinstance(point, list):  # a bar's value: it is placed by its category, which the grid does not move
            return point
        return [_grid_place(point[0], x_grid), _grid_place(point[1], y_grid), *point[2:]]

    if series["type"] != "heatmap":
        series["data"] = [
            {**item, "value": place(item["value"])} if isinstance(item, dict) else place(item)
            for item in series["data"]
        ]
    for key in ("markLine", "markArea"):
        for item in series.get(key, {}).get("data", []):
            for end in item if isinstance(item, list) else [item]:
                for axis, grid in (("xAxis", x_grid), ("yAxis", y_grid)):
                    if axis in end:
                        end[axis] = _grid_place(end[axis], grid)


def _numbers(values: Any) -> list[float]:  # noqa: ANN401
    """Return the finite numbers among ``values``, leaving out None, text and NaN."""
    return [float(v) for v in values if isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)]


def _on_axis(panel: PanelSpec, axis: str, *, second: bool = False) -> list[LayerSpec]:
    """Return the layers of a panel drawn on its ``"x"`` or ``"y"`` axis; with ``second``, on its second y axis."""
    if axis == "x":
        return list(panel.layers)
    return [layer for layer in panel.layers if bool(panel.secondary_y and layer.style.get("secondary_y")) == second]


def _axis_data(layers: list[LayerSpec], axis: str) -> list[float]:
    """Return the numbers the layers place on an axis: their values, a box's five numbers and a bar's error bars."""
    values: list[float] = []
    for layer in layers:
        encoding = getattr(layer, axis)
        column = [row.get(encoding.field) for row in layer.data] if encoding is not None else []
        values += _numbers(column)
        if axis == "y" and layer.mark == MarkType.boxplot:
            values += _numbers(v for row in layer.data for v in row.get("q_stats", []))
        if axis == "y" and layer.mark == MarkType.bar:
            for value, error in zip(column, layer.style.get("error_y") or [], strict=False):
                if _numbers([value]) and _numbers([error]):  # from zero up at most, as the bar's series draws it
                    values += [max(0.0, value - abs(error)), value + abs(error)]
    return values


def _marks_on(annotations: list[Annotation], axis: str) -> list[float]:
    """Return the places on an axis of the lines, bands and regions drawn on it."""
    values: list[Any] = []
    for ann in annotations:
        if AnnotationType(ann.annotation_type) == AnnotationType.constraint_region:
            values += [ann.style.get(f"{axis}_min"), ann.style.get(f"{axis}_max")]
        elif ann.axis == axis:
            values += [ann.value, ann.value_end]
    return _numbers(values)


def _round_out(low: float, high: float) -> tuple[float, float]:
    """Widen ``low`` to ``high`` to round numbers: multiples of a tenth of the span's power of ten.

    Each end moves by less than that step, so by less than a tenth of the span: 0.03 to 0.97 is 0 to 1.
    """
    power = math.floor(math.log10(high - low))
    step = 10.0 ** (power - 1)
    return round(math.floor(low / step) * step, 1 - power), round(math.ceil(high / step) * step, 1 - power)


def _whole_decades(values: list[float]) -> dict[str, float]:
    """Return the ends of a log axis that holds some positive numbers: the powers of ten around them."""
    low, high = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))
    return {"min": 10.0**low, "max": 10.0 ** max(high, low + 1)}


def _value_axis(panel: PanelSpec, axis: str, title: str, *, second: bool = False) -> dict[str, Any]:
    """Build an axis of values that holds the panel's data and the lines drawn on it.

    A ``domain`` in a layer's encoding fixes its range. Otherwise ECharts fits it to the data (``scale``), but for
    an axis of bars, which start at zero; and a line or band beyond the data, which ECharts leaves out of the range,
    widens it, as Plotly does. The second y axis has no lines of its own.
    """
    layers = _on_axis(panel, axis, second=second)
    log = is_log_axis(panel, axis, second=second)
    result: dict[str, Any] = {"type": "log" if log else "value", "name": title}
    if not log and not any(layer.mark == MarkType.bar for layer in layers):
        result["scale"] = True
    domain = None if second else axis_domain(panel, axis)
    if domain is not None:
        return result | {"min": domain[0], "max": domain[1]}
    data = _axis_data(layers, axis)
    marks = [] if second else _marks_on(panel.annotations, axis)
    if data and marks and log:  # a log axis is fitted to its data by ECharts: widened to whole powers of ten
        if min(marks) < min(data) or max(marks) > max(data):
            result |= _whole_decades([*data, *marks])
    elif data and marks:
        low, high = min(data), max(data)
        if "scale" not in result:
            low, high = min(low, 0.0), max(high, 0.0)
        pad = 0.05 * (max(high, *marks) - min(low, *marks))  # room for a line's label at the edge
        if min(marks) < low or max(marks) > high:
            low, high = _round_out(min(low, min(marks) - pad), max(high, max(marks) + pad))
            result |= {"min": low, "max": high}
    return result


def _label_width(axis: dict[str, Any], data: list[float]) -> int:
    """Return about how wide, in pixels, an axis's widest label is: of its categories, else of the numbers at its ends.

    ``data`` are the numbers on the axis, whose ends ECharts labels when the axis does not fix them.
    """
    if axis.get("type") == "category":
        texts = [str(category) for category in axis.get("data", [])]
    else:
        ends = [axis[key] for key in ("min", "max") if key in axis] or ([min(data), max(data)] if data else [0.0])
        span = max(ends) - min(ends)
        # ECharts writes some five ticks to the span, to the places their step needs, with commas in thousands:
        # 0 to 1 is labelled 0.2, 0.4, ..., wider than its ends.
        places = max(0, -math.floor(math.log10(span / 5))) if span > 0 else 0
        texts = [f"{value:,.{places}f}" for value in ends]
    return 7 * max((len(text) for text in texts), default=1)


def _titles_beside(option: dict[str, Any], panel: PanelSpec) -> None:
    """Write each y axis's title beside it, centered and past its labels, as Plotly does.

    At the end of the axis, where ECharts writes it, a long title is cut off.
    """
    axes = option["yAxis"] if isinstance(option["yAxis"], list) else [option["yAxis"]]
    for index, axis in enumerate(axes):
        if axis.get("show", True):
            data = _axis_data(_on_axis(panel, "y", second=index == 1), "y")
            axis |= {"nameLocation": "middle", "nameGap": _label_width(axis, data) + 14}


def _title_gap_below(axis: dict[str, Any]) -> int:
    """Return how far below an x axis its title sits, in pixels: below its labels, which a slant makes taller."""
    rotate = axis.get("axisLabel", {}).get("rotate", 0)
    if not rotate:
        return 30
    longest = max((len(str(category)) for category in axis.get("data", [])), default=0)
    return 22 + round(6 * longest * math.sin(math.radians(rotate)))


def _check_per_point_style(layer: LayerSpec, key: str, values: Any, n_points: int) -> None:  # noqa: ANN401
    """Check that a per-point style list has one entry per data point.

    A shorter list would otherwise silently truncate the series (marks
    simply vanish from the chart), and a longer list indicates the style
    was built for different data.

    Parameters
    ----------
    layer : LayerSpec
        The layer being rendered, used to name the offender in the message.
    key : str
        The ``layer.style`` key being checked (e.g. ``"colors"``).
    values : Any
        The per-point style entries.
    n_points : int
        Number of data points in the layer.

    Raises
    ------
    ValueError
        If ``len(values)`` differs from ``n_points``.
    """
    if len(values) != n_points:
        msg = (
            f"style[{key!r}] on layer {layer.name!r} has {len(values)} entries "
            f"but the layer has {n_points} data points; provide one entry per point."
        )
        raise ValueError(msg)


def _echarts_dash(dash: str) -> str:
    """Map Plotly-style dash names to ECharts ``lineStyle.type``."""
    mapping = {
        "solid": "solid",
        "dash": "dashed",
        "dot": "dotted",
        "dashdot": "dashed",
        "longdash": "dashed",
    }
    return mapping.get(dash, "solid")
