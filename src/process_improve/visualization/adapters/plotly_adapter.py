"""Plotly backend adapter: ChartSpec → Plotly figure dict.

Converts a :class:`ChartSpec` into a Plotly-compatible dict that can be
passed directly to ``plotly.graph_objects.Figure(data_dict)`` or
serialized to JSON via ``json.dumps``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from plotly.basedatatypes import BaseTraceType

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover - exercised via env-without-plotly
    from process_improve._extras import _MissingExtra

    go = _MissingExtra("plotly", "plotting")  # type: ignore[assignment]
    make_subplots = _MissingExtra("plotly", "plotting")  # type: ignore[assignment]

from process_improve.visualization.adapters.base import (
    AbstractAdapter,
    axis_domain,
    category_order,
    is_log_axis,
    refusal_lines,
)
from process_improve.visualization.colors import (
    DOE_PALETTE,
    SURFACE_COLORSCALE,
)
from process_improve.visualization.spec import (
    Annotation,
    ChartSpec,
    LayerSpec,
    PanelSpec,
)
from process_improve.visualization.themes import DEFAULT_THEME, ensure_themes
from process_improve.visualization.types import AnnotationType, MarkType, ScaleType

# ``SURFACE_COLORSCALE`` is a ``list[list[float | str]]`` (e.g. ``[[0.0, "#fff"], ...]``),
# which plotly accepts at runtime. The plotly stubs type the ``colorscale`` argument more
# narrowly as ``list[tuple[float, str]]``, so we cast for the type checker only.
_SURFACE_COLORSCALE = cast("list[tuple[float, str]]", SURFACE_COLORSCALE)

#: The marks drawn in three dimensions, whose axes are ``layout.scene``'s.
_THREE_D = (MarkType.surface, MarkType.wireframe)


def _category_axis(panel: PanelSpec) -> dict[str, Any]:
    """Return the x axis settings of a panel whose x holds categories, else none.

    Plotly reads text that looks like numbers as numbers, so the type is set; and it orders categories as the
    traces first reach them, so the order is given (:func:`category_order`).
    """
    if not any(layer.x is not None and layer.x.scale == ScaleType.category for layer in panel.layers):
        return {}
    return {"type": "category", "categoryorder": "array", "categoryarray": category_order(panel)}


def _log_axes(panel: PanelSpec) -> str:
    """Name a panel's log axes among its x and first y: ``""``, ``"x"``, ``"y"`` or ``"xy"``."""
    return "".join(axis for axis in "xy" if is_log_axis(panel, axis))


def _label_at(axis: str, value: float, log: str) -> dict[str, Any]:
    """Place a line's label on a log axis: Plotly draws a line there at its value, and a label at its power of ten."""
    return {f"annotation_{axis}": math.log10(value)} if axis in log else {}


def _apply_scales(fig: go.Figure, panel: PanelSpec, **cell: Any) -> None:  # noqa: ANN401
    """Make a log axis of each axis whose layers ask for one, and fix the range of the x and first y axis.

    The range is fixed where the layers give an ``Encoding.domain``; that of a log axis is in powers of ten.

    ``cell`` is the panel's ``row`` and ``col`` in a figure of several. Without a domain, Plotly fits the axis to
    the data and to the panel's lines and bands, which are shapes on its axes.
    """
    first: dict[str, Any] = dict(cell)
    if panel.secondary_y and not cell:  # the first of a single panel's two y axes; a panel of several has one
        first["secondary_y"] = False
        if is_log_axis(panel, "y", second=True):
            fig.update_yaxes(type="log", secondary_y=True)
    log = _log_axes(panel)
    for axis, update, where in (("x", fig.update_xaxes, cell), ("y", fig.update_yaxes, first)):
        if axis in log:
            update(type="log", **where)
        if (domain := axis_domain(panel, axis)) is not None:
            update(range=[math.log10(end) for end in domain] if axis in log else list(domain), **where)


class PlotlyAdapter(AbstractAdapter):
    """Translate a :class:`ChartSpec` to a Plotly figure dict."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self, spec: ChartSpec) -> dict[str, Any]:
        """Convert the full chart spec to a Plotly figure dict.

        Parameters
        ----------
        spec : ChartSpec
            The backend-agnostic chart specification.

        Returns
        -------
        dict
            Plotly figure dict with ``data`` and ``layout`` keys.
        """
        ensure_themes()
        n = len(spec.panels)
        if n == 0:
            return self._refusal(spec).to_dict()

        if n == 1:  # noqa: SIM108
            fig = self._single_panel(spec.panels[0], spec.title)
        else:
            fig = self._multi_panel(spec)

        return fig.to_dict()

    def render_panel(self, panel: PanelSpec) -> dict[str, Any]:
        """Convert a single panel to a Plotly figure dict.

        Parameters
        ----------
        panel : PanelSpec
            One chart panel.

        Returns
        -------
        dict
            Plotly figure dict.
        """
        ensure_themes()
        return self._single_panel(panel, panel.title).to_dict()

    def _refusal(self, spec: ChartSpec) -> go.Figure:
        """Return a page that says why there is no chart: the title, and the reason below it, without axes."""
        title, reason = refusal_lines(spec)
        page = PanelSpec()
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="<br>".join(title)), width=page.width, height=page.height, template=DEFAULT_THEME
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        if reason:
            fig.add_annotation(text="<br>".join(reason), x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        return fig

    # ------------------------------------------------------------------
    # Single-panel rendering
    # ------------------------------------------------------------------

    def _single_panel(self, panel: PanelSpec, title: str = "") -> go.Figure:
        if panel.secondary_y:  # noqa: SIM108
            fig = make_subplots(specs=[[{"secondary_y": True}]])
        else:
            fig = go.Figure()

        for layer in panel.layers:
            trace, on_secondary = self._layer_to_trace(layer)
            if panel.secondary_y and on_secondary:
                fig.add_trace(trace, secondary_y=True)
            else:
                fig.add_trace(trace)

        log = _log_axes(panel)
        for ann in panel.annotations:
            self._add_annotation(fig, ann, log=log)

        fig.update_layout(
            title=dict(text=title or panel.title),
            xaxis=dict(title=panel.x_title),
            width=panel.width,
            height=panel.height,
            template=DEFAULT_THEME,
        )

        if panel.secondary_y:
            fig.update_yaxes(title_text=panel.y_title, secondary_y=False)
            fig.update_yaxes(title_text=panel.secondary_y_title, secondary_y=True)
        else:
            fig.update_layout(yaxis=dict(title=panel.y_title))

        self._apply_hints(fig, panel.backend_hints)
        if axis := _category_axis(panel):
            fig.update_xaxes(**axis)
        _apply_scales(fig, panel)

        if any(layer.mark in _THREE_D for layer in panel.layers):
            # A 3D trace reads its axes from layout.scene: a title in layout.xaxis or layout.yaxis is never drawn.
            titles = {"xaxis": panel.x_title, "yaxis": panel.y_title, "zaxis": panel.z_title}
            fig.update_layout(scene={axis: dict(title=dict(text=text)) for axis, text in titles.items()})
            eye = panel.backend_hints.get("camera_eye")
            if eye is not None:
                # Where the scene is seen from. Plotly's own place is on the body diagonal of the scene's box,
                # from where the near and the far corner of a cube are one point.
                fig.update_layout(scene_camera_eye=dict(zip("xyz", eye, strict=True)))

        return fig

    def _apply_hints(self, fig: go.Figure, hints: dict[str, Any]) -> None:
        """Apply a single panel's backend hints to its axes and layout."""
        if hints.get("equal_aspect"):
            fig.update_yaxes(scaleanchor="x", scaleratio=1)
        if hints.get("bar_mode"):
            # How bar layers that share a category are placed: "overlay" draws them in the same place.
            fig.update_layout(barmode=hints["bar_mode"])
        # A tick for every category on the axes the hint names ("x", "xy"), and a margin that grows to hold the
        # longest name.
        every = hints.get("label_every_category", "")
        if "x" in every:
            fig.update_xaxes(tickmode="linear", automargin=True)
        if "y" in every:
            fig.update_yaxes(tickmode="linear", automargin=True)
        if hints.get("own_frame"):
            # A panel that draws its own frame, such as a triangle of blends: x and y are places on the page, on
            # one scale, and the axes are not drawn.
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)

    # ------------------------------------------------------------------
    # Multi-panel rendering
    # ------------------------------------------------------------------

    def _multi_panel(self, spec: ChartSpec) -> go.Figure:
        n = len(spec.panels)
        cols = min(spec.columns, n)
        rows = (n + cols - 1) // cols

        subtitles = [p.title for p in spec.panels]
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=subtitles)

        # The y axis of the first panel of each group that shares a response axis: the hint's value names the group.
        shared_with: dict[Any, str] = {}
        for idx, panel in enumerate(spec.panels):
            row = idx // cols + 1
            col = idx % cols + 1

            for layer in panel.layers:
                trace, _ = self._layer_to_trace(layer)
                fig.add_trace(trace, row=row, col=col)

            fig.update_xaxes(title_text=panel.x_title, row=row, col=col)
            fig.update_yaxes(title_text=panel.y_title, row=row, col=col)
            if axis := _category_axis(panel):
                fig.update_xaxes(**axis, row=row, col=col)
            _apply_scales(fig, panel, row=row, col=col)
            if group := panel.backend_hints.get("share_y"):  # one response axis: the panels' slopes compare
                if group not in shared_with:
                    shared_with[group] = "y" if idx == 0 else f"y{idx + 1}"
                else:
                    fig.update_yaxes(matches=shared_with[group], row=row, col=col)

            log = _log_axes(panel)
            for ann in panel.annotations:
                self._add_annotation(fig, ann, row=row, col=col, log=log)

        fig.update_layout(
            title=dict(text=spec.title),
            template=DEFAULT_THEME,
            showlegend=True,
        )
        if rows > 1:  # Plotly's default height squeezes a second row of panels and more into half of it each
            fig.update_layout(height=300 * rows)

        return fig

    # ------------------------------------------------------------------
    # Layer → Plotly trace
    # ------------------------------------------------------------------

    def _layer_to_trace(self, layer: LayerSpec) -> tuple[BaseTraceType, bool]:  # noqa: PLR0911
        """Convert a :class:`LayerSpec` to a Plotly trace.

        Returns
        -------
        tuple[go.BaseTraceType, bool]
            The trace and whether it targets the secondary y-axis.

        Raises
        ------
        NotImplementedError
            If the layer uses :attr:`MarkType.area`, which is declared in
            the spec vocabulary but not implemented here.
        """
        on_secondary = layer.style.get("secondary_y", False)
        mark = layer.mark if isinstance(layer.mark, MarkType) else MarkType(layer.mark)

        if mark == MarkType.area:
            msg = "MarkType.area is declared in the spec vocabulary but not implemented in the Plotly adapter."
            raise NotImplementedError(msg)

        # Marks that don't read from layer.x.field / layer.y.field at the
        # row level (they use layer.style grids or row-level ``q_stats``).
        if mark == MarkType.contour:
            return self._contour_trace(layer), on_secondary
        if mark == MarkType.surface:
            return self._surface_trace(layer), on_secondary
        if mark == MarkType.heatmap:
            return self._heatmap_trace(layer), on_secondary
        if mark == MarkType.wireframe:
            return self._wireframe_trace(layer), on_secondary
        if mark == MarkType.boxplot:
            return self._boxplot_trace(layer), on_secondary

        x_vals = [row[layer.x.field] for row in layer.data] if layer.x else []
        y_vals = [row[layer.y.field] for row in layer.data] if layer.y else []

        if mark == MarkType.bar:
            return self._bar_trace(layer, x_vals, y_vals), on_secondary

        if mark == MarkType.line:
            return self._line_trace(layer, x_vals, y_vals), on_secondary

        if mark == MarkType.scatter:
            return self._scatter_trace(layer, x_vals, y_vals), on_secondary

        # MarkType.text: ``mark`` is a MarkType, and every other member returns above.
        return self._text_trace(layer, x_vals, y_vals), on_secondary

    def _bar_trace(
        self,
        layer: LayerSpec,
        x_vals: list,
        y_vals: list,
    ) -> go.Bar:
        colors = layer.style.get("colors")
        kwargs: dict[str, Any] = {
            "x": x_vals,
            "y": y_vals,
            "name": layer.name,
            "marker": dict(color=colors or layer.color or DOE_PALETTE["primary"]),
            "opacity": layer.opacity,
        }
        error_y = layer.style.get("error_y")
        if error_y is not None:
            arr = [abs(float(e)) if e is not None else 0.0 for e in error_y]
            if any(v > 0 for v in arr):
                kwargs["error_y"] = dict(type="data", array=arr, visible=True)
        return go.Bar(**kwargs)

    def _line_trace(
        self,
        layer: LayerSpec,
        x_vals: list,
        y_vals: list,
    ) -> go.Scatter:
        dash = layer.style.get("dash", "solid")
        width = layer.style.get("width", 2)
        return go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines+markers" if layer.style.get("show_points") else "lines",  # as ECharts draws its symbols
            name=layer.name,
            line=dict(
                color=layer.color or DOE_PALETTE["primary"],
                dash=dash,
                width=width,
            ),
            opacity=layer.opacity,
            hoverinfo=layer.style.get("hoverinfo"),  # None leaves it to Plotly: the point's x and y
            showlegend=layer.style.get("show_legend"),  # None leaves it to Plotly: shown
            legendgroup=layer.style.get("legend_group"),
        )

    def _scatter_trace(
        self,
        layer: LayerSpec,
        x_vals: list,
        y_vals: list,
    ) -> go.Scatter:
        size = layer.style.get("size", 8)
        symbol = layer.style.get("symbol", "circle")
        colors = layer.style.get("colors")
        hover_field = layer.style.get("hover_field")
        hover_text = [row.get(hover_field, "") for row in layer.data] if hover_field else None
        marker: dict[str, Any] = {
            "color": colors or layer.color or DOE_PALETTE["primary"],
            "size": size,
            "symbol": symbol,
        }
        edge_color = layer.style.get("edge_color")
        if edge_color is not None:
            marker["line"] = {
                "color": edge_color,
                "width": layer.style.get("edge_width", 1),
            }
        return go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="markers",
            name=layer.name,
            marker=marker,
            opacity=layer.opacity,
            text=hover_text,
            hoverinfo="text" if hover_text is not None else layer.style.get("hoverinfo"),
            showlegend=layer.style.get("show_legend"),  # None leaves it to Plotly: shown
            # Layers of one group, in several panels, are shown and hidden together by one legend entry.
            legendgroup=layer.style.get("legend_group"),
        )

    def _contour_trace(self, layer: LayerSpec) -> go.Contour:
        x_vals = layer.style.get("x_grid", [])
        y_vals = layer.style.get("y_grid", [])
        z_matrix = layer.style.get("z_matrix", [])

        # Contour levels. `contours` may carry explicit start/end/size, which is
        # how a caller pins the levels to specification limits rather than
        # letting plotly choose them.
        contours: dict[str, Any] = dict(layer.style.get("contours", {}))
        contours.setdefault("showlabels", layer.style.get("showlabels", True))
        coloring = layer.style.get("contours_coloring")
        if coloring is not None:
            contours["coloring"] = coloring

        trace_kwargs: dict[str, Any] = {
            "x": x_vals,
            "y": y_vals,
            "z": z_matrix,
            "name": layer.name,
            "colorscale": layer.style.get("colorscale", _SURFACE_COLORSCALE),
            "contours": contours,
            "opacity": layer.opacity,
            "showscale": layer.style.get("showscale", True),
        }

        # Only forward the optional keys when set: passing zmin/zmax of None
        # would override plotly's own auto-ranging. ``fillcolor`` shades the
        # excluded side of a constraint contour (``contours.type`` "constraint"),
        # and ``hoverinfo`` "skip" keeps such a layer out of the hover labels.
        for key in ("zmin", "zmax", "ncontours", "fillcolor", "hoverinfo"):
            value = layer.style.get(key)
            if value is not None:
                trace_kwargs[key] = value

        # With line-drawn contours the layer color is the line color, and the layer is named in the legend, so
        # several responses overlaid on one panel can be told apart. Plotly reads ``line.color`` only when the
        # coloring is "none", which draws the lines alone; under "lines" it takes each line's color from the
        # colorscale by its level, whatever ``line.color`` says.
        if layer.color and contours.get("coloring") == "lines":
            contours["coloring"] = "none"
            trace_kwargs["line"] = dict(color=layer.color, width=2)
            trace_kwargs["showscale"] = False
            trace_kwargs["showlegend"] = True
        if "line_width" in layer.style:
            trace_kwargs["line"] = {**trace_kwargs.get("line", {}), "width": layer.style["line_width"]}

        return go.Contour(**trace_kwargs)

    def _surface_trace(self, layer: LayerSpec) -> go.Surface:
        x_vals = layer.style.get("x_grid", [])
        y_vals = layer.style.get("y_grid", [])
        z_matrix = layer.style.get("z_matrix", [])
        return go.Surface(
            x=x_vals,
            y=y_vals,
            z=z_matrix,
            name=layer.name,
            colorscale=_SURFACE_COLORSCALE,
        )

    def _heatmap_trace(self, layer: LayerSpec) -> go.Heatmap:
        """Build a heatmap from the layer's grid; ``zmin``, ``zmax`` and ``colorscale`` in its style fix the colors."""
        style = layer.style
        return go.Heatmap(
            x=style.get("x_grid", []),
            y=style.get("y_grid", []),
            z=style.get("z_matrix", []),
            name=layer.name,
            colorscale=style.get("colorscale", _SURFACE_COLORSCALE),
            zmin=style.get("zmin"),
            zmax=style.get("zmax"),
        )

    def _text_trace(
        self,
        layer: LayerSpec,
        x_vals: list,
        y_vals: list,
    ) -> go.Scatter:
        text_vals = [row.get("text", "") for row in layer.data]
        return go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="text",
            text=text_vals,
            name=layer.name,
            textfont=dict(size=layer.style.get("size", 12)),
            # Beside a marker the text names, not on it: one position, or one for each text.
            textposition=layer.style.get("position", "middle center"),
            showlegend=layer.style.get("show_legend"),  # None leaves it to Plotly: shown
        )

    def _boxplot_trace(self, layer: LayerSpec) -> go.Box:
        """Build a Plotly box trace from pre-computed quartiles.

        Each row in ``layer.data`` provides ``group`` (category label)
        and ``q_stats`` as ``[lower whisker end, Q1, median, Q3, upper whisker end]`` - matching
        the wire format used by the ECharts adapter.
        """
        groups = [row["group"] for row in layer.data]
        lower = [row["q_stats"][0] for row in layer.data]
        q1 = [row["q_stats"][1] for row in layer.data]
        median = [row["q_stats"][2] for row in layer.data]
        q3 = [row["q_stats"][3] for row in layer.data]
        upper = [row["q_stats"][4] for row in layer.data]
        return go.Box(
            x=groups,
            lowerfence=lower,
            q1=q1,
            median=median,
            q3=q3,
            upperfence=upper,
            name=layer.name,
            marker=dict(color=layer.color or DOE_PALETTE["primary"]),
            opacity=layer.opacity,
            boxpoints=False,
        )

    def _wireframe_trace(self, layer: LayerSpec) -> go.Scatter3d:
        """Build a 3D trace of lines, of points, or of both, from a wireframe layer.

        The layer's style says which: lines of its ``width``, markers of its ``size``, and neither where that is
        zero. A layer that gives neither is drawn as both, joined in the order of its rows. The rows' ``text``,
        where any has some, is written beside the points. A ``hover_field`` names the rows' own tooltip, and an
        ``edge_color`` outlines the points, as for a scatter layer.
        """
        x_vals = [row[layer.x.field] for row in layer.data] if layer.x else []
        y_vals = [row[layer.y.field] for row in layer.data] if layer.y else []
        z_vals = [row[layer.z.field] for row in layer.data] if layer.z else []
        text = [row.get("text", "") for row in layer.data]
        unsaid = "width" not in layer.style and "size" not in layer.style
        width = layer.style.get("width", 3 if unsaid else 0)
        size = layer.style.get("size", 5 if unsaid else 0)
        drawn = {"lines": width > 0, "markers": size > 0, "text": any(text)}
        marker: dict[str, Any] = dict(size=size or 5, color=layer.color or DOE_PALETTE["primary"])
        if layer.style.get("edge_color") is not None:
            marker["line"] = dict(color=layer.style["edge_color"], width=layer.style.get("edge_width", 1))
        hover_field = layer.style.get("hover_field")
        return go.Scatter3d(
            x=x_vals,
            y=y_vals,
            z=z_vals,
            mode="+".join(part for part, on in drawn.items() if on) or "none",  # Plotly's word for none of them
            name=layer.name,
            line=dict(color=layer.color or DOE_PALETTE["primary"], width=width or 3),
            marker=marker,
            text=text,
            textposition="top center",
            hovertext=[row.get(hover_field, "") for row in layer.data] if hover_field else None,
            hoverinfo="text" if hover_field else None,
        )

    # ------------------------------------------------------------------
    # Annotations → Plotly shapes / annotations
    # ------------------------------------------------------------------

    def _add_annotation(
        self,
        fig: go.Figure,
        ann: Annotation,
        *,
        row: int | None = None,
        col: int | None = None,
        log: str = "",
    ) -> None:
        # A member or its plain string value: AnnotationType is a str-Enum, so both convert.
        at = AnnotationType(ann.annotation_type)

        color = ann.style.get("color", DOE_PALETTE["threshold_me"])
        dash = ann.style.get("dash", "dash")
        width = ann.style.get("width", 2)

        if at in (AnnotationType.reference_line, AnnotationType.significance_threshold):
            if ann.value is None:
                return
            if ann.axis == "y":
                fig.add_hline(
                    y=ann.value,
                    line_dash=dash,
                    line_color=color,
                    line_width=width,
                    annotation_text=ann.label,
                    annotation_position="top right",
                    row=row or "all",
                    col=col or "all",
                    **_label_at("y", ann.value, log),
                )
            else:
                fig.add_vline(
                    x=ann.value,
                    line_dash=dash,
                    line_color=color,
                    line_width=width,
                    annotation_text=ann.label,
                    annotation_position="top right",
                    row=row or "all",
                    col=col or "all",
                    **_label_at("x", ann.value, log),
                )

        elif at == AnnotationType.reference_band:
            if ann.value is None or ann.value_end is None:
                return
            band_color = ann.style.get("fill_color", "rgba(37, 99, 235, 0.1)")
            if ann.axis == "y":
                fig.add_hrect(
                    y0=ann.value,
                    y1=ann.value_end,
                    fillcolor=band_color,
                    line_width=0,
                    row=row or "all",
                    col=col or "all",
                )
            else:
                fig.add_vrect(
                    x0=ann.value,
                    x1=ann.value_end,
                    fillcolor=band_color,
                    line_width=0,
                    row=row or "all",
                    col=col or "all",
                )

        elif at == AnnotationType.constraint_region:
            x_min = ann.style.get("x_min")
            x_max = ann.style.get("x_max")
            y_min = ann.style.get("y_min")
            y_max = ann.style.get("y_max")
            fill_color = ann.style.get("color", "rgba(220, 38, 38, 0.15)")
            if x_min is not None and x_max is not None:
                fig.add_vrect(
                    x0=x_min,
                    x1=x_max,
                    fillcolor=fill_color,
                    line_width=0,
                    annotation_text=ann.label,
                    row=row or "all",
                    col=col or "all",
                    **_label_at("x", x_max, log),
                )
            if y_min is not None and y_max is not None:
                fig.add_hrect(
                    y0=y_min,
                    y1=y_max,
                    fillcolor=fill_color,
                    line_width=0,
                    annotation_text=ann.label,
                    row=row or "all",
                    col=col or "all",
                    **_label_at("y", y_max, log),
                )

        else:  # AnnotationType.label, the one member left
            msg = "AnnotationType.label is declared in the spec vocabulary but not implemented in the Plotly adapter."
            raise NotImplementedError(msg)
