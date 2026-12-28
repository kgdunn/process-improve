"""Abstract base class for chart-spec adapters."""

from __future__ import annotations

import textwrap
from abc import ABC, abstractmethod
from numbers import Real
from typing import Any

from process_improve.visualization.spec import Annotation, ChartSpec, LayerSpec, PanelSpec
from process_improve.visualization.types import AnnotationType, MarkType, ScaleType

#: The marks that no adapter draws on a log axis: a grid is drawn by its cells, and 3D has axes of its own.
_NOT_ON_LOG = (MarkType.contour, MarkType.heatmap, MarkType.surface, MarkType.wireframe)


def category_order(panel: PanelSpec) -> list[Any]:
    """Return the categories of a panel's x axis, each once: by value when all are numbers, else as first reached.

    A panel's layers can reach the categories in different orders (a line that skips a level, a layer of runs that
    repeats them), and both Plotly and ECharts otherwise place each category where it first appears.
    """
    seen = list(
        dict.fromkeys(
            row[layer.x.field]
            for layer in panel.layers
            if layer.x is not None and layer.x.scale.value == "category"
            for row in layer.data
            if layer.x.field in row
        )
    )
    try:
        return sorted(seen, key=float)
    except (TypeError, ValueError):
        return seen


def axis_domain(panel: PanelSpec, axis: str) -> tuple[float, float] | None:
    """Return the range a panel's layers fix for its ``"x"`` or (first) ``"y"`` axis: the first ``Encoding.domain``.

    A layer drawn on a panel's second y axis does not fix the first. None leaves the range to the backend.
    """
    for layer in panel.layers:
        encoding = getattr(layer, axis)
        on_second = axis == "y" and panel.secondary_y and layer.style.get("secondary_y")
        if encoding is not None and encoding.domain is not None and not on_second:
            return encoding.domain
    return None


def is_log_axis(panel: PanelSpec, axis: str, *, second: bool = False) -> bool:
    """Report whether a panel's ``"x"`` or ``"y"`` axis is a log axis: one of its layers has that ``Encoding.scale``.

    With ``second``, the panel's second y axis. Every number the panel places on a log axis must be positive.

    Raises
    ------
    NotImplementedError
        If a contour, a heat map or a layer in three dimensions asks for a log scale.
    ValueError
        If a layer, or a line or band of the panel, has a number of zero or less on a log axis.
    """
    on_axis = [
        (layer, encoding)
        for layer in panel.layers
        if (encoding := getattr(layer, axis)) is not None
        and (axis == "x" or bool(panel.secondary_y and layer.style.get("secondary_y")) == second)
    ]
    for layer in panel.layers:
        scales = [encoding.scale for encoding in (layer.x, layer.y, layer.z) if encoding is not None]
        if layer.mark in _NOT_ON_LOG and ScaleType.log in scales:
            msg = f"ScaleType.log is not implemented for a {MarkType(layer.mark).value} layer ({layer.name!r})."
            raise NotImplementedError(msg)
    if all(encoding.scale != ScaleType.log for _, encoding in on_axis):
        return False
    title = {"x": panel.x_title, "y": panel.secondary_y_title if second else panel.y_title}[axis]
    placed = [
        (f"layer {layer.name!r}", value)
        for layer, encoding in on_axis
        for value in [*_on_the_axis(layer, encoding.field, axis), *(encoding.domain or ())]
    ]
    if not second:
        placed += [("a line or band", value) for ann in panel.annotations for value in _marked_at(ann, axis)]
    for what, value in placed:
        if isinstance(value, Real) and value <= 0:
            msg = f"The {axis} axis {title!r} is a log axis, which has positive numbers only: {what} has {value:g}."
            raise ValueError(msg)
    return True


def _on_the_axis(layer: LayerSpec, field: str, axis: str) -> list[Any]:
    """Return what a layer places on an axis: its values, a box's five numbers and the low ends of a bar's errors."""
    values = [row.get(field) for row in layer.data]
    if axis == "y" and layer.mark == MarkType.boxplot:
        values += [value for row in layer.data for value in row["q_stats"]]
    if axis == "y" and layer.mark == MarkType.bar:
        errors = zip(values, layer.style.get("error_y") or [], strict=False)
        values += [value - abs(error) for value, error in errors if value is not None and error is not None]
    return values


def _marked_at(ann: Annotation, axis: str) -> list[Any]:
    """Return the places of a line, band or region on an axis."""
    if AnnotationType(ann.annotation_type) == AnnotationType.constraint_region:
        return [ann.style.get(f"{axis}_min"), ann.style.get(f"{axis}_max")]
    return [ann.value, ann.value_end] if ann.axis == axis else []


class AbstractAdapter(ABC):
    """Convert a :class:`ChartSpec` to a backend-native representation.

    Subclasses implement :meth:`render` (full spec) and
    :meth:`render_panel` (single panel).
    """

    @abstractmethod
    def render(self, spec: ChartSpec) -> Any:  # noqa: ANN401
        """Convert a full :class:`ChartSpec` to the native format.

        Parameters
        ----------
        spec : ChartSpec
            The backend-agnostic chart specification.

        Returns
        -------
        Any
            Native representation (e.g. Plotly figure dict or ECharts
            option dict).
        """

    @abstractmethod
    def render_panel(self, panel: PanelSpec) -> Any:  # noqa: ANN401
        """Convert a single :class:`PanelSpec` to the native format.

        Parameters
        ----------
        panel : PanelSpec
            One chart panel.

        Returns
        -------
        Any
            Native representation for this panel.
        """


def refusal_lines(spec: ChartSpec) -> tuple[list[str], list[str]]:
    """Return the title and the reason of a chart that is not drawn, one without panels, in lines that fit across it.

    The reason is the spec's ``metadata["reason"]``, and may be empty: many titles say all there is to say.
    """
    return textwrap.wrap(spec.title, 60), textwrap.wrap(str(spec.metadata.get("reason", "")), 80)
