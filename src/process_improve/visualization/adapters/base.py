"""Abstract base class for chart-spec adapters."""

from __future__ import annotations

import textwrap
from abc import ABC, abstractmethod
from typing import Any

from process_improve.visualization.spec import ChartSpec, PanelSpec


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
