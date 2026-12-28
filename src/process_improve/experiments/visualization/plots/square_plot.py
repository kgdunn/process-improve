"""Square plot: 2D box with response values at the four 2^2 design vertices.

A square plot is the 2-factor analog of :class:`CubePlot`: it displays
the predicted (or observed) response at each corner of a 2x2 design.
Common in introductory DoE worksheets where readers reason about main
effects and interactions by inspecting the four corner responses.
"""

from __future__ import annotations

import itertools
import math

from process_improve.experiments.visualization.plots._fitted_model import FittedModel, held_words
from process_improve.experiments.visualization.plots.registry import (
    BasePlot,
    _four_figures,
    _warn_of_uncoded_runs,
    register_plot,
)
from process_improve.experiments.visualization.plots.surfaces import _coded_runs
from process_improve.visualization.colors import DOE_PALETTE
from process_improve.visualization.spec import (
    ChartSpec,
    Encoding,
    LayerSpec,
    PanelSpec,
)
from process_improve.visualization.types import MarkType


def _corner_text(value: float) -> str:
    """Write a corner's response: to two decimals, or to four figures below 1; nothing at a corner that was not run."""
    if math.isnan(value):
        return ""
    return _four_figures(value) if 0 < abs(value) < 1 else f"{value:.2f}"


@register_plot("square_plot")
class SquarePlot(BasePlot):
    """Square plot for 2-factor designs.

    Displays a 2D square with predicted response values at each of the
    four vertices of a 2x2 design.  The four edges are drawn as straight
    lines; each corner is annotated with its response value, and a corner
    without a run, when the runs' own means are drawn, with none.

    With more factors than the two drawn, the first two of a longer list, the
    predictions hold each other factor as :class:`CubePlot` does, and the title
    and ``metadata["held"]`` say where.

    Data sources
    ------------
    Requires ``analysis_results`` with a ``"coefficients"`` key, or
    ``design_data`` with ``response_column``, and at least 2 factors.
    """

    def to_spec(self) -> ChartSpec:
        """Build a square plot ChartSpec.

        Returns
        -------
        ChartSpec
        """
        model = FittedModel(self)
        factors = self.factors_to_plot or model.sweepable(self._get_factor_names())
        if len(factors) < 2:
            return ChartSpec(title="Square Plot - need exactly 2 factors")

        f1, f2 = factors[0], factors[1]
        x_title, y_title = self._label(f1), self._label(f2)

        vertices = list(itertools.product([-1, 1], repeat=2))
        vertex_values = self._get_vertex_values(model, f1, f2, vertices)

        if vertex_values is None:
            return ChartSpec(title="Square Plot - cannot compute vertex values")

        vertex_data = [
            {
                "x": float(x),
                "y": float(y),
                "text": _corner_text(val),
                "value": val,
            }
            for (x, y), val in zip(vertices, vertex_values)  # noqa: B905
        ]

        vertex_layer = LayerSpec(
            mark=MarkType.scatter,
            data=vertex_data,
            x=Encoding(field="x", title=x_title),
            y=Encoding(field="y", title=y_title),
            name="Vertices",
            color=DOE_PALETTE["primary"],
            style={"size": 12},
        )
        # Each value is written inside the square beside its corner, where no edge crosses it and no axis cuts it off.
        inward = [f"{'top' if y < 0 else 'bottom'} {'right' if x < 0 else 'left'}" for x, y in vertices]
        value_layer = LayerSpec(
            mark=MarkType.text,
            data=vertex_data,
            x=Encoding(field="x"),
            y=Encoding(field="y"),
            name="Responses",
            style={"size": 12, "position": inward, "show_legend": False},
        )

        # Edge order: traverse the square ((-1,-1) -> (1,-1) -> (1,1) -> (-1,1) -> close)
        edge_order = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]
        edge_data = [{"x": float(x), "y": float(y), "text": ""} for x, y in edge_order]

        edge_layer = LayerSpec(
            mark=MarkType.line,
            data=edge_data,
            x=Encoding(field="x"),
            y=Encoding(field="y"),
            name="Edges",
            color=DOE_PALETTE["grid"],
            style={"width": 1, "size": 0},
        )

        scale = self._transformed_name() if model.coefficients else None  # without a model the runs' means are drawn
        held = model.held(self.hold_values, (f1, f2)) if model.coefficients else {}
        title = f"Square Plot{f' of {scale}' if scale else ''}: {f1} x {f2}{held_words(held)}"
        panel = PanelSpec(
            layers=[edge_layer, vertex_layer, value_layer],
            title=title,
            x_title=x_title,
            y_title=y_title,
        )

        return ChartSpec(
            panels=[panel],
            title=title,
            plot_type="square_plot",
            metadata={
                "factors": [f1, f2],
                "held": held,
                "vertices": [
                    {"levels": list(v), "value": val}
                    for v, val in zip(vertices, vertex_values)  # noqa: B905
                ],
            },
        )

    def _get_vertex_values(
        self,
        model: FittedModel,
        f1: str,
        f2: str,
        vertices: list[tuple[int, ...]],
    ) -> list[float] | None:
        """Compute response values at the four square vertices.

        Tries model prediction first, then raw-data lookup, mirroring
        :class:`CubePlot._get_vertex_values`.
        """
        if model.coefficients:
            return [model.at(self.hold_values, {f1: float(v[0]), f2: float(v[1])}) for v in vertices]

        if self.design_data and self.response_column:
            import pandas as pd  # noqa: PLC0415

            df = pd.DataFrame(rows := _coded_runs(self))
            if all(c in df.columns for c in [f1, f2, self.response_column]):
                _warn_of_uncoded_runs(rows, [f1, f2])
                values = []
                for v in vertices:
                    mask = (df[f1] == v[0]) & (df[f2] == v[1])
                    subset = df[mask]
                    if len(subset) > 0:
                        values.append(float(subset[self.response_column].mean()))
                    else:
                        values.append(float("nan"))
                return values

        return None
