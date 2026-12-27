"""Cube plot: 3D wireframe with response values at 2^3 design vertices.

A cube plot displays the predicted (or observed) response at each
corner of the design cube for a 3-factor experiment.  Fully custom -
no charting library provides this natively.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from process_improve.experiments.visualization.plots._fitted_model import FittedModel, held_words
from process_improve.experiments.visualization.plots.registry import BasePlot, register_plot
from process_improve.experiments.visualization.plots.surfaces import (
    _coded_runs,
    _warn_of_uncoded_runs,
)
from process_improve.visualization.colors import DOE_PALETTE
from process_improve.visualization.spec import (
    ChartSpec,
    Encoding,
    LayerSpec,
    PanelSpec,
)
from process_improve.visualization.types import MarkType

#: Where the cube is seen from, in Plotly's scene: in front, to the right and above, so the first factor runs to
#: the right, the second into the page and the third up. No two corners are then one point on the page.
_CAMERA_EYE = (1.1, -2.4, 0.9)

#: The cube's twelve edges, as pairs of corners in the order ``itertools.product([-1, 1], repeat=3)`` lists them.
_EDGES = ((0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7))


def _at(levels: Sequence[float]) -> dict[str, Any]:
    """Return a point's place on the three axes, from its level of each factor."""
    x, y, z = (float(level) for level in levels)
    return {"x": x, "y": y, "z": z}


def _four_figures(value: float) -> str:
    """Write a number to four significant figures, in full: ``12350`` and ``0.00001235``, never ``1.235e+04``."""
    return np.format_float_positional(float(f"{value:.4g}"), trim="-")


@register_plot("cube_plot")
class CubePlot(BasePlot):
    """Cube plot for 3-factor designs.

    A 3D cube of :class:`MarkType.wireframe` layers (``go.Scatter3d`` in Plotly,
    ``scatter3D`` in ECharts): its twelve edges, drawn as lines, and two kinds of
    points.

    - **Vertices**, with a model: the predicted response at each of the 8 corners
      (2^3 = 8), written to four significant figures.
    - **Runs**, with ``design_data``: a point at each distinct setting of the three
      factors that was run, wherever it is: a corner, the middle of an edge (a
      Box-Behnken design) or the center. Its tooltip gives the number of runs there
      and their mean response. Without a model, the mean response is written beside
      the point.

    With more factors than the three drawn, the first three of a longer list, the predictions
    hold each other factor at its ``hold_values`` entry, else at its center, or averaged over its
    levels for a factor of labels: the title and ``metadata["held"]`` say where. The mean response
    of the runs at a corner is at whatever those runs had, which its tooltip says.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"coefficients"`` key, or
    ``design_data`` with ``response_column``, and at least 3 factors.
    """

    def to_spec(self) -> ChartSpec:
        """Build a cube plot ChartSpec.

        Returns
        -------
        ChartSpec
        """
        model = FittedModel(self)
        factors = self.factors_to_plot or model.sweepable(self._get_factor_names())
        if len(factors) < 3:
            return ChartSpec(title="Cube Plot - need exactly 3 factors")

        trio = (factors[0], factors[1], factors[2])
        shown = [self.factor_labels.get(name) or name for name in trio]  # on the axes and in the tooltips
        corners = list(itertools.product([-1, 1], repeat=3))
        coefficients = self._get_coefficients()
        runs = self._design_points(trio)
        if coefficients:
            values = [model.at(self.hold_values, dict(zip(trio, corner, strict=True))) for corner in corners]
        elif runs is not None and "mean" in runs:
            # The mean response of the runs at each corner, and NaN at a corner without a run.
            at_corner = runs.set_index(list(trio))["mean"]
            values = [float(at_corner.get(corner, np.nan)) for corner in corners]
        else:
            return ChartSpec(title="Cube Plot - cannot compute vertex values")

        def layer(name: str, data: list[dict[str, Any]], color: str, style: dict[str, Any]) -> LayerSpec:
            """Return a layer of the cube, on the three factors' axes."""
            x, y, z = (Encoding(field=axis, title=title) for axis, title in zip("xyz", shown, strict=True))
            return LayerSpec(mark=MarkType.wireframe, data=data, x=x, y=y, z=z, name=name, color=color, style=style)

        edge_data: list[dict[str, Any]] = []
        for edge in _EDGES:
            edge_data += [{**_at(corners[end]), "text": ""} for end in edge]
            edge_data.append({"x": None, "y": None, "z": None, "text": ""})  # a gap, so no line joins two edges
        # The grid's own gray is all but invisible on a white page.
        layers = [layer("Edges", edge_data, DOE_PALETTE["neutral"], {"width": 3, "size": 0})]
        if coefficients:
            vertex_data = [
                {**_at(corner), "text": _four_figures(value), "value": value}
                for corner, value in zip(corners, values, strict=True)
            ]
            layers.append(layer("Vertices", vertex_data, DOE_PALETTE["primary"], {"size": 8}))
        held = model.held(self.hold_values, trio) if coefficients else {}
        scale = self._transformed_name() if coefficients else None  # without a model the runs' own means are drawn
        if runs is not None:
            # A white face and a dark edge, as on the contour plot. Without a model, each has its mean response.
            style = {"size": 5, "width": 0, "hover_field": "hover", "edge_color": "#1a1a1a", "edge_width": 1.5}
            # The runs there have settings of their own of the factors the corners hold.
            measured = "mean response" + (", as measured" if scale else "")
            measured += f", at the runs' own {', '.join(held)}" if held else ""
            run_data = self._runs_data(runs, dict(zip(trio, shown, strict=True)), measured, labelled=not coefficients)
            layers.append(layer("Runs", run_data, "#ffffff", style))

        title = f"Cube Plot{f' of {scale}' if scale else ''}: {trio[0]} x {trio[1]} x {trio[2]}{held_words(held)}"
        panel = PanelSpec(
            layers=layers,
            title=title,
            x_title=shown[0],
            y_title=shown[1],
            z_title=shown[2],
            backend_hints={"camera_eye": _CAMERA_EYE},
        )
        return ChartSpec(
            panels=[panel],
            title=title,
            plot_type="cube_plot",
            metadata={
                "factors": list(trio),
                "held": held,
                "vertices": [
                    {"levels": list(corner), "value": value} for corner, value in zip(corners, values, strict=True)
                ],
                "design_points": [] if runs is None else runs.to_dict("records"),
                "requires_gl": True,
            },
        )

    def _design_points(self, trio: tuple[str, str, str]) -> pd.DataFrame | None:
        """Return the distinct settings of the three factors that were run, or None without those columns.

        One row for each, with the number of runs there (``n_runs``) and, given the
        response's column, their mean response (``mean``). With more factors than three
        the runs at one setting of these three differ in the others, and the mean is over them.
        """
        rows = _coded_runs(self)
        data = pd.DataFrame(rows)
        if not set(trio) <= set(data.columns):
            return None
        _warn_of_uncoded_runs(rows, trio)
        grouped = data.groupby(list(trio), sort=True)
        points = grouped.size().rename("n_runs").reset_index()
        if self.response_column is not None and self.response_column in data.columns:
            points["mean"] = grouped[self.response_column].mean().to_numpy()
        return points

    @staticmethod
    def _runs_data(runs: pd.DataFrame, shown: dict[str, str], measured: str, *, labelled: bool) -> list[dict[str, Any]]:
        """Return a point for each setting that was run; with ``labelled``, its mean response is written beside it.

        ``shown`` maps each of the three factors to the name its tooltip gives it, and ``measured`` names the mean.
        """
        data = []
        for row in runs.to_dict("records"):
            mean = float(row.get("mean", np.nan))
            written = _four_figures(mean) if np.isfinite(mean) else ""  # nothing for a setting with no result yet
            lines = [f"{title}: {row[name]:g}" for name, title in shown.items()] + [f"runs: {row['n_runs']}"]
            if written:
                lines.append(f"{measured}: {written}")
            point = {
                **_at([row[name] for name in shown]),
                "text": written if labelled else "",
                "hover": "<br>".join(lines),
            }
            data.append(point)
        return data
