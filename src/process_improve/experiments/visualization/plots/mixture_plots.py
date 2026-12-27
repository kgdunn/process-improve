# (c) Kevin Dunn, 2010-2026. MIT License.

"""Plots of a fitted mixture model: over a triangle of three components, and along each Cox direction.

The components of a blend sum to 1, so no two of them can be drawn against each other with
the others held. Two plots draw a Scheffe model of a blend instead:

- ``ternary``: three components on a triangle. Each corner is the blend richest in one
  component, and a component's proportion falls in equal steps from its corner to the
  side opposite. The fitted response is drawn as contours, with the runs and the blends
  that cannot be run.
- ``cox_trace``: any number of components, each along its Cox direction through a
  reference blend, where the others keep their proportions to each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from process_improve.experiments._analyses.mixture import (
    BLEND_SUM_TOLERANCE,
    component_limits,
    cox_reference,
    effect_span,
)
from process_improve.experiments.designs_mixture_constrained import CUBIC_DIFFERENCE
from process_improve.experiments.visualization.plots._fitted_model import refuse_no_estimate
from process_improve.experiments.visualization.plots.registry import BasePlot, register_plot
from process_improve.visualization.colors import (
    CANNOT_RUN_FILL,
    COLOR_MAPS,
    DEFAULT_COLOR_MAP,
    DOE_PALETTE,
    FACTOR_COLORS,
)
from process_improve.visualization.spec import ChartSpec, Encoding, LayerSpec, PanelSpec
from process_improve.visualization.types import MarkType

if TYPE_CHECKING:
    from process_improve.experiments.region import DesignRegion

# ---------------------------------------------------------------------------
# The model of a blend
# ---------------------------------------------------------------------------


def _components_of(term: str) -> tuple[str, ...]:
    """Return the components a Scheffe term multiplies: ``("A", "B")`` for ``A:B`` and for ``I(A * B * (A - B))``."""
    cubic = CUBIC_DIFFERENCE.fullmatch(term)
    return cubic.groups() if cubic else tuple(term.split(":"))


def blend_response(coefficients: list[dict[str, Any]], blends: pd.DataFrame) -> np.ndarray:
    """Return a Scheffe model's response at each blend, from its coefficient table.

    Each term is its coefficient times the product of its components (``A``, ``A:B``,
    ``A:B:C``), or times ``A * B * (A - B)`` for the full cubic model's
    ``I(A * B * (A - B))``. A term is never evaluated as text.

    Parameters
    ----------
    coefficients : list[dict]
        Each with ``"term"`` and ``"coefficient"``, as :func:`analyze_experiment` gives them.
    blends : pd.DataFrame
        One row per blend, with a column for every component the terms name.

    Returns
    -------
    np.ndarray
        The response at each row.
    """
    total = np.zeros(len(blends))
    for entry in coefficients:
        parts = [blends[name].to_numpy(dtype=float) for name in _components_of(entry["term"])]
        value = np.prod(parts, axis=0)
        if CUBIC_DIFFERENCE.fullmatch(entry["term"]):
            value = value * (parts[0] - parts[1])
        total += entry["coefficient"] * value
    return total


def _blend_model(plot: BasePlot, plot_type: str) -> tuple[list[str], list[dict[str, Any]], pd.DataFrame | None]:
    """Return the components, the coefficient table and the runs' blends of a plot's Scheffe model.

    The blends are None without ``design_data``.

    Raises
    ------
    ValueError
        If the results hold no coefficients, a term has no estimate, a term is not a product of the components
        (a model with an intercept, a square or a process variable), or the runs'
        settings do not sum to 1.
    """
    coefficients = plot._get_coefficients()
    names = list(plot.analysis_results.get("factor_names") or plot._get_factor_names())
    if not coefficients or not names:
        msg = f"plot_type={plot_type!r} needs analysis_results with the coefficients of a model of a blend."
        raise ValueError(msg)
    refuse_no_estimate(coefficients)
    other = [c["term"] for c in coefficients if not set(_components_of(c["term"])) <= set(names)]
    if other:
        msg = (
            f"plot_type={plot_type!r} draws a Scheffe model of a blend, whose terms are products of its components "
            f"{names}, such as 'A', 'A:B' and 'A:B:C'. This model has the term(s) {other}. A model with an "
            "intercept is drawn over its factors by plot_type='contour'."
        )
        raise ValueError(msg)
    if not plot.design_data:
        return names, coefficients, None
    blends = pd.DataFrame(plot.design_data)[names].astype(float)
    if not np.allclose(blends.sum(axis=1), 1.0, rtol=0.0, atol=BLEND_SUM_TOLERANCE):
        msg = (
            f"plot_type={plot_type!r} draws a blend, and the runs' settings of {names} do not sum to 1. A model of "
            "components beside process variables is not drawn."
        )
        raise ValueError(msg)
    return names, coefficients, blends


def _response_name(plot: BasePlot) -> str:
    """Return the name of the response the plot's model is of, as it was measured."""
    return plot.response_column or plot.analysis_results.get("response_name") or "response"


# ---------------------------------------------------------------------------
# Cox directions
# ---------------------------------------------------------------------------

#: The number of blends a Cox trace is drawn through.
_COX_POINTS = 41


def _cox_inputs(
    plot: BasePlot, names: list[str], blends: pd.DataFrame | None
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Return the reference blend and, for each component, the span of its proportion on its Cox direction.

    They are the ones the analysis took its effects over (``effect_reference`` and
    ``effect_range`` of the results), and else are found from the runs, and the plot's
    ``region`` when it has one, in the same way.

    Raises
    ------
    ValueError
        Without either, or if the reference blend is one component alone: the others then
        have no proportions to keep to each other.
    """
    results = plot.analysis_results
    # Effects taken along another direction are over other spans: the Cox spans are then found from the runs.
    along_cox = results.get("effect_direction", "cox") == "cox"
    if along_cox and "effect_reference" in results and "effect_range" in results:
        reference = np.array([results["effect_reference"][name] for name in names], dtype=float)
        spans = {name: [float(end) for end in results["effect_range"][name]] for name in names}
    elif blends is not None:
        reference, low, high = cox_reference(blends)
        region = plot.region if plot.region is None or isinstance(plot.region, dict) else plot.region.to_dict()
        limits, _ = component_limits(region, names)
        spans = {name: list(effect_span(reference, low, high, i, limits=limits)) for i, name in enumerate(names)}
    else:
        msg = (
            "The Cox directions go through a reference blend. Give the runs as design_data, or analysis_results "
            "that hold the effects along the Cox direction (analysis_type='effects')."
        )
        raise ValueError(msg)
    if np.any(reference >= 1.0 - 1e-12):
        msg = "The reference blend is one component alone, so the others have no proportions to keep to each other."
        raise ValueError(msg)
    return reference, spans


def _cox_traces(
    coefficients: list[dict[str, Any]], names: list[str], reference: np.ndarray, spans: dict[str, list[float]]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return each component's proportions along its Cox direction, and the fitted response at them.

    On component ``i``'s Cox direction through the reference blend ``s``, the blend with
    ``x_i`` of the component has the others at ``s_j (1 - x_i) / (1 - s_i)``. Each trace
    holds the reference blend itself, where every trace has the same response.
    """
    traces = {}
    for i, name in enumerate(names):
        start, stop = spans[name]
        at = np.union1d(np.linspace(start, stop, _COX_POINTS), [reference[i]])
        along = pd.DataFrame(np.outer((1.0 - at) / (1.0 - reference[i]), reference), columns=names)
        along[name] = at
        traces[name] = (at, blend_response(coefficients, along))
    return traces


@register_plot("cox_trace")
class CoxTracePlot(BasePlot):
    """The fitted response of a blend along each component's Cox direction through the reference blend.

    One line per component, against the change in its proportion from the reference
    blend. As a component moves, the others keep their proportions to each other. A steep
    line is a component the response depends on; a flat one is a component it does not;
    a curved one blends non-linearly with the others. Every line crosses at a change of 0,
    the reference blend.

    The reference blend and the span of each line are those the analysis took its
    effects over: the centroid of the design's distinct blends, and as far as every
    component stays within the range it takes in the design, and inside the design's
    region where it is known. So the change in a line from
    one end to the other is the component's effect in ``analysis_results["effects"]``.

    The chart's metadata holds the ``reference`` blend, the ``response_at_reference``,
    the ``effect_range`` and the ``effects``.
    """

    def to_spec(self) -> ChartSpec:
        """Build the chart specification."""
        names, coefficients, blends = _blend_model(self, "cox_trace")
        reference, spans = _cox_inputs(self, names, blends)
        traces = _cox_traces(coefficients, names, reference, spans)
        at_reference = float(blend_response(coefficients, pd.DataFrame([reference], columns=names))[0])
        response = self._transformed_name() or _response_name(self)

        x, y = Encoding(field="change"), Encoding(field="response")
        layers = [
            LayerSpec(
                mark=MarkType.line,
                data=[
                    {"change": float(change), "response": float(value)}
                    for change, value in zip(at - reference[i], fitted, strict=True)
                ],
                x=x,
                y=y,
                name=self.factor_labels.get(name, name),
                color=FACTOR_COLORS[i % len(FACTOR_COLORS)],
                style={"width": 2},
            )
            for i, (name, (at, fitted)) in enumerate(traces.items())
        ]
        # Each line named at its right end, so that it reads without a legend.
        layers.append(
            LayerSpec(
                mark=MarkType.text,
                data=[
                    {"change": float(at[-1] - reference[i]), "response": float(fitted[-1]), "text": f" {layer.name}"}
                    for i, ((at, fitted), layer) in enumerate(zip(traces.values(), layers, strict=True))
                ],
                x=x,
                y=y,
                name="Components",
                style={"size": 12, "position": "middle right", "show_legend": False},
            )
        )
        blend_text = ", ".join(f"{name} {value:.3g}" for name, value in zip(names, reference, strict=True))
        layers.append(
            LayerSpec(
                mark=MarkType.scatter,
                data=[
                    {"change": 0.0, "response": at_reference, "hover": f"{blend_text}: {response} {at_reference:.4g}"}
                ],
                x=x,
                y=y,
                name="Reference blend",
                color=DOE_PALETTE["neutral"],
                style={"size": 9, "hover_field": "hover"},
            )
        )
        panel = PanelSpec(
            layers=layers,
            x_title="Change in the component's proportion from the reference blend",
            y_title=f"Fitted {response}",
        )
        return ChartSpec(
            panels=[panel],
            title="Cox Trace",
            plot_type="cox_trace",
            metadata={
                "reference": dict(zip(names, reference.tolist(), strict=True)),
                "response_at_reference": at_reference,
                "effect_range": spans,
                "effects": {name: float(fitted[-1] - fitted[0]) for name, (_, fitted) in traces.items()},
            },
        )


# ---------------------------------------------------------------------------
# The triangle
# ---------------------------------------------------------------------------

#: The steps a side of the triangle's lattice: the fitted response is found at each of its blends.
_STEPS = 60

#: How far beyond the triangle a grid line's tick reaches, and where its label and a corner's name sit, in sides.
_TICK, _TICK_LABEL, _CORNER_LABEL = 0.02, 0.06, 0.09

#: How close to a contour's label its line is left out, in sides.
_LABEL_GAP = 0.035


def _on_page(fractions: np.ndarray) -> np.ndarray:
    """Return where points of the triangle sit on the page, ``(n, 2)``, from their three fractions ``(n, 3)``.

    The first component's corner is at the top, the second's at the bottom left and the third's at the bottom
    right, on a triangle with sides of length 1.
    """
    fractions = np.atleast_2d(np.asarray(fractions, dtype=float))
    return np.column_stack([fractions[:, 2] + fractions[:, 0] / 2.0, fractions[:, 0] * np.sqrt(3.0) / 2.0])


def _places_on_page(places: np.ndarray, steps: int) -> np.ndarray:
    """Return where places ``(n, 2)`` of a lattice of ``steps`` a side sit on the page, on its points or between."""
    places = np.atleast_2d(places)
    return _on_page(np.column_stack([places, steps - places.sum(axis=1)]) / steps)


def _lattice(steps: int) -> np.ndarray:
    """Return the places ``(i, j)`` of a triangular lattice: ``i`` steps of the first component, ``j`` of the second."""
    i, j = np.meshgrid(np.arange(steps + 1), np.arange(steps + 1), indexing="ij")
    inside = i + j <= steps
    return np.column_stack([i[inside], j[inside]])


def _small_triangles(steps: int) -> np.ndarray:
    """Return the lattice's small triangles, ``(m, 3, 2)``: the three places of each, pointing up and then down."""
    up, down = _lattice(steps - 1), _lattice(steps - 2)
    one_of_first, one_of_second = np.array([1, 0]), np.array([0, 1])
    return np.concatenate(
        [
            np.stack([up, up + one_of_first, up + one_of_second], axis=1),
            np.stack([down + one_of_first, down + one_of_second, down + one_of_first + one_of_second], axis=1),
        ]
    )


def _contour_pieces(surface: np.ndarray, level: float) -> np.ndarray:
    """Return the straight pieces of a surface's contour at a level, ``(m, 2, 2)``: two lattice points each.

    ``surface[i, j]`` is the surface at lattice place ``(i, j)``, and NaN where it is not
    drawn. Over each small triangle of the lattice the surface is taken as the plane
    through its three corners. Where the level lies between the corners, it crosses that
    plane along a straight piece between two of the triangle's edges.
    """
    triangles = _small_triangles(surface.shape[0] - 1)
    corners = surface[triangles[..., 0], triangles[..., 1]]
    above = corners >= level
    crossed = np.isfinite(corners).all(axis=1) & above.any(axis=1) & ~above.all(axis=1)
    corners, above, places = corners[crossed], above[crossed], triangles[crossed].astype(float)
    start, end = [0, 1, 2], [1, 2, 0]  # each triangle's three edges, corner to corner
    cut = above[:, start] != above[:, end]  # two of the three, in every triangle the level crosses
    rise = corners[:, end] - corners[:, start]
    along = np.divide(level - corners[:, start], rise, out=np.zeros_like(rise), where=cut)  # a cut edge is never level
    points = places[:, start] + along[..., None] * (places[:, end] - places[:, start])
    return points[cut].reshape(-1, 2, 2)


def _round_levels(low: float, high: float, about: int = 7) -> list[float]:
    """Return round values strictly between two numbers, about ``about`` of them.

    They are 1, 2 or 5 times a power of ten apart, whichever gives the number nearest ``about``.
    """
    if not high > low:
        return []
    power = 10.0 ** np.floor(np.log10((high - low) / about))
    step = min((m * power for m in (1, 2, 5, 10)), key=lambda step: abs((high - low) / step - about))
    levels = np.arange(np.ceil(low / step), np.floor(high / step) + 1) * step
    return [float(f"{level:.12g}") for level in levels if low < level < high]


def _frame_layers(titles: list[str], low: np.ndarray, span: float) -> list[LayerSpec]:
    """Return the triangle's frame: its grid lines with their ticks, its sides, and the labels of both.

    Each component has a grid line at about five round proportions, parallel to the side
    opposite its corner. The line ends in a tick beyond the triangle, where its label gives
    the component's proportion on it: the first component's ticks are on the left side, the
    second's along the bottom and the third's on the right side. A label reads along its own
    tick, which says which of the two lines meeting there it belongs to.
    """
    corners = _on_page(np.eye(3))
    grid: list[dict[str, float | None]] = []
    sides: list[dict[str, float | None]] = [{"x": px, "y": py} for px, py in corners[[0, 1, 2, 0]]]
    labels: list[dict[str, Any]] = []
    for s in range(3):
        for proportion in _round_levels(low[s], low[s] + span, about=5):
            tick = (proportion - low[s]) / span  # as a fraction of the way to the component's corner
            ends = np.zeros((2, 3))
            ends[:, s] = tick
            ends[0, (s + 1) % 3] = ends[1, (s + 2) % 3] = 1.0 - tick
            (x0, y0), (x1, y1) = start, far = _on_page(ends)
            out = (start - far) / np.linalg.norm(start - far)
            grid += [{"x": x1, "y": None}, {"x": x1, "y": y1}, {"x": x0, "y": y0}]
            sides += [{"x": x0, "y": None}, {"x": x0, "y": y0}, {"x": x0 + _TICK * out[0], "y": y0 + _TICK * out[1]}]
            at = start + _TICK_LABEL * out
            labels.append({"x": at[0], "y": at[1], "text": f"{proportion:g}"})
    for s, corner in enumerate(corners):
        at = corner + _CORNER_LABEL * (corner - corners.mean(axis=0)) / np.linalg.norm(corner - corners.mean(axis=0))
        labels.append({"x": at[0], "y": at[1], "text": f"{titles[s]} = {low[s] + span:.3g}"})
    x, y = Encoding(field="x"), Encoding(field="y")
    quiet = {"hoverinfo": "skip", "show_legend": False}
    return [
        LayerSpec(MarkType.line, grid, x, y, name="Grid", color=DOE_PALETTE["grid"], style={"width": 1, **quiet}),
        LayerSpec(
            MarkType.line, sides, x, y, name="Sides", color=DOE_PALETTE["neutral"], style={"width": 1.5, **quiet}
        ),
        LayerSpec(MarkType.text, labels, x, y, name="Proportions", style={"size": 11, **quiet}),
    ]


@dataclass(frozen=True)
class _Triangle:
    """Three components of a blend over their triangle, with the other components held.

    A point of the triangle is three fractions that sum to 1: how far each of the three
    components is from its lowest proportion to its corner.
    """

    names: list[str]  #: every component of the blend, in the model's order
    shown: list[str]  #: the three drawn: at the top, the bottom left and the bottom right
    held: dict[str, float]  #: the proportion of each of the others
    low: np.ndarray  #: the lowest proportion of each of the three
    span: float  #: how far each of the three rises above its lowest, to its corner

    def blends(self, fractions: np.ndarray) -> pd.DataFrame:
        """Return the blends at points of the triangle."""
        return pd.DataFrame(self.low + self.span * fractions, columns=self.shown).assign(**self.held)[self.names]

    def fractions(self, blends: pd.DataFrame) -> np.ndarray:
        """Return the points of the triangle that blends are at."""
        return (blends[self.shown].to_numpy(dtype=float) - self.low) / self.span


def _contour_layers(surface: np.ndarray, response: str) -> tuple[list[LayerSpec], list[float]]:
    """Return the layers of a surface's contours at round levels, with the layer of their labels, and the levels.

    A level's label sits where its contour passes nearest the straight line from the
    surface's lowest place to its highest, a line that crosses every level. The contour is
    left out around its label.
    """
    steps = surface.shape[0] - 1
    low, high = (
        _places_on_page(np.array(np.unravel_index(pick(surface), surface.shape)), steps)[0]
        for pick in (np.nanargmin, np.nanargmax)
    )
    transect = high - low
    ramp = COLOR_MAPS[DEFAULT_COLOR_MAP][6::-1]  # light for a low level and dark for a high one, as a surface
    levels = _round_levels(float(np.nanmin(surface)), float(np.nanmax(surface)))
    x, y = Encoding(field="x"), Encoding(field="y")
    layers, labels, drawn_levels = [], [], []
    for n, level in enumerate(levels):
        ends = _places_on_page(_contour_pieces(surface, level).reshape(-1, 2), steps).reshape(-1, 2, 2)
        if not len(ends):  # the level lies between blends that can be run with none between them that can
            continue
        middles = ends.mean(axis=1)
        along = np.clip((middles - low) @ transect / (transect @ transect), 0.0, 1.0)
        label = middles[np.argmin(np.linalg.norm(middles - (low + np.outer(along, transect)), axis=1))]
        labels.append({"x": float(label[0]), "y": float(label[1]), "text": f"{level:g}"})
        drawn_levels.append(level)
        layers.append(
            LayerSpec(
                mark=MarkType.line,
                data=[
                    point
                    for (x0, y0), (x1, y1) in ends[np.linalg.norm(middles - label, axis=1) > _LABEL_GAP].tolist()
                    for point in ({"x": x0, "y": y0}, {"x": x1, "y": y1}, {"x": x1, "y": None})
                ],
                x=x,
                y=y,
                name=f"{response} = {level:g}",
                color=ramp[round(n * (len(ramp) - 1) / max(len(levels) - 1, 1))],
                style={"width": 2, "hoverinfo": "name", "show_legend": False},  # its label names it
            )
        )
    quiet = {"hoverinfo": "skip", "show_legend": False}
    layers.append(LayerSpec(MarkType.text, labels, x, y, name="Levels", style={"size": 11, **quiet}))
    return layers, drawn_levels


def _marked_blends(fractions: np.ndarray, name: str) -> LayerSpec:
    """Return the layer that marks some points of the triangle in gray."""
    return LayerSpec(
        mark=MarkType.scatter,
        data=[{"x": px, "y": py} for px, py in _on_page(fractions).tolist()],
        x=Encoding(field="x"),
        y=Encoding(field="y"),
        name=name,
        color=CANNOT_RUN_FILL,
        style={"size": 4, "hoverinfo": "skip"},
    )


@register_plot("ternary")
class TernaryPlot(BasePlot):
    """The fitted response of a blend over a triangle of three of its components.

    Each corner is the blend richest in one component. A component's proportion falls in
    equal steps from its corner to the side opposite, along its grid lines, whose labels
    give it. The fitted response is drawn as contours, each labeled with its value, and
    the runs as points.

    - **Three components** fill the triangle. **Four or more**: three are drawn, named in
      ``factors_to_plot``, and the others are held at ``hold_values`` (proportions),
      or at the reference blend the analysis took its effects through. Without
      ``factors_to_plot``, the three drawn are those whose Cox trace moves the fitted
      response most. A run is drawn only where it holds the others at the same proportions.
    - **The triangle** reaches from each component's lowest proportion: the lower bound of
      a ``region``, or else the least the component takes in ``design_data``. So a design
      over part of the simplex fills the picture.
    - **A region** of the blend (a :class:`~process_improve.experiments.region.DesignRegion`
      of mixture components, with their bounds and any constraints) leaves out the fitted
      response where a blend cannot be run, and marks those blends in gray. A run with
      less of a component than its lower bound is off the triangle, and is not drawn.
    - **Beyond the runs**: a blend with more or less of a component than any run had is a place
      where no run supports the model. The fitted response is drawn there too. Without a
      ``region`` those blends are marked in gray, and the runs' range of each component is what
      they are judged by.

    The chart's metadata holds the ``components`` drawn, the proportions ``held``, the
    ``levels`` of the contours, the ``lowest`` and ``highest`` fitted response over the
    triangle with their blends, each with whether it is ``beyond_the_runs`` (None without
    ``design_data``), ``n_runs`` drawn, ``cannot_run_fraction``, and ``beyond_the_runs_fraction``
    of the blends drawn.
    """

    def _mixture_region(self, names: list[str]) -> DesignRegion | None:
        """Return the region of the blend, or None without one."""
        from process_improve.experiments.region import DesignRegion  # noqa: PLC0415

        if self.region is None:
            return None
        region = DesignRegion.from_dict(self.region) if isinstance(self.region, dict) else self.region
        if region.kind != "mixture" or set(region.names) != set(names):
            msg = (
                f"plot_type='ternary' draws the blends of {names}: its region must be one of those mixture "
                f"components. This one is a {region.kind} region of {region.names}."
            )
            raise ValueError(msg)
        return region

    def _shown(self, names: list[str], coefficients: list[dict[str, Any]], blends: pd.DataFrame | None) -> list[str]:
        """Return the three components to draw: ``factors_to_plot``, or those whose Cox trace moves most."""
        if self.factors_to_plot:
            shown = list(self.factors_to_plot)
            if len(set(shown)) != 3 or not set(shown) <= set(names):
                msg = f"factors_to_plot must name three different components of {names} to draw the triangle over."
                raise ValueError(msg)
            return shown
        if len(names) < 3:
            msg = "plot_type='ternary' draws three components; this model has two. Use plot_type='cox_trace'."
            raise ValueError(msg)
        if len(names) == 3:
            return names
        traces = _cox_traces(coefficients, names, *_cox_inputs(self, names, blends))
        moved = {name: float(np.ptp(fitted)) for name, (_, fitted) in traces.items()}
        return [name for name in names if name in sorted(moved, key=moved.__getitem__)[-3:]]

    def _triangle(
        self,
        names: list[str],
        coefficients: list[dict[str, Any]],
        blends: pd.DataFrame | None,
        region: DesignRegion | None,
    ) -> _Triangle:
        """Return the triangle to draw: its three components, where the others are held, and how far it reaches."""
        shown = self._shown(names, coefficients, blends)
        others = [name for name in names if name not in shown]
        reference: dict[str, float] = {}
        if any(name not in self.hold_values for name in others):
            reference = dict(zip(names, _cox_inputs(self, names, blends)[0].tolist(), strict=True))
        held = {name: float(self.hold_values.get(name, reference.get(name, 0.0))) for name in others}
        if region is not None:
            bounds = dict(zip(region.names, region.bounds, strict=True))
            low = np.array([bounds[name][0] for name in shown])
        else:
            low = np.zeros(3) if blends is None else blends[shown].min().to_numpy()
        span = 1.0 - sum(held.values()) - float(low.sum())
        if span <= 1e-9:
            msg = f"The components held at {held} leave {shown} no room to vary above their lowest proportions."
            raise ValueError(msg)
        return _Triangle(names, shown, held, low, span)

    def _runs_layer(self, triangle: _Triangle, blends: pd.DataFrame, response: str) -> LayerSpec:
        """Return the layer of the runs on the triangle: those that hold the other components where it does."""
        on_triangle = (triangle.fractions(blends) >= -1e-9).all(axis=1)  # not below a region's lower bound
        for name, value in triangle.held.items():
            on_triangle &= np.isclose(blends[name].to_numpy(), value, rtol=0.0, atol=1e-6)
        runs = blends[on_triangle]
        frame = pd.DataFrame(self.design_data)
        measured = frame[self.response_column].to_numpy()[on_triangle] if self.response_column in frame else None
        hover = [", ".join(f"{name} {row[name]:.3g}" for name in triangle.names) for row in runs.to_dict("records")]
        if measured is not None:
            hover = [f"{text}: {response} {value:.4g}" for text, value in zip(hover, measured, strict=True)]
        at = _on_page(triangle.fractions(runs)).tolist()
        return LayerSpec(
            mark=MarkType.scatter,
            data=[{"x": px, "y": py, "hover": text} for (px, py), text in zip(at, hover, strict=True)],
            x=Encoding(field="x"),
            y=Encoding(field="y"),
            name="Runs",
            color=DOE_PALETTE["background"],
            style={"size": 9, "edge_color": "#1a1a1a", "edge_width": 1.5, "hover_field": "hover"},
        )

    def to_spec(self) -> ChartSpec:
        """Build the chart specification."""
        names, coefficients, blends = _blend_model(self, "ternary")
        region = self._mixture_region(names)
        triangle = self._triangle(names, coefficients, blends, region)

        # The fitted response at each blend of the lattice, kept where the blend can be run.
        places = _lattice(_STEPS)
        fractions = np.column_stack([places, _STEPS - places.sum(axis=1)]) / _STEPS
        lattice = triangle.blends(fractions)
        can_run = np.ones(len(lattice), dtype=bool)
        if region is not None:
            can_run = region.feasible(lattice[region.names].to_numpy())
        if not can_run.any():
            msg = f"The region rules out every blend of {triangle.shown} with the others held at {triangle.held}."
            raise ValueError(msg)
        fitted = np.where(can_run, blend_response(coefficients, lattice), np.nan)
        surface = np.full((_STEPS + 1, _STEPS + 1), np.nan)
        surface[places[:, 0], places[:, 1]] = fitted

        response = self._transformed_name() or _response_name(self)
        titles = [self.factor_labels.get(name, name) for name in triangle.shown]
        layers = _frame_layers(titles, triangle.low, triangle.span)
        if not can_run.all():
            layers.append(_marked_blends(fractions[~can_run], "Cannot be run"))
        # No run supports the fit at a blend with more, or less, of a component than every run with a result has.
        beyond = None
        if blends is not None:
            ran = blends[self._has_a_result()]
            low, high = ran[names].min() - 1e-6, ran[names].max() + 1e-6
            beyond = ((lattice[names] < low) | (lattice[names] > high)).any(axis=1).to_numpy()
            if region is None and beyond.any():
                layers.append(_marked_blends(fractions[beyond], "Beyond the runs"))
        contours, levels = _contour_layers(surface, response)
        layers += contours
        if blends is not None:
            layers.append(self._runs_layer(triangle, blends, _response_name(self)))

        def at_blend(index: int) -> dict[str, Any]:
            found = {"blend": lattice.iloc[index].to_dict(), "response": float(fitted[index])}
            return found | {"beyond_the_runs": None if beyond is None else bool(beyond[index])}

        held = "".join(f", {name} held at {value:.3g}" for name, value in triangle.held.items())
        return ChartSpec(
            panels=[PanelSpec(layers=layers, height=560, backend_hints={"own_frame": True})],
            title=f"Fitted {response} over the blends of {', '.join(titles)}{held}",
            plot_type="ternary",
            metadata={
                "components": triangle.shown,
                "held": triangle.held,
                "levels": levels,
                "lowest": at_blend(int(np.nanargmin(fitted))),
                "highest": at_blend(int(np.nanargmax(fitted))),
                "n_runs": len(layers[-1].data) if blends is not None else 0,
                "cannot_run_fraction": float(np.mean(~can_run)),
                "beyond_the_runs_fraction": None if beyond is None else float(np.mean(beyond[can_run])),
            },
        )
