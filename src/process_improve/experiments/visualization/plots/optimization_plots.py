"""Optimization plots: desirability contour, overlay, ridge trace, steepest ascent.

These plots support multi-response optimization workflows.  They
consume fitted model coefficients, desirability goals, and constraint
specifications from :func:`~process_improve.experiments.optimization.optimize_responses`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from process_improve.experiments._analyses.transforms import transform_label
from process_improve.experiments._desirability import individual_desirability, overall_desirability
from process_improve.experiments.visualization.plots._fitted_model import FittedModel, labels_of, settled
from process_improve.experiments.visualization.plots.registry import BasePlot, _merged, register_plot
from process_improve.experiments.visualization.plots.surfaces import _coded_runs, _compute_grid, _extent
from process_improve.visualization.colors import (
    DESIRABILITY_COLORSCALE,
    DOE_PALETTE,
    FACTOR_COLORS,
    SWEET_SPOT_FILL,
)
from process_improve.visualization.spec import (
    Annotation,
    ChartSpec,
    Encoding,
    LayerSpec,
    PanelSpec,
)
from process_improve.visualization.types import AnnotationType, MarkType

# ---------------------------------------------------------------------------
# Helpers shared by the desirability and overlay plots
# ---------------------------------------------------------------------------

#: The limits that bound a response with a goal. A response to maximize is acceptable from ``low`` up (``high`` is
#: only where its desirability stops rising), and one to minimize up to ``high``. Any other response is bounded by
#: each limit it is given.
_BOUNDING_LIMITS = {"maximize": ("low",), "minimize": ("high",)}


def _asked(plot: BasePlot, **alone: Any) -> tuple[list[dict[str, Any]], dict[str, float]]:  # noqa: ANN401
    """Return the responses to draw, and the best settings found for them in coded units (empty when not searched).

    ``analysis_results`` is hand-assembled, ``{"optimization": {"responses": [...]}}``, or the result of
    ``optimize_responses``, which holds the same list under ``"desirability"`` beside the best settings it found
    (``"optimal_coded"``). With neither, the top-level coefficients are the one response, described by ``alone``,
    so the plot is of that model and not an empty frame.
    """
    for key in ("optimization", "desirability"):
        found = plot.analysis_results.get(key) or {}
        if found.get("responses"):
            return list(found["responses"]), dict(found.get("optimal_coded") or {})
    coefficients = plot._get_coefficients()
    return ([{**plot.analysis_results, **alone}] if coefficients else []), {}


def _name(response: dict[str, Any], position: int) -> str:
    """Return a response's name, or its number in the list for one without a name."""
    return str(response.get("name", f"Response {position + 1}"))


def _on_its_scale(plot: BasePlot, response: dict[str, Any], name: str) -> str:
    """Name a response as the scale its model is on: ``log(y)``, or as an optimizer's ``prediction_scale`` says it.

    An optimizer's response holds its coefficients and not its transform, which the result names beside them.
    """
    found = transform_label(response.get("model_summary") or {}, name)
    said = (plot.analysis_results.get("prediction_scale") or {}).get(name, "response")
    return f"{name}, {said}" if found == name and said != "response" else found


def _slice(
    plot: BasePlot, pair: tuple[str, str], best: dict[str, float]
) -> tuple[dict[str, Any], tuple[float, float], bool]:
    """Return what the factors not plotted are held at, how far each axis reaches, and whether ``best`` is drawn.

    A factor not plotted is held at its ``hold_values`` entry, else at its best setting, else at 0 (the center):
    the slice drawn for an optimizer's result is the one through the settings it found. Each axis reaches as far
    as :func:`~process_improve.experiments.visualization.plots.surfaces._extent` says, and as far as the best
    settings. The best settings are on the slice when no ``hold_values`` entry moves a factor away from them.
    """
    held = {name: value for name, value in {**best, **plot.hold_values}.items() if name not in pair}
    labels = labels_of(plot)
    extents = (
        max(_extent(plot, pair[0]), abs(best.get(pair[0], 0.0))),
        max(_extent(plot, pair[1]), abs(best.get(pair[1], 0.0))),
    )
    on_slice = all(name in best for name in pair) and all(
        name not in plot.hold_values or math.isclose(settled(labels, name, held[name]), at, abs_tol=1e-9)
        for name, at in best.items()
        if name not in pair
    )
    return held, extents, on_slice


def _furthest_run(plot: BasePlot, factors: Sequence[str]) -> float | None:
    """Return how far from the center the furthest run is, in coded units over some factors, or None without runs.

    A run whose result is missing is no run here: the fit does not rest on it.
    """
    runs = pd.DataFrame(_coded_runs(plot))[plot._has_a_result()]
    if not len(runs) or not set(factors) <= set(runs.columns):
        return None
    settings = runs[list(factors)].apply(pd.to_numeric, errors="coerce").dropna()
    return float(np.linalg.norm(settings.to_numpy(float), axis=1).max()) if len(settings) else None


def _end_of_the_runs(at: float) -> Annotation:
    """Return the line on a path past which it is further from the center than every run."""
    return Annotation(
        annotation_type=AnnotationType.reference_line,
        axis="x",
        value=at,
        label="furthest run",
        style={"color": DOE_PALETTE["zero_line"], "dash": "dot", "width": 1},
    )


def _best_layer(best: dict[str, float], pair: tuple[str, str], found: dict[str, float]) -> LayerSpec:
    """Return the marker of the best settings; its tooltip gives every factor's setting, then what ``found`` holds."""
    lines = [f"{name} = {value:.4g}" for name, value in {**best, **found}.items()]
    return LayerSpec(
        mark=MarkType.scatter,
        data=[{"x": best[pair[0]], "y": best[pair[1]], "hover": "<br>".join(["Best settings", *lines])}],
        x=Encoding(field="x"),
        y=Encoding(field="y"),
        name="Best settings",
        color="#ffffff",  # a white face and a dark edge, which read on every color beneath
        opacity=1.0,
        style={"size": 13, "symbol": "diamond", "hover_field": "hover", "edge_color": "#1a1a1a", "edge_width": 2},
    )


def _limits(response: dict[str, Any], name: str) -> tuple[float, float]:
    """Return the two limits a response must stay within, minus or plus infinity for a side that is open.

    Raises
    ------
    ValueError
        If both limits bound the response and ``low`` is not below ``high``.
    """
    bounding = _BOUNDING_LIMITS.get(str(response.get("goal")), ("low", "high"))

    def limit(end: str, open_end: float) -> float:
        """Return the limit at one end, or ``open_end`` where none bounds the response there."""
        value = response.get(end) if end in bounding else None
        return float(value) if value is not None and np.isfinite(value) else open_end

    low, high = limit("low", -math.inf), limit("high", math.inf)
    if not low < high:
        raise ValueError(f"The limits of {name!r} are low={low:g} and high={high:g}; low must be below high.")
    return low, high


def _resolve_goal_bounds(goal: dict[str, Any], surface: list[list[float]]) -> dict[str, Any]:
    """Return *goal* with finite ``low`` and ``high``, derived if not supplied.

    A response with no stated specification has nothing to ramp between. Rather
    than defaulting to an arbitrary [0, 1] or to infinities (which make the
    desirability undefined), the ramp spans the range the fitted model actually
    covers over the plotted region, and so changes with that region. A limit that is
    given stands, and only the other end is the model's.

    Parameters
    ----------
    goal : dict
        Goal dict, possibly missing ``low`` / ``high`` or carrying non-finite
        values for them.
    surface : list[list[float]]
        Predicted response over the grid.

    Returns
    -------
    dict
        A copy of *goal* with finite bounds. If the surface is flat, the bounds
        are nudged apart so the ramp stays well defined.
    """
    resolved = dict(goal)
    low = resolved.get("low")
    high = resolved.get("high")
    if low is not None and high is not None and np.isfinite(low) and np.isfinite(high):
        return resolved

    flat = [v for row in surface for v in row if np.isfinite(v)]
    if not flat:
        resolved["low"], resolved["high"] = 0.0, 1.0
        return resolved

    z_min, z_max = float(min(flat)), float(max(flat))
    if z_min == z_max:
        z_min, z_max = z_min - 0.5, z_max + 0.5
    # A limit that is given stands: the other end is the model's, or one span past it where the model is not beyond it.
    span = z_max - z_min
    if low is not None and np.isfinite(low):
        z_min, z_max = float(low), z_max if z_max > low else float(low) + span
    elif high is not None and np.isfinite(high):
        z_min, z_max = z_min if z_min < high else float(high) - span, float(high)
    resolved["low"], resolved["high"] = z_min, z_max
    return resolved


# ---------------------------------------------------------------------------
# Desirability contour plot
# ---------------------------------------------------------------------------


@register_plot("desirability_contour")
class DesirabilityContourPlot(BasePlot):
    """Contour plot of composite desirability over two factors.

    Evaluates multiple fitted models over a 2D grid, computes individual
    desirabilities for each response, then shows the composite
    desirability as a filled contour.

    Data sources
    ------------
    ``analysis_results`` is the result of
    :func:`~process_improve.experiments.optimization.optimize_responses`, or holds an
    ``"optimization"`` dict with ``"responses"``: a list of dicts each with
    ``"coefficients"``, ``"goal"``, ``"low"``, ``"high"``, and optionally ``"target"``,
    ``"weight"``, ``"importance"``, and ``"shape"`` with the keys of a smooth goal (see
    :func:`~process_improve.experiments.optimization.optimize_responses`).

    With an optimizer's result, a factor not plotted is held at its best setting unless
    ``hold_values`` names it, and the best settings are marked. The marker is left out when
    ``hold_values`` moves the slice away from them. ``metadata["best_settings"]`` holds the
    settings, each response's prediction there, and the composite desirability this plot
    computes there, which is the optimizer's.
    """

    def to_spec(self) -> ChartSpec:
        """Build a desirability contour ChartSpec.

        Returns
        -------
        ChartSpec
        """
        # A lone model has no stated specification: its bounds are left unset, and _resolve_goal_bounds derives
        # them from the range it spans over the plotted region.
        responses, best = _asked(self, goal="maximize", weight=1.0)
        if not responses:
            return ChartSpec(title="Desirability Contour - no optimization data")

        factors = self.factors_to_plot or self.analysis_results.get("factor_names") or self._get_factor_names()
        if len(factors) < 2:
            return ChartSpec(title="Desirability Contour - need at least 2 factors")

        pair = (factors[0], factors[1])
        titles = (self._label(pair[0]), self._label(pair[1]))
        held, extents, on_slice = _slice(self, pair, best)
        models = [FittedModel(self, response) for response in responses]
        grids = [_compute_grid(model, pair, self.hold_values, extents, best) for model in models]
        x_grid, y_grid, _ = grids[0]
        surfaces = [surface for _, _, surface in grids]
        # A response with no stated specification takes its ramp from the range its model spans here.
        goals = [_resolve_goal_bounds(resp, surface) for resp, surface in zip(responses, surfaces, strict=True)]
        importances = [r.get("importance", 1.0) for r in responses]

        def desirability(predicted: list[float]) -> float:
            """Return the composite desirability of one prediction for each response."""
            each = [individual_desirability(value, goal) for value, goal in zip(predicted, goals, strict=True)]
            return overall_desirability(each, goals, importances)

        # One row of each response's surface at a time, then one point of each: the grid is the surfaces' own.
        z_matrix = [[desirability(list(at)) for at in zip(*rows, strict=True)] for rows in zip(*surfaces, strict=True)]
        layers = [
            LayerSpec(
                mark=MarkType.contour,
                data=[],
                x=Encoding(field="x", title=titles[0]),
                y=Encoding(field="y", title=titles[1]),
                name="Composite Desirability",
                style={
                    "x_grid": x_grid,
                    "y_grid": y_grid,
                    "z_matrix": z_matrix,
                    "colorscale": DESIRABILITY_COLORSCALE,
                    "zmin": 0.0,
                    "zmax": 1.0,
                },
            )
        ]
        found: dict[str, Any] | None = None
        if best:
            predicted = {
                _name(response, k): model.at({}, best)
                for k, (response, model) in enumerate(zip(responses, models, strict=True))
            }
            at_best = desirability(list(predicted.values()))
            found = {"coded": best, "predicted": predicted, "desirability": at_best, "drawn": on_slice}
            if on_slice:
                layers.append(_best_layer(best, pair, {**predicted, "Desirability": at_best}))

        panel = PanelSpec(
            layers=layers,
            title=f"Desirability: {titles[0]} x {titles[1]}",
            x_title=titles[0],
            y_title=titles[1],
        )

        return ChartSpec(
            panels=[panel],
            title=f"Desirability Contour: {titles[0]} x {titles[1]}",
            plot_type="desirability_contour",
            metadata={
                "factors": list(pair),
                "hold_values": held if best else self.hold_values,
                "n_responses": len(responses),
                "best_settings": found,
                # The limits each desirability is worked between: given, or the ends of the model's range over the plot.
                "limits": {
                    _name(r, k): [g["low"], g["high"]] for k, (r, g) in enumerate(zip(responses, goals, strict=True))
                },
            },
        )


# ---------------------------------------------------------------------------
# Overlay plot
# ---------------------------------------------------------------------------


@register_plot("overlay")
class OverlayPlot(BasePlot):
    """Overlay contour plot for multiple responses, showing the sweet spot.

    Each response model is drawn as contour lines on shared axes. Where a
    response has a limit, the limit is its contour level, so the reader sees the
    boundary that matters rather than eight arbitrary levels. A response is
    bounded by ``low``, by ``high`` or by both. One with a ``goal`` of
    ``"maximize"`` is bounded by ``low`` alone, and one to ``"minimize"`` by
    ``high`` alone: beyond the other end of its ramp it is only better.

    The settings where *every* bounded response is within its limits are shaded.
    That region is the sweet spot: the operating points that meet all the
    specifications at once. Its edge is the contour at zero of the *margin*: how
    far inside its nearer limit the response closest to a limit is, each as a
    fraction of the range its model spans over the plot. The edge is therefore
    made of pieces of the responses' own limit contours. The sweet spot can be
    empty, which is a meaningful answer and is reported as such in the metadata.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"optimization"`` containing
    ``"responses"``, each with ``"coefficients"`` and optionally ``"low"`` /
    ``"high"``. The output of
    :func:`~process_improve.experiments.optimization.optimize_responses` is also
    accepted directly: a factor not plotted is then held at its best setting
    unless ``hold_values`` names it, and the best settings are marked when they
    are on the slice drawn.
    """

    def to_spec(self) -> ChartSpec:
        """Build an overlay ChartSpec.

        Returns
        -------
        ChartSpec

        Raises
        ------
        ValueError
            If the two limits that bound a response are not in order.
        """
        # A lone model is drawn as a plain contour, and not as an empty frame.
        responses, best = _asked(self, name="Response 1")
        if not responses:
            return ChartSpec(title="Overlay Plot - no response data")

        factors = self.factors_to_plot or self.analysis_results.get("factor_names") or self._get_factor_names()
        if len(factors) < 2:
            return ChartSpec(title="Overlay Plot - need at least 2 factors")

        pair = (factors[0], factors[1])
        titles = (self._label(pair[0]), self._label(pair[1]))
        held, extents, on_slice = _slice(self, pair, best)
        layers: list[LayerSpec] = []
        margins: list[np.ndarray] = []
        limits: dict[str, list[float | None]] = {}
        predicted: dict[str, float] = {}
        grid: tuple[list[float], list[float]] = ([], [])

        for position, response in enumerate(responses):
            if not response.get("coefficients"):
                continue
            name = _name(response, position)
            model = FittedModel(self, response)
            x_grid, y_grid, surface = _compute_grid(model, pair, self.hold_values, extents, best)
            grid = (x_grid, y_grid)
            low, high = _limits(response, name)
            shown = _on_its_scale(self, response, name)
            layers.append(self._response_layer(shown, position, (x_grid, y_grid, surface), (low, high), titles))
            predicted[name] = model.at({}, best)
            if math.isfinite(low) or math.isfinite(high):
                z = np.asarray(surface, dtype=float)
                margins.append(np.minimum(z - low, high - z) / (np.ptp(z) or 1.0))
                limits[name] = [end if math.isfinite(end) else None for end in (low, high)]

        margin = np.min(margins, axis=0) if margins else None
        if margin is not None:
            # Drawn first so it sits behind the response contours.
            layers.insert(0, self._sweet_spot_layer(margin, grid, titles))
        if best and on_slice:
            layers.append(_best_layer(best, pair, predicted))

        panel = PanelSpec(
            layers=layers,
            title=f"Overlay: {titles[0]} x {titles[1]}",
            x_title=titles[0],
            y_title=titles[1],
        )

        return ChartSpec(
            panels=[panel],
            title=f"Overlay Plot: {titles[0]} x {titles[1]}",
            plot_type="overlay",
            metadata={
                "factors": list(pair),
                "hold_values": held if best else self.hold_values,
                "n_responses": len(responses),
                "n_bounded_responses": len(margins),
                "specification_limits": limits,
                "sweet_spot_fraction": None if margin is None else float(np.mean(margin >= 0)),
                "sweet_spot_empty": None if margin is None else not bool((margin >= 0).any()),
                "best_settings": {"coded": best, "predicted": predicted, "drawn": on_slice} if best else None,
            },
        )

    @staticmethod
    def _response_layer(
        name: str,
        position: int,
        grid: tuple[list[float], list[float], list[list[float]]],
        limits: tuple[float, float],
        titles: tuple[str, str],
    ) -> LayerSpec:
        """Return one response's contour lines: at its limits, or at eight levels for a response with none."""
        style: dict[str, Any] = {
            "x_grid": grid[0],
            "y_grid": grid[1],
            "z_matrix": grid[2],
            "contours_coloring": "lines",
            "showscale": False,
        }
        given = [limit for limit in limits if math.isfinite(limit)]
        if given:
            # `size` is the gap between levels: contours at the limits given, and at no other level.
            style["contours"] = {"start": given[0], "end": given[-1], "size": (given[-1] - given[0]) or 1.0}
        else:
            style["ncontours"] = 8
        return LayerSpec(
            mark=MarkType.contour,
            data=[],
            x=Encoding(field="x", title=titles[0]),
            y=Encoding(field="y", title=titles[1]),
            name=name,
            color=FACTOR_COLORS[position % len(FACTOR_COLORS)],
            style=style,
        )

    @staticmethod
    def _sweet_spot_layer(
        margin: np.ndarray, grid: tuple[list[float], list[float]], titles: tuple[str, str]
    ) -> LayerSpec:
        """Return the layer that shades the sweet spot: a constraint contour of the margin at zero."""
        return LayerSpec(
            mark=MarkType.contour,
            data=[],
            x=Encoding(field="x", title=titles[0]),
            y=Encoding(field="y", title=titles[1]),
            name="Sweet spot",
            style={
                "x_grid": grid[0],
                "y_grid": grid[1],
                "z_matrix": margin.tolist(),
                # A constraint contour fills the side its operation does not keep: a margin of zero or more.
                "contours": {"type": "constraint", "operation": "<", "value": 0},
                "fillcolor": SWEET_SPOT_FILL,
                "line_width": 0,  # its edge is the responses' own limit contours, drawn over it
                "hoverinfo": "skip",
                "showscale": False,
                "showlabels": False,
            },
        )


# ---------------------------------------------------------------------------
# Ridge trace plot
# ---------------------------------------------------------------------------


@register_plot("ridge_trace")
class RidgeTracePlot(BasePlot):
    """Ridge trace plot for response-surface models.

    Traces the maximum of the predicted response, and the factor settings that give it,
    along spheres of increasing radius from the design center.  Useful for
    understanding how the optimum shifts as we move further from the
    center of the design space. The spheres are in the factors plotted; every other
    factor stays at its ``hold_values`` entry, or at its center without one. The radius goes
    to 1.5 coded units; with ``design_data`` a line marks the furthest run, past which the ridge
    is an extrapolation.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"coefficients"`` for a model of at most second
    order. The ridge of a first-order model is its path of steepest ascent. A model with
    a term of higher order is refused, and so is a two-level categorical factor among the
    factors plotted: leave it out of ``factors_to_plot`` to hold it at its ``hold_values`` entry.
    """

    def to_spec(self) -> ChartSpec:
        """Build a ridge trace ChartSpec.

        Returns
        -------
        ChartSpec
        """
        if not self._get_coefficients():
            return ChartSpec(title="Ridge Trace - no coefficients")

        model = FittedModel(self)
        factors = self.factors_to_plot or model.sweepable(self._get_factor_names())
        if not factors:
            return ChartSpec(title="Ridge Trace - no factors")

        from process_improve.experiments.optimization import _refuse_labels, _ridge_point  # noqa: PLC0415

        named = {key: _merged(self, key) for key in ("factor_coding", "factor_levels")}
        _refuse_labels([named], factors, "ridge_analysis")
        b0, b_vec, b_mat = model.second_order(factors, self.hold_values)

        # Solve the ridge exactly, rather than scanning multipliers and rescaling
        # the result onto the sphere: a rescaled point is not the constrained
        # optimum unless the multiplier happened to be the right one. See
        # :func:`~process_improve.experiments.optimization._ridge_point`.
        # A first-order model has no curvature, and its ridge is then r b / |b|.
        eigenvalues, eigenvectors = np.linalg.eigh(b_mat)
        radii = np.linspace(0, 1.5, 30)
        response_trace: list[float] = []
        factor_traces: dict[str, list[float]] = {f: [] for f in factors}

        for r in radii:
            if r == 0:
                x_r = np.zeros(len(factors))
            else:
                x_r, _mu = _ridge_point(b_vec, eigenvalues, eigenvectors, float(r), maximise=True)

            response_trace.append(float(b0 + b_vec @ x_r + x_r @ b_mat @ x_r))
            for j, f in enumerate(factors):
                factor_traces[f].append(float(x_r[j]))

        # Past the furthest run the ridge is an extrapolation, which each panel marks.
        furthest = _furthest_run(self, factors)
        marks = [_end_of_the_runs(furthest)] if furthest is not None and furthest < radii[-1] else []

        # Panel 1: Response vs radius
        predicted_title = f"Predicted {self._transformed_name() or 'Response'}"
        resp_data = [
            {"radius": float(r), "response": float(y)}
            for r, y in zip(radii, response_trace)  # noqa: B905
        ]
        resp_layer = LayerSpec(
            mark=MarkType.line,
            data=resp_data,
            x=Encoding(field="radius", title="Radius"),
            y=Encoding(field="response", title=predicted_title),
            name=self._transformed_name() or "Response",
            color=DOE_PALETTE["primary"],
            style={"width": 2},
        )

        resp_panel = PanelSpec(
            layers=[resp_layer],
            annotations=marks,
            title="Response vs Radius",
            x_title="Radius from Center",
            y_title=predicted_title,
        )

        # Panel 2: Factor settings vs radius
        factor_layers: list[LayerSpec] = []
        for i, f in enumerate(factors):
            fdata = [
                {"radius": float(r), "coded_level": float(v)}
                for r, v in zip(radii, factor_traces[f])  # noqa: B905
            ]
            color = FACTOR_COLORS[i % len(FACTOR_COLORS)]
            flayer = LayerSpec(
                mark=MarkType.line,
                data=fdata,
                x=Encoding(field="radius", title="Radius"),
                y=Encoding(field="coded_level", title="Coded Level"),
                name=self._label(f),
                color=color,
                style={"width": 2},
            )
            factor_layers.append(flayer)

        factor_panel = PanelSpec(
            layers=factor_layers,
            annotations=marks,
            title="Factor Settings vs Radius",
            x_title="Radius from Center",
            y_title="Coded Factor Level",
        )

        return ChartSpec(
            panels=[resp_panel, factor_panel],
            title="Ridge Trace of the Maximum Response",
            plot_type="ridge_trace",
            layout="column",
            columns=1,
            linked=True,
            metadata={"factors": factors, "hold_values": self.hold_values, "furthest_run_radius": furthest},
        )


# ---------------------------------------------------------------------------
# Steepest ascent path plot
# ---------------------------------------------------------------------------


@register_plot("steepest_ascent_path")
class SteepestAscentPathPlot(BasePlot):
    """Steepest ascent (or descent) path visualization.

    Shows the trajectory from the design center along the steepest
    ascent direction derived from a first-order model.  Displays both
    the path in factor space and the predicted response along the path.
    The other factors are held at their ``hold_values`` entry, or at their center:
    an interaction with a held factor turns the direction.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"coefficients"`` (first-order
    model) or ``"steepest_path"`` pre-computed results. A path of several
    responses (:func:`~process_improve.experiments.sequential.steepest_path`
    given a model for each) draws one predicted line for each response. A step that
    gives no prediction, or no setting of a factor, is a gap in its line.
    """

    def to_spec(self) -> ChartSpec:
        """Build a steepest ascent path ChartSpec.

        Returns
        -------
        ChartSpec
        """
        path_data = self._get_path_data()
        if path_data is None:
            return ChartSpec(title="Steepest Ascent - no path data")

        steps = path_data.get("steps", [])
        if not steps:
            return ChartSpec(title="Steepest Ascent - no steps computed")

        direction = path_data.get("direction", "ascent")
        path_label = "Compromise Path" if direction == "compromise" else f"Steepest {direction.capitalize()} Path"

        factors = self.factors_to_plot or self._get_factor_names()

        # Panel 1: Predicted response along path
        predicted_title = f"Predicted {self._transformed_name() or 'Response'}"
        resp_data = [{"step": s["step"], "predicted": s.get("predicted_response")} for s in steps]
        resp_layer = LayerSpec(
            mark=MarkType.line,
            data=resp_data,
            x=Encoding(field="step", title="Step"),
            y=Encoding(field="predicted", title=predicted_title),
            name="Predicted",
            color=DOE_PALETTE["primary"],
            style={"width": 2, "show_points": True},
        )

        # A path of several responses predicts each of them: one line for each, in place of the one
        resp_layers: list[LayerSpec] = [
            LayerSpec(
                mark=MarkType.line,
                data=[{"step": s["step"], "predicted": s["predicted_responses"][name]} for s in steps],
                x=Encoding(field="step", title="Step"),
                y=Encoding(field="predicted", title=predicted_title),
                name=name,
                color=FACTOR_COLORS[i % len(FACTOR_COLORS)],
                style={"width": 2, "show_points": True},
            )
            for i, name in enumerate(steps[0].get("predicted_responses", {}))
        ] or [resp_layer]

        # Add actual response overlay if available
        has_actual_response = any("actual_response" in s for s in steps)
        if has_actual_response:
            actual_data = [{"step": s["step"], "actual": s["actual_response"]} for s in steps if "actual_response" in s]
            actual_layer = LayerSpec(
                mark=MarkType.scatter,
                data=actual_data,
                x=Encoding(field="step"),
                y=Encoding(field="actual", title="Actual Response"),
                name="Actual",
                color=DOE_PALETTE["negative"],
                style={"size": 10, "symbol": "diamond"},
            )
            resp_layers.append(actual_layer)

        resp_panel = PanelSpec(
            layers=resp_layers,
            title=f"Response Along {path_label}",
            x_title="Step Number",
            y_title=self._transformed_name() or "Response",
        )

        # Panel 2: Factor trajectories
        factor_layers: list[LayerSpec] = []
        # Determine which factors to show
        path_factors = factors
        if not path_factors and steps:
            coded = steps[0].get("coded", {})
            path_factors = list(coded.keys())

        for i, f in enumerate(path_factors):
            fdata = [{"step": s["step"], "coded_level": s.get("coded", {}).get(f)} for s in steps]
            color = FACTOR_COLORS[i % len(FACTOR_COLORS)]
            flayer = LayerSpec(
                mark=MarkType.line,
                data=fdata,
                x=Encoding(field="step", title="Step"),
                y=Encoding(field="coded_level", title="Coded Level"),
                name=self._label(f),
                color=color,
                style={"width": 2, "show_points": True},
            )
            factor_layers.append(flayer)

        factor_panel = PanelSpec(
            layers=factor_layers,
            title="Factor Settings Along Path",
            x_title="Step Number",
            y_title="Coded Factor Level",
        )

        return ChartSpec(
            panels=[resp_panel, factor_panel],
            title=path_label,
            plot_type="steepest_ascent_path",
            layout="column",
            columns=1,
            linked=True,
            metadata={
                "direction": direction,
                "n_steps": len(steps),
                "factors": path_factors,
                "direction_vector": path_data.get("direction_vector", {}),
            },
        )

    def _get_path_data(self) -> dict[str, Any] | None:
        """Extract or compute steepest path data."""
        # Try pre-computed path from analysis_results
        if self.analysis_results:
            path = self.analysis_results.get("steepest_path")
            if path:
                return path

        # Compute from first-order coefficients
        if not self._get_coefficients():
            return None

        model = FittedModel(self)
        factors = self.factors_to_plot or model.sweepable(self._get_factor_names())
        if not factors:
            return None

        # The slopes at the center, per coded unit: a first-order model's linear coefficients.
        direction_vec = model.slopes_at_center(factors, self.hold_values)

        norm = sum(v**2 for v in direction_vec.values()) ** 0.5
        if norm == 0:
            return None

        # Normalize direction
        direction_norm = {f: v / norm for f, v in direction_vec.items()}

        # Generate steps
        step_size = 0.5
        n_steps = 10
        steps = []
        for step_num in range(n_steps + 1):
            coded = {f: direction_norm[f] * step_size * step_num for f in factors}
            predicted = model.at(self.hold_values, coded)
            steps.append({"step": step_num, "coded": coded, "predicted_response": predicted})

        return {
            "direction": "ascent",
            "direction_vector": direction_vec,
            "step_size": step_size,
            "steps": steps,
        }
