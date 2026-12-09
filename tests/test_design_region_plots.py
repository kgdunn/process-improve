"""The plots of the design region and of an optimizer's result: desirability, overlay, 3D surface, cube (#1581).

What is checked beyond the structure of the charts, by routes that share nothing with the plots' own:

- the desirability the contour plot computes at the best settings is the optimizer's, and no place on the
  slice through them does better;
- the overlay's sweet spot is where the composite desirability is above zero, read off the other plot;
- the sweet spot's edge crosses each row of the grid where the limit is, to rounding: a mask of cells could
  only say between which two grid points;
- a run on the 3D surface is its residual above the surface, from the fit's own residuals;
- the cube's eight corners are eight places on the page as it is first seen.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import analyze_experiment, optimize_responses
from process_improve.experiments.visualization import visualize_doe
from process_improve.experiments.visualization.plots.registry import create_plot
from process_improve.visualization.colors import FACTOR_COLORS, SWEET_SPOT_FILL

# A Box-Behnken design in three factors, written out in full: the middle of each edge of the cube, and three
# runs at the center. No run is at a corner.
_BOX_BEHNKEN = pd.DataFrame(
    [
        (-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 1, 0),
        (-1, 0, -1), (1, 0, -1), (-1, 0, 1), (1, 0, 1),
        (0, -1, -1), (0, 1, -1), (0, -1, 1), (0, 1, 1),
        (0, 0, 0), (0, 0, 0), (0, 0, 0),
    ],
    columns=["A", "B", "C"],
).astype(float)  # fmt: skip

_STRENGTH = {"response": "strength", "goal": "maximize", "low": 45.0, "high": 56.0}
# The second response's goal, of each kind, beside the strength to maximize.
_COST_GOALS = {
    "target": {"response": "cost", "goal": "target", "target": 22.0, "low": 20.0, "high": 24.0},
    "minimize": {"response": "cost", "goal": "minimize", "low": 14.0, "high": 21.0},
    "in_range": {"response": "cost", "goal": "in_range", "low": 18.0, "high": 21.0},
}


@pytest.fixture(scope="module")
def study() -> dict[str, Any]:
    """Return the runs of two responses on the Box-Behnken design, and the quadratic fit of each."""
    runs = _BOX_BEHNKEN.copy()
    rng = np.random.default_rng(1581)
    a, b, c = runs.A, runs.B, runs.C
    runs["strength"] = 50 + 5 * a - 3 * b + 2 * a * b - 4 * a**2 + 3 * c + rng.normal(0, 0.5, len(runs))
    runs["cost"] = 20 + 2 * a + 4 * c - 3 * b**2 + rng.normal(0, 0.5, len(runs))
    fits = {
        name: analyze_experiment(
            runs[["A", "B", "C", name]],
            response_column=name,
            model="quadratic",
            analysis_type=["coefficients", "residual_diagnostics"],
        )
        for name in ("strength", "cost")
    }
    return {"runs": runs, "fits": fits}


def _optimum(study: dict[str, Any], kind: str = "target") -> dict[str, Any]:
    """Return the optimizer's result for the strength to maximize and the cost with a goal of one kind."""
    models = [
        {"response_name": name, "factor_names": ["A", "B", "C"], "coefficients": fit["coefficients"]}
        for name, fit in study["fits"].items()
    ]
    return optimize_responses(models, goals=[_STRENGTH, _COST_GOALS[kind]])


@pytest.fixture(scope="module")
def optimum(study: dict[str, Any]) -> dict[str, Any]:
    """Return the optimizer's result for the strength to maximize and the cost on target."""
    return _optimum(study)


def _layer(spec: Any, name: str) -> Any:  # noqa: ANN401
    """Return the chart's layer of this name."""
    return next(layer for layer in spec.panels[0].layers if layer.name == name)


def _names(spec: Any) -> list[str]:  # noqa: ANN401
    """Return the names of the chart's layers, in the order they are drawn."""
    return [layer.name for layer in spec.panels[0].layers]


def _grid(layer: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # noqa: ANN401
    """Return a grid layer's x values, y values and surface, the surface with a row for each y."""
    style = layer.style
    return np.array(style["x_grid"]), np.array(style["y_grid"]), np.array(style["z_matrix"], dtype=float)


def _plane(**slopes: float) -> list[dict[str, Any]]:
    """Return the coefficients of a plane through 0 at the center."""
    terms = [{"term": name, "coefficient": slope} for name, slope in slopes.items()]
    return [{"term": "Intercept", "coefficient": 0.0}, *terms]


def _overlay(*responses: dict[str, Any], **options: Any) -> Any:  # noqa: ANN401
    """Return the overlay of hand-assembled responses over A and B."""
    results = {"optimization": {"responses": list(responses)}}
    return create_plot("overlay", analysis_results=results, factors_to_plot=["A", "B"], **options).to_spec()


# --------------------------------------------------------------------------- an optimizer's result


class TestAnOptimizersResult:
    @pytest.mark.parametrize("plot_type", ["desirability_contour", "overlay"])
    def test_both_plots_take_it_as_it_is(self, optimum: dict[str, Any], plot_type: str) -> None:
        """The contour plot said "no optimization data" of a result that the overlay drew."""
        spec = create_plot(plot_type, analysis_results=optimum).to_spec()
        assert spec.plot_type == plot_type
        assert spec.metadata["factors"] == ["A", "B"], "the result's first two factors, when none is named"
        assert spec.metadata["n_responses"] == 2

    @pytest.mark.parametrize("plot_type", ["desirability_contour", "overlay"])
    def test_the_factor_not_plotted_is_held_at_its_best_setting(self, optimum: dict[str, Any], plot_type: str) -> None:
        best = optimum["desirability"]["optimal_coded"]
        spec = create_plot(plot_type, analysis_results=optimum).to_spec()
        assert spec.metadata["hold_values"] == {"C": best["C"]}
        spec = create_plot(plot_type, analysis_results=optimum, factors_to_plot=["A", "C"]).to_spec()
        assert spec.metadata["hold_values"] == {"B": best["B"]}

    @pytest.mark.parametrize("plot_type", ["desirability_contour", "overlay"])
    def test_the_best_settings_are_marked_where_the_optimizer_found_them(
        self, optimum: dict[str, Any], plot_type: str
    ) -> None:
        found = optimum["desirability"]
        spec = create_plot(plot_type, analysis_results=optimum).to_spec()
        marker = _layer(spec, "Best settings")
        assert _names(spec)[-1] == "Best settings", "drawn last, on top"
        (point,) = marker.data
        assert (point["x"], point["y"]) == (found["optimal_coded"]["A"], found["optimal_coded"]["B"])
        assert spec.metadata["best_settings"]["coded"] == found["optimal_coded"]
        assert spec.metadata["best_settings"]["drawn"] is True
        # The plot predicts each response there from the same models, and gets the optimizer's predictions.
        assert spec.metadata["best_settings"]["predicted"] == pytest.approx(found["predicted_responses"], rel=1e-12)
        for name, value in found["predicted_responses"].items():
            assert f"{name} = {value:.4g}" in point["hover"]

    @pytest.mark.parametrize("plot_type", ["desirability_contour", "overlay"])
    def test_a_slice_away_from_the_best_settings_does_not_mark_them(
        self, optimum: dict[str, Any], plot_type: str
    ) -> None:
        """The best settings are not on a slice at another level of the third factor."""
        spec = create_plot(plot_type, analysis_results=optimum, hold_values={"C": 0.0}).to_spec()
        assert "Best settings" not in _names(spec)
        assert spec.metadata["hold_values"] == {"C": 0.0}
        assert spec.metadata["best_settings"]["drawn"] is False
        best = optimum["desirability"]["optimal_coded"]
        spec = create_plot(plot_type, analysis_results=optimum, hold_values={"C": best["C"]}).to_spec()
        assert "Best settings" in _names(spec), "held where the best settings are"

    @pytest.mark.parametrize("kind", list(_COST_GOALS))
    def test_the_desirability_at_the_best_settings_is_the_optimizers_and_the_most_on_the_slice(
        self, study: dict[str, Any], kind: str
    ) -> None:
        found = _optimum(study, kind)
        spec = create_plot("desirability_contour", analysis_results=found).to_spec()
        at_best = spec.metadata["best_settings"]["desirability"]
        assert at_best == pytest.approx(found["desirability"]["composite_desirability"], abs=1e-12)
        assert at_best > 0
        _, _, desirability = _grid(_layer(spec, "Composite Desirability"))
        assert desirability.max() <= at_best + 1e-9, "no place on the slice through the best settings does better"
        assert f"Desirability = {at_best:.4g}" in _layer(spec, "Best settings").data[0]["hover"]

    @pytest.mark.parametrize("kind", list(_COST_GOALS))
    def test_the_sweet_spot_is_where_the_composite_desirability_is_above_zero(
        self, study: dict[str, Any], kind: str
    ) -> None:
        """Two plots, two routes: the limits each goal sets, and the Derringer-Suich functions."""
        found = _optimum(study, kind)
        _, _, margin = _grid(_layer(create_plot("overlay", analysis_results=found).to_spec(), "Sweet spot"))
        contour = create_plot("desirability_contour", analysis_results=found).to_spec()
        _, _, desirability = _grid(_layer(contour, "Composite Desirability"))
        assert 0 < (margin > 0).mean() < 1, "the edge crosses the plot"
        np.testing.assert_array_equal(margin > 0, desirability > 0)

    def test_the_best_settings_are_in_the_sweet_spot(self, optimum: dict[str, Any]) -> None:
        spec = create_plot("overlay", analysis_results=optimum).to_spec()
        x, y, margin = _grid(_layer(spec, "Sweet spot"))
        best = optimum["desirability"]["optimal_coded"]
        nearest = margin[np.abs(y - best["B"]).argmin(), np.abs(x - best["A"]).argmin()]
        assert nearest > 0

    @pytest.mark.parametrize("plot_type", ["desirability_contour", "overlay"])
    def test_the_axes_reach_best_settings_beyond_the_cube(self, plot_type: str) -> None:
        """A composite design's region reaches beyond the coded cube, and so can its best settings."""
        response = {"name": "y", "coefficients": _plane(A=1.0, B=1.0), "goal": "maximize", "low": 0.0, "high": 3.0}
        results = {"desirability": {"responses": [response], "optimal_coded": {"A": 1.4, "B": -1.2}}}
        spec = create_plot(plot_type, analysis_results=results, factors_to_plot=["A", "B"]).to_spec()
        x, y, _ = _grid(spec.panels[0].layers[0])
        assert (x[0], x[-1], y[0], y[-1]) == (-1.4, 1.4, -1.2, 1.2)

    def test_without_an_optimizers_result_nothing_is_marked_and_the_center_is_held(self, study: dict[str, Any]) -> None:
        """The hand-assembled form is drawn as before."""
        response = {"name": "strength", "coefficients": study["fits"]["strength"]["coefficients"]}
        for plot_type, extra in (("overlay", {"low": 45.0}), ("desirability_contour", {**_STRENGTH})):
            results = {"optimization": {"responses": [{**response, **extra}]}}
            spec = create_plot(plot_type, analysis_results=results, factors_to_plot=["A", "B"]).to_spec()
            assert "Best settings" not in _names(spec)
            assert spec.metadata["best_settings"] is None
            assert spec.metadata["hold_values"] == {}


# --------------------------------------------------------------------------- the overlay's limits and sweet spot


class TestTheOverlaysLimits:
    def test_a_response_with_one_limit_is_bounded_on_that_side(self) -> None:
        """A response wanted "at least 0" had no boundary drawn, and took no part in the sweet spot."""
        spec = _overlay(
            {"name": "y1", "coefficients": _plane(A=1.0), "low": 0.0},
            {"name": "y2", "coefficients": _plane(B=1.0), "high": 0.0},
        )
        assert spec.metadata["specification_limits"] == {"y1": [0.0, None], "y2": [None, 0.0]}
        assert spec.metadata["n_bounded_responses"] == 2
        # One contour for each: at its limit, and at no other level.
        assert _layer(spec, "y1").style["contours"] == {"start": 0.0, "end": 0.0, "size": 1.0}
        assert _layer(spec, "y2").style["contours"] == {"start": 0.0, "end": 0.0, "size": 1.0}

    def test_the_margin_is_how_far_inside_its_limits_the_nearest_response_is(self) -> None:
        """Worked by hand: y1 = A at least 0, and y2 = B at most 0, each over a range of 2 on the plot."""
        spec = _overlay(
            {"name": "y1", "coefficients": _plane(A=1.0), "low": 0.0},
            {"name": "y2", "coefficients": _plane(B=1.0), "high": 0.0},
        )
        x, y, margin = _grid(_layer(spec, "Sweet spot"))
        a, b = np.meshgrid(x, y)
        np.testing.assert_allclose(margin, np.minimum(a, -b) / 2, atol=1e-15)
        # The sweet spot is the quadrant A >= 0 and B <= 0: 25 of the 50 grid values each way.
        np.testing.assert_array_equal(margin >= 0, (a >= 0) & (b <= 0))
        assert spec.metadata["sweet_spot_fraction"] == 0.25
        assert spec.metadata["sweet_spot_empty"] is False

    def test_a_response_with_two_limits_is_bounded_on_both_sides(self) -> None:
        spec = _overlay({"name": "y", "coefficients": _plane(A=1.0), "low": -0.5, "high": 0.5})
        x, y, margin = _grid(_layer(spec, "Sweet spot"))
        a, _ = np.meshgrid(x, y)
        np.testing.assert_allclose(margin, (0.5 - np.abs(a)) / 2, atol=1e-15)
        assert _layer(spec, "y").style["contours"] == {"start": -0.5, "end": 0.5, "size": 1.0}

    def test_the_edge_of_the_sweet_spot_is_the_limit_and_not_a_staircase(self) -> None:
        """A contour is drawn where the margin crosses zero between two grid points, by their straight line.

        The limit is the line A + 0.37 B = 0.1, which passes between grid points. On each row, the crossing of
        the margin is on that line to rounding. A mask of ones over the cells inside, which the sweet spot was,
        puts the edge on a grid point: up to 2 / 49 of a coded unit away, in steps.
        """
        spec = _overlay({"name": "y", "coefficients": _plane(A=1.0, B=0.37), "low": 0.1})
        x, y, margin = _grid(_layer(spec, "Sweet spot"))
        step = x[1] - x[0]
        furthest = 0.0
        for row, b in zip(margin, y, strict=True):
            last_outside = np.flatnonzero(row < 0)[-1]  # the margin rises with A
            below, above = row[last_outside], row[last_outside + 1]
            crossing = x[last_outside] + step * (0 - below) / (above - below)
            assert crossing == pytest.approx(0.1 - 0.37 * b, abs=1e-12)
            furthest = max(furthest, abs(x[last_outside + 1] - crossing))
        assert furthest > 0.9 * step, "a mask's edge, on the first grid point inside, is nearly a whole step off"

    def test_the_sweet_spot_is_shaded_by_a_constraint_contour_of_the_margin(self) -> None:
        spec = _overlay({"name": "y", "coefficients": _plane(A=1.0), "low": 0.0})
        assert _names(spec) == ["Sweet spot", "y"], "the shading is drawn first, behind the limits"
        style = _layer(spec, "Sweet spot").style
        # Plotly fills the side the operation does not keep: a margin of zero or more.
        assert style["contours"] == {"type": "constraint", "operation": "<", "value": 0}
        assert style["fillcolor"] == SWEET_SPOT_FILL
        assert style["line_width"] == 0, "its edge is the responses' own limit contours"

    @pytest.mark.parametrize(
        ("goal", "bounded_by"),
        [
            ("maximize", [-0.5, None]),
            ("minimize", [None, 0.5]),
            ("target", [-0.5, 0.5]),
            ("in_range", [-0.5, 0.5]),
            (None, [-0.5, 0.5]),
        ],
    )
    def test_a_goal_says_which_of_its_two_limits_bound_the_response(
        self, goal: str | None, bounded_by: list[float | None]
    ) -> None:
        """Past the far end of its ramp a response to maximize is only better: its ``high`` is no limit."""
        response = {"name": "y", "coefficients": _plane(A=1.0), "low": -0.5, "high": 0.5, "target": 0.0}
        spec = _overlay({**response, **({"goal": goal} if goal else {})})
        assert spec.metadata["specification_limits"] == {"y": bounded_by}
        x, y, margin = _grid(_layer(spec, "Sweet spot"))
        a, _ = np.meshgrid(x, y)
        low, high = (-math.inf if bounded_by[0] is None else -0.5), (math.inf if bounded_by[1] is None else 0.5)
        np.testing.assert_array_equal(margin >= 0, (a >= low) & (a <= high))

    def test_an_empty_sweet_spot_is_reported(self) -> None:
        spec = _overlay({"name": "y", "coefficients": _plane(A=1.0), "low": 5.0})  # A is never above 1
        assert spec.metadata["sweet_spot_empty"] is True
        assert spec.metadata["sweet_spot_fraction"] == 0.0
        _, _, margin = _grid(_layer(spec, "Sweet spot"))
        assert (margin < 0).all()

    def test_a_response_that_is_the_same_everywhere_is_inside_or_outside_everywhere(self) -> None:
        flat = [{"term": "Intercept", "coefficient": 3.0}]
        inside = _overlay({"name": "y", "coefficients": flat, "low": 2.0})
        outside = _overlay({"name": "y", "coefficients": flat, "low": 4.0})
        assert inside.metadata["sweet_spot_fraction"] == 1.0
        assert outside.metadata["sweet_spot_fraction"] == 0.0

    def test_a_response_without_a_limit_takes_no_part(self) -> None:
        spec = _overlay(
            {"name": "y1", "coefficients": _plane(A=1.0)},
            {"name": "y2", "coefficients": _plane(B=1.0), "high": math.inf, "low": None},
        )
        assert _names(spec) == ["y1", "y2"], "no sweet spot without a limit"
        assert spec.metadata["sweet_spot_empty"] is None
        assert spec.metadata["sweet_spot_fraction"] is None
        assert spec.metadata["specification_limits"] == {}
        assert _layer(spec, "y1").style["ncontours"] == 8

    @pytest.mark.parametrize(("low", "high"), [(1.0, 1.0), (2.0, 1.0)])
    def test_limits_that_are_not_in_order_are_refused(self, low: float, high: float) -> None:
        with pytest.raises(ValueError, match=r"The limits of 'y' are low=.* and high=1; low must be below high"):
            _overlay({"name": "y", "coefficients": _plane(A=1.0), "low": low, "high": high})

    def test_the_extent_is_how_far_the_axes_reach(self) -> None:
        spec = _overlay({"name": "y", "coefficients": _plane(A=1.0), "low": 0.0}, extent={"A": 2.0, "B": 1.5})
        x, y, _ = _grid(_layer(spec, "y"))
        assert (x[0], x[-1], y[0], y[-1]) == (-2.0, 2.0, -1.5, 1.5)


class TestTheOverlayInEachBackend:
    def _chart(self, backend: str) -> dict[str, Any]:
        results = {
            "optimization": {
                "responses": [
                    {"name": "y1", "coefficients": _plane(A=1.0), "low": 0.0},
                    {"name": "y2", "coefficients": _plane(B=1.0), "low": -0.5, "high": 0.5},
                ]
            }
        }
        return visualize_doe(plot_type="overlay", analysis_results=results, factors_to_plot=["A", "B"], backend=backend)

    def test_plotly_draws_each_response_s_limits_in_its_own_color_and_names_it(self) -> None:
        """Plotly took a line's color from the color scale by its level: pale for one limit, dark for the other."""
        shaded, first, second = self._chart("plotly")["plotly"]["data"]
        for trace, color in ((first, FACTOR_COLORS[0]), (second, FACTOR_COLORS[1])):
            # Plotly reads line.color only when the coloring is "none", which draws the lines alone.
            assert trace["contours"]["coloring"] == "none"
            assert trace["line"]["color"] == color
            assert trace["showlegend"] is True
        assert (first["name"], second["name"]) == ("y1", "y2")
        assert shaded["contours"]["type"] == "constraint"
        assert shaded["fillcolor"] == SWEET_SPOT_FILL
        assert shaded["line"]["width"] == 0

    def test_echarts_shades_the_grid_points_in_the_sweet_spot(self) -> None:
        """ECharts has no constraint contour: the cells the operation does not keep are drawn."""
        option = self._chart("echarts")["echarts"]
        shaded = option["series"][0]
        assert shaded["name"] == "Sweet spot"
        assert shaded["itemStyle"]["color"] == SWEET_SPOT_FILL
        # Placed by index on the grid's categories, which are the grid's values written out.
        x_values, y_values = (np.array(option[axis]["data"], dtype=float) for axis in ("xAxis", "yAxis"))
        cells = {(x_values[round(x)], y_values[round(y)]) for x, y, _ in shaded["data"]}
        assert len(cells) == 25 * 24, "A at least 0: 25 grid values; B within 0.5 of 0: 24"
        assert all(x >= 0 and abs(y) <= 0.5 for x, y in cells)

    def test_echarts_draws_each_response_s_limits_as_the_cells_they_pass_through(self) -> None:
        """ECharts has no contour line: the cells nearest to each limit are drawn in the response's color."""
        option = self._chart("echarts")["echarts"]
        _, first, second = option["series"]
        x_values, y_values = (np.array(option[axis]["data"], dtype=float) for axis in ("xAxis", "yAxis"))
        assert [first["itemStyle"]["color"], second["itemStyle"]["color"]] == FACTOR_COLORS[:2]
        assert {round(x_values[round(x)], 1) for x, _, _ in first["data"]} == {0.0}  # y1 = A, its limit at 0
        assert {round(abs(y_values[round(y)]), 1) for _, y, _ in second["data"]} == {0.5}  # y2 = B, limits at -0.5, 0.5
        assert option["legend"]["data"] == ["Sweet spot", "y1", "y2"]  # as in Plotly
        assert "visualMap" not in option  # no grid is filled with colors


# --------------------------------------------------------------------------- the runs on the 3D surface


class TestTheRunsOnTheSurface:
    def _spec(self, study: dict[str, Any], **options: Any) -> Any:  # noqa: ANN401
        return create_plot(
            "surface_3d",
            analysis_results=study["fits"]["strength"],
            design_data=study["runs"][["A", "B", "C", "strength"]].to_dict("records"),
            response_column="strength",
            factors_to_plot=["A", "B"],
            **options,
        ).to_spec()

    def test_the_runs_on_the_slice_are_drawn_and_the_others_are_not(self, study: dict[str, Any]) -> None:
        """With the third factor at its center: the four runs that vary A and B, and the three at the center."""
        spec = self._spec(study)
        runs = _layer(spec, "Runs")
        on_slice = study["runs"][study["runs"].C == 0]
        assert spec.metadata["n_runs"] == len(runs.data) == len(on_slice) == 7
        assert [(p["x"], p["y"]) for p in runs.data] == list(zip(on_slice.A, on_slice.B, strict=True))

    def test_a_run_is_drawn_at_its_measured_response(self, study: dict[str, Any]) -> None:
        on_slice = study["runs"][study["runs"].C == 0]
        assert [p["z"] for p in _layer(self._spec(study), "Runs").data] == list(on_slice.strength)

    def test_a_run_s_height_above_the_surface_is_its_residual(self, study: dict[str, Any]) -> None:
        """The surface is read at the run's place; the residual is the fit's own."""
        spec = self._spec(study)
        x, y, surface = _grid(_layer(spec, "Response Surface"))
        residuals = np.array(study["fits"]["strength"]["residual_diagnostics"]["residuals"])
        on_slice = np.flatnonzero(study["runs"].C == 0)
        corners = 0
        for point, residual in zip(_layer(spec, "Runs").data, residuals[on_slice], strict=True):
            if abs(point["x"]) == 1 and abs(point["y"]) == 1:  # a place the grid has a point at
                fitted = surface[np.abs(y - point["y"]).argmin(), np.abs(x - point["x"]).argmin()]
                assert point["z"] - fitted == pytest.approx(residual, abs=1e-9)
                corners += 1
        assert corners == 4

    def test_another_slice_has_other_runs(self, study: dict[str, Any]) -> None:
        runs = _layer(self._spec(study, hold_values={"C": 1.0}), "Runs")
        assert sorted((p["x"], p["y"]) for p in runs.data) == [(-1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (1.0, 0.0)]

    def test_a_slice_through_no_run_has_none(self, study: dict[str, Any]) -> None:
        spec = self._spec(study, hold_values={"C": 0.5})
        assert _names(spec) == ["Response Surface"]
        assert "n_runs" not in spec.metadata

    def test_a_factor_the_model_does_not_name_does_not_take_a_run_off_the_slice(self, study: dict[str, Any]) -> None:
        """A column of the runs that is no factor of the model, such as the run order, is not held anywhere."""
        runs = study["runs"][["A", "B", "strength"]].assign(RunOrder=range(1, 16))
        fit = analyze_experiment(
            runs[["A", "B", "strength"]], response_column="strength", model="quadratic", analysis_type=["coefficients"]
        )
        spec = create_plot(
            "surface_3d",
            analysis_results=fit,
            design_data=runs.to_dict("records"),
            response_column="strength",
            factors_to_plot=["A", "B"],
        ).to_spec()
        assert spec.metadata["n_runs"] == 15

    def test_a_run_without_a_result_is_drawn_on_the_surface(self, study: dict[str, Any]) -> None:
        rows = study["runs"][["A", "B", "C"]].to_dict("records")
        spec = create_plot(
            "surface_3d",
            analysis_results=study["fits"]["strength"],
            design_data=[{**row, "strength": None} for row in rows],
            response_column="strength",
            factors_to_plot=["A", "B"],
        ).to_spec()
        x, y, surface = _grid(_layer(spec, "Response Surface"))
        corner = next(p for p in _layer(spec, "Runs").data if (p["x"], p["y"]) == (1.0, 1.0))
        assert corner["z"] == pytest.approx(surface[-1, -1], abs=1e-9)
        assert x[-1] == y[-1] == 1.0

    def test_with_a_transformed_response_a_run_is_on_the_models_scale(self, study: dict[str, Any]) -> None:
        """The surface is of the logarithm of the response, and so is a run's height."""
        runs = study["runs"][["A", "B", "C", "strength"]]
        fit = analyze_experiment(
            runs, response_column="strength", model="quadratic", transform="log", analysis_type=["coefficients"]
        )
        spec = create_plot(
            "surface_3d",
            analysis_results=fit,
            design_data=runs.to_dict("records"),
            response_column="strength",
            factors_to_plot=["A", "B"],
        ).to_spec()
        on_slice = runs[runs.C == 0]
        np.testing.assert_allclose([p["z"] for p in _layer(spec, "Runs").data], np.log(on_slice.strength), rtol=1e-12)

    def test_without_the_runs_only_the_surface_is_drawn(self, study: dict[str, Any]) -> None:
        spec = create_plot(
            "surface_3d", analysis_results=study["fits"]["strength"], factors_to_plot=["A", "B"]
        ).to_spec()
        assert _names(spec) == ["Response Surface"]

    def test_plotly_draws_the_runs_as_points_with_their_own_tooltips(self, study: dict[str, Any]) -> None:
        chart = visualize_doe(
            plot_type="surface_3d",
            analysis_results=study["fits"]["strength"],
            design_data=study["runs"][["A", "B", "C", "strength"]].to_dict("records"),
            response_column="strength",
            factors_to_plot=["A", "B"],
            backend="plotly",
        )
        surface, runs = chart["plotly"]["data"]
        assert (surface["type"], runs["type"], runs["mode"]) == ("surface", "scatter3d", "markers")
        assert runs["hoverinfo"] == "text"
        assert len(runs["hovertext"]) == 7
        assert "strength:" in runs["hovertext"][0]
        assert runs["marker"]["line"]["color"] == "#1a1a1a", "a white face with a dark edge, as on the contour plot"


# --------------------------------------------------------------------------- the cube


def _on_the_page(points: np.ndarray, eye: tuple[float, float, float]) -> np.ndarray:
    """Return where points are seen from far along ``eye``: their places across the line of sight."""
    sight = np.array(eye) / np.linalg.norm(eye)  # from the cube to the eye
    across = np.cross([0.0, 0.0, 1.0], sight)  # to the right, with the third axis up
    across /= np.linalg.norm(across)
    return np.column_stack([points @ across, points @ np.cross(sight, across)])


class TestTheCube:
    def _cube(self, study: dict[str, Any], *, model: bool, runs: pd.DataFrame | None = None) -> Any:  # noqa: ANN401
        runs = study["runs"][["A", "B", "C", "strength"]] if runs is None else runs
        return create_plot(
            "cube_plot",
            analysis_results=study["fits"]["strength"] if model else None,
            design_data=runs.to_dict("records"),
            response_column="strength",
            factors_to_plot=["A", "B", "C"],
        ).to_spec()

    def test_without_a_model_each_setting_that_was_run_has_its_mean_response(self, study: dict[str, Any]) -> None:
        """A Box-Behnken design drew eight corners labelled "nan", and none of its runs."""
        spec = self._cube(study, model=False)
        assert _names(spec) == ["Edges", "Runs"]
        points = _layer(spec, "Runs").data
        assert len(points) == 13, "the middle of each of the twelve edges, and the center"
        runs = study["runs"]
        for point in points:
            here = runs[(runs["A"] == point["x"]) & (runs["B"] == point["y"]) & (runs["C"] == point["z"])]
            assert float(point["text"]) == pytest.approx(here.strength.mean(), rel=5e-4), "four significant figures"
            assert f"runs: {len(here)}" in point["hover"]
        assert all("nan" not in layer_point["text"] for layer in spec.panels[0].layers for layer_point in layer.data)

    def test_the_center_is_one_point_of_three_runs(self, study: dict[str, Any]) -> None:
        spec = self._cube(study, model=False)
        center = next(p for p in spec.metadata["design_points"] if (p["A"], p["B"], p["C"]) == (0, 0, 0))
        assert center["n_runs"] == 3
        assert center["mean"] == pytest.approx(study["runs"].strength[-3:].mean())
        assert sum(p["n_runs"] for p in spec.metadata["design_points"]) == 15

    def test_a_corner_without_a_run_has_no_value_and_draws_nothing(self, study: dict[str, Any]) -> None:
        spec = self._cube(study, model=False)
        assert all(math.isnan(vertex["value"]) for vertex in spec.metadata["vertices"])
        assert "Vertices" not in _names(spec)

    def test_with_a_model_the_corners_are_predicted_and_the_runs_are_marked_without_text(
        self, study: dict[str, Any]
    ) -> None:
        """The runs show that the corners of a Box-Behnken design are predictions where nothing was run."""
        spec = self._cube(study, model=True)
        assert _names(spec) == ["Edges", "Vertices", "Runs"]
        assert len(_layer(spec, "Vertices").data) == 8
        assert len(_layer(spec, "Runs").data) == 13
        assert {point["text"] for point in _layer(spec, "Runs").data} == {""}
        assert not {(p["x"], p["y"], p["z"]) for p in _layer(spec, "Runs").data} & set(
            itertools.product([-1.0, 1.0], repeat=3)
        )

    def test_a_factorial_s_runs_are_at_the_corners(self) -> None:
        corners = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=["A", "B", "C"])
        runs = pd.concat([corners, corners.iloc[:2]], ignore_index=True)  # two corners are run twice
        runs["strength"] = np.arange(10.0)
        spec = create_plot(
            "cube_plot", design_data=runs.to_dict("records"), response_column="strength", factors_to_plot=list("ABC")
        ).to_spec()
        values = [vertex["value"] for vertex in spec.metadata["vertices"]]
        assert values == [4.0, 5.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "the mean of runs 0 and 8, and of 1 and 9, first"
        assert [p["text"] for p in _layer(spec, "Runs").data] == ["4", "5", "2", "3", "4", "5", "6", "7"]
        assert [p["n_runs"] for p in spec.metadata["design_points"]] == [2, 2, 1, 1, 1, 1, 1, 1]

    def test_runs_without_a_response_are_marked_on_a_models_cube(self, study: dict[str, Any]) -> None:
        spec = create_plot(
            "cube_plot",
            analysis_results=study["fits"]["strength"],
            design_data=study["runs"][["A", "B", "C"]].to_dict("records"),
            factors_to_plot=["A", "B", "C"],
        ).to_spec()
        assert len(_layer(spec, "Runs").data) == 13
        assert "mean" not in spec.metadata["design_points"][0]
        assert "mean response" not in _layer(spec, "Runs").data[0]["hover"]

    def test_the_axes_and_the_tooltips_take_the_factor_labels(self, study: dict[str, Any]) -> None:
        """The labels were asked for and not drawn: the axes read A, B and C."""
        spec = create_plot(
            "cube_plot",
            design_data=study["runs"][["A", "B", "C", "strength"]].to_dict("records"),
            response_column="strength",
            factors_to_plot=["A", "B", "C"],
            factor_labels={"A": "Enzyme [%]", "C": "Mixer"},
        ).to_spec()
        panel = spec.panels[0]
        assert (panel.x_title, panel.y_title, panel.z_title) == ("Enzyme [%]", "B", "Mixer")
        assert _layer(spec, "Runs").data[0]["hover"].startswith("Enzyme [%]: -1<br>B: -1<br>Mixer: 0<br>runs: 1")
        assert spec.metadata["factors"] == ["A", "B", "C"], "the metadata keeps the factors' own names"

    def test_the_cube_is_seen_from_where_its_eight_corners_are_eight_places(self, study: dict[str, Any]) -> None:
        """From Plotly's own place, on the cube's diagonal, the near and the far corner are one point.

        Their two values were printed on top of each other.
        """
        corners = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))

        def nearest_pair(eye: tuple[float, float, float]) -> float:
            page = _on_the_page(corners, eye)
            return min(float(np.linalg.norm(p - q)) for p, q in itertools.combinations(page, 2))

        assert nearest_pair((1.25, 1.25, 1.25)) == pytest.approx(0.0, abs=1e-12), "Plotly's own eye"
        chart = visualize_doe(
            plot_type="cube_plot",
            analysis_results=study["fits"]["strength"],
            factors_to_plot=["A", "B", "C"],
            backend="plotly",
        )
        eye = chart["plotly"]["layout"]["scene"]["camera"]["eye"]
        assert nearest_pair((eye["x"], eye["y"], eye["z"])) > 0.4, "of a cube whose edges are 2 long"
        # The first factor runs to the right, the second into the page and the third up.
        page = _on_the_page(np.eye(3), (eye["x"], eye["y"], eye["z"]))
        assert page[0][0] > 0
        assert page[2][1] > 0
        assert eye["y"] < 0

    def test_plotly_draws_the_runs_with_their_tooltips(self, study: dict[str, Any]) -> None:
        chart = visualize_doe(
            plot_type="cube_plot",
            design_data=study["runs"][["A", "B", "C", "strength"]].to_dict("records"),
            response_column="strength",
            factors_to_plot=["A", "B", "C"],
            backend="plotly",
        )
        edges, runs = chart["plotly"]["data"]
        assert (edges["name"], edges["mode"]) == ("Edges", "lines")
        assert (runs["name"], runs["mode"]) == ("Runs", "markers+text")
        assert runs["hoverinfo"] == "text"
        assert "mean response:" in runs["hovertext"][0]


# --------------------------------------------------------------------------- the options of one plot type


class TestPlotOptions:
    def _asked(self, study: dict[str, Any]) -> dict[str, Any]:
        return {
            "plot_type": "contour",
            "analysis_results": study["fits"]["strength"],
            "factors_to_plot": ["A", "B"],
            "backend": "plotly",
        }

    def test_the_extent_reaches_a_plot_through_visualize_doe(self, study: dict[str, Any]) -> None:
        trace = visualize_doe(**self._asked(study), extent=1.5)["plotly"]["data"][0]
        assert (trace["x"][0], trace["x"][-1]) == (-1.5, 1.5)

    def test_the_contour_plot_s_units_and_overlays_reach_it(self, study: dict[str, Any]) -> None:
        """``units="actual"`` could be given to the plot's class only."""
        coding = {"A": {"low": 140.0, "high": 160.0}, "B": {"low": 1.5, "high": 2.5}}
        fit = {**study["fits"]["strength"], "factor_coding": coding}
        chart = visualize_doe(**{**self._asked(study), "analysis_results": fit}, units="actual")
        trace = chart["plotly"]["data"][0]
        assert (trace["x"][0], trace["x"][-1]) == (140.0, 160.0)
        assert (trace["y"][0], trace["y"][-1]) == (1.5, 2.5)
        chart = visualize_doe(**self._asked(study), overlays=["stationary_point"])
        assert any("tationary" in str(trace.get("name", "")) for trace in chart["plotly"]["data"])

    @pytest.mark.parametrize(("plot_type", "option"), [("pareto", {"units": "actual"}), ("contour", {"colour": "red"})])
    def test_an_option_the_plot_type_does_not_take_is_refused_by_name(
        self, plot_type: str, option: dict[str, Any]
    ) -> None:
        (name,) = option
        with pytest.raises(TypeError, match=rf"plot_type '{plot_type}' takes no option '{name}'"):
            visualize_doe(plot_type=plot_type, analysis_results={"effects": {"A": 1.0}}, **option)
