"""The plots that follow a fit: actual by predicted, and the studentized residuals with their limits (#1578).

Two things are checked beyond the structure of the charts:

- the numbers drawn are the right ones, by routes that share nothing with the library's: the
  studentized residuals from refitting without each run, on a published example with a published value;
- the two limits hold the error rates they state, by simulation on a design written out in full.
"""

from __future__ import annotations

import json
import typing
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from process_improve.experiments._analyses.diagnostics import _run_residual_diagnostics
from process_improve.experiments._tools.visualize_doe import VisualizeDoeInput
from process_improve.experiments.analysis import analyze_experiment
from process_improve.experiments.visualization import visualize_doe
from process_improve.experiments.visualization.plots.registry import create_plot, get_available_plot_types
from process_improve.tool_spec import discover_tools, execute_tool_call
from process_improve.visualization.colors import DIAGNOSTIC_COLORS, DOE_PALETTE
from process_improve.visualization.types import DOEPlotType

# The delivery time of 25 vending-machine service calls, against the cases stocked and the distance
# walked: Montgomery, Peck and Vining, Introduction to Linear Regression Analysis, Example 3.1.
# Their Table 4.1 gives the residuals of the fit; call 9 is the outlier, with an externally
# studentized residual ("R-student") of 4.3108.
_DELIVERY = pd.DataFrame(
    [
        (16.68, 7, 560), (11.50, 3, 220), (12.03, 3, 340), (14.88, 4, 80), (13.75, 6, 150),
        (18.11, 7, 330), (8.00, 2, 110), (17.83, 7, 210), (79.24, 30, 1460), (21.50, 5, 605),
        (40.33, 16, 688), (21.00, 10, 215), (13.50, 4, 255), (19.75, 6, 462), (24.00, 9, 448),
        (29.00, 10, 776), (15.35, 6, 200), (19.00, 7, 132), (9.50, 3, 36), (35.10, 17, 770),
        (17.90, 10, 140), (52.32, 26, 810), (18.75, 9, 450), (19.83, 8, 635), (10.75, 4, 150),
    ],
    columns=["time", "cases", "distance"],
).astype(float)  # fmt: skip

# A 2^3 factorial with four center points, in standard order: the design the error rates are simulated on.
_FACTORIAL = pd.DataFrame(
    [
        (-1, -1, -1), (1, -1, -1), (-1, 1, -1), (1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, 1),
        (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0),
    ],
    columns=["A", "B", "C"],
).astype(float)  # fmt: skip


def _model_matrix(runs: pd.DataFrame) -> np.ndarray:
    """Return the model matrix of the intercept, the three main effects and the A:B interaction."""
    return np.column_stack([np.ones(len(runs)), runs.A, runs.B, runs.C, runs.A * runs.B])


@pytest.fixture(scope="module")
def delivery() -> dict[str, Any]:
    """Return the analysis of the delivery times."""
    return analyze_experiment(
        _DELIVERY,
        response_column="time",
        model="time ~ cases + distance",
        analysis_type=["anova", "residual_diagnostics"],
    )


def _layer(spec: Any, name: str) -> Any:  # noqa: ANN401
    """Return the layer of the chart's one panel whose name starts with ``name``."""
    return next(layer for layer in spec.panels[0].layers if layer.name.startswith(name))


def _refitted_without_each_run(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return each run's externally studentized residual, from the fit of the other runs.

    The run's response, less what the other runs predict for it, over the standard error of that
    difference: the definition, with no use of the leverage or of the fit of all the runs.
    """
    values = []
    for i in range(len(y)):
        others = np.arange(len(y)) != i
        coefficients, sse, *_ = np.linalg.lstsq(X[others], y[others], rcond=None)
        variance = sse[0] / (others.sum() - X.shape[1])
        spread = 1 + X[i] @ np.linalg.inv(X[others].T @ X[others]) @ X[i]
        values.append((y[i] - X[i] @ coefficients) / np.sqrt(variance * spread))
    return np.array(values)


# ---------------------------------------------------------------------------
# Actual by predicted
# ---------------------------------------------------------------------------


class TestActualVsPredicted:
    def test_it_is_a_plot_type_everywhere_plot_types_are_listed(self) -> None:
        assert "actual_vs_predicted" in get_available_plot_types()
        assert DOEPlotType.actual_vs_predicted.value == "actual_vs_predicted"
        assert "actual_vs_predicted" in typing.get_args(VisualizeDoeInput.model_fields["plot_type"].annotation)

    def test_the_points_are_the_responses_against_their_fitted_values(self, delivery: dict[str, Any]) -> None:
        spec = create_plot("actual_vs_predicted", analysis_results=delivery).to_spec()
        points = _layer(spec, "Runs").data
        X = np.column_stack([np.ones(25), _DELIVERY.cases, _DELIVERY.distance])
        fitted = X @ np.linalg.lstsq(X, _DELIVERY.time.to_numpy(), rcond=None)[0]
        assert [p["actual"] for p in points] == pytest.approx(_DELIVERY.time.tolist())
        assert [p["predicted"] for p in points] == pytest.approx(fitted.tolist())
        assert points[8]["hover"] == "row 9: actual 79.24, predicted 71.82"

    def test_the_solid_line_is_where_actual_equals_predicted_and_spans_the_points(
        self, delivery: dict[str, Any]
    ) -> None:
        spec = create_plot("actual_vs_predicted", analysis_results=delivery).to_spec()
        line, points = _layer(spec, "Actual = predicted").data, _layer(spec, "Runs").data
        assert all(end["actual"] == end["predicted"] for end in line)
        every = [p[axis] for p in points for axis in ("actual", "predicted")]
        assert [end["actual"] for end in line] == pytest.approx([min(every), max(every)])

    def test_the_dashed_line_is_the_mean_response(self, delivery: dict[str, Any]) -> None:
        spec = create_plot("actual_vs_predicted", analysis_results=delivery).to_spec()
        (mean_line,) = spec.panels[0].annotations
        assert (mean_line.axis, mean_line.label, mean_line.style["dash"]) == ("y", "mean", "dash")
        assert mean_line.value == pytest.approx(_DELIVERY.time.mean())
        assert spec.metadata["mean"] == pytest.approx(22.384)

    def test_the_rmse_r_squared_and_p_value_are_those_of_the_fit(self, delivery: dict[str, Any]) -> None:
        # By hand from the sums of squares; the book gives MS_Res = 10.6239 and R^2 = 0.9596.
        X = np.column_stack([np.ones(25), _DELIVERY.cases, _DELIVERY.distance])
        y = _DELIVERY.time.to_numpy()
        residual = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        sse, sst = residual @ residual, ((y - y.mean()) ** 2).sum()
        f_ratio = ((sst - sse) / 2) / (sse / 22)
        spec = create_plot("actual_vs_predicted", analysis_results=delivery).to_spec()
        assert spec.metadata["rmse"] == pytest.approx(np.sqrt(sse / 22))
        assert spec.metadata["rmse"] ** 2 == pytest.approx(10.6239, abs=5e-4)
        assert spec.metadata["r_squared"] == pytest.approx(1 - sse / sst)
        assert spec.metadata["r_squared"] == pytest.approx(0.9596, abs=5e-5)
        assert spec.metadata["p_value"] == pytest.approx(stats.f.sf(f_ratio, 2, 22))
        assert spec.metadata["n_points"] == 25

    def test_the_title_carries_the_three_numbers(self, delivery: dict[str, Any]) -> None:
        spec = create_plot("actual_vs_predicted", analysis_results=delivery).to_spec()
        assert spec.title == "Actual by Predicted: RMSE 3.259, R² 0.9596, p < 0.0001"
        assert spec.panels[0].title == spec.title

    def test_a_p_value_of_0_0001_or_more_is_written_out(self) -> None:
        runs = _FACTORIAL.assign(y=[52.1, 60.3, 47.9, 61.8, 50.6, 59.4, 49.0, 63.2, 55.7, 54.1, 56.9, 55.0])
        found = analyze_experiment(
            runs, response_column="y", model="y ~ C", analysis_type=["anova", "residual_diagnostics"]
        )
        spec = create_plot("actual_vs_predicted", analysis_results=found).to_spec()
        assert spec.title.endswith(f"p {found['model_summary']['f_p_value']:.4f}")
        assert found["model_summary"]["f_p_value"] > 0.5

    def test_the_axes_name_the_response(self, delivery: dict[str, Any]) -> None:
        named = create_plot("actual_vs_predicted", analysis_results=delivery).to_spec().panels[0]
        assert (named.x_title, named.y_title) == ("Predicted time", "Actual time")
        given = create_plot("actual_vs_predicted", analysis_results=delivery, response_column="Minutes")
        assert given.to_spec().panels[0].y_title == "Actual Minutes"
        bare = {"residual_diagnostics": delivery["residual_diagnostics"]}
        spec = create_plot("actual_vs_predicted", analysis_results=bare).to_spec()
        assert spec.panels[0].y_title == "Actual response"
        assert spec.title == "Actual by Predicted"
        assert spec.metadata["rmse"] is None

    def test_with_a_transform_both_axes_are_on_the_models_scale_and_say_so(self) -> None:
        found = analyze_experiment(
            _DELIVERY,
            response_column="time",
            model="time ~ cases + distance",
            transform="log",
            analysis_type=["anova", "residual_diagnostics"],
        )
        spec = create_plot("actual_vs_predicted", analysis_results=found).to_spec()
        assert spec.panels[0].x_title == "Predicted log(time)"
        assert spec.panels[0].y_title == "Actual log(time)"
        assert [p["actual"] for p in _layer(spec, "Runs").data] == pytest.approx(np.log(_DELIVERY.time).tolist())

    def test_without_residuals_there_is_nothing_to_draw(self) -> None:
        spec = create_plot("actual_vs_predicted", analysis_results={}).to_spec()
        assert spec.title == "Actual by Predicted - no data"
        assert spec.panels == []

    @pytest.mark.parametrize("backend", ["plotly", "echarts"])
    def test_both_backends_draw_it(self, delivery: dict[str, Any], backend: str) -> None:
        out = visualize_doe(plot_type="actual_vs_predicted", analysis_results=delivery, backend=backend)
        figure = json.loads(json.dumps(out[backend]))
        drawn = figure["data"] if backend == "plotly" else figure["series"]
        assert [trace["name"] for trace in drawn][:2] == ["Actual = predicted", "Runs"]
        assert out["data"]["metadata"]["r_squared"] == pytest.approx(0.9596, abs=5e-5)


# ---------------------------------------------------------------------------
# Studentized residuals with limits
# ---------------------------------------------------------------------------


class TestStudentizedResiduals:
    @pytest.mark.parametrize("plot_type", ["residuals_vs_order", "residuals_vs_fitted"])
    def test_each_run_is_drawn_at_its_residual_from_the_fit_of_the_other_runs(
        self, delivery: dict[str, Any], plot_type: str
    ) -> None:
        X = np.column_stack([np.ones(25), _DELIVERY.cases, _DELIVERY.distance])
        expected = _refitted_without_each_run(X, _DELIVERY.time.to_numpy())
        assert expected[8] == pytest.approx(4.3108, abs=5e-5)  # Table 4.1 of the book
        spec = create_plot(plot_type, analysis_results=delivery, studentized=True).to_spec()
        points = _layer(spec, "Residuals").data
        if plot_type == "residuals_vs_order":
            assert [p["run_order"] for p in points] == list(range(1, 26))
            assert [p["residual"] for p in points] == pytest.approx(expected.tolist())
        else:
            by_fitted = np.argsort(delivery["residual_diagnostics"]["fitted_values"], kind="stable")
            assert [p["residual"] for p in points] == pytest.approx(expected[by_fitted].tolist())

    def test_the_limits_are_the_t_quantiles_on_one_degree_of_freedom_fewer(self, delivery: dict[str, Any]) -> None:
        # 22 residual degrees of freedom, so 21: the t table gives 2.080 at 0.025 and 3.527 at 0.001 = 0.05 / 50.
        found = create_plot("residuals_vs_order", analysis_results=delivery, studentized=True).to_spec().metadata
        assert found["degrees_of_freedom"] == 21
        assert found["n_residuals"] == 25
        assert found["individual_limit"] == pytest.approx(2.080, abs=5e-4)
        assert found["simultaneous_limit"] == pytest.approx(3.527, abs=5e-4)
        # Each limit by its definition: the tail area beyond it, over both tails and (simultaneous) all runs.
        assert 2 * stats.t.sf(found["individual_limit"], 21) == pytest.approx(0.05)
        assert 2 * 25 * stats.t.sf(found["simultaneous_limit"], 21) == pytest.approx(0.05)

    def test_the_confidence_level_sets_the_limits(self, delivery: dict[str, Any]) -> None:
        plot = create_plot("residuals_vs_fitted", analysis_results=delivery, studentized=True, confidence_level=0.99)
        spec = plot.to_spec()
        assert 2 * stats.t.sf(spec.metadata["individual_limit"], 21) == pytest.approx(0.01)
        assert 2 * 25 * stats.t.sf(spec.metadata["simultaneous_limit"], 21) == pytest.approx(0.01)
        assert [layer.name for layer in spec.panels[0].layers[:2]] == [
            "Individual limit (99%)",
            "Simultaneous limit (99%)",
        ]

    def test_the_outlier_is_beyond_both_limits_and_no_other_run_is_beyond_either(
        self, delivery: dict[str, Any]
    ) -> None:
        spec = create_plot("residuals_vs_order", analysis_results=delivery, studentized=True).to_spec()
        assert spec.metadata["rows_beyond_individual"] == [9]
        assert spec.metadata["rows_beyond_simultaneous"] == [9]
        colors = _layer(spec, "Residuals").style["colors"]
        assert colors[8] == DOE_PALETTE["threshold_sme"]
        assert set(colors[:8] + colors[9:]) == {DIAGNOSTIC_COLORS["residual"]}

    def test_the_runs_beyond_the_limits_are_named_as_the_analysis_names_them(self) -> None:
        """A run left out for a missing response shifts the rows after it, not the labels (#1679)."""
        data = _DELIVERY.set_axis(range(1, 26)).astype({"time": float})
        data.loc[3, "time"] = np.nan
        with pytest.warns(UserWarning, match="missing response"):
            found = analyze_experiment(
                data, response_column="time", model="time ~ cases + distance", analysis_type=["residual_diagnostics"]
            )
        for plot_type in ("residuals_vs_order", "residuals_vs_fitted"):  # the second draws the runs out of order
            spec = create_plot(plot_type, analysis_results=found, studentized=True).to_spec()
            assert spec.metadata["rows_beyond_simultaneous"] == [8]
            assert spec.metadata["run_labels_beyond_simultaneous"] == [9]
        assert found["residual_diagnostics"]["run_labels"][7] == 9
        # Results without run_labels name no run.
        del found["residual_diagnostics"]["run_labels"]
        spec = create_plot("residuals_vs_order", analysis_results=found, studentized=True).to_spec()
        assert spec.metadata["run_labels_beyond_simultaneous"] is None

    def test_a_run_between_the_limits_takes_the_individual_limits_color(self, delivery: dict[str, Any]) -> None:
        # At 90% the individual limit is 1.721: calls 9 and 20 (-1.9967) are beyond it, and only call 9
        # is beyond the simultaneous one.
        plot = create_plot("residuals_vs_order", analysis_results=delivery, studentized=True, confidence_level=0.90)
        spec = plot.to_spec()
        assert spec.metadata["rows_beyond_individual"] == [9, 20]
        assert spec.metadata["rows_beyond_simultaneous"] == [9]
        colors = _layer(spec, "Residuals").style["colors"]
        assert (colors[8], colors[19]) == (DOE_PALETTE["threshold_sme"], DOE_PALETTE["threshold_me"])

    @pytest.mark.parametrize("plot_type", ["residuals_vs_order", "residuals_vs_fitted"])
    def test_each_limit_is_a_line_above_zero_and_one_below_across_the_points(
        self, delivery: dict[str, Any], plot_type: str
    ) -> None:
        spec = create_plot(plot_type, analysis_results=delivery, studentized=True).to_spec()
        x_field = "run_order" if plot_type == "residuals_vs_order" else "fitted"
        at = [p[x_field] for p in _layer(spec, "Residuals").data]
        for name, dash in (("Individual", "dash"), ("Simultaneous", "solid")):
            layer = _layer(spec, name)
            limit = spec.metadata[f"{name.lower()}_limit"]
            assert layer.name == f"{name} limit (95%)"
            assert layer.style["dash"] == dash
            assert [p["residual"] for p in layer.data] == [limit, limit, None, -limit, -limit]
            assert [p[x_field] for p in layer.data] == [min(at), max(at), max(at), min(at), max(at)]

    def test_the_run_order_plot_joins_the_points_and_the_fitted_plot_does_not(self, delivery: dict[str, Any]) -> None:
        in_order = create_plot("residuals_vs_order", analysis_results=delivery, studentized=True).to_spec()
        by_fitted = create_plot("residuals_vs_fitted", analysis_results=delivery, studentized=True).to_spec()
        assert [layer.name.split(" ")[0] for layer in in_order.panels[0].layers] == [
            "Individual",
            "Simultaneous",
            "Trend",
            "Residuals",
        ]
        assert _layer(in_order, "Trend").data == _layer(in_order, "Residuals").data
        assert [layer.name.split(" ")[0] for layer in by_fitted.panels[0].layers] == [
            "Individual",
            "Simultaneous",
            "Residuals",
        ]

    def test_the_points_follow_the_designs_run_order(self, delivery: dict[str, Any]) -> None:
        order = np.random.default_rng(5).permutation(25) + 1
        design = [{"RunOrder": int(at)} for at in order]
        plot = create_plot("residuals_vs_order", analysis_results=delivery, design_data=design, studentized=True)
        spec = plot.to_spec()
        values = delivery["residual_diagnostics"]["externally_studentized_residuals"]
        points = _layer(spec, "Residuals").data
        assert [p["run_order"] for p in points] == list(range(1, 26))
        assert [p["residual"] for p in points] == [values[int(np.flatnonzero(order == at)[0])] for at in range(1, 26)]
        assert spec.metadata["rows_beyond_simultaneous"] == [9], "a row of the data, not a position in run order"

    @pytest.mark.parametrize(("studentized", "key_left_out"), [(False, False), (True, False), (False, True)])
    def test_with_a_missing_response_the_fitted_runs_are_drawn_in_their_run_order(
        self, studentized: bool, key_left_out: bool
    ) -> None:
        # #1679: design_data holds all 25 runs and the fit 24, so RunOrder was not used and the axis
        # showed the positions 1 to 24 among the fitted runs, with no message. The response is missing
        # as a null, or as a key the row does not have. The analysis is given no RunOrder, so the plot
        # picks the fitted runs' rows by run_labels and reads it from them.
        order = np.random.default_rng(1679).permutation(25) + 1
        rows = [
            {**run, "RunOrder": int(at)} for run, at in zip(_DELIVERY.to_dict(orient="records"), order, strict=True)
        ]
        if key_left_out:
            del rows[6]["time"]
        else:
            rows[6]["time"] = None
        discover_tools()
        analyzed = [{name: value for name, value in row.items() if name != "RunOrder"} for row in rows]
        found = execute_tool_call(
            "analyze_experiment",
            {"design_matrix": analyzed, "response_column": "time", "analysis_type": ["anova", "residual_diagnostics"]},
        )
        diagnostics = found["residual_diagnostics"]
        assert diagnostics["run_order"]["positions"] is None, "the plot reads the run order from design_data"
        plot = create_plot("residuals_vs_order", analysis_results=found, design_data=rows, studentized=studentized)
        drawn = _layer(plot.to_spec(), "Residuals").data
        values = diagnostics["externally_studentized_residuals" if studentized else "residuals"]
        expected = sorted((order[label], value) for label, value in zip(diagnostics["run_labels"], values, strict=True))
        assert [(p["run_order"], p["residual"]) for p in drawn] == expected
        assert order[6] not in [p["run_order"] for p in drawn], "the run left out is not drawn"

    def test_labels_that_are_not_positions_in_the_rows_are_not_used(self) -> None:
        # A frame indexed from 1 (as a generated design is) with its last response missing has run_labels
        # 1 to 24, each a position in the 25 rows; the responses at those positions show they are not. A
        # missing value in a column the fit does not use, on the first row, does not change that.
        # The analysis is given no RunOrder, so the plot reads it from design_data.
        runs = _DELIVERY.set_axis(range(1, 26)).assign(RunOrder=np.arange(25, 0, -1), note="")
        runs.loc[25, "time"] = np.nan
        runs.loc[1, "note"] = None
        with pytest.warns(UserWarning, match="left out of the analysis"):
            found = analyze_experiment(
                runs.drop(columns="RunOrder"),
                response_column="time",
                model="time ~ cases + distance",
                analysis_type=["residual_diagnostics"],
            )
        assert found["residual_diagnostics"]["run_labels"] == list(range(1, 25))
        rows = runs.to_dict(orient="records")
        drawn = create_plot("residuals_vs_order", analysis_results=found, design_data=rows).to_spec()
        in_rows_order = list(enumerate(found["residual_diagnostics"]["residuals"], start=1))
        assert [(p["run_order"], p["residual"]) for p in _layer(drawn, "Residuals").data] == in_rows_order

    def test_labels_that_pick_other_rows_with_responses_are_not_used(self) -> None:
        # The first two rows swapped in the index: every label is a position, and the run left out (label 6)
        # is at its own position, so only the responses at the picked positions show the labels are not.
        runs = _DELIVERY.set_axis([1, 0, *range(2, 25)]).assign(RunOrder=range(25, 0, -1))
        runs.loc[6, "time"] = np.nan
        with pytest.warns(UserWarning, match="left out of the analysis"):
            found = analyze_experiment(
                runs.drop(columns="RunOrder"),
                response_column="time",
                model="time ~ cases + distance",
                analysis_type=["residual_diagnostics"],
            )
        drawn = create_plot("residuals_vs_order", analysis_results=found, design_data=runs.to_dict(orient="records"))
        in_rows_order = list(enumerate(found["residual_diagnostics"]["residuals"], start=1))
        assert [(p["run_order"], p["residual"]) for p in _layer(drawn.to_spec(), "Residuals").data] == in_rows_order

    @pytest.mark.parametrize("transform", ["log", "box_cox"])
    def test_a_transformed_response_is_compared_on_the_fits_scale(self, transform: str) -> None:
        # The fitted values and residuals are on the transform's scale; the rows hold the response as given,
        # here as text, which the analysis reads as a number. The analysis is given no RunOrder, so the plot
        # picks the fitted runs' rows by comparing the responses.
        order = np.random.default_rng(1883).permutation(25) + 1
        rows = [
            {**run, "RunOrder": int(at), "time": str(run["time"])}
            for run, at in zip(_DELIVERY.to_dict(orient="records"), order, strict=True)
        ]
        rows[6]["time"] = None
        discover_tools()
        analyzed = [{name: value for name, value in row.items() if name != "RunOrder"} for row in rows]
        asked = {"design_matrix": analyzed, "response_column": "time", "transform": transform}
        found = execute_tool_call("analyze_experiment", {**asked, "analysis_type": ["residual_diagnostics"]})
        drawn = create_plot("residuals_vs_order", analysis_results=found, design_data=rows).to_spec()
        labels = found["residual_diagnostics"]["run_labels"]
        assert [p["run_order"] for p in _layer(drawn, "Residuals").data] == sorted(order[labels].tolist())

    def test_labels_that_are_not_numbers_are_not_used(self, delivery: dict[str, Any]) -> None:
        # A MultiIndex frame's labels come back from JSON as lists, which cannot be positions.
        found = json.loads(json.dumps(delivery))
        found["residual_diagnostics"]["run_labels"] = [[0, at] for at in range(25)]
        rows = [{"RunOrder": at} for at in range(26, 0, -1)]
        drawn = create_plot("residuals_vs_order", analysis_results=found, design_data=rows).to_spec()
        assert [p["run_order"] for p in _layer(drawn, "Residuals").data] == list(range(1, 26)), "the rows' order"

    def test_labels_that_name_a_row_twice_are_not_used(self, delivery: dict[str, Any]) -> None:
        found = json.loads(json.dumps(delivery))
        found["residual_diagnostics"]["run_labels"] = [0, 0, *range(2, 25)]
        rows = [{"RunOrder": at} for at in range(26, 0, -1)]
        drawn = create_plot("residuals_vs_order", analysis_results=found, design_data=rows).to_spec()
        assert [p["run_order"] for p in _layer(drawn, "Residuals").data] == list(range(1, 26)), "the rows' order"

    def test_a_response_outside_the_transforms_range_is_not_a_fitted_runs(self) -> None:
        # Logs of the delivery times are fitted; the row at a label holds -1, whose log is not a fitted value.
        rows = [{**run, "RunOrder": 26 - at} for at, run in enumerate(_DELIVERY.to_dict(orient="records"))]
        discover_tools()
        asked = {"design_matrix": _DELIVERY.to_dict(orient="records"), "response_column": "time", "transform": "log"}
        found = execute_tool_call("analyze_experiment", {**asked, "analysis_type": ["residual_diagnostics"]})
        given = [*rows, {"RunOrder": 1}]
        given[3] = {**given[3], "time": -1.0}
        drawn = create_plot("residuals_vs_order", analysis_results=found, design_data=given).to_spec()
        assert [p["run_order"] for p in _layer(drawn, "Residuals").data] == list(range(1, 26)), "the rows' order"

    @pytest.mark.parametrize("given", ["no response", "rows shuffled", "no design_data"])
    def test_the_run_order_the_analysis_used_is_drawn(self, given: str) -> None:
        # #1679: design_data without the response, or with its rows in another order than the data the
        # analysis was given, drew the residuals in the rows' order, though the analysis used the run order.
        order = np.random.default_rng(1679).permutation(25) + 1
        runs = _DELIVERY.assign(RunOrder=order)
        runs.loc[6, "time"] = np.nan
        with pytest.warns(UserWarning, match="left out of the analysis"):
            found = analyze_experiment(
                runs, response_column="time", model="time ~ cases + distance", analysis_type=["residual_diagnostics"]
            )
        rows = {
            "no response": runs.drop(columns="time").to_dict(orient="records"),
            "rows shuffled": runs.iloc[::-1].to_dict(orient="records"),
            "no design_data": None,
        }[given]
        drawn = create_plot("residuals_vs_order", analysis_results=found, design_data=rows).to_spec()
        fitted = np.delete(order, 6)
        expected = sorted(zip(fitted.tolist(), found["residual_diagnostics"]["residuals"], strict=True))
        assert [(p["run_order"], p["residual"]) for p in _layer(drawn, "Residuals").data] == expected

    @pytest.mark.parametrize("run_order", [[3, 1, 2, 6, 5, 4], "3, 1, 2"])
    def test_a_run_order_written_by_hand_is_not_read(self, run_order: object) -> None:
        # A list, as generate_design gives run_order, is not the analysis's entry: the rows' order is drawn.
        found = {"residual_diagnostics": {"residuals": [0.1, -0.2, 0.3, -0.1, 0.05, -0.15], "run_order": run_order}}
        drawn = create_plot("residuals_vs_order", analysis_results=found).to_spec()
        assert [p["run_order"] for p in _layer(drawn, "Residuals").data] == list(range(1, 7))

    def test_a_saturated_fit_still_gives_its_run_order(self) -> None:
        runs = pd.DataFrame(
            {"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1], "y": [1.0, 3.0, 2.0, 7.0], "RunOrder": [3, 1, 4, 2]}
        )
        found = analyze_experiment(runs, response_column="y", model="y ~ A * B", analysis_type=["residual_diagnostics"])
        check = found["residual_diagnostics"]["run_order"]
        assert (check["known"], check["positions"], check["serially_dependent"]) == (True, [3, 1, 4, 2], None)
        drawn = create_plot("residuals_vs_order", analysis_results=found).to_spec()
        assert [p["run_order"] for p in _layer(drawn, "Residuals").data] == [1, 2, 3, 4]

    def test_the_titles_and_the_axis_say_what_is_drawn(self, delivery: dict[str, Any]) -> None:
        in_order = create_plot("residuals_vs_order", analysis_results=delivery, studentized=True).to_spec()
        by_fitted = create_plot("residuals_vs_fitted", analysis_results=delivery, studentized=True).to_spec()
        assert in_order.title == "Studentized Residuals vs Run Order"
        assert by_fitted.title == "Studentized Residuals vs Fitted Values"
        assert in_order.panels[0].y_title == by_fitted.panels[0].y_title == "Externally studentized residual"
        assert (in_order.plot_type, by_fitted.plot_type) == ("residuals_vs_order", "residuals_vs_fitted")

    @pytest.mark.parametrize("plot_type", ["residuals_vs_order", "residuals_vs_fitted"])
    def test_by_default_the_residuals_themselves_are_drawn_without_limits(
        self, delivery: dict[str, Any], plot_type: str
    ) -> None:
        spec = create_plot(plot_type, analysis_results=delivery).to_spec()
        assert (
            spec.title
            == {
                "residuals_vs_order": "Residuals vs Run Order",
                "residuals_vs_fitted": "Residuals vs Fitted Values",
            }[plot_type]
        )
        assert [p["residual"] for p in _layer(spec, "Residuals").data] == delivery["residual_diagnostics"]["residuals"]
        assert not any("limit" in layer.name for layer in spec.panels[0].layers)
        assert spec.panels[0].y_title == "Residuals"
        assert spec.metadata == {}

    def test_the_other_plots_ignore_it(self, delivery: dict[str, Any]) -> None:
        for plot_type in ("normal_probability", "actual_vs_predicted"):
            plain = create_plot(plot_type, analysis_results=delivery).to_spec().to_dict()
            asked = create_plot(plot_type, analysis_results=delivery, studentized=True).to_spec().to_dict()
            assert asked == plain

    @pytest.mark.parametrize("model", ["y ~ A * B * C", "y ~ A + B + C + A:B + A:C + B:C"])
    def test_a_fit_with_fewer_than_two_residual_degrees_of_freedom_has_none_to_studentize_with(
        self, model: str
    ) -> None:
        # The eight corners alone: saturated by the full model, and one degree of freedom without A:B:C.
        runs = _FACTORIAL.iloc[:8].assign(y=[52.1, 60.3, 47.9, 61.8, 50.6, 59.4, 49.0, 63.2])
        found = analyze_experiment(
            runs, response_column="y", model=model, analysis_type=["anova", "residual_diagnostics"]
        )
        assert found["model_summary"]["df_residual"] < 2
        for plot_type, title in (
            ("residuals_vs_order", "Studentized Residuals vs Run Order"),
            ("residuals_vs_fitted", "Studentized Residuals vs Fitted Values"),
        ):
            spec = create_plot(plot_type, analysis_results=found, studentized=True).to_spec()
            assert spec.title == f"{title} - needs a fit with two or more residual degrees of freedom"
            assert spec.panels == []
            assert spec.plot_type == plot_type

    def test_a_fit_of_every_run_exactly_is_said_to_leave_no_residual(self) -> None:
        runs = _FACTORIAL.iloc[:8].assign(y=5.0)
        found = analyze_experiment(
            runs, response_column="y", model="y ~ A + B", analysis_type=["anova", "residual_diagnostics"]
        )
        spec = create_plot("residuals_vs_order", analysis_results=found, studentized=True).to_spec()
        assert spec.title.endswith("the model fits every run exactly, so there is no residual to judge")
        assert spec.panels == []

    def test_without_the_model_summary_there_are_no_degrees_of_freedom_to_go_by(self, delivery: dict[str, Any]) -> None:
        bare = {"residual_diagnostics": delivery["residual_diagnostics"]}
        spec = create_plot("residuals_vs_order", analysis_results=bare, studentized=True).to_spec()
        assert spec.panels == []
        assert "needs a fit" in spec.title

    @pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning", "ignore:The design matrix is rank-deficient")
    def test_a_run_the_model_fits_exactly_is_left_out_and_not_counted(self) -> None:
        # C**3 and C differ only in the one run at C = 5, so that run alone estimates the cubic term:
        # its leverage is 1, and its residual is 0 over 0.
        runs = pd.concat([_FACTORIAL, pd.DataFrame({"A": [0.0], "B": [0.0], "C": [5.0]})], ignore_index=True)
        runs["y"] = [52.1, 60.3, 47.9, 61.8, 50.6, 59.4, 49.0, 63.2, 55.7, 54.1, 56.9, 55.0, 70.0]
        found = analyze_experiment(
            runs, response_column="y", model="y ~ A + B + C + I(C**3)", analysis_type=["residual_diagnostics"]
        )
        assert found["residual_diagnostics"]["leverage"][12] == pytest.approx(1.0, abs=1e-12)
        spec = create_plot("residuals_vs_order", analysis_results=found, studentized=True).to_spec()
        assert [p["run_order"] for p in _layer(spec, "Residuals").data] == list(range(1, 13))
        assert spec.metadata["n_residuals"] == 12
        df = found["model_summary"]["df_residual"] - 1
        assert 2 * 12 * stats.t.sf(spec.metadata["simultaneous_limit"], df) == pytest.approx(0.05)
        assert _layer(spec, "Individual").data[1]["run_order"] == 12

    def test_a_leverage_of_one_but_for_rounding_counts_as_one_and_a_leverage_near_one_does_not(self) -> None:
        def drawn(leverage: float) -> dict[str, Any]:
            found = {
                "residual_diagnostics": {
                    "residuals": [0.4, -0.7, 0.2, 1e-14],
                    "externally_studentized_residuals": [0.5, -0.9, 0.3, 2.5e-7],
                    "leverage": [0.4, 0.4, 0.4, leverage],
                },
                "model_summary": {"df_residual": 5},
            }
            return create_plot("residuals_vs_order", analysis_results=found, studentized=True).to_spec().metadata

        assert drawn(1 - 2e-16)["n_residuals"] == 3
        assert drawn(1 + 2e-16)["n_residuals"] == 3
        assert drawn(0.999)["n_residuals"] == 4

    def test_without_the_leverages_every_run_with_a_value_is_drawn(self) -> None:
        found = {
            "residual_diagnostics": {
                "residuals": [0.4, -0.7, 0.2],
                "externally_studentized_residuals": [0.5, None, 9.0],
            },
            "model_summary": {"df_residual": 5},
        }
        listed = create_plot("residuals_vs_order", analysis_results=found, studentized=True).to_spec().metadata
        assert listed["n_residuals"] == 2
        assert listed["rows_beyond_simultaneous"] == [3]

    def test_values_that_do_not_match_the_runs_are_refused(self) -> None:
        found = {
            "residual_diagnostics": {"residuals": [0.4, -0.7, 0.2], "externally_studentized_residuals": [0.5, 0.1]},
            "model_summary": {"df_residual": 5},
        }
        with pytest.raises(ValueError, match="shorter"):
            create_plot("residuals_vs_order", analysis_results=found, studentized=True).to_spec()

    @pytest.mark.parametrize("backend", ["plotly", "echarts"])
    def test_both_backends_draw_the_limits_as_data_so_that_the_axis_reaches_them(
        self, delivery: dict[str, Any], backend: str
    ) -> None:
        out = visualize_doe(
            plot_type="residuals_vs_order", analysis_results=delivery, studentized=True, backend=backend
        )
        figure = json.loads(json.dumps(out[backend]))
        limit = out["data"]["metadata"]["simultaneous_limit"]
        if backend == "plotly":
            trace = next(t for t in figure["data"] if t["name"] == "Simultaneous limit (95%)")
            assert trace["y"] == [limit, limit, None, -limit, -limit]
        else:
            series = next(s for s in figure["series"] if s["name"] == "Simultaneous limit (95%)")
            assert [y for _, y in series["data"]] == [limit, limit, None, -limit, -limit]

    def test_the_tool_takes_the_option_and_returns_the_limits(self, delivery: dict[str, Any]) -> None:
        discover_tools()
        asked = {"plot_type": "residuals_vs_order", "analysis_results": delivery, "studentized": True}
        out = execute_tool_call("visualize_doe", asked)
        assert out["title"] == "Studentized Residuals vs Run Order"
        assert out["data"]["metadata"]["rows_beyond_simultaneous"] == [9]
        assert out["data"]["metadata"]["run_labels_beyond_simultaneous"] == [8], "its position from 0, as run_labels"
        plain = execute_tool_call("visualize_doe", {**asked, "studentized": False})
        assert plain["title"] == "Residuals vs Run Order"
        predicted = execute_tool_call("visualize_doe", {**asked, "plot_type": "actual_vs_predicted"})
        assert predicted["title"].startswith("Actual by Predicted: RMSE 3.259")


# ---------------------------------------------------------------------------
# The error rates of the two limits, on pure noise
# ---------------------------------------------------------------------------


def _limits_of(runs: pd.DataFrame, confidence_level: float = 0.95) -> dict[str, Any]:
    """Return the metadata of the studentized plot of one fit of ``runs``: the limits do not depend on the response."""
    y = np.random.default_rng(0).normal(size=len(runs))
    found = analyze_experiment(
        runs.assign(y=y), response_column="y", model="y ~ A + B + C + A:B", analysis_type=["residual_diagnostics"]
    )
    plot = create_plot(
        "residuals_vs_order", analysis_results=found, studentized=True, confidence_level=confidence_level
    )
    return plot.to_spec().metadata


def _studentized_noise(X: np.ndarray, n_draws: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the internally and the externally studentized residuals of ``n_draws`` responses of pure noise.

    One row per draw. From the residual-maker matrix, and the identity that takes the one to the other.
    """
    n, p = X.shape
    hat = X @ np.linalg.inv(X.T @ X) @ X.T
    noise = np.random.default_rng(seed).normal(size=(n_draws, n))
    residuals = noise @ (np.eye(n) - hat)
    variance = (residuals**2).sum(axis=1, keepdims=True) / (n - p)
    internal = residuals / np.sqrt(variance * (1 - np.diag(hat)))
    external = internal * np.sqrt((n - p - 1) / (n - p - internal**2))
    return internal, external


class TestErrorRatesOnPureNoise:
    """Twelve runs, five coefficients: seven residual degrees of freedom, so t on six."""

    N_DRAWS = 40_000

    def test_the_identity_used_here_gives_the_residual_from_the_fit_of_the_other_runs(self) -> None:
        X = _model_matrix(_FACTORIAL)
        _, external = _studentized_noise(X, 3, seed=11)
        noise = np.random.default_rng(11).normal(size=(3, 12))
        for row, y in zip(external, noise, strict=True):
            assert row == pytest.approx(_refitted_without_each_run(X, y))

    @pytest.mark.parametrize("confidence_level", [0.95, 0.99])
    def test_each_run_is_beyond_the_individual_limit_at_the_level_stated(self, confidence_level: float) -> None:
        alpha = 1 - confidence_level
        limits = _limits_of(_FACTORIAL, confidence_level)
        _, external = _studentized_noise(_model_matrix(_FACTORIAL), self.N_DRAWS, seed=1578)
        fraction = (np.abs(external) > limits["individual_limit"]).mean(axis=0)
        standard_error = np.sqrt(alpha * (1 - alpha) / self.N_DRAWS)
        # Twelve runs, each within 3.5 standard errors: all twelve are with probability 0.994.
        assert np.abs(fraction - alpha).max() < 3.5 * standard_error, fraction

    @pytest.mark.parametrize("confidence_level", [0.95, 0.99])
    def test_some_run_is_beyond_the_simultaneous_limit_at_no_more_than_the_level_stated(
        self, confidence_level: float
    ) -> None:
        alpha = 1 - confidence_level
        limits = _limits_of(_FACTORIAL, confidence_level)
        _, external = _studentized_noise(_model_matrix(_FACTORIAL), self.N_DRAWS, seed=1578)
        fraction = (np.abs(external) > limits["simultaneous_limit"]).any(axis=1).mean()
        standard_error = np.sqrt(alpha * (1 - alpha) / self.N_DRAWS)
        assert fraction < alpha + 3 * standard_error
        # Bonferroni's limit gives away little: two runs beyond it at once is rare.
        assert fraction > 0.9 * alpha - 3 * standard_error

    def test_on_runs_of_unequal_leverage_the_simultaneous_limit_still_holds_its_rate(self) -> None:
        # The 25 delivery calls: leverages from 0.04 to 0.50. The user guide quotes the two fractions.
        X = np.column_stack([np.ones(25), _DELIVERY.cases, _DELIVERY.distance])
        _, external = _studentized_noise(X, self.N_DRAWS, seed=1578)
        sizes = np.abs(external)
        standard_error = np.sqrt(0.05 * 0.95 / self.N_DRAWS)
        assert np.abs((sizes > stats.t.isf(0.025, 21)).mean(axis=0) - 0.05).max() < 3.5 * standard_error
        assert (sizes > stats.t.isf(0.025, 21)).any(axis=1).mean() == pytest.approx(0.85, abs=0.01)
        assert (sizes > stats.t.isf(0.05 / 50, 21)).any(axis=1).mean() == pytest.approx(0.05, abs=3 * standard_error)

    def test_a_fixed_limit_of_three_holds_neither_rate(self) -> None:
        internal, external = _studentized_noise(_model_matrix(_FACTORIAL), self.N_DRAWS, seed=1578)
        beyond = np.abs(external) > 3
        # One run: 2 P(t on 6 > 3) = 0.024, not a level anyone chose. Some run of the twelve: far over 0.05.
        assert beyond.mean() == pytest.approx(2 * stats.t.sf(3, 6), abs=0.001)
        assert beyond.any(axis=1).mean() > 0.20
        # And the internally studentized residual cannot reach 3 here, whatever the data: its
        # square is at most the residual degrees of freedom, 7.
        assert np.abs(internal).max() <= np.sqrt(7)
        outlier = np.zeros(12)
        outlier[8] = 1e6
        X = _model_matrix(_FACTORIAL)
        residual = outlier - X @ np.linalg.lstsq(X, outlier, rcond=None)[0]
        leverage = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T)
        internal_of_the_outlier = residual[8] / np.sqrt(residual @ residual / 7 * (1 - leverage[8]))
        assert internal_of_the_outlier < 3

    @pytest.mark.slow
    def test_the_rates_hold_for_the_values_the_library_computes_and_the_runs_the_plot_names(self) -> None:
        # The whole route, 1,500 times: a response of noise, the library's diagnostics, the plot's lists of runs.
        X = _model_matrix(_FACTORIAL)
        rng = np.random.default_rng(1578)
        n_draws, n_individual, n_any = 1_500, 0, 0
        for _ in range(n_draws):
            fit = sm.OLS(pd.Series(rng.normal(size=12), name="y"), pd.DataFrame(X)).fit()
            found = {**_run_residual_diagnostics(fit), "model_summary": {"df_residual": fit.df_resid}}
            listed = create_plot("residuals_vs_order", analysis_results=found, studentized=True).to_spec().metadata
            n_individual += len(listed["rows_beyond_individual"])
            n_any += bool(listed["rows_beyond_simultaneous"])
        # Runs of one fit are not independent, so the pooled fraction is given a wide allowance.
        assert n_individual / (12 * n_draws) == pytest.approx(0.05, abs=0.008)
        assert n_any / n_draws < 0.05 + 3 * np.sqrt(0.05 * 0.95 / n_draws)
        assert n_any / n_draws > 0.03
