"""The prediction profiler: the fitted model along each factor through one point, with its confidence band (#1575)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import analyze_experiment, optimize_responses
from process_improve.experiments.optimization import _new_run_scatter
from process_improve.experiments.visualization.plots.registry import create_plot, get_available_plot_types
from process_improve.visualization.types import DOEPlotType


def _runs(labels: tuple[str, ...] = (), scale: float = 1.0) -> pd.DataFrame:
    """Return a three-level design in A and B, crossed with labels of C or a third numeric factor, and a response."""
    rng = np.random.default_rng(1)
    third = labels or (-1.0, 0.0, 1.0)
    df = pd.DataFrame(
        [(a, b, c) for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0) for c in third], columns=list("ABC")
    )
    c_effect = (df["C"] == third[1]) * 2.0 if labels else df["C"]
    df["y"] = 50 + 3 * df["A"] - 2 * df["B"] + c_effect - 4 * df["A"] ** 2 + 1.5 * df["A"] * df["B"]
    df["y"] += rng.normal(0, 0.5, len(df))
    df["A"] = 200 + scale * df["A"] if scale != 1.0 else df["A"]
    return df


def _reference(df: pd.DataFrame, point: dict) -> dict:
    """Return analyze_experiment's own prediction, with its confidence interval of the mean, at one point."""
    found = analyze_experiment(
        df, response_column="y", model="quadratic", analysis_type="prediction", new_points=pd.DataFrame([point])
    )
    return found["predictions"][0]


def _fit(df: pd.DataFrame, response: str = "y") -> dict:
    """Return analyze_experiment's coefficients of a quadratic model."""
    return analyze_experiment(df, response_column=response, model="quadratic", analysis_type="coefficients")


def _layer(panel, name: str):
    """Return a panel's layer by its name."""
    return next(layer for layer in panel.layers if layer.name == name)


def test_registered() -> None:
    assert "profiler" in get_available_plot_types()
    assert DOEPlotType.profiler.value == "profiler"


def test_prediction_and_band_at_the_point_match_the_analysis() -> None:
    df = _runs()
    spec = create_plot("profiler", analysis_results=_fit(df), hold_values={"A": 0.5, "B": -0.3}).to_spec()
    reference = _reference(df, {"A": 0.5, "B": -0.3, "C": 0.0})
    assert spec.metadata["point"] == {"A": 0.5, "B": -0.3, "C": 0.0}
    assert spec.metadata["predicted"]["y"] == pytest.approx(reference["predicted"])
    assert spec.metadata["interval"]["y"] == pytest.approx((reference["ci_low"], reference["ci_high"]))
    assert [panel.title for panel in spec.panels] == ["A", "B", "C"]
    assert spec.panels[0].y_title == f"y = {reference['predicted']:.4g}"


def test_each_trace_is_the_model_along_its_factor_with_the_others_at_the_point() -> None:
    df = _runs()
    spec = create_plot("profiler", analysis_results=_fit(df), hold_values={"A": 0.5, "B": -0.3}).to_spec()
    panel_b = spec.panels[1]
    first, low, high = (
        _layer(panel_b, name).data[0]
        for name in ("Prediction", "95% confidence interval", "95% confidence interval (upper)")
    )
    reference = _reference(df, {"A": 0.5, "B": first["x"], "C": 0.0})
    assert first["x"] == -1.0
    assert first["y"] == pytest.approx(reference["predicted"])
    assert (low["y"], high["y"]) == pytest.approx((reference["ci_low"], reference["ci_high"]))
    # The point is marked where every trace passes through its prediction.
    marked = _layer(panel_b, "The point").data
    assert marked == [{"x": -0.3, "y": pytest.approx(spec.metadata["predicted"]["y"])}]


def test_confidence_level_widens_the_band() -> None:
    fit = _fit(_runs())
    narrow = create_plot("profiler", analysis_results=fit, confidence_level=0.8).to_spec().metadata["interval"]["y"]
    wide = create_plot("profiler", analysis_results=fit, confidence_level=0.99).to_spec().metadata["interval"]["y"]
    assert wide[0] < narrow[0] < narrow[1] < wide[1]


def test_a_fit_without_its_covariance_has_no_band() -> None:
    fit = _fit(_runs())
    bare = {"coefficients": fit["coefficients"], "factor_names": fit["factor_names"]}
    spec = create_plot("profiler", analysis_results=bare).to_spec()
    assert [layer.name for layer in spec.panels[0].layers] == ["Prediction", "The point"]
    assert spec.metadata["interval"] == {"Response": None}
    assert spec.panels[0].y_title.startswith("Response = ")


def test_a_factor_in_its_own_units_has_its_axis_in_them() -> None:
    df = _runs(scale=5.0)
    spec = create_plot(
        "profiler", analysis_results=_fit(df), design_data=_runs().to_dict("records"), hold_values={"A": 0.5}
    ).to_spec()
    line = _layer(spec.panels[0], "Prediction").data
    # The fit coded A's 195 to 205 to -1 to +1, and the runs (coded) reach +-1: the axis is in A's own units.
    assert (line[0]["x"], line[-1]["x"]) == (195.0, 205.0)
    assert _layer(spec.panels[0], "The point").data[0]["x"] == 202.5
    reference = _reference(df, {"A": 202.5, "B": 0.0, "C": 0.0})
    assert spec.metadata["predicted"]["y"] == pytest.approx(reference["predicted"])


def test_a_region_gives_the_axis_its_units() -> None:
    from process_improve.experiments.factor import Factor
    from process_improve.experiments.region import DesignRegion

    region = DesignRegion(
        [Factor(name=name, low=low, high=high) for name, low, high in (("A", 100, 300), ("B", 0, 10))]
    )
    spec = create_plot("profiler", analysis_results=_fit(_runs()), region=region).to_spec()
    assert [row["x"] for row in _layer(spec.panels[1], "Prediction").data][::40] == [0.0, 10.0]


def test_factors_of_labels_are_a_point_at_each_level() -> None:
    df = _runs(labels=("x", "y", "w"))
    spec = create_plot(
        "profiler", analysis_results=_fit(df), design_data=df.to_dict("records"), hold_values={"C": "y"}
    ).to_spec()
    prediction = _layer(spec.panels[2], "Prediction")
    assert prediction.mark.value == "scatter"
    assert [row["x"] for row in prediction.data] == ["w", "x", "y"]
    for row in prediction.data:
        assert row["y"] == pytest.approx(_reference(df, {"A": 0.0, "B": 0.0, "C": row["x"]})["predicted"])
    assert _layer(spec.panels[2], "The point").data[0]["x"] == "y"


def test_two_labels_come_from_the_fits_coding() -> None:
    df = _runs(labels=("lo", "hi"))
    fit = _fit(df)
    assert set(fit["factor_coding"]["C"].values()) == {"lo", "hi"}
    spec = create_plot("profiler", analysis_results=fit).to_spec()  # no runs needed: the coding names both
    shown = _layer(spec.panels[2], "Prediction").data
    assert [row["x"] for row in shown] == [fit["factor_coding"]["C"]["low"], fit["factor_coding"]["C"]["high"]]
    for row in shown:
        assert row["y"] == pytest.approx(_reference(df, {"A": 0.0, "B": 0.0, "C": row["x"]})["predicted"])
    assert spec.metadata["point"]["C"] == fit["factor_coding"]["C"]["low"]  # a factor of labels: its first level


def test_the_analysis_names_the_levels_of_three_labels() -> None:
    """The runs named the level that no contrast does; the analysis now gives every level (EX8-02)."""
    df = _runs(labels=("x", "y", "w"))
    fit = _fit(df)
    assert fit["factor_levels"] == {"C": ["w", "x", "y"]}
    prediction = _layer(create_plot("profiler", analysis_results=fit).to_spec().panels[2], "Prediction")
    assert [row["x"] for row in prediction.data] == ["w", "x", "y"]
    del fit["factor_levels"]  # a result without them, and no runs to name the levels: its contrasts mean nothing
    with pytest.raises(ValueError, match=r"Cannot evaluate the model term\(s\) \['C\[S\.w\]"):
        create_plot("profiler", analysis_results=fit).to_spec()


def test_a_label_not_among_the_levels_is_refused() -> None:
    df = _runs(labels=("x", "y", "w"))
    plot = create_plot("profiler", analysis_results=_fit(df), design_data=df.to_dict("records"), hold_values={"C": "q"})
    with pytest.raises(ValueError, match="hold it at one of"):
        plot.to_spec()


def test_an_optimizers_result_gives_a_row_per_response_and_one_of_desirability() -> None:
    df = _runs()
    df["z"] = 10 - df["A"] + df["C"] ** 2 + np.random.default_rng(2).normal(0, 0.3, len(df))
    fits = [_fit(df.drop(columns="z")), _fit(df.drop(columns="y"), "z")]
    goals = [
        {"response": "y", "goal": "maximize", "low": 40, "high": 55},
        {"response": "z", "goal": "minimize", "low": 8, "high": 12},
    ]
    found = optimize_responses(fits, goals=goals, method="desirability")
    best = found["desirability"]
    spec = create_plot("profiler", analysis_results=found).to_spec()
    assert len(spec.panels) == 9
    assert [panel.y_title.split(" = ")[0] for panel in spec.panels if panel.y_title] == ["y", "z", "Desirability"]
    assert spec.metadata["point"] == best["optimal_coded"]
    assert spec.metadata["predicted"] == pytest.approx(best["predicted_responses"])
    desirability = spec.panels[6].y_title.split(" = ")[1]
    assert float(desirability) == pytest.approx(best["composite_desirability"], abs=1e-4)
    # The optimizer carries each model's covariance, so each response has the band its own fit gives.
    alone = create_plot("profiler", analysis_results=fits[0], hold_values=best["optimal_coded"]).to_spec()
    assert spec.metadata["interval"]["y"] == pytest.approx(alone.metadata["interval"]["y"])
    # A response's panels share its axis, and no other row's.
    assert {panel.backend_hints["share_y"] for panel in spec.panels[3:6]} == {"row 1"}
    figure = create_plot("profiler", analysis_results=found).to_plotly()
    layout = figure["layout"]
    assert layout["yaxis2"]["matches"] == "y"
    assert layout["yaxis5"]["matches"] == "y4"
    assert "matches" not in layout["yaxis4"]


def test_echarts_shares_each_rows_axis() -> None:
    df = _runs()
    df["z"] = 1000 + df["A"]
    fits = [_fit(df.drop(columns="z")), _fit(df.drop(columns="y"), "z")]
    found = optimize_responses(
        fits,
        goals=[
            {"response": "y", "goal": "maximize", "low": 40, "high": 55},
            {"response": "z", "goal": "maximize", "low": 999, "high": 1001},
        ],
        method="desirability",
    )
    option = create_plot("profiler", analysis_results=found).to_echarts()
    axes = option["yAxis"]
    assert axes[0]["min"] == axes[1]["min"] == axes[2]["min"]
    assert axes[3]["min"] == axes[4]["min"] > axes[0]["max"]


def test_no_coefficients_or_no_factors() -> None:
    assert create_plot("profiler").to_spec().title == "Prediction Profiler - no coefficients"
    only = {"coefficients": [{"term": "Intercept", "coefficient": 1.0}]}
    assert create_plot("profiler", analysis_results=only).to_spec().title == "Prediction Profiler - no factors"


def test_mean_scatter_leaves_out_the_new_runs_own_error() -> None:
    model = {"unscaled_covariance": [[0.25]], "model_summary": {"mse_residual": 4.0, "df_residual": 5}}
    matrix = np.array([[1.0]])
    assert _new_run_scatter(model, matrix)[0] == pytest.approx([np.sqrt(4.0 * 1.25)])
    assert _new_run_scatter(model, matrix, new_run=False)[0] == pytest.approx([1.0])


def test_fits_it_cannot_sweep_in_coded_units_are_refused() -> None:
    actual = analyze_experiment(
        _runs(scale=5.0), response_column="y", model="quadratic", analysis_type="coefficients", coding="actual"
    )
    with pytest.raises(ValueError, match="actual units"):
        create_plot("profiler", analysis_results=actual).to_spec()
    blends = pd.DataFrame([(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)] * 2)
    blends = blends.set_axis(["x1", "x2", "x3"], axis=1).assign(y=lambda d: 10 * d.x1 + 20 * d.x2 + 15 * d.x3)
    blends["y"] += np.random.default_rng(0).normal(0, 0.3, len(blends))
    mixture = analyze_experiment(blends, response_column="y", model="scheffe_quadratic", analysis_type="coefficients")
    with pytest.raises(ValueError, match="cox_trace"):
        create_plot("profiler", analysis_results=mixture).to_spec()


def test_hold_values_must_suit_the_factor() -> None:
    fit = _fit(_runs())
    for held, match in (({"A": float("nan")}, "finite"), ({"A": "x"}, "a number, in coded units")):
        with pytest.raises(ValueError, match=match):
            create_plot("profiler", analysis_results=fit, hold_values=held).to_spec()


def test_a_subset_of_factors_is_profiled_through_the_whole_point() -> None:
    df = _runs()
    spec = create_plot(
        "profiler", analysis_results=_fit(df), factors_to_plot=["B"], hold_values={"A": 0.5, "C": -1.0}
    ).to_spec()
    assert [panel.title for panel in spec.panels] == ["B"]
    reference = _reference(df, {"A": 0.5, "B": 0.0, "C": -1.0})
    assert spec.metadata["predicted"]["y"] == pytest.approx(reference["predicted"])


def test_a_blocked_fit_is_profiled_at_the_average_block() -> None:
    df = _runs().assign(Block=[1, 2, 3] * 9)
    df["y"] += df["Block"]
    fit = analyze_experiment(df, response_column="y", model="interactions", analysis_type="coefficients")
    spec = create_plot("profiler", analysis_results=fit).to_spec()
    blocks = analyze_experiment(
        df,
        response_column="y",
        model="interactions",
        analysis_type="prediction",
        new_points=pd.DataFrame({"A": 0.0, "B": 0.0, "C": 0.0, "Block": [1, 2, 3]}),
    )["predictions"]
    assert spec.metadata["predicted"]["y"] == pytest.approx(np.mean([p["predicted"] for p in blocks]))


def test_treatment_contrasts_of_an_explicit_formula() -> None:
    df = _runs(labels=("x", "y", "w"))
    formula = "y ~ A + B + C + A:B"
    fit = analyze_experiment(df, response_column="y", model=formula, analysis_type="coefficients")
    spec = create_plot("profiler", analysis_results=fit, design_data=df.to_dict("records")).to_spec()
    assert spec.metadata["point"]["C"] == "w"  # the reference level, which treatment contrasts leave out, is first
    levels = _layer(spec.panels[2], "Prediction").data
    found = analyze_experiment(
        df,
        response_column="y",
        model=formula,
        analysis_type="prediction",
        new_points=pd.DataFrame({"A": 0.0, "B": 0.0, "C": [row["x"] for row in levels]}),
    )["predictions"]
    assert [row["y"] for row in levels] == pytest.approx([p["predicted"] for p in found])


def test_an_optimizers_factor_of_two_labels_and_its_importance() -> None:
    df = _runs(labels=("lo", "hi"), scale=5.0)
    df["z"] = 10 - df["B"] + np.random.default_rng(2).normal(0, 0.3, len(df))
    fits = [_fit(df.drop(columns="z")), _fit(df.drop(columns="y"), "z")]
    goals = [
        {"response": "y", "goal": "maximize", "low": 40, "high": 55},
        {"response": "z", "goal": "maximize", "low": 8, "high": 12},
    ]
    found = optimize_responses(fits, goals=goals, method="desirability", response_importance=[1.0, 3.0])
    best = found["desirability"]
    spec = create_plot("profiler", analysis_results=found).to_spec()
    coding = fits[0]["factor_coding"]["C"]
    assert spec.metadata["point"]["C"] == coding["low" if best["optimal_coded"]["C"] < 0 else "high"]
    assert [row["x"] for row in _layer(spec.panels[0], "Prediction").data][::40] == [195.0, 205.0]
    desirability = spec.panels[6].y_title.split(" = ")[1]
    assert float(desirability) == pytest.approx(best["composite_desirability"], abs=1e-4)


def test_an_optimizers_bound_is_a_label_to_rounding() -> None:
    """One platform gave the low label's -1 as -0.9999999999999974. A setting between the two labels is refused."""
    df = _runs(labels=("lo", "hi"), scale=5.0)
    df["z"] = 10 - df["B"] + np.random.default_rng(2).normal(0, 0.3, len(df))
    fits = [_fit(df.drop(columns="z")), _fit(df.drop(columns="y"), "z")]
    goals = [
        {"response": "y", "goal": "maximize", "low": 40, "high": 55},
        {"response": "z", "goal": "maximize", "low": 8, "high": 12},
    ]
    found = optimize_responses(fits, goals=goals, method="desirability")
    coding = fits[0]["factor_coding"]["C"]
    for coded, label in ((-0.9999999999999974, coding["low"]), (1.0000000000000002, coding["high"])):
        found["desirability"]["optimal_coded"]["C"] = coded
        assert create_plot("profiler", analysis_results=found).to_spec().metadata["point"]["C"] == label
    found["desirability"]["optimal_coded"]["C"] = -0.99
    with pytest.raises(ValueError, match=r"'C' is held at -0\.99; hold it at one of \['hi', 'lo'\]"):
        create_plot("profiler", analysis_results=found).to_spec()


def test_the_upper_limit_has_no_legend_entry_of_its_own() -> None:
    spec = create_plot("profiler", analysis_results=_fit(_runs())).to_spec()
    shown = [layer.name for layer in spec.panels[0].layers if layer.style["show_legend"]]
    assert shown == ["Prediction", "95% confidence interval", "The point"]


def test_echarts_draws_a_labels_limits_as_ticks() -> None:
    df = _runs(labels=("x", "y", "w"))
    option = create_plot("profiler", analysis_results=_fit(df), design_data=df.to_dict("records")).to_echarts()
    limits = [s for s in option["series"] if s["name"] == "95% confidence interval" and s["type"] == "scatter"]
    limit = limits[0]  # C's: A's and B's are lines
    assert (limit["symbol"], limit["symbolSize"]) == ("rect", [14, 2])


def test_a_transformed_fit_names_its_scale() -> None:
    df = _runs().assign(y=lambda d: np.exp(d["y"] / 20))
    fit = analyze_experiment(df, response_column="y", model="quadratic", analysis_type="coefficients", transform="log")
    spec = create_plot("profiler", analysis_results=fit).to_spec()
    assert spec.panels[0].y_title.startswith("log(y) = ")


def test_the_tool_holds_a_factor_of_labels_at_a_label() -> None:
    from process_improve.experiments._tools.visualize_doe import VisualizeDoeInput

    assert VisualizeDoeInput(plot_type="profiler", hold_values={"C": "hi"}).hold_values == {"C": "hi"}
