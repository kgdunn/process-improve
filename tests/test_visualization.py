"""Tests for Tool 6: visualize_doe and all DOE plot types.

Covers ChartSpec IR construction, Plotly adapter output, ECharts adapter
output, JSON round-trip serialisability, and the public ``visualize_doe``
entry point.
"""

from __future__ import annotations

import json
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import DesignRegion, Factor, generate_design, steepest_path
from process_improve.experiments._desirability import (
    composite_desirability,
    desirability_maximize,
    desirability_minimize,
    desirability_target,
    individual_desirability,
)
from process_improve.experiments.analysis import analyze_experiment
from process_improve.experiments.visualization import main_effects_plot, visualize_doe
from process_improve.experiments.visualization.plots.registry import (
    create_plot,
    get_available_plot_types,
)
from process_improve.experiments.visualization.plots.surfaces import _clip_line
from process_improve.visualization.adapters import EChartsAdapter, PlotlyAdapter
from process_improve.visualization.colors import (
    CANNOT_RUN_FILL,
    COLOR_MAPS,
    DEFAULT_COLOR_MAP,
    DESIRABILITY_COLORSCALE,
    ECHARTS_VISUAL_MAP_COLORS,
    SURFACE_COLORSCALE,
    colorscale,
)
from process_improve.visualization.spec import ChartSpec, Encoding, LayerSpec, PanelSpec
from process_improve.visualization.types import DOEPlotType, MarkType

#: The name of the running line on the chart of effects, which says what it is a percentage of.
_CUMULATIVE = "Cumulative % of the sum of |effects|"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def two_factor_effects() -> dict[str, float]:
    """Effects dict for a 2^2 design."""
    return {"A": 5.25, "B": -3.50, "A:B": 1.75}


def _pareto_bars(spec: ChartSpec) -> list[dict[str, Any]]:
    """Return the bars of a Pareto chart in the order drawn, each with its error: both signs' layers together."""
    layers = [layer for layer in spec.panels[0].layers if layer.mark == MarkType.bar]
    bars = []
    for position in range(len(layers[0].data)):
        for layer in layers:
            size = layer.data[position][layer.y.field]
            if size is not None:
                errors = layer.style.get("error_y")
                error = errors[position] if errors else None
                bars.append({"name": layer.data[position]["name"], "size": size, "error": error, "sign": layer.name})
    return bars


@pytest.fixture
def three_factor_effects() -> dict[str, float]:
    """Effects dict for a 2^3 design."""
    return {"A": 8.0, "B": -4.0, "C": 2.0, "A:B": 1.5, "A:C": -0.5, "B:C": 0.3, "A:B:C": 0.1}


@pytest.fixture
def lenth_data() -> dict[str, Any]:
    """Lenth method results."""
    return {
        "ME": 3.0,
        "SME": 5.0,
        "PSE": 1.2,
        "effects": [
            {"term": "A", "effect": 8.0, "active_ME": True, "active_SME": True},
            {"term": "B", "effect": -4.0, "active_ME": True, "active_SME": False},
            {"term": "C", "effect": 2.0, "active_ME": False, "active_SME": False},
            {"term": "A:B", "effect": 1.5, "active_ME": False, "active_SME": False},
        ],
    }


@pytest.fixture
def coefficients_2f() -> list[dict[str, Any]]:
    """Coefficients for a 2-factor model."""
    return [
        {"term": "Intercept", "coefficient": 40.0},
        {"term": "A", "coefficient": 5.25},
        {"term": "B", "coefficient": -3.50},
        {"term": "A:B", "coefficient": 1.75},
    ]


@pytest.fixture
def coefficients_3f() -> list[dict[str, Any]]:
    """Coefficients for a 3-factor model."""
    return [
        {"term": "Intercept", "coefficient": 40.0},
        {"term": "A", "coefficient": 5.25},
        {"term": "B", "coefficient": -3.50},
        {"term": "C", "coefficient": 2.00},
        {"term": "A:B", "coefficient": 1.75},
        {"term": "A:C", "coefficient": -0.50},
        {"term": "B:C", "coefficient": 0.30},
    ]


@pytest.fixture
def quadratic_coefficients() -> list[dict[str, Any]]:
    """Coefficients for a quadratic RSM model."""
    return [
        {"term": "Intercept", "coefficient": 80.0},
        {"term": "A", "coefficient": 5.0},
        {"term": "B", "coefficient": -3.0},
        {"term": "I(A ** 2)", "coefficient": -4.0},
        {"term": "I(B ** 2)", "coefficient": -2.5},
        {"term": "A:B", "coefficient": 1.5},
    ]


@pytest.fixture
def design_data_2f() -> list[dict[str, Any]]:
    """Design data for a 2^2 replicated design."""
    return [
        {"A": -1, "B": -1, "y": 28},
        {"A": 1, "B": -1, "y": 36},
        {"A": -1, "B": 1, "y": 18},
        {"A": 1, "B": 1, "y": 31},
        {"A": -1, "B": -1, "y": 25},
        {"A": 1, "B": -1, "y": 32},
        {"A": -1, "B": 1, "y": 19},
        {"A": 1, "B": 1, "y": 30},
    ]


@pytest.fixture
def design_data_3f() -> list[dict[str, Any]]:
    """Design data for a 2^3 design."""
    return [
        {"A": -1, "B": -1, "C": -1, "y": 22},
        {"A": 1, "B": -1, "C": -1, "y": 32},
        {"A": -1, "B": 1, "C": -1, "y": 15},
        {"A": 1, "B": 1, "C": -1, "y": 29},
        {"A": -1, "B": -1, "C": 1, "y": 24},
        {"A": 1, "B": -1, "C": 1, "y": 35},
        {"A": -1, "B": 1, "C": 1, "y": 17},
        {"A": 1, "B": 1, "C": 1, "y": 31},
    ]


@pytest.fixture
def residual_diagnostics() -> dict[str, Any]:
    """Residual diagnostics from a model fit."""
    fitted = [28.5, 34.0, 18.5, 30.5, 28.5, 34.0, 18.5, 30.5]
    residuals = [-0.5, 2.0, -0.5, 0.5, -3.5, -2.0, 0.5, -0.5]
    return {"fitted_values": fitted, "residuals": residuals}


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_all_plot_types_registered(self) -> None:
        """Every DOEPlotType enum member should be available."""
        available = get_available_plot_types()
        for pt in DOEPlotType:
            assert pt.value in available, f"{pt.value} not registered"

    def test_create_plot_returns_base_plot(self, two_factor_effects: dict) -> None:
        plot = create_plot(
            "pareto",
            analysis_results={"effects": two_factor_effects},
        )
        assert hasattr(plot, "to_spec")

    def test_create_plot_unknown_type(self) -> None:
        with pytest.raises(ValueError, match="Unknown plot_type"):
            create_plot("nonexistent_plot_type")

    def test_factor_name_extraction_against_design_data(self) -> None:
        """SEC-33 (#282) sub-item 6: ``BasePlot._get_factor_names`` cross-
        references formula tokens against the supplied ``design_data``
        instead of relying on a static reserved-word blocklist.

        The previous blocklist ``{"I", "np", "power"}`` missed common
        statsmodels transforms (Q, center, standardize, ...). Whenever
        ``design_data`` is present, the correct test is "does this token
        actually correspond to a column in the design?" -- which is what
        the test below pins.
        """
        # ``np.power(A, 2) + center(B)`` -- statsmodels' newer transform
        # spellings. ``np``, ``power``, and ``center`` are *not* columns;
        # the cross-reference filter must drop them and keep only A, B.
        plot = create_plot(
            "pareto",  # any concrete plot type works; we exercise the base helper.
            analysis_results={
                "effects": {"A": 1.0, "B": -2.0},
                "model_summary": {
                    "formula": "y ~ np.power(A, 2) + center(B) + A:B",
                },
            },
            design_data=[{"A": -1, "B": -1, "y": 0.0}],
        )
        names = plot._get_factor_names()
        assert "A" in names
        assert "B" in names
        # Transforms that aren't columns must be filtered out.
        for noise in ("np", "power", "center", "y"):
            assert noise not in names


# ---------------------------------------------------------------------------
# Significance plots
# ---------------------------------------------------------------------------


class TestParetoPlot:
    def test_spec_structure(self, two_factor_effects: dict) -> None:
        plot = create_plot("pareto", analysis_results={"effects": two_factor_effects})
        spec = plot.to_spec()
        assert isinstance(spec, ChartSpec)
        assert spec.plot_type == "pareto"
        assert len(spec.panels) == 1
        # The bars of each sign, which the legend names, and the cumulative line.
        assert [layer.name for layer in spec.panels[0].layers] == [
            "Positive effect",
            "Negative effect",
            _CUMULATIVE,
        ]
        assert [(bar["name"], bar["size"], bar["sign"]) for bar in _pareto_bars(spec)] == [
            ("A", 5.25, "Positive effect"),
            ("B", 3.50, "Negative effect"),
            ("A·B", 1.75, "Positive effect"),
        ]

    def test_with_lenth_thresholds(self, two_factor_effects: dict, lenth_data: dict) -> None:
        plot = create_plot(
            "pareto",
            analysis_results={"effects": two_factor_effects, "lenth_method": lenth_data},
        )
        spec = plot.to_spec()
        # Should have threshold annotations
        assert len(spec.panels[0].annotations) >= 1

    def test_plotly_output(self, two_factor_effects: dict) -> None:
        plot = create_plot("pareto", analysis_results={"effects": two_factor_effects})
        fig_dict = plot.to_plotly()
        assert "data" in fig_dict
        assert "layout" in fig_dict

    def test_echarts_output(self, two_factor_effects: dict) -> None:
        plot = create_plot("pareto", analysis_results={"effects": two_factor_effects})
        config = plot.to_echarts()
        assert "series" in config

    def test_json_serialisable(self, two_factor_effects: dict) -> None:
        result = visualize_doe(plot_type="pareto", analysis_results={"effects": two_factor_effects})
        json_str = json.dumps(result)
        assert json_str  # Should not raise

    def test_empty_effects(self) -> None:
        plot = create_plot("pareto", analysis_results={"effects": {}})
        spec = plot.to_spec()
        assert "no effects" in spec.title.lower() or spec.plot_type == "pareto"

    def test_no_error_bars_without_uncertainty(self, two_factor_effects: dict) -> None:
        """Bar layer should not carry error_y when no uncertainty info supplied."""
        plot = create_plot("pareto", analysis_results={"effects": two_factor_effects})
        spec = plot.to_spec()
        assert [bar["error"] for bar in _pareto_bars(spec)] == [None, None, None]

    def test_error_bars_from_effect_std_errors(self, two_factor_effects: dict) -> None:
        """``effect_std_errors`` should drive per-bar error bars sorted with the bars."""
        std_errors = {"A": 0.5, "B": 0.4, "A:B": 0.3}
        plot = create_plot(
            "pareto",
            analysis_results={
                "effects": two_factor_effects,
                "effect_std_errors": std_errors,
            },
            rank_by="effect",
        )
        bars = _pareto_bars(plot.to_spec())
        assert [bar["name"] for bar in bars] == ["A", "B", "A·B"]
        assert [bar["error"] for bar in bars] == pytest.approx([0.5, 0.4, 0.3])

    def test_error_bars_fall_back_to_lenth_pse(
        self,
        three_factor_effects: dict,
        lenth_data: dict,
    ) -> None:
        """Without explicit std errors, Lenth's PSE should populate uniform error bars."""
        plot = create_plot(
            "pareto",
            analysis_results={"effects": three_factor_effects, "lenth_method": lenth_data},
        )
        errors = [bar["error"] for bar in _pareto_bars(plot.to_spec())]
        assert len(errors) == len(three_factor_effects)
        assert all(e == pytest.approx(lenth_data["PSE"]) for e in errors)

    def test_plotly_renders_error_bars(self, two_factor_effects: dict) -> None:
        """Plotly bar trace should expose ``error_y`` when uncertainty is present."""
        plot = create_plot(
            "pareto",
            analysis_results={
                "effects": two_factor_effects,
                "effect_std_errors": {"A": 0.5, "B": 0.4, "A:B": 0.3},
            },
            rank_by="effect",
        )
        fig_dict = plot.to_plotly()
        bar_traces = [t for t in fig_dict["data"] if t.get("type") == "bar"]
        # A trace for each sign, with an error where it has a bar: A and A:B are positive, B is negative.
        assert [trace["name"] for trace in bar_traces] == ["Positive effect", "Negative effect"]
        assert all(trace["error_y"]["visible"] is True for trace in bar_traces)
        assert [list(trace["error_y"]["array"]) for trace in bar_traces] == [[0.5, 0.0, 0.3], [0.0, 0.4, 0.0]]
        assert [list(trace["y"]) for trace in bar_traces] == [[5.25, None, 1.75], [None, 3.5, None]]
        assert fig_dict["layout"]["barmode"] == "overlay"

    def test_echarts_renders_error_bars_alongside_thresholds(
        self,
        two_factor_effects: dict,
        lenth_data: dict,
    ) -> None:
        """ECharts bar series should carry markLine pairs for error bars,
        and Lenth threshold annotations must coexist with them.
        """
        plot = create_plot(
            "pareto",
            analysis_results={
                "effects": two_factor_effects,
                "effect_std_errors": {"A": 0.5, "B": 0.4, "A:B": 0.3},
                "lenth_method": lenth_data,
            },
        )
        config = plot.to_echarts()
        bar_series = [s for s in config["series"] if s["type"] == "bar"]
        mark_data = [d for s in bar_series for d in s["markLine"]["data"]]
        # Three error-bar pairs (each is [start, end]) over the two signs' series + ME + SME annotations
        pair_entries = [d for d in mark_data if isinstance(d, list)]
        threshold_entries = [d for d in mark_data if isinstance(d, dict)]
        assert len(pair_entries) == 3
        assert len(threshold_entries) >= 1


class TestHalfNormalPlot:
    def test_spec_structure(self, three_factor_effects: dict) -> None:
        plot = create_plot("half_normal", analysis_results={"effects": three_factor_effects})
        spec = plot.to_spec()
        assert spec.plot_type == "half_normal"
        assert len(spec.panels) == 1

    def test_with_lenth(self, three_factor_effects: dict, lenth_data: dict) -> None:
        plot = create_plot(
            "half_normal",
            analysis_results={"effects": three_factor_effects, "lenth_method": lenth_data},
        )
        spec = plot.to_spec()
        # Should have scatter + reference + label layers
        assert len(spec.panels[0].layers) >= 2

    def test_the_reference_line_is_the_noise_s_and_misses_a_large_effect(self) -> None:
        """An 8-run design with one large effect (#1595): the line leaves the origin with the PSE as its slope.

        Joined through the first and last inactive points it ran through, or toward, the largest
        effect in a small design. Inactive effects are normal draws with the effects' standard
        error, so their sizes lie along the line of that slope through the origin.
        """
        runs = pd.DataFrame(
            [(a, b, c) for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)], columns=list("ABC")
        )
        runs["y"] = 20 + 6 * runs["A"] + np.random.default_rng(2).normal(0, 1, 8)
        fit = analyze_experiment(runs, response_column="y", model="A*B*C", analysis_type=["effects", "lenth_method"])
        plot = create_plot("half_normal", analysis_results=fit)
        points, line, labels = plot.to_spec().panels[0].layers
        start, end = line.data
        assert start == {"quantile": 0.0, "abs_effect": 0.0}
        assert end["abs_effect"] / end["quantile"] == pytest.approx(fit["lenth_method"]["PSE"])
        largest = points.data[-1]
        assert largest["name"] == "A"
        assert largest["abs_effect"] > 5 * fit["lenth_method"]["PSE"] * largest["quantile"]  # far above the line
        # the label names its marker from beside it, and is no entry of the legend
        assert [row["text"].strip() for row in labels.data] == ["A"]
        named = next(trace for trace in plot.to_plotly()["data"] if trace["mode"] == "text")
        assert named["textposition"] == "middle left"
        assert named["showlegend"] is False


class TestDanielPlot:
    def test_spec_structure(self, three_factor_effects: dict) -> None:
        plot = create_plot("daniel", analysis_results={"effects": three_factor_effects})
        spec = plot.to_spec()
        assert spec.plot_type == "daniel"
        assert len(spec.panels) == 1

    def test_the_reference_line_passes_through_the_origin_with_the_pse_as_slope(self, lenth_data: dict) -> None:
        """A least-squares line through every point is pulled toward the active effects it should set apart."""
        effects = {entry["term"]: entry["effect"] for entry in lenth_data["effects"]}
        plot = create_plot("daniel", analysis_results={"effects": effects, "lenth_method": lenth_data})
        _, line, labels = plot.to_spec().panels[0].layers
        low, high = line.data
        assert (low["quantile"], low["effect"]) == pytest.approx((-high["quantile"], -high["effect"]))
        assert high["effect"] / high["quantile"] == pytest.approx(lenth_data["PSE"])
        # each active effect is named from the side toward the middle of the plot
        positions = dict(zip([row["text"].strip() for row in labels.data], labels.style["position"], strict=True))
        assert positions == {"A": "middle left", "B": "middle right"}


class TestReferenceDistributionPlot:
    """Box, Hunter and Hunter's blood-coagulation diets (Section 6.4) under the t of scale 0.97 (#800 E3)."""

    @staticmethod
    def _diets() -> dict[str, Any]:
        from process_improve.experiments import Comparisons, least_squares_means, reference_catalogue

        entry = next(e for e in reference_catalogue.reference_experiments() if e["name"] == "bhh-blood-coagulation")
        blood = pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"])
        return least_squares_means(blood, "y ~ diet", "diet", Comparisons(reference_rule="average_replication"))

    def test_the_averages_sit_under_the_scaled_t(self) -> None:
        from scipy import stats

        found = self._diets()
        result = visualize_doe(plot_type="reference_distribution", analysis_results=found, response_column="y")
        curve, dots, labels = result["data"]["panels"][0]["layers"]
        assert [(d["mean"], d["height"], d["text"]) for d in dots["data"]] == [
            (pytest.approx(m), 0.0, level) for level, m in zip("ABCD", (61, 66, 68, 61), strict=True)
        ]
        assert labels["data"] == dots["data"]
        x = np.array([p["mean"] for p in curve["data"]])
        height = np.array([p["height"] for p in curve["data"]])
        scale = found["reference_scale"]
        assert x[height.argmax()] == pytest.approx(64.0)  # centered at the mean of the four averages
        assert height.max() == pytest.approx(stats.t.pdf(0, 20) / scale)  # 24 animals less 4 diets
        assert x.min() < 61, "the curve spans every average"
        assert x.max() > 68
        assert len(result["plotly"]["data"]) == len(result["echarts"]["series"]) == 3

    @pytest.mark.parametrize(
        "found", [{}, {"means": [{"level": "A", "mean": 1.0}], "reference_scale": float("nan"), "df": 3.0}]
    )
    def test_without_means_or_a_scale_the_plot_says_so(self, found: dict) -> None:
        spec = create_plot("reference_distribution", analysis_results=found).to_spec()
        assert spec.title == "Reference Distribution - no least-squares means"


# ---------------------------------------------------------------------------
# Effect plots
# ---------------------------------------------------------------------------


class TestMainEffectsPlot:
    def test_spec_structure(self, design_data_2f: list) -> None:
        plot = create_plot("main_effects", design_data=design_data_2f, response_column="y")
        spec = plot.to_spec()
        assert spec.plot_type == "main_effects"
        # One panel per factor, each with its runs behind the line through its averages
        assert [panel.title for panel in spec.panels] == ["A", "B"]
        assert [layer.name for layer in spec.panels[0].layers] == ["Runs", "A"]

    def test_no_data(self) -> None:
        plot = create_plot("main_effects")
        spec = plot.to_spec()
        assert "no data" in spec.title.lower()


class TestMainEffectsPlotConvenience:
    """Tests for the standalone ``main_effects_plot`` convenience function."""

    def test_from_dataframe(self, design_data_2f: list) -> None:
        import pandas as pd
        import plotly.graph_objects as go

        df = pd.DataFrame(design_data_2f)
        fig = main_effects_plot(df, response_column="y")
        assert isinstance(fig, go.Figure)
        # One trace per factor (A and B)
        assert len(fig.data) >= 2

    def test_from_model(self) -> None:
        import plotly.graph_objects as go

        from process_improve.experiments import c, gather, lm

        A = c(-1, +1, -1, +1)
        B = c(-1, -1, +1, +1)
        y = c(52, 74, 62, 80, name="y")
        expt = gather(A=A, B=B, y=y, title="ME convenience test")
        model = lm("y ~ A + B", expt)

        fig = main_effects_plot(model)
        assert isinstance(fig, go.Figure)
        # A and B factors → 2 line traces
        assert len(fig.data) >= 2

    def test_factors_subset(self, design_data_3f: list) -> None:
        import pandas as pd

        df = pd.DataFrame(design_data_3f)
        fig = main_effects_plot(df, response_column="y", factors_to_plot=["A", "C"])
        # Two factors plotted → at least two line traces
        assert len(fig.data) >= 2

    def test_from_model_with_explicit_factors(self) -> None:
        """Passing factors_to_plot with a Model should override the level-1 list."""
        import plotly.graph_objects as go

        from process_improve.experiments import c, gather, lm

        A = c(-1, +1, -1, +1, -1, +1, -1, +1)
        B = c(-1, -1, +1, +1, -1, -1, +1, +1)
        C = c(-1, -1, -1, -1, +1, +1, +1, +1)
        y = c(22, 32, 15, 29, 24, 35, 17, 31, name="y")
        expt = gather(A=A, B=B, C=C, y=y, title="ME factor subset")
        model = lm("y ~ A + B + C", expt)

        fig = main_effects_plot(model, factors_to_plot=["A"])
        assert isinstance(fig, go.Figure)

    def test_dataframe_missing_response_column(self, design_data_2f: list) -> None:
        import pandas as pd

        df = pd.DataFrame(design_data_2f)
        with pytest.raises(ValueError, match="response_column"):
            main_effects_plot(df)

    def test_response_column_not_in_data(self, design_data_2f: list) -> None:
        import pandas as pd

        df = pd.DataFrame(design_data_2f)
        with pytest.raises(ValueError, match="not found in data columns"):
            main_effects_plot(df, response_column="missing")

    def test_invalid_input_type(self) -> None:
        with pytest.raises(TypeError, match="Model or a pandas DataFrame"):
            main_effects_plot([1, 2, 3])  # type: ignore[arg-type]


class TestInteractionPlot:
    def test_spec_structure(self, design_data_2f: list) -> None:
        plot = create_plot(
            "interaction",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "interaction"

    def test_need_two_factors(self, design_data_2f: list) -> None:
        plot = create_plot(
            "interaction",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A"],
        )
        spec = plot.to_spec()
        assert "need at least 2" in spec.title.lower()


class TestPerturbationPlot:
    def test_spec_structure(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "perturbation",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "perturbation"
        # One line per factor
        assert len(spec.panels[0].layers) >= 2


# ---------------------------------------------------------------------------
# Diagnostic plots
# ---------------------------------------------------------------------------


class TestResidualsVsFittedPlot:
    def test_spec_structure(self, residual_diagnostics: dict) -> None:
        plot = create_plot(
            "residuals_vs_fitted",
            analysis_results={"residual_diagnostics": residual_diagnostics},
        )
        spec = plot.to_spec()
        assert spec.plot_type == "residuals_vs_fitted"
        assert len(spec.panels[0].layers) == 1
        # Should have zero reference line annotation
        assert len(spec.panels[0].annotations) >= 1
        assert spec.panels[0].x_title == "Fitted Values"

    def test_x_axis_names_the_response(self, residual_diagnostics: dict) -> None:
        plot = create_plot(
            "residuals_vs_fitted",
            analysis_results={"residual_diagnostics": residual_diagnostics},
            response_column="Conversion",
        )
        panel = plot.to_spec().panels[0]
        assert panel.x_title == "Fitted Conversion"
        assert panel.layers[0].x.title == "Fitted Conversion"


class TestNormalProbabilityPlot:
    def test_spec_structure(self, residual_diagnostics: dict) -> None:
        plot = create_plot(
            "normal_probability",
            analysis_results={"residual_diagnostics": residual_diagnostics},
        )
        spec = plot.to_spec()
        assert spec.plot_type == "normal_probability"
        # Scatter + reference line
        assert len(spec.panels[0].layers) == 2


class TestResidualsVsOrderPlot:
    def test_spec_structure(self, residual_diagnostics: dict) -> None:
        plot = create_plot(
            "residuals_vs_order",
            analysis_results={"residual_diagnostics": residual_diagnostics},
        )
        spec = plot.to_spec()
        assert spec.plot_type == "residuals_vs_order"

    def test_residuals_are_drawn_in_the_designs_run_order(
        self, residual_diagnostics: dict, design_data_2f: list
    ) -> None:
        # #1094: rows in standard order were drawn in that order, which hides a drift over time.
        run_order = [3, 8, 1, 6, 2, 7, 4, 5]
        design = [{**row, "RunOrder": at} for row, at in zip(design_data_2f, run_order, strict=True)]
        plot = create_plot(
            "residuals_vs_order",
            analysis_results={"residual_diagnostics": residual_diagnostics},
            design_data=design,
        )
        points = plot.to_spec().panels[0].layers[1].data
        residuals = residual_diagnostics["residuals"]
        assert [p["run_order"] for p in points] == list(range(1, 9))
        assert [p["residual"] for p in points] == [residuals[run_order.index(at)] for at in range(1, 9)]

    @pytest.mark.parametrize("run_order", [None, [1, 2, 3, 3, 5, 6, 7, 8], [1, 2, 3]])
    def test_without_a_usable_run_order_the_rows_order_is_drawn(
        self, residual_diagnostics: dict, design_data_2f: list, run_order: list | None
    ) -> None:
        design = design_data_2f if run_order is None else [{"RunOrder": at} for at in run_order]
        plot = create_plot(
            "residuals_vs_order",
            analysis_results={"residual_diagnostics": residual_diagnostics},
            design_data=design,
        )
        points = plot.to_spec().panels[0].layers[1].data
        assert [p["run_order"] for p in points] == list(range(1, 9))
        assert [p["residual"] for p in points] == residual_diagnostics["residuals"]


class TestBoxCoxPlot:
    def test_spec_with_positive_response(self, design_data_2f: list) -> None:
        plot = create_plot("box_cox", design_data=design_data_2f, response_column="y")
        spec = plot.to_spec()
        assert spec.plot_type == "box_cox"
        assert "optimal_lambda" in spec.metadata


# ---------------------------------------------------------------------------
# Surface plots
# ---------------------------------------------------------------------------


class TestContourPlot:
    def test_spec_structure(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "contour"
        assert len(spec.panels) == 1

    def test_quadratic_model(self, quadratic_coefficients: list) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        layer = spec.panels[0].layers[0]
        z = layer.style["z_matrix"]
        assert len(z) == 50  # Grid resolution
        assert len(z[0]) == 50

    def test_zero_reference_lines(self, coefficients_2f: list) -> None:
        """Issue #5: solid black H/V lines through the origin."""
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        anns = spec.panels[0].annotations
        axes = sorted(a.axis for a in anns if a.value == 0.0)
        assert axes == ["x", "y"]
        # Lines should be solid and dark
        for ann in anns:
            assert ann.style.get("dash") == "solid"

    def test_full_factor_labels_on_axes(self, coefficients_2f: list) -> None:
        """Issue #15: full variable names on contour axes."""
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
            factor_labels={"A": "Temperature", "B": "Pressure"},
        )
        spec = plot.to_spec()
        panel = spec.panels[0]
        assert "Temperature" in panel.x_title
        assert "Pressure" in panel.y_title
        # Symbol is preserved for traceability
        assert "(A)" in panel.x_title
        assert "(B)" in panel.y_title

    def test_equal_aspect_hint(self, coefficients_2f: list) -> None:
        """Issues #14 and #22: 1:1 aspect ratio hint."""
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.panels[0].backend_hints.get("equal_aspect") is True

        # And the Plotly adapter applies it as a scaleanchor
        fig = plot.to_plotly()
        layout = fig["layout"]
        # scaleanchor is set on yaxis when equal_aspect is requested
        assert layout.get("yaxis", {}).get("scaleanchor") == "x"

    def test_design_points_overlay(self, coefficients_2f: list, design_data_2f: list) -> None:
        """Issue #11: experimental points overlaid with jittered replicates."""
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        layers = spec.panels[0].layers
        assert len(layers) == 2  # contour + scatter overlay
        scatter = layers[1]
        assert scatter.mark.value == "scatter"
        assert len(scatter.data) == len(design_data_2f)
        # Replicated runs should have distinct (jittered) coordinates
        coords = {(round(r["x"], 6), round(r["y"], 6)) for r in scatter.data}
        assert len(coords) == len(design_data_2f)

    def test_design_point_hover_lists_all_factors(
        self,
        coefficients_3f: list,
        design_data_3f: list,
    ) -> None:
        """Issue #23: hover text exposes all factor levels for the run."""
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_3f},
            design_data=design_data_3f,
            response_column="y",
            factors_to_plot=["A", "B"],
            hold_values={"C": 0.0},
        )
        spec = plot.to_spec()
        scatter = spec.panels[0].layers[1]
        hover = scatter.data[0]["hover"]
        assert "A" in hover
        assert "B" in hover
        assert "C" in hover  # held factor still shown
        assert "y" in hover  # response shown

    def test_no_design_points_without_data(self, coefficients_2f: list) -> None:
        """Without design_data, only the contour layer is emitted."""
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert len(spec.panels[0].layers) == 1

    def test_plotly_contour_labels_enabled(self, coefficients_2f: list) -> None:
        """Issue #10: contour line labels visible (Plotly ``showlabels``)."""
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        fig = plot.to_plotly()
        contour_trace = next(t for t in fig["data"] if t.get("type") == "contour")
        assert contour_trace["contours"]["showlabels"] is True


#: Davies 11.7, Table 11-7: a 2^3 factorial completed to a composite design, axial runs at plus or minus 2 (coded).
_DAVIES_COMPOSITE = [
    (-1, -1, -1, 55.9), (-1, -1, 1, 63.3), (-1, 1, -1, 67.5), (-1, 1, 1, 68.8), (1, -1, -1, 70.6),
    (1, -1, 1, 68.0), (1, 1, -1, 68.6), (1, 1, 1, 62.4), (0, 0, 0, 66.9), (2, 0, 0, 65.4),
    (-2, 0, 0, 56.9), (0, 2, 0, 67.5), (0, -2, 0, 65.0), (0, 0, 2, 68.9), (0, 0, -2, 60.3),
]  # fmt: skip


def _second_order_matrix(coefficients: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Return b and B of y = b0 + x'b + x'Bx for a two-factor quadratic in A and B."""
    c = {row["term"]: row["coefficient"] for row in coefficients}
    return np.array([c["A"], c["B"]]), np.array([[c["I(A ** 2)"], c["A:B"] / 2], [c["A:B"] / 2, c["I(B ** 2)"]]])


def _cross(u: np.ndarray | list[float], v: np.ndarray | list[float]) -> float:
    """Return the cross product of two vectors in the plane: zero when they are parallel."""
    return float(u[0] * v[1] - u[1] * v[0])


class TestContourOverTheDesign:
    """The contour plot covers the design's runs, in coded or actual units, with the canonical analysis drawn (#799)."""

    @staticmethod
    def _composite(alpha: float) -> list[dict[str, Any]]:
        points = [(-1, -1), (1, -1), (-1, 1), (1, 1), (-alpha, 0), (alpha, 0), (0, -alpha), (0, alpha), (0, 0)]
        return [{"A": a, "B": b, "y": 0.0} for a, b in points]

    def test_the_grid_covers_a_composite_designs_axial_runs(self, quadratic_coefficients: list) -> None:
        spec = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            design_data=self._composite(2.0),
            response_column="y",
            factors_to_plot=["A", "B"],
        ).to_spec()
        style = spec.panels[0].layers[0].style
        assert (style["x_grid"][0], style["x_grid"][-1]) == (-2.0, 2.0)
        assert (style["y_grid"][0], style["y_grid"][-1]) == (-2.0, 2.0)
        assert spec.metadata["extent"] == {"A": 2.0, "B": 2.0}

    def test_without_runs_beyond_the_cube_the_grid_is_the_cube(self, quadratic_coefficients: list) -> None:
        spec = create_plot(
            "contour", analysis_results={"coefficients": quadratic_coefficients}, factors_to_plot=["A", "B"]
        ).to_spec()
        style = spec.panels[0].layers[0].style
        assert (style["x_grid"][0], style["x_grid"][-1]) == (-1.0, 1.0)

    @pytest.mark.parametrize(("extent", "expected"), [(1.5, (1.5, 1.5)), ({"A": 3.0}, (3.0, 2.0))])
    def test_an_extent_overrides_the_design(
        self, quadratic_coefficients: list, extent: float | dict[str, float], expected: tuple
    ) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            design_data=self._composite(2.0),
            response_column="y",
            factors_to_plot=["A", "B"],
            extent=extent,
        )
        assert tuple(plot.to_spec().metadata["extent"].values()) == expected

    @pytest.mark.parametrize("extent", [0.0, -1.0, float("nan")])
    def test_an_extent_must_be_a_positive_number(self, quadratic_coefficients: list, extent: float) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            extent=extent,
        )
        with pytest.raises(ValueError, match="positive number of coded units"):
            plot.to_spec()

    @pytest.mark.parametrize("plot_type", ["surface_3d", "prediction_variance"])
    def test_the_other_surface_plots_cover_the_axial_runs_too(
        self, quadratic_coefficients: list, plot_type: str
    ) -> None:
        design = [{**run, "y": float(k)} for k, run in enumerate(self._composite(math.sqrt(2)))]
        spec = create_plot(
            plot_type,
            analysis_results={"coefficients": quadratic_coefficients},
            design_data=design,
            response_column="y",
            factors_to_plot=["A", "B"],
        ).to_spec()
        assert spec.panels[0].layers[0].style["x_grid"][-1] == pytest.approx(math.sqrt(2))

    def test_the_stationary_point_and_the_canonical_axes_are_drawn(self, quadratic_coefficients: list) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            overlays=["stationary_point", "canonical_axes"],
        )
        layers = {layer.name: layer for layer in plot.to_spec().panels[0].layers}
        b, big_b = _second_order_matrix(quadratic_coefficients)
        stationary = -0.5 * np.linalg.solve(big_b, b)
        marker = layers["Stationary point (maximum)"].data[0]
        assert (marker["x"], marker["y"]) == pytest.approx(tuple(stationary))
        values, vectors = np.linalg.eigh(big_b)
        axes = [layer for name, layer in layers.items() if name.startswith("Canonical axis")]
        assert len(axes) == 2
        for layer in axes:
            (x0, y0), (x1, y1) = ((p["x"], p["y"]) for p in layer.data)
            value = float(layer.name.rsplit(" ", 1)[1])
            vector = vectors[:, int(np.argmin(np.abs(values - value)))]
            assert _cross(vector, [x1 - x0, y1 - y0]) == pytest.approx(0.0, abs=1e-9), "along its eigenvector"
            assert _cross([x1 - x0, y1 - y0], stationary - [x0, y0]) == pytest.approx(0.0, abs=1e-9), "through it"
            assert max(abs(x0), abs(y0)) == pytest.approx(1.0), "from the edge of the plot"
            assert max(abs(x1), abs(y1)) == pytest.approx(1.0), "to the edge of the plot"
        traces = [trace for trace in plot.to_plotly()["data"] if trace.get("mode") == "lines"]
        assert len(traces) == 2

    def test_davies_composite_design_is_drawn_with_its_axial_runs_and_canonical_axes(self) -> None:
        """Davies 11.7 (Fig. 11-9): eigenvalues -3.190, 0.780 and -0.069, axial runs at plus or minus 2."""
        design = [dict(zip(("T", "c", "t", "y"), row, strict=True)) for row in _DAVIES_COMPOSITE]
        result = analyze_experiment(
            pd.DataFrame(design), response_column="y", model="quadratic", analysis_type="coefficients", coding="coded"
        )
        spec = create_plot(
            "contour",
            analysis_results=result,
            design_data=design,
            response_column="y",
            factors_to_plot=["T", "c"],
            hold_values={"t": 0.0},
            overlays=["stationary_point", "canonical_axes"],
        ).to_spec()
        assert spec.metadata["extent"] == {"T": 2.0, "c": 2.0}
        values = sorted(round(axis["eigenvalue"], 3) for axis in spec.metadata["canonical_axes"])
        assert values == [-3.19, -0.069, 0.78]

    def test_actual_units_move_every_layer_and_the_reference_lines(self, quadratic_coefficients: list) -> None:
        coding = {"A": {"low": 100.0, "high": 150.0}, "B": {"low": 1.0, "high": 3.0}}
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients, "factor_coding": coding},
            design_data=self._composite(2.0),
            response_column="y",
            factors_to_plot=["A", "B"],
            overlays=["stationary_point"],
            units="actual",
        )
        panel = plot.to_spec().panels[0]
        style = panel.layers[0].style
        assert (style["x_grid"][0], style["x_grid"][-1]) == (75.0, 175.0)
        assert (style["y_grid"][0], style["y_grid"][-1]) == (0.0, 4.0)
        b, big_b = _second_order_matrix(quadratic_coefficients)
        stationary = -0.5 * np.linalg.solve(big_b, b)
        marker = next(layer for layer in panel.layers if layer.name.startswith("Stationary")).data[0]
        assert marker["x"] == pytest.approx(125 + 25 * stationary[0])
        runs = next(layer for layer in panel.layers if layer.name == "Runs").data
        assert {(round(p["x"], 6), round(p["y"], 6)) for p in runs} >= {(175.0, 2.0), (125.0, 4.0), (75.0, 2.0)}
        assert [(a.axis, a.value) for a in panel.annotations] == [("x", 125.0), ("y", 2.0)]
        assert panel.backend_hints["equal_aspect"] is False

    def test_actual_units_can_come_from_the_region(self, quadratic_coefficients: list) -> None:
        region = DesignRegion([Factor(name="A", low=100, high=150), Factor(name="B", low=20, high=60)])
        spec = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            region=region,
            units="actual",
        ).to_spec()
        assert spec.panels[0].layers[0].style["y_grid"][-1] == 60.0

    def test_actual_units_need_the_factors_ranges(self, quadratic_coefficients: list) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            units="actual",
        )
        with pytest.raises(ValueError, match="needs the range of 'A'"):
            plot.to_spec()

    def test_the_canonical_overlays_need_a_second_order_model(self) -> None:
        first_order = [
            {"term": "Intercept", "coefficient": 40.0},
            {"term": "A", "coefficient": 5.25},
            {"term": "B", "coefficient": -3.5},
        ]
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": first_order},
            factors_to_plot=["A", "B"],
            overlays="stationary_point",
        )
        with pytest.raises(ValueError, match="canonical analysis"):
            plot.to_spec()

    def test_the_canonical_overlays_need_a_model_of_second_order_at_most(self) -> None:
        cubic = [
            {"term": "Intercept", "coefficient": 40.0},
            {"term": "A", "coefficient": 5.25},
            {"term": "B", "coefficient": -3.5},
            {"term": "I(A ** 2)", "coefficient": -2.0},
            {"term": "I(B ** 2)", "coefficient": -1.0},
            {"term": "I(A ** 3)", "coefficient": 0.5},
        ]
        plot = create_plot(
            "contour", analysis_results={"coefficients": cubic}, factors_to_plot=["A", "B"], overlays="stationary_point"
        )
        with pytest.raises(ValueError, match=r"canonical analysis of the model: .* needs a second-order model"):
            plot.to_spec()

    def test_an_axis_along_a_held_factor_is_not_drawn(self) -> None:
        """C has no interaction, so one canonical axis is C alone: it crosses the plotted plane at one point."""
        coefficients = [
            {"term": "Intercept", "coefficient": 50.0},
            {"term": "A", "coefficient": 2.0},
            {"term": "B", "coefficient": -1.0},
            {"term": "C", "coefficient": 0.5},
            {"term": "A:B", "coefficient": 1.0},
            {"term": "I(A ** 2)", "coefficient": -3.0},
            {"term": "I(B ** 2)", "coefficient": -2.0},
            {"term": "I(C ** 2)", "coefficient": -1.0},
        ]
        spec = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients},
            factors_to_plot=["A", "B"],
            hold_values={"C": 0.0},
            overlays=["canonical_axes"],
        ).to_spec()
        drawn = sorted(round(axis["eigenvalue"], 3) for axis in spec.metadata["canonical_axes"])
        assert drawn == [-3.207, -1.793], "the eigenvalues of A and B's 2 x 2 part, not C's -1"
        assert sum(layer.name.startswith("Canonical axis") for layer in spec.panels[0].layers) == 2

    @pytest.mark.parametrize(
        ("point", "direction", "ends"),
        [
            pytest.param((0.0, 0.5), (1.0, 0.0), ((-1.0, 0.5), (1.0, 0.5)), id="along x, inside"),
            pytest.param((0.0, 2.0), (1.0, 0.0), None, id="along x, above the box"),
            pytest.param((3.0, 0.0), (1.0, 1.0), None, id="past the corner"),
            pytest.param((0.0, 0.0), (0.0, 0.0), None, id="no direction in the plane"),
        ],
    )
    def test_a_line_is_cut_to_the_plotted_box(self, point: tuple, direction: tuple, ends: tuple | None) -> None:
        assert _clip_line(point, direction, (1.0, 1.0)) == ends

    @pytest.mark.parametrize(
        ("options", "message"), [({"units": "metric"}, "units must be"), ({"overlays": ["ridge"]}, "Unknown overlays")]
    )
    def test_unknown_options_are_refused(self, quadratic_coefficients: list, options: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            create_plot("contour", analysis_results={"coefficients": quadratic_coefficients}, **options)


class TestSurface3DPlot:
    def test_spec_structure(self, quadratic_coefficients: list) -> None:
        plot = create_plot(
            "surface_3d",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "surface_3d"
        assert spec.metadata.get("requires_gl") is True


class TestPredictionVariancePlot:
    def test_spec_structure(self, design_data_2f: list) -> None:
        plot = create_plot(
            "prediction_variance",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "prediction_variance"

    def test_a_blocked_fit_is_drawn_for_its_factors_terms(self) -> None:
        """The fit's block contrasts are no columns of the design: the plot leaves them out, and is drawn (#1229)."""
        factors = [Factor(name=name, low=-1, high=1) for name in "ABC"]
        design = generate_design(factors, "full_factorial", n_blocks=2, random_state=1).design
        runs = design.assign(y=10 + 2 * design["A"] - design["B"] + 0.5 * (design["Block"] == 2))
        fit = analyze_experiment(runs, response_column="y", analysis_type="coefficients", model="main_effects")
        assert "Block1" in fit["model_summary"]["formula"], "the fit holds a contrast for its blocks"
        plot = create_plot(
            "prediction_variance", analysis_results=fit, design_data=runs.to_dict("records"), response_column="y"
        )
        spec = plot.to_spec()
        assert spec.metadata["model"] == "A + B + C"
        unblocked = create_plot(
            "prediction_variance", design_data=runs.to_dict("records"), response_column="y", model="A + B + C"
        )
        assert spec.panels[0].layers[0].style["z_matrix"] == unblocked.to_spec().panels[0].layers[0].style["z_matrix"]

    def test_a_factor_named_as_a_block_contrast_stays_and_the_contrast_goes(self) -> None:
        """The fit names its contrast ``Block1_`` when a factor is ``Block1``: the factor stays, the contrast goes."""
        factors = [Factor(name=name, low=-1, high=1) for name in ("A", "Block1", "C")]
        design = generate_design(factors, "full_factorial", n_blocks=2, random_state=1).design
        runs = design.assign(y=10 + 2 * design["A"] - design["Block1"] + 0.5 * (design["Block"] == 2))
        fit = analyze_experiment(runs, response_column="y", analysis_type="coefficients", model="main_effects")
        assert "Block1_" in fit["model_summary"]["formula"], "the contrast made way for the factor's name"
        plot = create_plot(
            "prediction_variance", analysis_results=fit, design_data=runs.to_dict("records"), response_column="y"
        )
        assert plot.to_spec().metadata["model"] == "A + Block1 + C"


# ---------------------------------------------------------------------------
# Surface plots over a region: the settings that cannot be run
# ---------------------------------------------------------------------------

#: A with B and C, coded from their actual ranges; the heat limit cuts the A-B square on a diagonal.
REGION_FACTORS = [
    Factor(name="A", low=100, high=150),
    Factor(name="B", low=20, high=60),
    Factor(name="C", low=0, high=10),
]
STRAIGHT = "3*A + 5*B <= 600"
CURVED = "A**2/2500 + B + C >= 26"


def _coded_grid(x_grid: list[float], y_grid: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return the grid's points as rows (x, y), y slowest, as a plot's ``z_matrix`` is laid out."""
    gx, gy = np.meshgrid(x_grid, y_grid)
    return gx.ravel(), gy.ravel()


class TestRegionShading:
    @pytest.fixture
    def region(self) -> DesignRegion:
        return DesignRegion(REGION_FACTORS, [STRAIGHT, CURVED])

    def test_the_shading_comes_after_the_response_and_before_the_runs(
        self, quadratic_coefficients: list, design_data_2f: list, region: DesignRegion
    ) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A", "B"],
            region=region,
        )
        names = [layer.name for layer in plot.to_spec().panels[0].layers]
        assert names == ["Response", "Cannot be run", "Runs"]
        data = plot.to_plotly()["data"]
        runs = data[2]
        # A white face and a dark edge read on every color of the ramp, where a dark dot is lost (#1242).
        assert (runs["marker"]["color"], runs["marker"]["line"]["color"], runs["opacity"]) == (
            "#ffffff",
            "#1a1a1a",
            1.0,
        )
        assert [trace["type"] for trace in data] == ["contour", "contour", "scatter"]
        assert data[0]["name"] == "Response", "the response stays data[0]"
        shading = data[1]
        assert shading["contours"] == {"type": "constraint", "operation": "<=", "value": 0, "showlabels": False}
        assert shading["fillcolor"] == CANNOT_RUN_FILL
        assert (shading["hoverinfo"], shading["showscale"]) == ("skip", False)
        assert "fillcolor" not in data[0]
        assert "hoverinfo" not in data[0]

    @pytest.mark.parametrize("hold_c", [-1.0, 0.0, 0.6])
    def test_the_slack_is_at_most_zero_exactly_where_a_setting_can_be_run(
        self, quadratic_coefficients: list, region: DesignRegion, hold_c: float
    ) -> None:
        spec = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            hold_values={"C": hold_c},
            region=region,
        ).to_spec()
        style = spec.panels[0].layers[1].style
        x, y = _coded_grid(style["x_grid"], style["y_grid"])
        allowed = region.feasible(np.column_stack([x, y, np.full(x.size, hold_c)]))
        slack = np.asarray(style["z_matrix"]).ravel()
        np.testing.assert_array_equal(slack <= 0, allowed)
        np.testing.assert_array_equal(slack > 0, ~allowed, err_msg="the side a constraint contour shades")
        assert 0 < allowed.mean() < 1
        assert spec.metadata["cannot_run_fraction"] == pytest.approx(1 - allowed.mean())

    @pytest.mark.parametrize("plot_type", ["contour", "prediction_variance", "surface_3d"])
    @pytest.mark.parametrize(
        "limit",
        [
            "sqrt(A - 120) + B <= 70",  # NaN below A = 120: those settings cannot be run
            "log(A - 100) + B <= 50",  # minus infinity along A = 100, the log of 0: the limit holds there
        ],
    )
    def test_settings_where_a_limit_cannot_be_evaluated_are_shaded(
        self, plot_type: str, limit: str, quadratic_coefficients: list, design_data_2f: list
    ) -> None:
        """``sqrt(A - 120)`` is undefined below A = 120; those settings cannot be run, and NaN there was left clear.

        A NaN slack fails both ``<= 0`` and ``> 0``, and a figure's JSON writes it (and inf) as null,
        which Plotly leaves unshaded and the ECharts mask drops. ``log(A - 100)`` is minus infinity
        along the plot's A = 100 edge instead, which meets the limit: that edge stays clear, so the
        slack there must go below zero, not above it with the settings that cannot be evaluated.
        """
        region = DesignRegion(REGION_FACTORS[:2], [limit])
        kwargs: dict[str, Any] = {"factors_to_plot": ["A", "B"], "region": region}
        if plot_type == "prediction_variance":
            kwargs.update(design_data=design_data_2f, response_column="y")
        else:
            kwargs["analysis_results"] = {"coefficients": quadratic_coefficients}
        plot = create_plot(plot_type, **kwargs)
        spec = plot.to_spec()
        layer = spec.panels[0].layers[0 if plot_type == "surface_3d" else 1]
        x, y = _coded_grid(layer.style["x_grid"], layer.style["y_grid"])
        with np.errstate(invalid="ignore", divide="ignore"):
            allowed = region.feasible(np.column_stack([x, y]))
        if limit.startswith("log"):
            edge = np.isclose(x, -1.0)
            assert edge.sum() == len(layer.style["y_grid"])
            assert allowed[edge].all(), "log(0) is minus infinity, so the limit holds all along A = 100"
        assert 0.3 < 1 - allowed.mean() < 0.5
        assert spec.metadata["cannot_run_fraction"] == pytest.approx(1 - allowed.mean())
        z = np.asarray(layer.style["z_matrix"], dtype=float).ravel()
        if plot_type == "surface_3d":
            np.testing.assert_array_equal(np.isnan(z), ~allowed)
            return
        assert np.isfinite(z).all(), "inf and NaN would reach the figure as null"
        np.testing.assert_array_equal(z > 0, ~allowed)
        mask = plot.to_echarts()["series"][1]["data"]
        assert len(mask) == int((~allowed).sum())

    @pytest.mark.parametrize("plot_type", ["contour", "surface_3d"])
    @pytest.mark.parametrize(("x", "y", "held"), [("A", "C", "B"), ("C", "B", "A"), ("B", "A", "C")])
    def test_any_pair_of_the_regions_factors_is_shaded_by_name(
        self, plot_type: str, x: str, y: str, held: str, quadratic_coefficients: list
    ) -> None:
        """The shading looks each factor up by name: plotted along x, along y, or held.

        Every other test plots A and B, the region's first two factors, where filling the
        region's first column with the x grid and its second with the y grid gives the same.
        """
        region = DesignRegion(REGION_FACTORS, [STRAIGHT, CURVED, "A + 10*C <= 150"])
        spec = create_plot(
            plot_type,
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=[x, y],
            hold_values={held: -0.6},
            region=region,
        ).to_spec()
        layer = spec.panels[0].layers[0 if plot_type == "surface_3d" else 1]
        gx, gy = _coded_grid(layer.style["x_grid"], layer.style["y_grid"])
        coded = np.zeros((gx.size, 3))
        coded[:, region.names.index(x)], coded[:, region.names.index(y)] = gx, gy
        coded[:, region.names.index(held)] = -0.6
        allowed = region.feasible(coded)
        assert 0.05 < allowed.mean() < 0.95
        z = np.asarray(layer.style["z_matrix"], dtype=float).ravel()
        if plot_type == "surface_3d":
            np.testing.assert_array_equal(np.isnan(z), ~allowed)
        else:
            np.testing.assert_array_equal(z > 0, ~allowed)
        assert spec.metadata["cannot_run_fraction"] == pytest.approx(1 - allowed.mean())

    def test_a_straight_limit_has_a_linear_slack_so_its_edge_is_drawn_straight(
        self, quadratic_coefficients: list
    ) -> None:
        spec = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            region=DesignRegion(REGION_FACTORS, [STRAIGHT]),
        ).to_spec()
        style = spec.panels[0].layers[1].style
        x, y = _coded_grid(style["x_grid"], style["y_grid"])
        slack = np.asarray(style["z_matrix"]).ravel()
        fit, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(x), x, y]), slack, rcond=None)
        np.testing.assert_allclose(fit[0] + fit[1] * x + fit[2] * y, slack, atol=1e-9)
        assert spec.metadata["cannot_run_fraction"] == pytest.approx(0.375, abs=0.02)
        assert spec.metadata["cannot_run_share"] == spec.metadata["cannot_run_fraction"], "the former key, until 3.0"

    def test_the_held_factors_move_the_slice(self, quadratic_coefficients: list) -> None:
        region = DesignRegion(REGION_FACTORS, ["A + 10*C <= 150"])
        shares = [
            create_plot(
                "contour",
                analysis_results={"coefficients": quadratic_coefficients},
                factors_to_plot=["A", "B"],
                hold_values={"C": c},
                region=region,
            )
            .to_spec()
            .metadata["cannot_run_fraction"]
            for c in (-1.0, 0.0, 1.0)
        ]
        assert shares[0] == 0.0, "with C at its low end every A can be run"
        assert shares[0] < shares[1] < shares[2]

    def test_the_surface_leaves_out_the_settings_that_cannot_be_run(
        self, quadratic_coefficients: list, region: DesignRegion
    ) -> None:
        def surface(region: DesignRegion | None = None) -> tuple[ChartSpec, np.ndarray]:
            plot = create_plot(
                "surface_3d",
                analysis_results={"coefficients": quadratic_coefficients},
                factors_to_plot=["A", "B"],
                region=region,
            )
            spec = plot.to_spec()
            return spec, np.asarray(spec.panels[0].layers[0].style["z_matrix"], dtype=float)

        _, everywhere = surface()
        spec, limited = surface(region=region)
        style = spec.panels[0].layers[0].style
        x, y = _coded_grid(style["x_grid"], style["y_grid"])
        allowed = region.feasible(np.column_stack([x, y, np.zeros(x.size)])).reshape(limited.shape)
        np.testing.assert_array_equal(np.isnan(limited), ~allowed)
        np.testing.assert_array_equal(limited[allowed], everywhere[allowed])
        assert spec.metadata["cannot_run_fraction"] == pytest.approx(1 - allowed.mean())
        assert len(spec.panels[0].layers) == 1
        # JSON has no NaN: the settings left out are null in both figures (#1749).
        plot = create_plot(
            "surface_3d",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            region=region,
        )
        json.dumps(plot.to_plotly(), allow_nan=False)
        json.dumps(plot.to_echarts(), allow_nan=False)

    def test_the_prediction_variance_is_shaded_too(self, design_data_3f: list, region: DesignRegion) -> None:
        plot = create_plot(
            "prediction_variance",
            design_data=design_data_3f,
            response_column="y",
            factors_to_plot=["A", "B"],
            hold_values={"C": 0.5},
            region=region.to_dict(),
        )
        spec = plot.to_spec()
        layers = spec.panels[0].layers
        assert [layer.name for layer in layers] == ["SPV", "Cannot be run"]
        x, y = _coded_grid(layers[1].style["x_grid"], layers[1].style["y_grid"])
        allowed = region.feasible(np.column_stack([x, y, np.full(x.size, 0.5)]))
        np.testing.assert_array_equal(np.asarray(layers[1].style["z_matrix"]).ravel() <= 0, allowed)
        assert [trace["name"] for trace in plot.to_plotly()["data"]] == ["SPV", "Cannot be run"]

    @pytest.mark.parametrize("plot_type", ["contour", "surface_3d", "prediction_variance"])
    def test_without_limits_the_figure_is_unchanged(
        self, plot_type: str, quadratic_coefficients: list, design_data_3f: list
    ) -> None:
        """No region, region=None and a region without limits draw the same figure, in both backends."""
        kwargs: dict[str, Any] = {"factors_to_plot": ["A", "B"]}
        if plot_type == "prediction_variance":
            kwargs.update(design_data=design_data_3f, response_column="y")
        else:
            kwargs.update(analysis_results={"coefficients": quadratic_coefficients})
        figures = [
            json.dumps(visualize_doe(plot_type=plot_type, **kwargs, **extra), sort_keys=True)
            for extra in ({}, {"region": None}, {"region": DesignRegion(REGION_FACTORS)})
        ]
        assert figures[0] == figures[1] == figures[2]
        assert "cannot_run_fraction" not in figures[0]
        assert "Cannot be run" not in figures[0]

    def test_echarts_draws_the_settings_that_cannot_be_run_as_a_masked_heatmap(
        self, quadratic_coefficients: list, region: DesignRegion
    ) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            region=region,
        )
        style = plot.to_spec().panels[0].layers[1].style
        option = plot.to_echarts()
        json.dumps(option, allow_nan=False)
        response, mask = option["series"]
        assert (response["type"], response["name"]) == ("heatmap", "Response")
        assert (mask["type"], mask["name"], mask["silent"]) == ("heatmap", "Cannot be run", True)
        assert mask["itemStyle"] == {"color": CANNOT_RUN_FILL}
        x, y = _coded_grid(style["x_grid"], style["y_grid"])
        ruled_out = np.asarray(style["z_matrix"]).ravel() > 0
        # ECharts reads a number on a category axis as the category's index: the cells are placed by index.
        index_of = (
            {value: index for index, value in enumerate(style["x_grid"])},
            {value: index for index, value in enumerate(style["y_grid"])},
        )
        expected = [[index_of[0][a], index_of[1][b], 1] for a, b in zip(x[ruled_out], y[ruled_out], strict=True)]
        assert mask["data"] == expected
        assert len(response["data"]) == len(x)

    @pytest.mark.parametrize(
        ("operation", "excluded"),
        [
            ("<=", [[2.0, 0.0, 1]]),
            ("<", [[1.0, 0.0, 1], [2.0, 0.0, 1]]),
            (">=", [[0.0, 0.0, 1]]),
            (">", [[0.0, 0.0, 1], [1.0, 0.0, 1]]),
        ],
    )
    def test_echarts_masks_the_side_a_constraint_contour_excludes(self, operation: str, excluded: list) -> None:
        """The cells are placed by their index on the grid (-1, 0, 1), as ECharts reads a category axis."""
        layer = LayerSpec(
            mark=MarkType.contour,
            data=[],
            name="limit",
            style={
                "x_grid": [-1.0, 0.0, 1.0],
                "y_grid": [0.0],
                "z_matrix": [[-1.0, 0.0, 1.0]],
                "contours": {"type": "constraint", "operation": operation, "value": 0},
            },
        )
        option = EChartsAdapter().render(ChartSpec(panels=[PanelSpec(layers=[layer])]))
        assert option["series"][0]["data"] == excluded
        assert option["series"][0]["itemStyle"] == {"color": CANNOT_RUN_FILL}

    def test_echarts_refuses_an_equality_constraint_contour(self) -> None:
        layer = LayerSpec(
            mark=MarkType.contour,
            data=[],
            name="limit",
            style={
                "x_grid": [0.0],
                "y_grid": [0.0],
                "z_matrix": [[0.0]],
                "contours": {"type": "constraint", "operation": "="},
            },
        )
        with pytest.raises(ValueError, match="operation '='"):
            EChartsAdapter().render(ChartSpec(panels=[PanelSpec(layers=[layer])]))

    def test_visualize_doe_passes_the_region_through(self, quadratic_coefficients: list, region: DesignRegion) -> None:
        result = visualize_doe(
            plot_type="contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            region=region.to_dict(),
        )
        assert [trace["name"] for trace in result["plotly"]["data"]] == ["Response", "Cannot be run"]
        assert [series["name"] for series in result["echarts"]["series"]] == ["Response", "Cannot be run"]

    def test_a_region_a_plot_cannot_use_is_refused(self, quadratic_coefficients: list) -> None:
        def contour(region: Any) -> ChartSpec:  # noqa: ANN401
            return create_plot(
                "contour",
                analysis_results={"coefficients": quadratic_coefficients},
                factors_to_plot=["A", "B"],
                region=region,
            ).to_spec()

        mixture = DesignRegion([Factor(name=n, type="mixture", low=0, high=1) for n in "AB"])
        with pytest.raises(ValueError, match="mixture region"):
            contour(mixture)
        elsewhere = DesignRegion([Factor(name=n, low=0, high=1) for n in "XY"], ["X + Y <= 1"])
        with pytest.raises(ValueError, match="include neither 'A' nor 'B'"):
            contour(elsewhere)
        with pytest.raises(TypeError, match="DesignRegion or its dict form"):
            contour("A + B <= 1")


# ---------------------------------------------------------------------------
# Cube plot
# ---------------------------------------------------------------------------


class TestCubePlot:
    def test_spec_structure(self, coefficients_3f: list) -> None:
        plot = create_plot(
            "cube_plot",
            analysis_results={"coefficients": coefficients_3f},
            factors_to_plot=["A", "B", "C"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "cube_plot"
        assert spec.metadata.get("requires_gl") is True
        assert len(spec.metadata["vertices"]) == 8

    def test_needs_3_factors(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "cube_plot",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert "need exactly 3" in spec.title.lower()

    def test_raw_data_fallback(self, design_data_3f: list) -> None:
        plot = create_plot(
            "cube_plot",
            design_data=design_data_3f,
            response_column="y",
            factors_to_plot=["A", "B", "C"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "cube_plot"


# ---------------------------------------------------------------------------
# Square plot
# ---------------------------------------------------------------------------


class TestSquarePlot:
    def test_spec_structure(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "square_plot",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "square_plot"
        assert len(spec.metadata["vertices"]) == 4

    def test_needs_2_factors(self) -> None:
        plot = create_plot(
            "square_plot",
            analysis_results={"coefficients": [{"term": "Intercept", "coefficient": 5.0}]},
            factors_to_plot=["A"],
        )
        spec = plot.to_spec()
        assert "need exactly 2" in spec.title.lower()

    def test_raw_data_fallback(self, design_data_2f: list) -> None:
        plot = create_plot(
            "square_plot",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "square_plot"
        values = [v["value"] for v in spec.metadata["vertices"]]
        assert len(values) == 4
        assert all(isinstance(v, float) for v in values)

    def test_vertex_values_from_coefficients(self, coefficients_2f: list) -> None:
        """Predicted values should follow y = b0 + bA*A + bB*B + bAB*A*B."""
        plot = create_plot(
            "square_plot",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        # Vertex order follows itertools.product([-1, 1], repeat=2):
        # (-1,-1), (-1,1), (1,-1), (1,1)
        expected = [
            40.0 + 5.25 * (-1) + (-3.50) * (-1) + 1.75 * (-1) * (-1),
            40.0 + 5.25 * (-1) + (-3.50) * (1) + 1.75 * (-1) * (1),
            40.0 + 5.25 * (1) + (-3.50) * (-1) + 1.75 * (1) * (-1),
            40.0 + 5.25 * (1) + (-3.50) * (1) + 1.75 * (1) * (1),
        ]
        got = [v["value"] for v in spec.metadata["vertices"]]
        for g, e in zip(got, expected):  # noqa: B905
            assert abs(g - e) < 1e-9


# ---------------------------------------------------------------------------
# Optimization plots
# ---------------------------------------------------------------------------


class TestDesirabilityContourPlot:
    def test_spec_structure(self, quadratic_coefficients: list) -> None:
        plot = create_plot(
            "desirability_contour",
            analysis_results={
                "coefficients": quadratic_coefficients,
                "optimization": {
                    "responses": [
                        {
                            "coefficients": quadratic_coefficients,
                            "goal": "maximize",
                            "low": 60.0,
                            "high": 90.0,
                        },
                    ],
                },
            },
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "desirability_contour"
        # Light for a desirability of 0 and dark for 1, in the default map: not red to green, which not every
        # reader tells apart.
        scale = spec.panels[0].layers[0].style["colorscale"]
        assert scale == DESIRABILITY_COLORSCALE == colorscale()
        assert not {"#DC2626", "#059669"} & {colour for _, colour in scale}

    def test_single_response_fallback(self, quadratic_coefficients: list) -> None:
        """Falls back to top-level coefficients when no optimization key."""
        plot = create_plot(
            "desirability_contour",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "desirability_contour"


class TestOverlayPlot:
    def test_spec_structure(self, quadratic_coefficients: list, coefficients_2f: list) -> None:
        plot = create_plot(
            "overlay",
            analysis_results={
                "optimization": {
                    "responses": [
                        {"name": "Yield", "coefficients": quadratic_coefficients},
                        {"name": "Purity", "coefficients": coefficients_2f},
                    ],
                },
            },
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "overlay"
        assert len(spec.panels[0].layers) == 2


class TestRidgeTracePlot:
    def test_spec_structure(self, quadratic_coefficients: list) -> None:
        plot = create_plot(
            "ridge_trace",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "ridge_trace"
        assert len(spec.panels) == 2  # Response + factor panels


class TestSteepestAscentPathPlot:
    def test_spec_with_coefficients(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "steepest_ascent_path",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "steepest_ascent_path"
        assert len(spec.panels) == 2
        assert spec.metadata["n_steps"] > 0

    def test_spec_with_precomputed_path(self) -> None:
        path = {
            "direction": "ascent",
            "direction_vector": {"A": 0.8, "B": 0.6},
            "step_size": 0.5,
            "steps": [
                {"step": 0, "coded": {"A": 0.0, "B": 0.0}, "predicted_response": 40.0},
                {"step": 1, "coded": {"A": 0.4, "B": 0.3}, "predicted_response": 43.5},
                {"step": 2, "coded": {"A": 0.8, "B": 0.6}, "predicted_response": 47.0},
            ],
        }
        plot = create_plot(
            "steepest_ascent_path",
            analysis_results={"steepest_path": path},
        )
        spec = plot.to_spec()
        assert spec.plot_type == "steepest_ascent_path"


# ---------------------------------------------------------------------------
# Design quality plots
# ---------------------------------------------------------------------------


class TestFDSPlot:
    def test_spec_structure(self, design_data_2f: list) -> None:
        plot = create_plot("fds_plot", design_data=design_data_2f, response_column="y")
        spec = plot.to_spec()
        assert spec.plot_type == "fds_plot"
        assert "median_spv" in spec.metadata


class TestPowerCurvePlot:
    def test_spec_structure(self, design_data_2f: list) -> None:
        plot = create_plot("power_curve", design_data=design_data_2f, response_column="y")
        spec = plot.to_spec()
        assert spec.plot_type == "power_curve"
        assert "n_runs" in spec.metadata


# ---------------------------------------------------------------------------
# Adapter tests
# ---------------------------------------------------------------------------


class TestPlotlyAdapter:
    def test_renders_pareto(self, two_factor_effects: dict) -> None:
        plot = create_plot("pareto", analysis_results={"effects": two_factor_effects})
        spec = plot.to_spec()
        result = PlotlyAdapter().render(spec)
        assert "data" in result
        assert "layout" in result
        assert len(result["data"]) >= 2  # Bar + line

    def test_renders_contour(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        result = PlotlyAdapter().render(spec)
        assert "data" in result

    def test_multi_panel(self, quadratic_coefficients: list) -> None:
        plot = create_plot(
            "ridge_trace",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        result = PlotlyAdapter().render(spec)
        assert "data" in result


class TestEChartsAdapter:
    def test_renders_pareto(self, two_factor_effects: dict) -> None:
        plot = create_plot("pareto", analysis_results={"effects": two_factor_effects})
        spec = plot.to_spec()
        result = EChartsAdapter().render(spec)
        assert "series" in result

    def test_renders_contour(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        result = EChartsAdapter().render(spec)
        assert "series" in result


# ---------------------------------------------------------------------------
# Public API: visualize_doe
# ---------------------------------------------------------------------------


class TestVisualizeDoe:
    def test_returns_both_backends(self, two_factor_effects: dict) -> None:
        result = visualize_doe(
            plot_type="pareto",
            analysis_results={"effects": two_factor_effects},
        )
        assert "plotly" in result
        assert "echarts" in result
        assert result["plot_type"] == "pareto"

    def test_plotly_only(self, two_factor_effects: dict) -> None:
        result = visualize_doe(
            plot_type="pareto",
            analysis_results={"effects": two_factor_effects},
            backend="plotly",
        )
        assert "plotly" in result
        assert result.get("echarts") is None

    def test_echarts_only(self, two_factor_effects: dict) -> None:
        result = visualize_doe(
            plot_type="pareto",
            analysis_results={"effects": two_factor_effects},
            backend="echarts",
        )
        assert result.get("plotly") is None
        assert "echarts" in result

    def test_json_round_trip(self, two_factor_effects: dict) -> None:
        result = visualize_doe(
            plot_type="pareto",
            analysis_results={"effects": two_factor_effects},
        )
        json_str = json.dumps(result)
        parsed = json.loads(json_str)
        assert parsed["plot_type"] == "pareto"

    def test_unknown_plot_type(self) -> None:
        with pytest.raises(ValueError, match="nonexistent"):
            visualize_doe(plot_type="nonexistent")

    @pytest.mark.parametrize(
        "plot_type",
        [
            "pareto",
            "half_normal",
            "daniel",
        ],
    )
    def test_significance_plots(self, plot_type: str, three_factor_effects: dict, lenth_data: dict) -> None:
        result = visualize_doe(
            plot_type=plot_type,
            analysis_results={"effects": three_factor_effects, "lenth_method": lenth_data},
        )
        assert result["plot_type"] == plot_type
        assert json.dumps(result)

    @pytest.mark.parametrize(
        "plot_type",
        [
            "residuals_vs_fitted",
            "normal_probability",
            "residuals_vs_order",
        ],
    )
    def test_diagnostic_plots(self, plot_type: str, residual_diagnostics: dict) -> None:
        result = visualize_doe(
            plot_type=plot_type,
            analysis_results={"residual_diagnostics": residual_diagnostics},
        )
        assert result["plot_type"] == plot_type
        assert json.dumps(result)

    def test_contour_plot(self, coefficients_2f: list) -> None:
        result = visualize_doe(
            plot_type="contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A", "B"],
        )
        assert result["plot_type"] == "contour"
        assert json.dumps(result)

    def test_surface_3d_plot(self, quadratic_coefficients: list) -> None:
        result = visualize_doe(
            plot_type="surface_3d",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
        )
        assert result["plot_type"] == "surface_3d"

    def test_cube_plot(self, coefficients_3f: list) -> None:
        result = visualize_doe(
            plot_type="cube_plot",
            analysis_results={"coefficients": coefficients_3f},
            factors_to_plot=["A", "B", "C"],
        )
        assert result["plot_type"] == "cube_plot"

    def test_main_effects_plot(self, design_data_2f: list) -> None:
        result = visualize_doe(
            plot_type="main_effects",
            design_data=design_data_2f,
            response_column="y",
        )
        assert result["plot_type"] == "main_effects"

    def test_interaction_plot(self, design_data_2f: list) -> None:
        result = visualize_doe(
            plot_type="interaction",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A", "B"],
        )
        assert result["plot_type"] == "interaction"


# ---------------------------------------------------------------------------
# Tool spec integration
# ---------------------------------------------------------------------------


class TestToolSpecIntegration:
    def test_tool_registered(self) -> None:
        """visualize_doe should be in the tool registry."""
        from process_improve.experiments.tools import get_experiments_tool_specs

        specs = get_experiments_tool_specs()
        names = [s["name"] for s in specs]
        assert "visualize_doe" in names

    def test_execute_tool_call(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "visualize_doe",
            {
                "plot_type": "pareto",
                "analysis_results": {"effects": {"A": 5.0, "B": -3.0}},
            },
        )
        assert "error" not in result
        assert result["plot_type"] == "pareto"


# ---------------------------------------------------------------------------
# Desirability helper functions (optimization_plots.py)
# ---------------------------------------------------------------------------


class TestDesirabilityHelpers:
    """Unit tests for the pure desirability functions in optimization_plots."""

    def test_maximize_boundaries(self) -> None:
        assert desirability_maximize(0.0, low=1.0, high=2.0) == 0.0
        assert desirability_maximize(3.0, low=1.0, high=2.0) == 1.0
        assert desirability_maximize(1.5, low=1.0, high=2.0) == pytest.approx(0.5)

    def test_minimize_boundaries(self) -> None:
        assert desirability_minimize(0.5, low=1.0, high=2.0) == 1.0
        assert desirability_minimize(2.5, low=1.0, high=2.0) == 0.0
        assert desirability_minimize(1.5, low=1.0, high=2.0) == pytest.approx(0.5)

    def test_target_all_branches(self) -> None:
        # Outside [low, high] on either side -> 0
        assert desirability_target(0.5, low=1.0, target=2.0, high=3.0) == 0.0
        assert desirability_target(3.5, low=1.0, target=2.0, high=3.0) == 0.0
        # Below target: rising ramp
        assert desirability_target(1.5, low=1.0, target=2.0, high=3.0) == pytest.approx(0.5)
        # Above target: falling ramp
        assert desirability_target(2.5, low=1.0, target=2.0, high=3.0) == pytest.approx(0.5)

    def test_individual_desirability_goal_dispatch(self) -> None:
        assert individual_desirability(0.75, {"goal": "maximize", "low": 0.0, "high": 1.0}) == pytest.approx(0.75)
        assert individual_desirability(0.25, {"goal": "minimize", "low": 0.0, "high": 1.0}) == pytest.approx(0.75)
        target_goal = {"goal": "target", "low": 0.0, "target": 0.5, "high": 1.0}
        assert individual_desirability(0.25, target_goal) == pytest.approx(0.5)

    def test_individual_desirability_rejects_unknown_goal(self) -> None:
        """An unrecognized goal is an error, not a silent zero.

        The plotting copy of this helper used to return 0.0 here, which made a
        typo in a goal name look like an infeasible response.
        """
        with pytest.raises(ValueError, match="Unknown goal type"):
            individual_desirability(0.5, {"goal": "unknown_goal"})

    def test_individual_desirability_asymmetric_target_weights(self) -> None:
        """A target goal may ramp at different rates on each side."""
        goal = {"goal": "target", "low": 0.0, "target": 0.5, "high": 1.0, "weight": 1.0, "weight_high": 2.0}
        assert individual_desirability(0.25, goal) == pytest.approx(0.5)
        assert individual_desirability(0.75, goal) == pytest.approx(0.25)

    def test_composite_empty_list(self) -> None:
        assert composite_desirability([]) == 0.0

    def test_composite_any_zero(self) -> None:
        assert composite_desirability([0.9, 0.0, 0.8]) == 0.0

    def test_composite_importance_weighting(self) -> None:
        """Importance weights should change the geometric mean."""
        unweighted = composite_desirability([0.25, 1.0])
        weighted = composite_desirability([0.25, 1.0], importances=[3.0, 1.0])
        assert unweighted == pytest.approx(0.25**0.5)
        assert weighted == pytest.approx(0.25**0.75)
        assert weighted != pytest.approx(unweighted)


# ---------------------------------------------------------------------------
# Optimization plot edge cases
# ---------------------------------------------------------------------------


class TestDesirabilityContourEdgeCases:
    def test_no_optimisation_data(self) -> None:
        plot = create_plot("desirability_contour")
        spec = plot.to_spec()
        assert "no optimization data" in spec.title.lower()

    def test_empty_optimization_key_and_no_coefficients(self) -> None:
        """An optimization dict without responses and no top-level coefficients."""
        plot = create_plot("desirability_contour", analysis_results={"optimization": {}})
        spec = plot.to_spec()
        assert "no optimization data" in spec.title.lower()

    def test_single_factor(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "desirability_contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A"],
        )
        spec = plot.to_spec()
        assert "need at least 2" in spec.title.lower()


class TestOverlayPlotEdgeCases:
    def test_no_analysis_results(self) -> None:
        plot = create_plot("overlay")
        spec = plot.to_spec()
        assert "no response data" in spec.title.lower()

    def test_missing_optimization_key_falls_back_to_single_response(self, coefficients_2f: list) -> None:
        """Top-level coefficients degrade to a one-response contour.

        This matches the desirability contour plot's behavior, and is more
        useful than an empty frame. There are no bounds, so there is no sweet
        spot to shade and the metadata says so.
        """
        plot = create_plot("overlay", analysis_results={"coefficients": coefficients_2f}, factors_to_plot=["A", "B"])
        spec = plot.to_spec()
        assert spec.plot_type == "overlay"
        assert len(spec.panels[0].layers) == 1
        assert spec.metadata["n_bounded_responses"] == 0
        assert spec.metadata["sweet_spot_empty"] is None

    def test_accepts_optimize_responses_output(self, coefficients_2f: list) -> None:
        """The result of optimize_responses can be passed straight through."""
        plot = create_plot(
            "overlay",
            analysis_results={
                "desirability": {
                    "responses": [{"name": "Yield", "coefficients": coefficients_2f, "low": 30.0, "high": 50.0}],
                },
            },
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.metadata["n_bounded_responses"] == 1

    def test_single_factor(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "overlay",
            analysis_results={
                "optimization": {"responses": [{"name": "Yield", "coefficients": coefficients_2f}]},
            },
            factors_to_plot=["A"],
        )
        spec = plot.to_spec()
        assert "need at least 2" in spec.title.lower()

    def test_response_with_empty_coefficients_skipped(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "overlay",
            analysis_results={
                "optimization": {
                    "responses": [
                        {"name": "Yield", "coefficients": coefficients_2f},
                        {"name": "NoModel", "coefficients": []},
                    ],
                },
            },
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        # Only one contour layer: the empty-coefficient response is skipped
        assert len(spec.panels[0].layers) == 1
        assert spec.metadata["n_responses"] == 2

    def test_bounds_pin_the_contour_levels(self, coefficients_2f: list) -> None:
        """A bounded response draws its contours at the specification limits.

        Previously the bounds became a text label that no adapter rendered, so
        the limits never reached the reader.
        """
        plot = create_plot(
            "overlay",
            analysis_results={
                "optimization": {
                    "responses": [
                        {"name": "Yield", "coefficients": coefficients_2f, "low": 30.0, "high": 50.0},
                    ],
                },
            },
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        # Layer 0 is the sweet-spot shading; layer 1 is the response itself.
        response_layer = next(layer for layer in spec.panels[0].layers if layer.name == "Yield")
        assert response_layer.style["contours"] == {"start": 30.0, "end": 50.0, "size": 20.0}
        assert spec.metadata["specification_limits"] == {"Yield": [30.0, 50.0]}

    def test_sweet_spot_matches_a_hand_computed_region(self) -> None:
        """The shaded region is exactly where both responses are in range.

        Two planes are used so the feasible set can be worked out by hand:
        y1 = A rises with A alone and is wanted at or above 0, so it is in
        specification for A >= 0; y2 = B rises with B alone and is wanted at or
        below 0, so it is in specification for B <= 0. The sweet spot is
        therefore the quadrant A >= 0 and B <= 0, one quarter of the region.
        """
        y1 = [{"term": "Intercept", "coefficient": 0.0}, {"term": "A", "coefficient": 1.0}]
        y2 = [{"term": "Intercept", "coefficient": 0.0}, {"term": "B", "coefficient": 1.0}]
        plot = create_plot(
            "overlay",
            analysis_results={
                "optimization": {
                    "responses": [
                        {"name": "y1", "coefficients": y1, "low": 0.0, "high": 10.0},
                        {"name": "y2", "coefficients": y2, "low": -10.0, "high": 0.0},
                    ],
                },
            },
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        margin_layer = spec.panels[0].layers[0]
        assert margin_layer.name == "Sweet spot"

        # The layer holds the margin: how far inside its limits the nearest response is, which is
        # zero or more in the sweet spot. The 50-point grid spans [-1, 1] inclusive, so 25 of the
        # 50 values are <= 0 and 25 are >= 0: a quarter of the cells, plus the shared axes.
        margin = margin_layer.style["z_matrix"]
        x_grid = margin_layer.style["x_grid"]
        y_grid = margin_layer.style["y_grid"]
        for j, y_val in enumerate(y_grid):
            for i, x_val in enumerate(x_grid):
                expected_inside = x_val >= 0.0 and y_val <= 0.0
                is_inside = margin[j][i] >= 0.0
                assert is_inside == expected_inside, f"cell ({x_val:.3f}, {y_val:.3f})"

        assert spec.metadata["n_bounded_responses"] == 2
        assert spec.metadata["sweet_spot_empty"] is False
        assert spec.metadata["sweet_spot_fraction"] == pytest.approx(0.25, abs=0.02)

    def test_empty_sweet_spot_is_reported(self) -> None:
        """Specifications that cannot be met together report an empty region."""
        y1 = [{"term": "Intercept", "coefficient": 0.0}, {"term": "A", "coefficient": 1.0}]
        plot = create_plot(
            "overlay",
            analysis_results={
                "optimization": {
                    "responses": [
                        # A never exceeds +1 over the coded region, so a
                        # specification of 5 to 10 is unreachable everywhere.
                        {"name": "y1", "coefficients": y1, "low": 5.0, "high": 10.0},
                    ],
                },
            },
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.metadata["sweet_spot_empty"] is True
        assert spec.metadata["sweet_spot_fraction"] == 0.0


class TestRidgeTracePlotEdgeCases:
    def test_no_coefficients(self) -> None:
        plot = create_plot("ridge_trace")
        spec = plot.to_spec()
        assert "no coefficients" in spec.title.lower()

    def test_no_factors(self) -> None:
        plot = create_plot(
            "ridge_trace",
            analysis_results={"coefficients": [{"term": "Intercept", "coefficient": 1.0}]},
        )
        spec = plot.to_spec()
        assert "no factors" in spec.title.lower()

    def test_repeated_eigenvalues_still_trace(self) -> None:
        """Equal quadratic coefficients make B a multiple of the identity.

        Every eigenvalue is then the leading one. The multiplier is still
        unique above the spectrum, so the whole trace solves; this used to be
        the case that made ``B + mu*I`` singular at one point of a scan over
        mu, which the old implementation had to skip over.
        """
        coefficients = [
            {"term": "A", "coefficient": 1.0},
            {"term": "B", "coefficient": 1.0},
            {"term": "I(A ** 2)", "coefficient": 10.0},
            {"term": "I(B ** 2)", "coefficient": 10.0},
        ]
        plot = create_plot(
            "ridge_trace",
            analysis_results={"coefficients": coefficients},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "ridge_trace"
        assert len(spec.panels) == 2
        # All 30 radii produce a response trace.
        assert len(spec.panels[0].layers[0].data) == 30

    def test_zero_linear_terms_follow_the_flattest_direction(self) -> None:
        """With b = 0 the ridge runs along the leading eigenvector, not the center.

        This test previously asserted the trace stayed at the center for every
        radius. That was the old implementation showing: it solved
        ``(B + mu*I) x = -b/2``, got the zero vector for ``b = 0``, and could
        not rescale a zero vector onto the sphere, so it drew a flat line at
        the origin. The origin is not on the sphere of radius 1, so the plot
        was answering a different question from the one it asked.

        The surface here is ``5 - 2*A**2 - 3*B**2``. Its flattest direction is
        A, so the best point at radius r is ``(+/-r, 0)`` with response
        ``5 - 2*r**2``. That is what #208 made the plot show, by giving it the
        same solver ``optimize_responses(method="ridge_analysis")`` uses.
        """
        coefficients = [
            {"term": "Intercept", "coefficient": 5.0},
            {"term": "I(A ** 2)", "coefficient": -2.0},
            {"term": "I(B ** 2)", "coefficient": -3.0},
        ]
        plot = create_plot(
            "ridge_trace",
            analysis_results={"coefficients": coefficients},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()

        traces = {layer.name: layer.data for layer in spec.panels[1].layers}
        for row in traces["A"]:
            assert abs(row["coded_level"]) == pytest.approx(row["radius"], abs=1e-9)
        for row in traces["B"]:
            assert row["coded_level"] == pytest.approx(0.0, abs=1e-9)

        for row in spec.panels[0].layers[0].data:
            assert row["response"] == pytest.approx(5.0 - 2.0 * row["radius"] ** 2, abs=1e-9)


class TestSteepestAscentPathEdgeCases:
    def test_no_coefficients(self) -> None:
        plot = create_plot("steepest_ascent_path")
        spec = plot.to_spec()
        assert "no path data" in spec.title.lower()

    def test_coefficients_without_factors(self, coefficients_2f: list) -> None:
        """Coefficients present but no factor names derivable anywhere."""
        plot = create_plot(
            "steepest_ascent_path",
            analysis_results={"coefficients": coefficients_2f},
        )
        spec = plot.to_spec()
        assert "no path data" in spec.title.lower()

    def test_all_zero_linear_coefficients(self) -> None:
        coefficients = [
            {"term": "Intercept", "coefficient": 40.0},
            {"term": "A", "coefficient": 0.0},
            {"term": "B", "coefficient": 0.0},
        ]
        plot = create_plot(
            "steepest_ascent_path",
            analysis_results={"coefficients": coefficients},
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert "no path data" in spec.title.lower()

    def test_precomputed_path_with_empty_steps(self) -> None:
        plot = create_plot(
            "steepest_ascent_path",
            analysis_results={"steepest_path": {"direction": "ascent", "steps": []}},
        )
        spec = plot.to_spec()
        assert "no steps computed" in spec.title.lower()

    def test_a_path_of_several_responses_draws_a_line_for_each(self) -> None:
        """A compromise path predicts every response at each step, and the plot draws each (#798)."""
        models = {
            "y": {
                "coefficients": [{"term": "A", "coefficient": 2.0}, {"term": "B", "coefficient": 1.0}],
                "factor_names": ["A", "B"],
            },
            "cost": {
                "coefficients": [{"term": "Intercept", "coefficient": 5.0}, {"term": "B", "coefficient": 3.0}],
                "factor_names": ["A", "B"],
            },
        }
        path = steepest_path(models, n_steps=3, goal={"y": "maximize", "cost": "minimize"})
        spec = create_plot("steepest_ascent_path", analysis_results={"steepest_path": path}).to_spec()
        lines = spec.panels[0].layers
        assert [line.name for line in lines] == ["y", "cost"]
        assert [point["predicted"] for point in lines[1].data] == [
            step["predicted_responses"]["cost"] for step in path["steps"]
        ]
        assert spec.title == "Compromise Path"
        assert spec.panels[0].title == "Response Along Compromise Path"

    def test_actual_response_overlay(self) -> None:
        """Steps carrying actual_response add a scatter overlay of observations."""
        path = {
            "direction": "ascent",
            "direction_vector": {"A": 1.0},
            "step_size": 0.5,
            "steps": [
                {"step": 0, "coded": {"A": 0.0}, "predicted_response": 40.0, "actual_response": 39.5},
                {"step": 1, "coded": {"A": 0.5}, "predicted_response": 43.0},
                {"step": 2, "coded": {"A": 1.0}, "predicted_response": 46.0, "actual_response": 45.2},
            ],
        }
        plot = create_plot(
            "steepest_ascent_path",
            analysis_results={"steepest_path": path},
        )
        spec = plot.to_spec()
        resp_layers = spec.panels[0].layers
        assert len(resp_layers) == 2
        actual_layer = resp_layers[1]
        assert actual_layer.name == "Actual"
        # Only the two steps with actual_response contribute points
        assert len(actual_layer.data) == 2
        assert actual_layer.data[0]["actual"] == pytest.approx(39.5)


# ---------------------------------------------------------------------------
# Effect plot edge cases
# ---------------------------------------------------------------------------


class TestMainEffectsPlotEdgeCases:
    def test_infer_response_from_y_column(self, design_data_2f: list) -> None:
        """Without response_column the 'y' column is used as the response."""
        plot = create_plot("main_effects", design_data=design_data_2f)
        spec = plot.to_spec()
        assert spec.plot_type == "main_effects"
        assert "Mean y" in spec.panels[0].y_title

    def test_infer_response_falls_back_to_last_column(self) -> None:
        data = [
            {"A": -1, "B": -1, "conversion": 28},
            {"A": 1, "B": -1, "conversion": 36},
            {"A": -1, "B": 1, "conversion": 18},
            {"A": 1, "B": 1, "conversion": 31},
        ]
        plot = create_plot("main_effects", design_data=data, factors_to_plot=["A", "B"])
        spec = plot.to_spec()
        assert "Mean conversion" in spec.panels[0].y_title

    def test_response_column_not_in_data(self, design_data_2f: list) -> None:
        plot = create_plot("main_effects", design_data=design_data_2f, response_column="missing")
        spec = plot.to_spec()
        assert "no response column" in spec.title.lower()

    def test_unknown_factor_skipped(self, design_data_2f: list) -> None:
        plot = create_plot(
            "main_effects",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A", "Z"],
        )
        spec = plot.to_spec()
        # Z is not a data column: only A's panel is produced
        assert [panel.title for panel in spec.panels] == ["A"]

    def test_intercept_only_formula_falls_back_to_columns(self, design_data_2f: list) -> None:
        """A 'y ~ 1' formula yields no factor names; columns are used instead."""
        plot = create_plot(
            "main_effects",
            design_data=design_data_2f,
            response_column="y",
            analysis_results={"model_summary": {"formula": "y ~ 1"}},
        )
        spec = plot.to_spec()
        assert sorted(panel.title for panel in spec.panels) == ["A", "B"]


class TestMainEffectsPanels:
    """#1577: one panel per factor, on its own axis, the runs drawn, and a note where a middle average misleads."""

    @staticmethod
    def _dsd(n_center_points: int = 1) -> pd.DataFrame:
        """Return a six-factor definitive screening design, T in its own units, and a categorical factor."""
        factors = [Factor(name="T", low=195, high=205)] + [Factor(name=n, low=-1, high=1) for n in "BCDEF"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # its error degrees of freedom: not tested here
            design = generate_design(factors, design_type="dsd", n_center_points=n_center_points).design
        runs = design[[f.name for f in factors]].astype(float)
        runs["T"] = 200 + 5 * runs["T"]
        runs["S"] = (["x", "y"] * len(runs))[: len(runs)]
        runs["y"] = 3 + runs["B"] ** 2 + 0.1 * np.arange(len(runs))
        return runs

    def test_each_factor_has_its_own_category_axis_and_the_panels_share_the_response_axis(self) -> None:
        plot = create_plot("main_effects", design_data=self._dsd().to_dict("records"), response_column="y")
        layout = plot.to_plotly()["layout"]
        assert layout["xaxis"]["type"] == "category"  # 195, 200 and 205 as three settings, not a number line
        assert layout["xaxis7"]["type"] == "category"
        assert all(layout[f"yaxis{i}"]["matches"] == "y" for i in range(2, 8))
        lines = [trace for trace in plot.to_plotly()["data"] if trace["mode"] == "lines+markers"]
        assert lines[0]["x"] == ["195.0", "200.0", "205.0"]
        assert lines[-1]["x"] == ["x", "y"]

    def test_the_runs_are_drawn_behind_the_averages_and_named_once(self) -> None:
        runs = self._dsd()
        data = create_plot("main_effects", design_data=runs.to_dict("records"), response_column="y").to_plotly()["data"]
        points = [trace for trace in data if trace["name"] == "Runs"]
        assert len(points) == 7
        assert all(len(trace["y"]) == len(runs) for trace in points)
        assert [trace.get("showlegend") for trace in points] == [True] + [False] * 6
        assert data[0]["name"] == "Runs"  # first in each panel: drawn under its line

    def test_a_middle_average_that_holds_other_factors_squares_is_named(self) -> None:
        """With one center run, a DSD's middle runs hold more of the other factors' squares than its end runs."""
        spec = create_plot("main_effects", design_data=self._dsd().to_dict("records"), response_column="y").to_spec()
        assert [panel.title for panel in spec.panels] == ["T *", "B *", "C *", "D *", "E *", "F *", "S"]
        assert "* the middle average holds other factors' squares" in spec.title

    def test_a_full_three_level_factorial_has_no_note(self) -> None:
        grid = [{"A": a, "B": b, "y": a + b * b} for a in (-1, 0, 1) for b in (-1, 0, 1)]
        spec = create_plot("main_effects", design_data=grid, response_column="y").to_spec()
        assert ([panel.title for panel in spec.panels], spec.title) == (["A", "B"], "Main Effects Plot")

    def test_echarts_names_each_category_once_and_shares_the_response_range(self) -> None:
        option = create_plot(
            "main_effects", design_data=self._dsd().to_dict("records"), response_column="y"
        ).to_echarts()
        assert option["xAxis"][0]["data"] == ["195.0", "200.0", "205.0"]
        assert len({(axis["min"], axis["max"]) for axis in option["yAxis"]}) == 1

    def test_an_interaction_at_the_middle_is_named_too(self) -> None:
        """A's middle runs hold B*C at +1 alone, its end runs at 0 on average: the bend may be B*C's."""
        ends = [{"A": a, "B": b, "C": c} for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        middle = [{"A": 0, "B": 1, "C": 1}, {"A": 0, "B": -1, "C": -1}]
        runs = [{**run, "y": float(i)} for i, run in enumerate(ends + middle)]
        spec = create_plot("main_effects", design_data=runs, response_column="y").to_spec()
        assert [panel.title for panel in spec.panels] == ["A *", "B", "C"]
        assert "squares or interactions" in spec.title

    def test_columns_that_are_not_factors_add_no_note(self) -> None:
        grid = pd.DataFrame([{"A": a, "B": b, "y": a + b * b} for a in (-1, 0, 1) for b in (-1, 0, 1)])
        grid["y2"] = np.random.default_rng(0).normal(size=len(grid))  # a second response: many levels
        grid["RunOrder"] = np.random.default_rng(1).permutation(len(grid))
        named = create_plot(
            "main_effects", design_data=grid.to_dict("records"), response_column="y", factors_to_plot=["A", "B"]
        )
        assert [panel.title for panel in named.to_spec().panels] == ["A", "B"]
        found = create_plot("main_effects", design_data=grid.drop(columns="y2").to_dict("records"), response_column="y")
        assert [panel.title for panel in found.to_spec().panels] == ["A", "B"], "the run order is not a factor"

    def test_only_the_runs_with_a_result_say_what_an_average_holds(self) -> None:
        """B's middle runs, all at A = 0, are the ones without a result: A's middle average holds no B squared."""
        grid = [{"A": a, "B": b, "y": a + b} for a in (-1, 0, 1) for b in (-1, 0, 1)]
        grid += [{"A": 0, "B": 0, "y": float("nan")}] * 3
        spec = create_plot("main_effects", design_data=grid, response_column="y").to_spec()
        assert [panel.title for panel in spec.panels] == ["A", "B"]

    def test_a_negative_zero_is_the_middle_level(self) -> None:
        grid = [{"A": -0.0 if i % 2 else 0.0, "B": b, "y": float(b + i)} for i, b in enumerate((-1, 1, -1, 1))]
        grid += [{"A": a, "B": b, "y": a + b} for a in (-1, 1) for b in (-1, 1)]
        line = next(
            layer
            for layer in create_plot("main_effects", design_data=grid, response_column="y").to_spec().panels[0].layers
            if layer.name == "A"
        )
        assert [point["level"] for point in line.data] == ["-1.0", "0.0", "1.0"]

    def test_a_grid_names_each_factor_once_and_grows_with_its_rows(self) -> None:
        runs = self._dsd().drop(columns="S")  # whose labels are not balanced over the levels, which an axis would say
        plot = create_plot("main_effects", design_data=runs.to_dict("records"), response_column="y")
        assert {panel.x_title for panel in plot.to_spec().panels} == {""}, "the panel's title names its factor"
        assert plot.to_plotly()["layout"]["height"] == 600  # six panels: two rows of four


class TestInteractionPlotEdgeCases:
    def test_the_settings_are_in_order_whichever_line_reaches_them_first(self) -> None:
        """The center runs make a line of their own, which has only the middle setting (#1689's review)."""
        runs = [{"A": a, "B": b, "y": a + b} for a in (-1, 1) for b in (-1, 1)] + [{"A": 0, "B": 0, "y": 0}] * 3
        plot = create_plot("interaction", design_data=runs, response_column="y", factors_to_plot=["A", "B"])
        assert plot.to_plotly()["layout"]["xaxis"]["categoryarray"] == ["-1", "0", "1"]
        assert plot.to_echarts()["xAxis"]["data"] == ["-1", "0", "1"]

    def test_panels_that_share_the_response_axis_match_the_first_of_them(self) -> None:
        line = LayerSpec(
            mark=MarkType.line, data=[{"x": 0, "y": 1}, {"x": 1, "y": 2}], x=Encoding(field="x"), y=Encoding(field="y")
        )
        panels = [
            PanelSpec(layers=[line]),
            *[PanelSpec(layers=[line], backend_hints={"share_y": True}) for _ in range(2)],
        ]
        layout = PlotlyAdapter().render(ChartSpec(panels=panels, layout="grid", columns=3))["layout"]
        assert "matches" not in layout["yaxis2"]
        assert layout["yaxis3"]["matches"] == "y2"

    def test_no_data(self) -> None:
        plot = create_plot("interaction")
        spec = plot.to_spec()
        assert "no data" in spec.title.lower()

    def test_bad_response_column(self, design_data_2f: list) -> None:
        plot = create_plot(
            "interaction",
            design_data=design_data_2f,
            response_column="missing",
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert "no response column" in spec.title.lower()

    def test_factors_not_in_data(self, design_data_2f: list) -> None:
        plot = create_plot(
            "interaction",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A", "Z"],
        )
        spec = plot.to_spec()
        assert "not in data" in spec.title.lower()

    def test_infer_response_from_y_column(self, design_data_2f: list) -> None:
        plot = create_plot(
            "interaction",
            design_data=design_data_2f,
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert spec.plot_type == "interaction"
        assert "Mean y" in spec.panels[0].y_title

    def test_infer_response_falls_back_to_last_column(self) -> None:
        data = [
            {"A": -1, "B": -1, "conversion": 28},
            {"A": 1, "B": -1, "conversion": 36},
            {"A": -1, "B": 1, "conversion": 18},
            {"A": 1, "B": 1, "conversion": 31},
        ]
        plot = create_plot("interaction", design_data=data, factors_to_plot=["A", "B"])
        spec = plot.to_spec()
        assert "Mean conversion" in spec.panels[0].y_title


class TestPerturbationPlotEdgeCases:
    def test_no_coefficients(self) -> None:
        plot = create_plot("perturbation")
        spec = plot.to_spec()
        assert "no coefficients" in spec.title.lower()

    def test_no_factors(self) -> None:
        plot = create_plot(
            "perturbation",
            analysis_results={"coefficients": [{"term": "Intercept", "coefficient": 1.0}]},
        )
        spec = plot.to_spec()
        assert "no factors" in spec.title.lower()

    def test_quadratic_term_with_hold_values(self, quadratic_coefficients: list) -> None:
        """Quadratic I(A ** 2) terms curve the sweep; the other factor sits at its hold value, square included.

        For factor A at the sweep endpoints, with B held at 0.5:
        y(-1) = 80 - 5 - 3*0.5 - 4 - 2.5*0.25 + 1.5*(-1)*0.5 = 68.125
        y(+1) = 80 + 5 - 3*0.5 - 4 - 2.5*0.25 + 1.5*(+1)*0.5 = 79.625
        The held factor's own square, I(B ** 2), is part of the model at the hold point (#1574).
        """
        plot = create_plot(
            "perturbation",
            analysis_results={"coefficients": quadratic_coefficients},
            factors_to_plot=["A", "B"],
            hold_values={"B": 0.5},
        )
        spec = plot.to_spec()
        layer_a = next(layer for layer in spec.panels[0].layers if layer.name == "A")
        assert layer_a.data[0]["predicted"] == pytest.approx(68.125)
        assert layer_a.data[-1]["predicted"] == pytest.approx(79.625)

    def test_every_trace_passes_through_the_prediction_at_the_hold_point(self) -> None:
        """Three factors held away from the center: each trace, at its own hold value, reads the same response."""
        levels = np.linspace(-1, 1, 50)
        hold = {"A": float(levels[40]), "B": float(levels[8]), "C": float(levels[30])}
        coefficients = [
            {"term": "Intercept", "coefficient": 400.0},
            {"term": "A", "coefficient": 20.0},
            {"term": "B", "coefficient": -12.0},
            {"term": "C", "coefficient": 8.0},
            {"term": "I(A ** 2)", "coefficient": -15.0},
            {"term": "I(B ** 2)", "coefficient": 9.0},
            {"term": "I(C ** 2)", "coefficient": -30.0},
            {"term": "A:B", "coefficient": 6.0},
            {"term": "A:C", "coefficient": -4.0},
            {"term": "B:C", "coefficient": 11.0},
        ]
        a, b, c = hold.values()
        at_hold = 400 + 20 * a - 12 * b + 8 * c - 15 * a**2 + 9 * b**2 - 30 * c**2 + 6 * a * b - 4 * a * c + 11 * b * c
        spec = create_plot(
            "perturbation",
            analysis_results={"coefficients": coefficients},
            factors_to_plot=["A", "B", "C"],
            hold_values=hold,
        ).to_spec()
        for layer, position in zip(spec.panels[0].layers, (40, 8, 30), strict=True):
            assert layer.data[position]["coded_level"] == pytest.approx(hold[layer.name])
            assert layer.data[position]["predicted"] == pytest.approx(at_hold)
        assert "Deviation from Center" not in spec.panels[0].x_title

    def test_a_term_belongs_to_the_factor_it_names_not_to_one_whose_name_it_contains(self) -> None:
        """Factors A and AB: the square of AB is not A's, so A's trace is a straight line."""
        coefficients = [
            {"term": "Intercept", "coefficient": 2.0},
            {"term": "A", "coefficient": 1.0},
            {"term": "AB", "coefficient": 0.5},
            {"term": "I(AB ** 2)", "coefficient": 10.0},
        ]
        spec = create_plot(
            "perturbation", analysis_results={"coefficients": coefficients}, factors_to_plot=["A", "AB"]
        ).to_spec()
        trace = next(layer for layer in spec.panels[0].layers if layer.name == "A")
        assert all(point["predicted"] == pytest.approx(2.0 + point["coded_level"]) for point in trace.data)
        assert "Deviation from Center" in spec.panels[0].x_title  # nothing held away from the center

    def test_hold_values_that_read_as_actual_units_warn(self, quadratic_coefficients: list) -> None:
        """A hold value of 180 is not a coded level: the plot would extrapolate the model 180 half-ranges out."""
        results = {"coefficients": quadratic_coefficients}
        with pytest.warns(UserWarning, match=r"hold_values are in coded units.*'B': 180"):
            create_plot("perturbation", analysis_results=results, hold_values={"B": 180})
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # an axial distance is a coded level
            create_plot("perturbation", analysis_results=results, hold_values={"B": 1.682})


class TestBoxPlotsRefuseABlend:
    """A Scheffe model's components sum to 1: a plot over the coded box would draw negative proportions (#1576)."""

    SCHEFFE: list[dict[str, Any]] = [  # noqa: RUF012
        {"term": "x1", "coefficient": 15.0},
        {"term": "x2", "coefficient": 8.0},
        {"term": "x3", "coefficient": 6.0},
        {"term": "x1:x2", "coefficient": 10.0},
        {"term": "x1:x3", "coefficient": 22.0},
        {"term": "x2:x3", "coefficient": 4.0},
    ]

    @pytest.mark.parametrize("plot_type", ["contour", "surface_3d", "perturbation"])
    def test_a_scheffe_model_is_refused(self, plot_type: str) -> None:
        plot = create_plot(
            plot_type, analysis_results={"coefficients": self.SCHEFFE}, factors_to_plot=["x1", "x2", "x3"][:2]
        )
        with pytest.raises(ValueError, match=r"Scheffe model of a blend.*ternary plot"):
            plot.to_spec()

    def test_a_special_cubic_blend_is_refused_too(self) -> None:
        cubic = [*self.SCHEFFE, {"term": "x1:x2:x3", "coefficient": 30.0}]
        plot = create_plot("contour", analysis_results={"coefficients": cubic}, factors_to_plot=["x1", "x2"])
        with pytest.raises(ValueError, match="Scheffe model of a blend"):
            plot.to_spec()

    @pytest.mark.parametrize("coding", ["coded", "actual"])
    def test_a_process_model_without_an_intercept_is_drawn(self, coding: str) -> None:
        """Y = A + 2B + AB has the form of a Scheffe model, and its fit says that it is not one."""
        runs = pd.DataFrame([(a, b, a + 2 * b + a * b) for a in (-1.0, 1.0) for b in (-1.0, 1.0)] * 2)
        runs.columns = ["A", "B", "y"]
        fit = analyze_experiment(
            runs, response_column="y", model="y ~ A*B - 1", coding=coding, analysis_type="coefficients"
        )
        spec = create_plot("contour", analysis_results=fit, factors_to_plot=["A", "B"]).to_spec()
        style = next(layer.style for layer in spec.panels[0].layers if "z_matrix" in layer.style)
        a, b = np.meshgrid(style["x_grid"], style["y_grid"])
        np.testing.assert_allclose(style["z_matrix"], a + 2 * b + a * b, atol=1e-9)

    @pytest.mark.filterwarnings("ignore")  # an intercept beside components that sum to 1 is one term too many
    @pytest.mark.parametrize("plot_type", ["contour", "perturbation", "ridge_trace"])
    def test_a_coded_fit_to_blends_is_refused(self, plot_type: str) -> None:
        """It was drawn over the cube of coded settings, most of which are no blend."""
        blends = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (0.4, 0.3, 0.3)]
        runs = pd.DataFrame(blends, columns=["x1", "x2", "x3"]).assign(y=[10.0, 5, 8, 9, 12, 7, 9])
        fit = analyze_experiment(runs, response_column="y", model="main_effects", analysis_type="coefficients")
        assert fit["coding"] == "coded"
        with pytest.raises(ValueError, match=r"another fit to blends.*ternary plot"):
            create_plot(plot_type, analysis_results=fit, factors_to_plot=["x1", "x2"]).to_spec()

    def test_visualize_doe_refuses_it(self) -> None:
        with pytest.raises(ValueError, match="Scheffe model of a blend"):
            visualize_doe(
                plot_type="contour", analysis_results={"coefficients": self.SCHEFFE}, factors_to_plot=["x1", "x2"]
            )

    @pytest.mark.parametrize(
        "extra", [{"term": "Intercept", "coefficient": 40.0}, {"term": "I(x1 ** 2)", "coefficient": -3.0}]
    )
    def test_a_model_with_an_intercept_or_a_square_is_drawn(self, extra: dict[str, Any]) -> None:
        """Interactions without squares, or squares without an intercept: not the form of a blend."""
        plot = create_plot(
            "contour", analysis_results={"coefficients": [extra, *self.SCHEFFE]}, factors_to_plot=["x1", "x2"]
        )
        assert plot.to_spec().panels


# ---------------------------------------------------------------------------
# Significance plot edge cases
# ---------------------------------------------------------------------------


class TestHalfNormalPlotEdgeCases:
    def test_empty_effects(self) -> None:
        plot = create_plot("half_normal", analysis_results={"effects": {}})
        spec = plot.to_spec()
        assert "no effects data" in spec.title.lower()

    def test_single_effect(self) -> None:
        plot = create_plot("half_normal", analysis_results={"effects": {"A": 5.0}})
        spec = plot.to_spec()
        assert spec.plot_type == "half_normal"
        ref_layer = spec.panels[0].layers[1]
        # From the origin, with the pseudo standard error of the one effect as its slope: 1.5 times its size
        assert ref_layer.data[0] == {"quantile": 0, "abs_effect": 0}
        assert ref_layer.data[1]["abs_effect"] / ref_layer.data[1]["quantile"] == pytest.approx(7.5)

    def test_all_but_one_significant(self, lenth_data: dict) -> None:
        """However few effects are inactive, the line is the analysis's: from the origin, with its PSE as slope."""
        lenth = dict(lenth_data)
        lenth["effects"] = [{"term": "A", "effect": 8.0, "active_ME": True}]
        plot = create_plot(
            "half_normal",
            analysis_results={"effects": {"A": 8.0, "B": -4.0}, "lenth_method": lenth},
        )
        spec = plot.to_spec()
        ref_layer = spec.panels[0].layers[1]
        assert ref_layer.data[0]["abs_effect"] == 0
        assert ref_layer.data[1]["abs_effect"] / ref_layer.data[1]["quantile"] == pytest.approx(lenth["PSE"])

    def test_lenth_without_me_key(self) -> None:
        """A lenth dict without ME produces no threshold annotation."""
        plot = create_plot(
            "half_normal",
            analysis_results={
                "effects": {"A": 8.0, "B": -4.0},
                "lenth_method": {"effects": [{"term": "A", "effect": 8.0, "active_ME": True}]},
            },
        )
        spec = plot.to_spec()
        assert len(spec.panels[0].annotations) == 0


class TestDanielPlotEdgeCases:
    def test_empty_effects(self) -> None:
        plot = create_plot("daniel", analysis_results={"effects": {}})
        spec = plot.to_spec()
        assert "no effects data" in spec.title.lower()

    def test_single_effect(self) -> None:
        plot = create_plot("daniel", analysis_results={"effects": {"A": 5.0}})
        spec = plot.to_spec()
        assert spec.plot_type == "daniel"
        ref_layer = spec.panels[0].layers[1]
        # Through the origin, with the pseudo standard error of the one effect as its slope
        assert [row["quantile"] for row in ref_layer.data] == pytest.approx([-1.1, 1.1])
        assert [row["effect"] for row in ref_layer.data] == pytest.approx([-8.25, 8.25])


class TestParetoPlotEdgeCases:
    def test_lenth_with_only_me(self, two_factor_effects: dict) -> None:
        plot = create_plot(
            "pareto",
            analysis_results={"effects": two_factor_effects, "lenth_method": {"ME": 3.0}},
        )
        spec = plot.to_spec()
        assert len(spec.panels[0].annotations) == 1

    def test_lenth_with_only_sme(self, two_factor_effects: dict) -> None:
        plot = create_plot(
            "pareto",
            analysis_results={"effects": two_factor_effects, "lenth_method": {"SME": 5.0}},
        )
        spec = plot.to_spec()
        anns = spec.panels[0].annotations
        assert len(anns) == 1
        assert "SME" in (anns[0].label or "")

    def test_std_errors_with_no_matching_terms(self, two_factor_effects: dict) -> None:
        """A std-error dict that matches no term yields no error bars."""
        plot = create_plot(
            "pareto",
            analysis_results={
                "effects": two_factor_effects,
                "effect_std_errors": {"Z": 1.0},
            },
        )
        assert [bar["error"] for bar in _pareto_bars(plot.to_spec())] == [None, None, None]


# ---------------------------------------------------------------------------
# Diagnostic plot edge cases
# ---------------------------------------------------------------------------


class TestDiagnosticPlotEdgeCases:
    @pytest.mark.parametrize(
        "plot_type",
        [
            "residuals_vs_fitted",
            "normal_probability",
            "residuals_vs_order",
        ],
    )
    def test_empty_diagnostics_guard(self, plot_type: str) -> None:
        plot = create_plot(plot_type, analysis_results={})
        spec = plot.to_spec()
        assert "no data" in spec.title.lower()


class TestBoxCoxPlotEdgeCases:
    def test_insufficient_values(self) -> None:
        data = [{"y": 5.0}, {"y": 6.0}]
        plot = create_plot("box_cox", design_data=data, response_column="y")
        spec = plot.to_spec()
        assert "The model leaves 1 residual degree of freedom" in spec.metadata["reason"]
        assert spec.panels == []

    def test_a_run_without_a_response_is_left_out_of_the_profile(self) -> None:
        # #1679: its NaN made every log-likelihood NaN, and the optimal lambda the grid's first, -3.
        data = [{"y": y} for y in (28.0, 36.0, 18.0, 31.0, 27.0, 29.0, 26.0)]
        with_a_gap = create_plot("box_cox", design_data=[*data, {"y": None}], response_column="y").to_spec()
        without = create_plot("box_cox", design_data=data, response_column="y").to_spec()
        assert with_a_gap.metadata == without.metadata
        assert with_a_gap.metadata["optimal_lambda"] > -3

    def test_non_positive_response(self) -> None:
        data = [{"y": 5.0}, {"y": 0.0}, {"y": 6.0}, {"y": 7.0}]
        plot = create_plot("box_cox", design_data=data, response_column="y")
        spec = plot.to_spec()
        assert "requires all positive" in spec.title.lower()

    def test_the_residuals_alone_do_not_hold_the_model(self, residual_diagnostics: dict) -> None:
        """EX8-01: the response rebuilt as fitted + residuals was profiled about its mean, with no model."""
        plot = create_plot("box_cox", analysis_results={"residual_diagnostics": residual_diagnostics})
        assert "pass design_data with the response column" in plot.to_spec().title

    def test_a_response_that_does_not_vary_has_no_profile(self) -> None:
        """Every power fits it exactly, so the likelihood has no maximum (EX5-23, #1969)."""
        spec = create_plot("box_cox", design_data=[{"y": 5.0}] * 6, response_column="y").to_spec()
        assert "The model fits every run exactly" in spec.metadata["reason"]
        assert spec.panels == []

    def test_response_column_missing_from_design_data(self) -> None:
        """A response column absent from the design columns yields no values."""
        data = [{"z": 5.0}, {"z": 6.0}, {"z": 7.0}]
        plot = create_plot("box_cox", design_data=data, response_column="y")
        spec = plot.to_spec()
        assert "insufficient data" in spec.title.lower()

    def test_mismatched_fitted_and_residual_lengths(self) -> None:
        plot = create_plot(
            "box_cox",
            analysis_results={
                "residual_diagnostics": {
                    "fitted_values": [10.0, 11.0, 12.0],
                    "residuals": [0.5, -0.5],
                },
            },
        )
        spec = plot.to_spec()
        assert "insufficient data" in spec.title.lower()


# ---------------------------------------------------------------------------
# Surface plot edge cases
# ---------------------------------------------------------------------------


class TestSurfacePlotEdgeCases:
    def test_contour_no_coefficients(self) -> None:
        plot = create_plot("contour")
        spec = plot.to_spec()
        assert "no coefficients" in spec.title.lower()

    def test_contour_single_factor(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A"],
        )
        spec = plot.to_spec()
        assert "need at least 2" in spec.title.lower()

    def test_surface_3d_no_coefficients(self) -> None:
        plot = create_plot("surface_3d")
        spec = plot.to_spec()
        assert "no coefficients" in spec.title.lower()

    def test_surface_3d_single_factor(self, coefficients_2f: list) -> None:
        plot = create_plot(
            "surface_3d",
            analysis_results={"coefficients": coefficients_2f},
            factors_to_plot=["A"],
        )
        spec = plot.to_spec()
        assert "need at least 2" in spec.title.lower()

    def test_no_scatter_overlay_when_rows_lack_plotted_factors(
        self,
        coefficients_2f: list,
    ) -> None:
        """Design rows without the plotted factor columns produce no overlay."""
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            design_data=[{"X": 1.0, "y": 2.0}],
            response_column="y",
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert len(spec.panels[0].layers) == 1

    def test_hover_with_non_numeric_values(self, coefficients_2f: list) -> None:
        """Non-numeric factor and response values fall back to str() in hover."""
        design_data = [
            {"A": -1, "B": -1, "batch": "low", "y": "n/a"},
            {"A": 1, "B": 1, "batch": "high", "y": "n/a"},
        ]
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            design_data=design_data,
            response_column="y",
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        scatter = spec.panels[0].layers[1]
        hover = scatter.data[0]["hover"]
        assert "batch: low" in hover
        assert "y: n/a" in hover

    def test_overlay_without_response_column(self, coefficients_2f: list) -> None:
        """Design points without a response column omit the response field."""
        design_data = [{"A": -1, "B": -1}, {"A": 1, "B": 1}]
        plot = create_plot(
            "contour",
            analysis_results={"coefficients": coefficients_2f},
            design_data=design_data,
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        scatter = spec.panels[0].layers[1]
        assert len(scatter.data) == 2
        assert all("response" not in point for point in scatter.data)
        assert "A" in scatter.data[0]["hover"]


class TestPredictionVarianceEdgeCases:
    def test_no_design_data(self) -> None:
        plot = create_plot("prediction_variance")
        spec = plot.to_spec()
        assert "no design data" in spec.title.lower()

    def test_single_factor(self, design_data_2f: list) -> None:
        plot = create_plot(
            "prediction_variance",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A"],
        )
        spec = plot.to_spec()
        assert "need at least 2" in spec.title.lower()

    def test_three_factor_design_with_hold_values(self, design_data_3f: list) -> None:
        """The third (non-plotted) factor is held at its hold value.

        Factors are derived from the data columns so that the model matrix
        includes C, which is then pinned at 0.5 while A and B are swept.
        """
        plot = create_plot(
            "prediction_variance",
            design_data=design_data_3f,
            response_column="y",
            hold_values={"C": 0.5},
        )
        spec = plot.to_spec()
        assert spec.plot_type == "prediction_variance"
        z = spec.panels[0].layers[0].style["z_matrix"]
        assert len(z) == 40
        assert len(z[0]) == 40


# ---------------------------------------------------------------------------
# Design quality plot edge cases
# ---------------------------------------------------------------------------


class TestFDSPlotEdgeCases:
    def test_no_design_data(self) -> None:
        plot = create_plot("fds_plot")
        spec = plot.to_spec()
        assert "no design data" in spec.title.lower()

    def test_factors_to_plot_does_not_shrink_the_design(self, design_data_2f: list) -> None:
        """The FDS curve belongs to the whole design, whatever factors_to_plot says."""
        plot = create_plot(
            "fds_plot",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A"],
        )
        spec = plot.to_spec()
        assert spec.metadata["n_factors"] == 2


class TestPowerCurvePlotEdgeCases:
    def test_no_design_information(self) -> None:
        plot = create_plot("power_curve")
        spec = plot.to_spec()
        assert "no design information" in spec.title.lower()

    def test_design_info_from_model_summary(self) -> None:
        plot = create_plot(
            "power_curve",
            analysis_results={"model_summary": {"n_obs": 8, "n_params": 4}},
        )
        spec = plot.to_spec()
        assert spec.plot_type == "power_curve"
        assert spec.metadata["n_runs"] == 8
        assert spec.metadata["n_terms"] == 4
        assert spec.metadata["residual_df"] == 4

    def test_model_summary_with_zero_counts(self) -> None:
        plot = create_plot(
            "power_curve",
            analysis_results={"model_summary": {"n_obs": 0, "n_params": 0}},
        )
        spec = plot.to_spec()
        assert "no design information" in spec.title.lower()


# ---------------------------------------------------------------------------
# Cube and square plot edge cases
# ---------------------------------------------------------------------------


class TestCubePlotEdgeCases:
    def test_no_data_source(self) -> None:
        plot = create_plot("cube_plot", factors_to_plot=["A", "B", "C"])
        spec = plot.to_spec()
        assert "cannot compute vertex values" in spec.title.lower()

    def test_raw_data_fallback_with_missing_vertex(self, design_data_3f: list) -> None:
        """A vertex absent from the raw data gets a NaN value."""
        # Drop the (-1, -1, -1) run: the first product([-1, 1], repeat=3) vertex
        data = design_data_3f[1:]
        plot = create_plot(
            "cube_plot",
            design_data=data,
            response_column="y",
            factors_to_plot=["A", "B", "C"],
        )
        spec = plot.to_spec()
        vertices = spec.metadata["vertices"]
        assert vertices[0]["levels"] == [-1, -1, -1]
        assert math.isnan(vertices[0]["value"])
        # The remaining vertices are still populated
        assert all(not math.isnan(v["value"]) for v in vertices[1:])

    def test_raw_data_missing_factor_column(self, design_data_2f: list) -> None:
        """Design data lacking the C column cannot supply vertex values."""
        plot = create_plot(
            "cube_plot",
            design_data=design_data_2f,
            response_column="y",
            factors_to_plot=["A", "B", "C"],
        )
        spec = plot.to_spec()
        assert "cannot compute vertex values" in spec.title.lower()


class TestSquarePlotEdgeCases:
    def test_no_data_source(self) -> None:
        plot = create_plot("square_plot", factors_to_plot=["A", "B"])
        spec = plot.to_spec()
        assert "cannot compute vertex values" in spec.title.lower()

    def test_raw_data_fallback_with_missing_vertex(self, design_data_2f: list) -> None:
        """A vertex absent from the raw data gets a NaN value."""
        data = [r for r in design_data_2f if not (r["A"] == -1 and r["B"] == -1)]
        plot = create_plot(
            "square_plot",
            design_data=data,
            response_column="y",
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        vertices = spec.metadata["vertices"]
        assert vertices[0]["levels"] == [-1, -1]
        assert math.isnan(vertices[0]["value"])
        assert all(not math.isnan(v["value"]) for v in vertices[1:])

    def test_raw_data_missing_factor_column(self) -> None:
        """Design data lacking the B column cannot supply vertex values."""
        data = [{"A": -1, "y": 10.0}, {"A": 1, "y": 12.0}]
        plot = create_plot(
            "square_plot",
            design_data=data,
            response_column="y",
            factors_to_plot=["A", "B"],
        )
        spec = plot.to_spec()
        assert "cannot compute vertex values" in spec.title.lower()


# ---------------------------------------------------------------------------
# Registry factor-name inference edge cases
# ---------------------------------------------------------------------------


class TestFactorNameInference:
    def test_formula_without_design_data_uses_blocklist(self) -> None:
        """With no design data the static reserved-word blocklist applies."""
        plot = create_plot(
            "pareto",
            analysis_results={
                "effects": {"A": 1.0, "B": -2.0},
                "model_summary": {"formula": "y ~ A + np.power(B, 2) + I(A ** 2)"},
            },
        )
        names = plot._get_factor_names()
        assert "A" in names
        assert "B" in names
        for noise in ("np", "power", "I"):
            assert noise not in names

    def test_design_data_with_only_response_column(self) -> None:
        plot = create_plot(
            "pareto",
            analysis_results={"effects": {}},
            design_data=[{"y": 1.0}],
            response_column="y",
        )
        assert plot._get_factor_names() == []

    def test_formula_without_tilde_falls_back_to_design_data(self) -> None:
        plot = create_plot(
            "pareto",
            analysis_results={
                "effects": {"A": 1.0},
                "model_summary": {"formula": "not-a-formula"},
            },
            design_data=[{"A": -1, "y": 0.0}],
            response_column="y",
        )
        assert plot._get_factor_names() == ["A"]


# ---------------------------------------------------------------------------
# Three-dimensional plots in Plotly: the scene's axes, and what a wireframe draws
# ---------------------------------------------------------------------------


class TestThreeDimensionalPlotly:
    def test_a_cube_titles_the_scene_s_axes_with_its_factors(self, coefficients_3f: list) -> None:
        """A 3D trace reads its axes from layout.scene; a title in layout.xaxis is never drawn."""
        plot = create_plot(
            "cube_plot", analysis_results={"coefficients": coefficients_3f}, factors_to_plot=["A", "B", "C"]
        )
        scene = plot.to_plotly()["layout"]["scene"]
        assert [scene[axis]["title"]["text"] for axis in ("xaxis", "yaxis", "zaxis")] == ["A", "B", "C"]

    def test_a_surface_titles_its_response_axis_too(self, quadratic_coefficients: list) -> None:
        plot = create_plot(
            "surface_3d", analysis_results={"coefficients": quadratic_coefficients}, factors_to_plot=["A", "B"]
        )
        scene = plot.to_plotly()["layout"]["scene"]
        assert [scene[axis]["title"]["text"] for axis in ("xaxis", "yaxis", "zaxis")] == ["A", "B", "Response"]

    def test_a_cube_s_edges_are_lines_and_its_corners_are_points_with_their_values(self, coefficients_3f: list) -> None:
        """No line joins the corners in the order they are listed, across the cube."""
        plot = create_plot(
            "cube_plot", analysis_results={"coefficients": coefficients_3f}, factors_to_plot=["A", "B", "C"]
        )
        edges, corners = plot.to_plotly()["data"]
        assert (edges["name"], edges["mode"]) == ("Edges", "lines")
        assert edges["line"]["width"] == 3
        assert edges["line"]["color"] != "#E5E7EB", "seen on a white page"
        assert (corners["name"], corners["mode"]) == ("Vertices", "markers+text")
        assert corners["marker"]["size"] == 8
        assert len(corners["text"]) == 8

    def test_a_corner_s_value_is_written_to_four_significant_figures(self) -> None:
        coefficients = [{"term": "Intercept", "coefficient": 1234.5678}, {"term": "A", "coefficient": 0.001234}]
        plot = create_plot(
            "cube_plot", analysis_results={"coefficients": coefficients}, factors_to_plot=["A", "B", "C"]
        )
        texts = {vertex["text"] for vertex in plot.to_spec().panels[0].layers[1].data}
        assert texts == {"1235"}
        small = [{"term": "Intercept", "coefficient": 0.0}, {"term": "A", "coefficient": 0.00123456}]
        plot = create_plot("cube_plot", analysis_results={"coefficients": small}, factors_to_plot=["A", "B", "C"])
        assert {vertex["text"] for vertex in plot.to_spec().panels[0].layers[1].data} == {"-0.001235", "0.001235"}

    @pytest.mark.parametrize(
        ("value", "written"),
        [
            (12345.6, "12350"),
            (1234567.0, "1235000"),
            (0.0000123456, "0.00001235"),
            (85.0, "85"),
            (-0.5, "-0.5"),
            (0.0, "0"),
        ],
    )
    def test_a_corner_s_value_is_written_in_full_never_with_an_exponent(self, value: float, written: str) -> None:
        plot = create_plot(
            "cube_plot",
            analysis_results={"coefficients": [{"term": "Intercept", "coefficient": value}]},
            factors_to_plot=["A", "B", "C"],
        )
        assert {vertex["text"] for vertex in plot.to_spec().panels[0].layers[1].data} == {written}

    def test_a_wireframe_layer_that_says_nothing_of_its_style_draws_lines_and_points(self) -> None:
        from process_improve.visualization.adapters.plotly_adapter import PlotlyAdapter
        from process_improve.visualization.spec import ChartSpec, Encoding, LayerSpec, PanelSpec
        from process_improve.visualization.types import MarkType

        rows = [{"x": 0.0, "y": 0.0, "z": 0.0}, {"x": 1.0, "y": 1.0, "z": 1.0}]
        layer = LayerSpec(
            mark=MarkType.wireframe, data=rows, x=Encoding(field="x"), y=Encoding(field="y"), z=Encoding(field="z")
        )
        figure = PlotlyAdapter().render(ChartSpec(panels=[PanelSpec(layers=[layer])]))
        assert figure["data"][0]["mode"] == "lines+markers", "no row has text to write"

    def test_a_wireframe_layer_with_neither_lines_nor_points_nor_text_draws_none(self) -> None:
        """Plotly refuses an empty mode: its word for a trace that draws nothing is ``none``."""
        from process_improve.visualization.adapters.plotly_adapter import PlotlyAdapter
        from process_improve.visualization.spec import ChartSpec, Encoding, LayerSpec, PanelSpec
        from process_improve.visualization.types import MarkType

        layer = LayerSpec(
            mark=MarkType.wireframe,
            data=[{"x": 0.0, "y": 0.0, "z": 0.0}],
            x=Encoding(field="x"),
            y=Encoding(field="y"),
            z=Encoding(field="z"),
            style={"width": 0, "size": 0},
        )
        figure = PlotlyAdapter().render(ChartSpec(panels=[PanelSpec(layers=[layer])]))
        assert figure["data"][0]["mode"] == "none"


class TestColourMaps:
    """The Scientific colour maps a surface is drawn in."""

    @pytest.mark.parametrize("name", list(COLOR_MAPS))
    def test_a_map_is_nine_colours_and_low_fades_into_the_page(self, name: str) -> None:
        light, dark = colorscale(name), colorscale(name, dark_page=True)
        assert [at for at, _ in light] == [i / 8 for i in range(9)]
        assert [colour for _, colour in dark] == COLOR_MAPS[name]
        assert [colour for _, colour in light] == COLOR_MAPS[name][::-1]

    def test_the_default_is_batlow_light_for_low(self) -> None:
        assert DEFAULT_COLOR_MAP == "batlow"
        assert colorscale() == SURFACE_COLORSCALE
        assert SURFACE_COLORSCALE[0] == [0.0, "#faccfa"]
        assert SURFACE_COLORSCALE[-1] == [1.0, "#011959"]
        assert [colour for _, colour in SURFACE_COLORSCALE] == ECHARTS_VISUAL_MAP_COLORS

    def test_an_unknown_map_is_refused_with_the_maps_there_are(self) -> None:
        with pytest.raises(ValueError, match="Unknown color map 'jet': choose one of batlow, devon, lajolla, grayC"):
            colorscale("jet")


def test_grey_on_a_dark_page_starts_at_the_page_s_own_grey():
    """A low value fades into a dark page (#141517), not into black, which is darker than the page."""
    low = colorscale("grayC", dark_page=True)[0][1]
    assert abs(int(str(low)[1:3], 16) - 0x14) <= 2
    assert colorscale("grayC")[0][1] == "#dcdcdc", "on a light page the light end is kept"
