# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``visualize_doe`` (ENG-02)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.tool_spec import clean, tool_spec


class VisualizeDoeInput(BaseModel):
    """Input contract for ``visualize_doe``."""

    model_config = ConfigDict(extra="forbid")

    plot_type: Literal[
        "pareto",
        "half_normal",
        "daniel",
        "main_effects",
        "interaction",
        "perturbation",
        "actual_vs_predicted",
        "residuals_vs_fitted",
        "normal_probability",
        "residuals_vs_order",
        "box_cox",
        "contour",
        "surface_3d",
        "prediction_variance",
        "cube_plot",
        "square_plot",
        "desirability_contour",
        "overlay",
        "ridge_trace",
        "steepest_ascent_path",
        "fds_plot",
        "power_curve",
        "correlation_map",
        "design_points",
        "ternary",
        "cox_trace",
    ] = Field(
        ...,
        description="Type of DOE plot to generate.",
    )
    analysis_results: dict[str, Any] | None = Field(
        None,
        description=(
            "Results from fit_linear_model or analyze_experiment. "
            "Should contain keys like 'coefficients', 'effects', "
            "'residual_diagnostics', 'lenth_method', 'model_summary'. "
            "For overlay and desirability_contour: the result of optimize_responses, as it is."
        ),
    )
    design_data: list[dict[str, Any]] | None = Field(
        None,
        description=(
            "Raw design matrix as a list of dicts (one per run). Factor columns should be coded -1/+1; the "
            "components of a mixture are proportions that sum to 1. Beside analysis_results, contour, "
            "surface_3d and cube_plot mark the runs."
        ),
    )
    response_column: str | None = Field(
        None,
        description="Name of the response column in design_data.",
    )
    factors_to_plot: list[str] | None = Field(
        None,
        description=(
            "Which factors to plot (2 for contour/interaction, 3 for cube_plot and ternary). If omitted, inferred "
            "from data."
        ),
    )
    hold_values: dict[str, float] | None = Field(
        None,
        description=(
            "Coded values for factors not being plotted (default 0 = center; for overlay and "
            "desirability_contour of an optimizer's result, the best settings). E.g. {'C': 0.5}. For ternary: the "
            "proportions of the components not drawn (default: the reference blend's)."
        ),
    )
    highlight_significant: bool = Field(
        True,
        description="Highlight significant effects on Pareto/half-normal plots.",
    )
    confidence_level: float = Field(
        0.95,
        gt=0,
        lt=1,
        description="Confidence level for thresholds (default 0.95).",
    )
    studentized: bool = Field(
        False,
        description=(
            "For residuals_vs_fitted and residuals_vs_order: draw each run's externally studentized residual "
            "in place of its residual, with an individual and a simultaneous (Bonferroni) limit at "
            "1 - confidence_level. A run beyond the simultaneous limit is an outlier at that level."
        ),
    )
    color_by: str | None = Field(
        None,
        description=(
            "For design_points: the column of design_data whose values group the runs, such as 'Block'. "
            "Without it the runs are grouped as original and added (of an augment_design result), or by Block."
        ),
    )
    backend: Literal["both", "plotly", "echarts"] = Field(
        "both",
        description="Which rendering backend(s) to include in output.",
    )


@tool_spec(
    name="visualize_doe",
    description=(
        "Generate DOE visualizations from analysis results or design data. "
        "Supports 26 plot types: significance plots (pareto, half_normal, daniel), "
        "factor-effect plots (main_effects, interaction, perturbation), "
        "diagnostic plots (actual_vs_predicted, residuals_vs_fitted, normal_probability, residuals_vs_order, "
        "box_cox), "
        "response-surface plots (contour, surface_3d, prediction_variance), "
        "cube plot (cube_plot), square plot (square_plot), "
        "optimization plots (desirability_contour, overlay, ridge_trace, steepest_ascent_path), "
        "design-quality plots (fds_plot, power_curve, correlation_map), "
        "the runs over each pair of factors (design_points: colored by block, or as the original and the added "
        "runs when analysis_results is the result of augment_design), "
        "and plots of a mixture model (ternary: the fitted response over a triangle of three components; "
        "cox_trace: along each component's Cox direction). "
        "Returns both Plotly and ECharts configurations for dual-backend rendering. "
        "Pass analysis_results from fit_linear_model or analyze_experiment, or raw design_data. "
        "overlay and desirability_contour take the result of optimize_responses: they shade the settings where "
        "every response is within its limits and mark the best settings."
    ),
    input_model=VisualizeDoeInput,
    examples="""
    # "Show me a Pareto chart of my effects"
        -> ``visualize_doe(plot_type="pareto",
                analysis_results={"effects": {"A": 5.2, "B": -3.1, "A:B": 1.0}})``

    # "Draw a contour plot of Temperature vs Pressure"
        -> ``visualize_doe(plot_type="contour",
                analysis_results={"coefficients": [...]},
                factors_to_plot=["Temperature", "Pressure"])``
    """,
    category="experiments",
)
def visualize_doe_tool(spec: VisualizeDoeInput) -> dict[str, Any]:
    """Generate a DOE visualization."""
    try:
        from process_improve.experiments.visualization import visualize_doe  # noqa: PLC0415

        # An option of one plot type is passed on only when given, as the others refuse it.
        options: dict[str, Any] = {} if spec.color_by is None else {"color_by": spec.color_by}
        result = visualize_doe(
            plot_type=spec.plot_type,
            analysis_results=spec.analysis_results,
            design_data=spec.design_data,
            response_column=spec.response_column,
            factors_to_plot=spec.factors_to_plot,
            hold_values=spec.hold_values,
            highlight_significant=spec.highlight_significant,
            confidence_level=spec.confidence_level,
            studentized=spec.studentized,
            backend=spec.backend,
            **options,
        )
        return clean(result)
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool visualize_doe failed")
        return {"error": str(e)}


_register("visualize_doe")
