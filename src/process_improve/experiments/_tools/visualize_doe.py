# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``visualize_doe`` (ENG-02)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.tool_spec import clean, tool_spec

# How far an axis reaches from the center, in coded units.
_Extent = Annotated[float, Field(gt=0, allow_inf_nan=False)]

# The options that only some plot types take. One is passed on only when given, as the others refuse it.
_OPTIONS_OF_ONE_PLOT_TYPE = ("color_by", "units", "overlays", "rank_by", "sigma_known", "random_effects")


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
        "profiler",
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
            "Results from fit_linear_model or analyze_experiment, as they are. pareto, half_normal and daniel read "
            "'effects' ({term: effect}), with the limits of 'lenth_method' when it is there; "
            "the plots of a fitted model (contour, surface_3d, "
            "cube_plot, square_plot, perturbation, ridge_trace, ...) read 'coefficients' ([{'term': ..., "
            "'coefficient': ...}], the 'Intercept' among them) with 'factor_coding' and 'model_summary'; the plots of "
            "residuals read 'residual_diagnostics', which only analyze_experiment gives. "
            "For overlay, desirability_contour and profiler: the result of optimize_responses, as it is."
        ),
    )
    design_data: list[dict[str, Any]] | None = Field(
        None,
        description=(
            "Raw design matrix as a list of dicts (one per run). Factor columns should be coded -1/+1, or in "
            "the units analysis_results was fitted in, whose factor_coding then codes them; the "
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
    hold_values: dict[str, bool | float | str] | None = Field(
        None,
        description=(
            "Coded values for factors not being plotted (default 0 = center; for overlay and "
            "desirability_contour of an optimizer's result, the best settings). E.g. {'C': 0.5}. A factor of "
            "labels is held at one of its labels, e.g. {'Catalyst': 'B'} (default: the average over its levels; "
            "for profiler, its first level), and Block at one of the blocks (default: their average). For ternary: the "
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
            "1 - confidence_level. A run beyond the simultaneous limit is an outlier at that level. The chart's "
            "metadata names the runs beyond each limit in run_labels_beyond_individual and "
            "run_labels_beyond_simultaneous, by the analysis's run_labels."
        ),
    )
    color_by: str | None = Field(
        None,
        description=(
            "For design_points: the column of design_data whose values group the runs, such as 'Block'. "
            "Without it the runs are grouped as original and added (of an augment_design result), or by Block."
        ),
    )
    rank_by: Literal["t", "effect"] | None = Field(
        None,
        description=(
            "For pareto: what the bars show and are ranked by. 't' is each effect over its standard error, with "
            "an individual and a simultaneous limit at confidence_level: it orders the terms by the evidence for "
            "them. 'effect' is the size of each effect, with Lenth's margins when the analysis has lenth_method. "
            "Without it: 't' when the fit has a standard error for every effect and no lenth_method, else 'effect'."
        ),
    )
    sigma_known: bool | None = Field(
        None,
        description=(
            "For power_curve: true when the analysis will use a sigma known from past records, which the Python "
            "function analyze_experiment can (its sigma argument) and the analyze_experiment tool cannot. "
            "Each test then reads "
            "the normal, not the t, and needs no residual degrees of freedom, so a saturated design has a curve too."
        ),
    )
    random_effects: dict[str, float] | None = Field(
        None,
        description=(
            "For power_curve, fds_plot and prediction_variance, when runs share random effects, such as a "
            "split-plot design's whole plots: each key the column of design_data that labels a run's group "
            "(e.g. 'WholePlot'), each value that effect's variance over the run variance (a generated design "
            "records its ratio in metadata['whole_plot_variance_ratio']). Name every column of plots: WholePlot "
            "and SubPlot, or Row and Column; one not named is no factor, and its runs count as independent. "
            "The plot then uses "
            "X' V^-1 X in place of X'X, as evaluate_design and compare_designs do with the same ratios. "
            "Default: the runs are independent."
        ),
    )
    factor_labels: dict[str, str] | None = Field(
        None,
        description=(
            "A title for each factor, by its column name, for the axes, legends and tooltips. "
            "E.g. {'A': 'Temperature [degC]'}. A factor not named keeps its column name."
        ),
    )
    model: str | None = Field(
        None,
        description=(
            "For fds_plot, power_curve, prediction_variance and correlation_map: the model the plot is computed "
            "for (the correlation map draws its terms first, then the second-order terms outside it), as "
            "'main_effects', 'interactions', 'quadratic' or the right-hand side of a formula "
            "('A + B + A:B + I(A ** 2)'). "
            "Default: the formula of analysis_results, else the richest of the three that the design can estimate."
        ),
    )
    region: dict[str, Any] | None = Field(
        None,
        description=(
            "The settings that can be run: pass metadata['region'] from generate_design. contour and "
            "prediction_variance shade the settings its limits rule out and surface_3d leaves them out, with the "
            "factors not plotted held at hold_values. For ternary, the region of the blend: the triangle is drawn "
            "from the components' lower bounds, and the blends that cannot be run are marked."
        ),
    )
    extent: _Extent | dict[str, _Extent] | None = Field(
        None,
        description=(
            "For contour, surface_3d, prediction_variance, desirability_contour and overlay: how far the axes "
            "reach from the center, in coded units; one number for both axes, or one for each factor. "
            "Default: far enough to cover every run in design_data, and at least 1."
        ),
    )
    units: Literal["coded", "actual"] | None = Field(
        None,
        description=(
            "For contour: the units its axes are drawn in (default 'coded'). 'actual' takes the factors' ranges "
            "from analysis_results['factor_coding'], or else from region. hold_values stay coded."
        ),
    )
    overlays: list[Literal["stationary_point", "canonical_axes"]] | None = Field(
        None,
        description=(
            "For contour, of a second-order model: mark the stationary point with its classification "
            "('stationary_point') and draw each canonical axis through it with its eigenvalue ('canonical_axes')."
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
        "Supports 27 plot types: significance plots (pareto, half_normal, daniel), "
        "factor-effect plots (main_effects, interaction, perturbation, and profiler: the fitted model along each "
        "factor through one point, with its confidence band, and for the result of optimize_responses a row for "
        "each response and one of the composite desirability through the best settings), "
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
        "every response is within its limits and mark the best settings. "
        "factor_labels titles the factors, and region (metadata['region'] of generate_design) marks the settings "
        "that cannot be run."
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

    # "Shade the settings the pressure limit rules out, and label the axes in full"
        -> ``visualize_doe(plot_type="contour",
                analysis_results={"coefficients": [...]},
                region=<metadata["region"] returned by generate_design>,
                factor_labels={"T": "Temperature [degC]", "P": "Pressure [bar]"})``
    """,
    category="experiments",
)
def visualize_doe_tool(spec: VisualizeDoeInput) -> dict[str, Any]:
    """Generate a DOE visualization."""
    try:
        from process_improve.experiments.region import DesignRegion  # noqa: PLC0415
        from process_improve.experiments.visualization import visualize_doe  # noqa: PLC0415

        given = {name: getattr(spec, name) for name in _OPTIONS_OF_ONE_PLOT_TYPE}
        options: dict[str, Any] = {name: value for name, value in given.items() if value is not None}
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
            factor_labels=spec.factor_labels,
            model=spec.model,
            # Built here, so that a region is checked whichever plot is asked for.
            region=None if spec.region is None else DesignRegion.from_dict(spec.region),
            extent=spec.extent,
            backend=spec.backend,
            **options,
        )
        return clean(result)
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool visualize_doe failed")
        return {"error": str(e)}


_register("visualize_doe")
