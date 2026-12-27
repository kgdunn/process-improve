"""(c) Kevin Dunn, 2010-2026. MIT License.

Agent-callable tool wrappers for process monitoring.

Pydantic input contract (ENG-04 / ENG-10): each tool pairs its
``@tool_spec`` decorator with a ``BaseModel`` carrying
``ConfigDict(extra="forbid")``; the function receives the parsed
model as its single positional argument.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from process_improve.tool_spec import clean, get_tool_specs, tool_spec

_MONITORING_TOOL_NAMES: list[str] = []


def _register(name: str) -> None:
    _MONITORING_TOOL_NAMES.append(name)


# ---------------------------------------------------------------------------
# control_chart
# ---------------------------------------------------------------------------


class ControlChartInput(BaseModel):
    """Input contract for ``control_chart``."""

    model_config = ConfigDict(extra="forbid")

    values: list[float] = Field(
        ...,
        min_length=5,
        description="Time-ordered sequence of numeric observations.",
    )
    chart_type: Literal["shewhart", "holt_winters", "ewma", "cusum"] = Field(
        "holt_winters",
        description=(
            "Type of control chart. 'shewhart': individual observations chart. "
            "'holt_winters' (default): a robust chart blending Shewhart "
            "(no-history) and CUSUM-like (infinite-history) properties via its "
            "smoothing parameters. 'ewma': exponentially weighted moving average "
            "chart (weight 0.2), which detects a small sustained shift in the mean "
            "that a Shewhart chart misses. 'cusum': tabular cumulative sum chart "
            "(k = 0.5, h = 5, in units of the spread), which also detects a small "
            "sustained shift, and dates its start and estimates the new mean."
        ),
    )
    style: Literal["robust", "regular"] = Field(
        "robust",
        description=(
            "How the shewhart, ewma and cusum charts estimate the target and the spread. 'robust' (default): median "
            "and MAD. 'regular': mean and std. The holt_winters chart does not read it: its estimates are robust, "
            "and for fewer than 10 values they are the median and the std."
        ),
    )


@tool_spec(
    name="control_chart",
    description=(
        "Build a control chart for a sequence of numeric observations and identify out-of-control points. "
        "Supports Shewhart (xbar), Holt-Winters (HW), EWMA and CUSUM chart types; the Holt-Winters chart "
        "blends Shewhart and CUSUM-like behavior through its smoothing parameters. For the EWMA chart "
        "a point is out of control when the EWMA statistic, not the observation, is outside the limits of its own "
        "sample, `ewma_upper_limits` and `ewma_lower_limits`, one value per observation. They are narrower for the "
        "first samples and widen to `upper_control_limit` and `lower_control_limit`, the steady-state limits, so an "
        "early point can be out of control inside those two. The CUSUM chart has no limits on the "
        "observations: a point is out of control when the upper or lower cumulative sum exceeds the "
        "decision interval, and each alarm in `cusum_alarms` gives its direction, the sample where the "
        "shift is estimated to have started, and the estimated new mean. "
        "For the Shewhart, EWMA and CUSUM charts the robust style (default) uses median and MAD instead of mean and "
        "std, making them resistant to outliers in the Phase-I data; the Holt-Winters chart, the default chart_type, "
        "has robust estimates of its own and does not read style. "
        "Returns the calculated target (center line), upper and lower control limits, and indices of "
        "any out-of-control observations."
    ),
    input_model=ControlChartInput,
    examples="""
    # "Are any of these measurements out of control? [10.1, 10.3, 10.2, 10.0, 15.5, 10.1]"
        -> ``control_chart(values=[10.1, 10.3, 10.2, 10.0, 15.5, 10.1])``

    # "Build a Shewhart chart for my process data"
        -> ``control_chart(values=[...], chart_type="shewhart")``

    # "Has the mean of my process drifted by a small amount?"
        -> ``control_chart(values=[...], chart_type="ewma")``

    # "When did the mean of my process shift, and to what?"
        -> ``control_chart(values=[...], chart_type="cusum")``
    """,
    category="monitoring",
)
def control_chart(spec: ControlChartInput) -> dict[str, Any]:
    """Build a control chart and return limits + out-of-control points."""
    from process_improve.monitoring.control_charts import ControlChart  # noqa: PLC0415

    variant_map = {
        "shewhart": "xbar.no.subgroup",
        "holt_winters": "hw",
        "ewma": "ewma",
        "cusum": "cusum",
    }
    variant = variant_map.get(spec.chart_type, "hw")

    try:
        cc = ControlChart(style=spec.style, variant=variant)
        y = pd.Series(np.asarray(spec.values, dtype=float))
        cc.calculate_limits(y)

        target = cc.target
        s = cc.s
        is_ewma, is_cusum = spec.chart_type == "ewma", spec.chart_type == "cusum"
        ucl = lcl = None
        if target is not None and s is not None and not is_cusum:
            # The EWMA statistic averages recent samples, so its limits are narrower; the
            # steady-state width is 3 s sqrt(w / (2 - w)), and a weight w = 1 gives the 3 s of Shewhart.
            weight = cc.ld_1 if is_ewma and cc.ld_1 is not None else 1.0
            half_width = 3 * s * float(np.sqrt(weight / (2 - weight)))
            ucl, lcl = target + half_width, target - half_width
        ooc_indices = list(cc.idx_outside_3S) if cc.idx_outside_3S else []
        ooc_values = [float(spec.values[i]) for i in ooc_indices if i < len(spec.values)]

        result: dict[str, Any] = {
            "target": target,
            "upper_control_limit": ucl,
            "lower_control_limit": lcl,
            "spread": s,
            "out_of_control_indices": ooc_indices,
            "out_of_control_values": ooc_values,
            "n_out_of_control": len(ooc_indices),
            "n_observations": len(spec.values),
            "chart_type": spec.chart_type,
            "style": spec.style,
        }
        if is_ewma:
            result["ewma_weight"] = cc.ld_1
            result["out_of_control_ewma"] = cc.df["ewma"].to_numpy()[ooc_indices]
            # The limits each point is judged against: upper_control_limit is their steady-state value.
            result["ewma_upper_limits"] = cc.df["ewma_ucl"].to_numpy()
            result["ewma_lower_limits"] = cc.df["ewma_lcl"].to_numpy()
        if is_cusum and s is not None:
            # The sums are compared with the decision interval, not the observations with limits.
            result["reference_value"] = cc.k * s
            result["decision_interval"] = cc.h * s
            result["cusum_alarms"] = cc.cusum_alarms.reset_index().to_dict("records")
        return clean(result)
    except (ValueError, TypeError, KeyError) as exc:
        return {"error": str(exc)}


_register("control_chart")


# ---------------------------------------------------------------------------
# process_capability
# ---------------------------------------------------------------------------


class ProcessCapabilityInput(BaseModel):
    """Input contract for ``process_capability``."""

    model_config = ConfigDict(extra="forbid")

    values: list[float] = Field(
        ...,
        min_length=5,
        description="Process measurement values.",
    )
    lower_spec: float | None = Field(
        None,
        description="Lower specification limit. Omit if there is no lower limit.",
    )
    upper_spec: float | None = Field(
        None,
        description="Upper specification limit. Omit if there is no upper limit.",
    )
    robust: bool = Field(
        True,
        description=(
            "If true (default), use robust statistics (median/Sn) for the calculation. "
            "Set to false for classical mean/std calculation."
        ),
    )


@tool_spec(
    name="process_capability",
    description=(
        "Calculate the process capability index (Cpk) for a set of measurements against "
        "specification limits. Cpk measures how well a process fits within its specification "
        "limits, accounting for process centering. "
        "A Cpk >= 1.33 is generally considered capable; Cpk >= 1.67 is excellent. "
        "Cpk < 1.0 is by convention not capable: the nearer limit is less than three standard deviations "
        "from the center, or the center is beyond it (a Cpk below 0), so that more than 0.13% of a normal process "
        "lies beyond the limit. "
        "It is an expectation and not a count: no measurement need be out of specification. "
        "Provide at least one of lower_spec or upper_spec. "
        "Also returns rsd, the relative standard deviation of the measurements as a percentage: 100 x Sn / median, "
        "or 100 x standard deviation / mean when robust is false."
    ),
    input_model=ProcessCapabilityInput,
    examples="""
    # "What is the Cpk for my data [10.1, 10.2, 9.9, 10.0] with spec limits 9.5 to 10.5?"
        -> ``process_capability(values=[10.1, 10.2, 9.9, 10.0], lower_spec=9.5, upper_spec=10.5)``
    """,
    category="monitoring",
)
def process_capability(spec: ProcessCapabilityInput) -> dict[str, Any]:
    """Calculate Cpk process capability index."""
    from process_improve.monitoring.metrics import calculate_cpk  # noqa: PLC0415

    try:
        df = pd.DataFrame({"value": np.asarray(spec.values, dtype=float)})
        trim = 2.5 if spec.robust else 0.0
        specs = (
            spec.lower_spec if spec.lower_spec is not None else np.nan,
            spec.upper_spec if spec.upper_spec is not None else np.nan,
        )

        cpk_result = calculate_cpk(df, which_column="value", specifications=specs, trim_percentile=trim)
        cpk_float = float(cpk_result.cpk)

        # A NaN Cpk (no usable spec side, or zero spread) previously fell
        # through every >= comparison into the "Poor capability" branch,
        # reporting a confident verdict for an undefined statistic.
        if np.isnan(cpk_float):
            interpretation = (
                "Cpk could not be computed (undefined): check that at least one "
                "specification limit is usable and that the data have non-zero spread."
            )
        elif cpk_float >= 1.67:
            interpretation = f"Cpk = {cpk_float:.3f}. Excellent capability - process is well within spec limits."
        elif cpk_float >= 1.33:
            interpretation = f"Cpk = {cpk_float:.3f}. Good capability - process fits within spec limits."
        elif cpk_float >= 1.0:
            interpretation = f"Cpk = {cpk_float:.3f}. Marginal capability - process barely fits within spec limits."
        elif cpk_float < 0:
            interpretation = f"Cpk = {cpk_float:.3f}. Poor capability - the center of the process is out of spec."
        else:
            interpretation = (
                f"Cpk = {cpk_float:.3f}. Poor capability - the nearer spec limit is within 3 standard deviations of "
                "the center."
            )

        return clean(
            {
                "cpk": cpk_float,
                "rsd": float(cpk_result.rsd),
                "interpretation": interpretation,
                "lower_spec": spec.lower_spec,
                "upper_spec": spec.upper_spec,
                "n": len(spec.values),
                "robust": spec.robust,
            }
        )
    except (ValueError, TypeError, KeyError) as exc:
        return {"error": str(exc)}


_register("process_capability")


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------


def get_monitoring_tool_specs() -> list[dict]:
    """Return tool specs for all monitoring tools registered in this module."""
    return get_tool_specs(names=_MONITORING_TOOL_NAMES)
