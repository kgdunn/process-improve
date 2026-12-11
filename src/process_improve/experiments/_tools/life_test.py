# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrappers: ``accelerated_life_test_plan`` and ``analyze_life_test``, a life test's plan and fit (#1554)."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.experiments._tools.nonlinear_design import PriorInput
from process_improve.tool_spec import clean, tool_spec

#: The most stresses a plan takes, as many as the plan itself does. Of 40 random plans of four stresses made four at
#: a time on four cores, the slowest took 1.3 s; of 100 more, 2.8 s.
MAX_TOOL_STRESSES = 4

#: The most stresses a plan is chosen for when a planning value is a prior, which stands as 256 sets of planning
#: values. With a prior on every value, a plan of one stress took at most 0.93 s over 846 inputs (1.2 s four at a
#: time); one of two stresses took up to 17 s, and 24 to 26 s four at a time, past the safe mode's 10 s timeout.
MAX_TOOL_PRIOR_STRESSES = 1

#: The most units the fit takes from a tool call.
MAX_TOOL_UNITS = 5000

#: The most units a plan tests, chosen or given.
MAX_TOOL_PLAN_UNITS = 100_000

_RELATIONSHIPS = (
    "'arrhenius' for a temperature in degrees Celsius, 'inverse_power' for a positive stress such as a voltage, "
    "'linear' where the logarithm of life falls in a straight line with the stress"
)


class StressInput(BaseModel):
    """A stress of a life test: how life depends on it, its value in use, and the range a plan may test."""

    model_config = ConfigDict(extra="forbid")

    relationship: Literal["arrhenius", "inverse_power", "linear"] = Field(..., description=_RELATIONSHIPS + ".")
    use: FiniteFloat = Field(..., description="The stress in use, where life is to be estimated.")
    low: FiniteFloat | None = Field(
        None, description="The lowest level the tool may choose. Needed to choose a plan; not used with `plan`."
    )
    high: FiniteFloat | None = Field(
        None, description="The highest level the tool may choose. Needed to choose a plan; not used with `plan`."
    )


class LifeTestPlanInput(BaseModel):
    """Input contract for ``accelerated_life_test_plan``."""

    model_config = ConfigDict(extra="forbid")

    stresses: dict[str, StressInput] = Field(
        ...,
        min_length=1,
        max_length=MAX_TOOL_STRESSES,
        description=(
            f"Each stress by name, at most {MAX_TOOL_STRESSES}: "
            "{'temperature': {'relationship': 'arrhenius', 'use': 50, 'low': 60, 'high': 120}}."
        ),
    )
    planning_values: dict[str, FiniteFloat | PriorInput] = Field(
        ...,
        description=(
            "What is expected of the units: 'life_at_use' (the time by which 63.2% fail at the use conditions for "
            "a Weibull life, 50% for a lognormal one, in the units of censoring_time), 'sigma' (the scale of the "
            "logarithm of life: 1 over the Weibull shape), and one entry per stress: the activation energy in eV "
            "for 'arrhenius', the power for 'inverse_power', the fall in the natural logarithm of life per unit "
            "of stress for 'linear'. Each is a number, or a prior when it is not well known, such as "
            "{'distribution': 'uniform', 'low': 0.5, 'high': 0.9}: a plan is then chosen, or evaluated, on average "
            f"over the prior; one is chosen so for {MAX_TOOL_PRIOR_STRESSES} stress only. Give 'life_at_use' and "
            "'sigma' a lognormal or uniform prior, as they are positive."
        ),
    )
    censoring_time: FiniteFloat = Field(
        ..., gt=0, description="The time the test stops; a unit not failed by then survives."
    )
    n_units: int | None = Field(
        None,
        ge=2,
        le=MAX_TOOL_PLAN_UNITS,
        description="The units to test. Needed unless `plan` is given; not used with it.",
    )
    plan: list[dict[str, FiniteFloat]] | None = Field(
        None,
        min_length=1,
        max_length=50,
        description=(
            "A plan of your own to evaluate instead of choosing one: one dict per setting, with each stress by "
            f"name and 'n_units', the units tested there, at most {MAX_TOOL_PLAN_UNITS} in all."
        ),
    )
    distribution: Literal["weibull", "lognormal"] = Field("weibull", description="The distribution of life.")
    criterion: Literal["quantile_variance", "d_optimal"] = Field(
        "quantile_variance",
        description=(
            "'quantile_variance': the smallest variance of the estimate of the quantile of life in use; "
            "'d_optimal': the best joint estimate of every coefficient. Not used with `plan`."
        ),
    )
    quantile: float = Field(
        0.1, gt=0.0, lt=1.0, description="The fraction failed by the life to estimate: 0.1 is the life 90% reach."
    )


@tool_spec(
    name="accelerated_life_test_plan",
    description=(
        "Plan an accelerated life test: the stress levels to test units at, and how many units at each, so the "
        "life in use (a quantile of it) is estimated as precisely as the units allow. Units at a high stress fail "
        "sooner; a model of how life depends on the stress carries the result back to the use conditions. Give "
        "`plan` to evaluate a plan of your own instead, such as one with a middle level. Returns 'plan' (one row "
        "per setting: the stresses, 'n_units', 'failure_probability' by the censoring time, 'expected_failures'), "
        "'quantile_standard_error' (of the logarithm of the quantile), 'precision_factor' (the 95% interval of "
        "the quantile is the estimate divided and multiplied by it), 'log_determinant', and for a chosen plan "
        "'efficiency_lower_bound' (1 means no plan is better). Large-sample figures: a level with few expected "
        "failures is less precise than they say."
    ),
    input_model=LifeTestPlanInput,
    examples="""
    # "Plan a 100-unit test of a part used at 50 C, testable from 60 to 120 C, stopping at 5000 hours"
        -> ``accelerated_life_test_plan(
                stresses={"temperature": {"relationship": "arrhenius", "use": 50, "low": 60, "high": 120}},
                planning_values={"life_at_use": 200000, "sigma": 0.5, "temperature": 0.7},
                n_units=100, censoring_time=5000)``

    # "How precise is a plan with a middle level?"
        -> ``accelerated_life_test_plan(..., plan=[{"temperature": 80, "n_units": 40},
                {"temperature": 100, "n_units": 30}, {"temperature": 120, "n_units": 30}])``
    """,
    category="experiments",
)
def accelerated_life_test_plan_tool(spec: LifeTestPlanInput) -> dict[str, Any]:
    """Choose, or evaluate, the plan of an accelerated life test."""
    try:
        from process_improve.experiments import accelerated_life_test_plan, evaluate_life_test_plan  # noqa: PLC0415

        stresses = {name: stress.model_dump(exclude_none=True) for name, stress in spec.stresses.items()}
        planning_values = {
            name: value if isinstance(value, float) else value.model_dump(exclude_none=True)
            for name, value in spec.planning_values.items()
        }
        if spec.plan is not None:
            if sum(row.get("n_units", 0) for row in spec.plan) > MAX_TOOL_PLAN_UNITS:
                return {"error": f"The plan tests more than {MAX_TOOL_PLAN_UNITS} units, the most the tool takes."}
            found = evaluate_life_test_plan(
                pd.DataFrame(spec.plan),
                stresses,
                planning_values,
                spec.censoring_time,
                distribution=spec.distribution,
                quantile=spec.quantile,
            )
        elif spec.n_units is None:
            return {"error": "Give n_units, the units to test, or a plan of your own to evaluate."}
        elif len(stresses) > MAX_TOOL_PRIOR_STRESSES and any(isinstance(v, dict) for v in planning_values.values()):
            return {
                "error": f"With a prior, a plan is chosen here for {MAX_TOOL_PRIOR_STRESSES} stress only: for more "
                "it takes too long. Give each planning value as a number, evaluate a plan of your own with `plan`, "
                "or choose the plan in Python code."
            }
        else:
            found = accelerated_life_test_plan(
                stresses,
                planning_values,
                n_units=spec.n_units,
                censoring_time=spec.censoring_time,
                distribution=spec.distribution,
                criterion=spec.criterion,
                quantile=spec.quantile,
            )
        return clean(found | {"plan": found["plan"].to_dict("records")})
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool accelerated_life_test_plan failed")
        return {"error": str(e)}


_register("accelerated_life_test_plan")


class AnalyzeLifeTestInput(BaseModel):
    """Input contract for ``analyze_life_test``."""

    model_config = ConfigDict(extra="forbid")

    data: list[dict[str, Any]] = Field(
        ...,
        min_length=3,
        description=(
            f"One dict per unit, at most {MAX_TOOL_UNITS}: each stress it was tested at, its time (when it failed, "
            "or when its test stopped) and whether it failed (1) or was still running (0). Example: "
            "[{'temperature': 100, 'time': 310, 'failed': 1}, {'temperature': 100, 'time': 1000, 'failed': 0}, ...]"
        ),
    )
    stresses: dict[str, StressInput] = Field(
        ...,
        min_length=1,
        description="Each stress by name, with its relationship and its use condition; low and high are not needed.",
    )
    time: str = Field("time", description="The column of the times.")
    failed: str = Field("failed", description="The column that says whether the unit failed (1) or not (0).")
    distribution: Literal["weibull", "lognormal"] = Field("weibull", description="The distribution of life.")
    quantile: float = Field(
        0.1, gt=0.0, lt=1.0, description="The fraction failed by the life to estimate: 0.1 is the life 90% reach."
    )
    conflevel: float = Field(0.95, gt=0.0, lt=1.0, description="The confidence level of the intervals.")


@tool_spec(
    name="analyze_life_test",
    description=(
        "Fit the results of an accelerated life test by maximum likelihood, with units that had not failed when "
        "their test stopped counted as survivors: the life in use and how it depends on each stress. Returns "
        "'coefficients' (one row per 'life_at_use', stress and 'sigma': the estimate, its standard error and "
        "confidence interval), 'quantile_at_use' (the life the given fraction fails by, in use, with its "
        "interval), 'covariance' (of the logarithm of the life at use, labelled 'log_life_at_use', each stress's "
        "coefficient and 'sigma'), 'planning_values' (the estimates as accelerated_life_test_plan takes them, to "
        "plan a further test), 'log_likelihood', 'n_units' and 'n_failures'."
    ),
    input_model=AnalyzeLifeTestInput,
    examples="""
    # "Twelve units at 100 and 130 C, the test stopped at 1000 hours: what is the life at 50 C?"
        -> ``analyze_life_test(data=[{"temperature": 100, "time": 310, "failed": 1}, ...],
                stresses={"temperature": {"relationship": "arrhenius", "use": 50}})``
    """,
    category="experiments",
)
def analyze_life_test_tool(spec: AnalyzeLifeTestInput) -> dict[str, Any]:
    """Fit the results of a life test."""
    try:
        from process_improve.experiments import analyze_life_test  # noqa: PLC0415

        if len(spec.data) > MAX_TOOL_UNITS:
            return {"error": f"data has {len(spec.data)} units; the tool takes at most {MAX_TOOL_UNITS}."}
        found = analyze_life_test(
            pd.DataFrame(spec.data, dtype=object),  # pandas < 3 raises on an int beyond a float
            {name: stress.model_dump(exclude_none=True) for name, stress in spec.stresses.items()},
            time=spec.time,
            failed=spec.failed,
            distribution=spec.distribution,
            quantile=spec.quantile,
            conflevel=spec.conflevel,
        )
        return clean(
            found
            | {
                "coefficients": found["coefficients"].reset_index().to_dict("records"),
                "covariance": found["covariance"].to_dict(),
            }
        )
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool analyze_life_test failed")
        return {"error": str(e)}


_register("analyze_life_test")
