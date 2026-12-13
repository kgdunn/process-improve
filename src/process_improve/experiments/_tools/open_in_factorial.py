# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``open_in_factorial``, a link that opens a study's brief in the browser app."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.experiments.app_link import (
    EXPRESSION_MOST,
    LABEL_MOST,
    MAX_CONSTRAINTS,
    MAX_FACTORS,
    MAX_RESPONSES,
    UNITS_MOST,
)
from process_improve.tool_spec import clean, tool_spec


class ResponseInput(BaseModel):
    """One response of the brief: what is measured on each run."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=LABEL_MOST, description="Its name, in the reader's own words.")
    units: str = Field("", max_length=UNITS_MOST, description="Its units, such as '%' or 'MPa'.")
    goal: Literal["maximize", "minimize", "target", "learn"] = Field(
        "learn", description="What the reader wants of it. 'learn' when they only want to see what changes it."
    )
    target: float | None = Field(None, description="The value to reach, with the goal 'target' only.")


class OpenInFactorialInput(BaseModel):
    """Input contract for ``open_in_factorial``."""

    model_config = ConfigDict(extra="forbid")

    factors: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=MAX_FACTORS,
        description=(
            "The factors to change: continuous ({'name', 'low', 'high', 'units'}) or categorical ({'name', "
            "'type': 'categorical', 'levels': [...]}, 2 to 8 levels). A name is letters, digits and _, as it names "
            "a column of the run sheet. No other key is taken: not hard_limits, not min_when_used, no mixture."
        ),
    )
    responses: list[ResponseInput] = Field(
        ..., min_length=1, max_length=MAX_RESPONSES, description="What is measured on each run, the main one first."
    )
    constraints: list[str] | None = Field(
        None,
        max_length=MAX_CONSTRAINTS,
        description=(
            "Limits on the settings, as for generate_design: each an expression in the factors' own units over "
            f"the continuous factors, such as '3*T + 5*D <= 600', of at most {EXPRESSION_MOST} characters."
        ),
    )
    aim: Literal["main_effects", "interactions", "main_quadratic", "quadratic"] | None = Field(
        None,
        description=(
            "What the study is to learn: main effects; main effects and two-factor interactions; main effects and "
            "curvature; or all three ('quadratic'). Omit it and the app picks one for the number of factors."
        ),
    )


@tool_spec(
    name="open_in_factorial",
    description=(
        "Return a link that opens a planned study in Factorial (https://factori.al/), this package's free browser "
        "app, where a person with no Python makes the design, types the results and reads the analysis. The link "
        "carries the brief only: the factors, the responses, the limits on the settings and the aim. The app shows "
        "the brief in its form, the person checks each line, and the app makes the design in their browser. The "
        "brief is packed after the '#' of the link, which a browser sends to no server, so nothing is stored "
        "anywhere. Use it at the end of planning a study with someone who will run it. Give the link exactly as "
        "returned: do not shorten it or encode it again."
    ),
    input_model=OpenInFactorialInput,
    examples="""
    # "Three factors, yield as high as possible, and temperature plus ten times pressure at most 190"
        -> ``open_in_factorial(factors=[{"name": "Temperature", "low": 120, "high": 150, "units": "degC"},
                                        {"name": "Pressure", "low": 1, "high": 5, "units": "bar"},
                                        {"name": "Catalyst", "type": "categorical", "levels": ["A", "B"]}],
                               responses=[{"name": "Yield", "units": "%", "goal": "maximize"}],
                               constraints=["Temperature + 10*Pressure <= 190"], aim="interactions")``
    """,
    category="experiments",
)
def open_in_factorial_tool(spec: OpenInFactorialInput) -> dict[str, Any]:
    """Return the link that opens the brief in Factorial."""
    try:
        from process_improve.experiments.app_link import brief_link  # noqa: PLC0415

        responses = [r.model_dump(exclude_none=True) for r in spec.responses]
        link = brief_link(spec.factors, responses, spec.constraints, spec.aim)
        counted = [(len(spec.factors), "factor"), (len(responses), "response"), (len(spec.constraints or []), "limit")]
        *first, last = [f"{n} {word}{'' if n == 1 else 's'}" for n, word in counted if n]
        said = f"{', '.join(first)} and {last}"  # a brief has a factor and a response at least
        return clean(
            {
                "link": link,
                "opens": f"A study to check, with {said}. Factorial makes the design in the reader's browser.",
            }
        )
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool open_in_factorial failed")
        return {"error": str(e)}


_register("open_in_factorial")
