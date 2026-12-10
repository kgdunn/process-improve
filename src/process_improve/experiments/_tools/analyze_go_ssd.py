# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``analyze_go_ssd``, the two-stage analysis of a group-orthogonal supersaturated design."""

from __future__ import annotations

import dataclasses
from typing import Annotated, Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.tool_spec import clean, tool_spec

#: Columns a design carries that are not factors.
_NOT_FACTORS = frozenset({"RunOrder", "Block"})


class AnalyzeGoSsdInput(BaseModel):
    """Input contract for ``analyze_go_ssd``."""

    model_config = ConfigDict(extra="forbid")

    design_matrix: list[Annotated[dict[str, Any], Field(max_length=1000)]] = Field(
        ...,
        min_length=3,
        max_length=500,
        description=(
            "One dict per run with the factor settings, coded or in actual units (each factor is coded from its "
            "own lowest and highest value), and the response. Example: [{'X1': -1, 'X2': 1, ..., 'y': 12.1}, ...]."
        ),
    )
    response_column: str = Field(..., description="Name of the response column in design_matrix.")
    factor_names: list[str] | None = Field(
        None,
        min_length=1,
        description="The factor columns, each once. Default: every column except the response, RunOrder and Block.",
    )
    groups: list[list[str]] | None = Field(
        None,
        description=(
            "The factors of each group, as generate_design gives them in metadata['factor_groups']. Default: "
            "factors whose columns are correlated are put in one group."
        ),
    )
    alpha: float = Field(
        0.05, gt=0.0, lt=1.0, description="Significance level of the group tests, the factor search and the pooling."
    )


@tool_spec(
    name="analyze_go_ssd",
    description=(
        "Analyze the results of a group-orthogonal supersaturated design (GO-SSD, generate_design with "
        "design_type='go_ssd') in the two stages it is built for (Jones et al. 2020). The groups' columns are "
        "orthogonal to each other's, and the fake factors' columns give an error estimate that no active effect "
        "biases. Stage 1 tests each group with an F-test and pools the inactive groups into the error; stage 2 "
        "finds, in each active group, the fewest factors that leave no significant residual. A group of rank w "
        "resolves up to w - 1 active factors: a group listed in 'unresolved_groups' holds more, and needs runs "
        "that vary only its factors. Returns the group tests, the active main effects, the pooled error and the "
        "combined model's coefficients."
    ),
    input_model=AnalyzeGoSsdInput,
    examples="""
    # "Which of my 12 factors matter in this 12-run GO-SSD?"
        -> ``analyze_go_ssd(design_matrix=[{"X1": -1, "X2": 1, ..., "y": 4.2}, ...], response_column="y",
                groups=[["X1", "X2", "X3", "X4"], ["X5", "X6", "X7", "X8"], ["X9", "X10", "X11", "X12"]])``
    """,
    category="experiments",
)
def analyze_go_ssd_tool(spec: AnalyzeGoSsdInput) -> dict[str, Any]:
    """Run the two-stage GO-SSD analysis."""
    try:
        from process_improve.experiments.go_ssd import analyze_go_ssd  # noqa: PLC0415

        df = pd.DataFrame(spec.design_matrix)
        if spec.response_column not in df.columns:
            raise ValueError(f"response_column {spec.response_column!r} is not a column of design_matrix.")
        names = spec.factor_names
        if names is None:
            names = [c for c in df.columns if c != spec.response_column and c not in _NOT_FACTORS]
        missing = [name for name in names if name not in df.columns]
        if missing:
            raise ValueError(f"factor_names {missing} are not columns of design_matrix.")
        result = analyze_go_ssd(df[names], df[spec.response_column], groups=spec.groups, alpha=spec.alpha)
        return clean({"factor_names": names, "response_name": spec.response_column, **dataclasses.asdict(result)})
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool analyze_go_ssd failed")
        return {"error": str(e)}


_register("analyze_go_ssd")
