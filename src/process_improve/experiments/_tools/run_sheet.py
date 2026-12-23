# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrappers: ``write_run_sheet`` and ``read_run_sheet``, a design out to the lab and its results back."""

from __future__ import annotations

import base64
import io
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from process_improve.experiments._tools import (
    _TOOL_EXPECTED_EXCEPTIONS,
    MAX_DESIGN_FACTORS,
    MAX_TOOL_RESPONSES,
    _register,
    logger,
)
from process_improve.tool_spec import clean, tool_spec

_FACTORS = (
    "The factors, as for generate_design: continuous ({'name', 'low', 'high', 'units'}) or categorical "
    "({'name', 'type': 'categorical', 'levels': [...]})."
)
_LABELS = (
    "How the factors' columns are named: omitted for the factors' own names, 'X' for X01, X02, ... in the order "
    "of factors, or a mapping from a factor's name to its column, e.g. {'Temperature': 'X01'}."
)


class WriteRunSheetInput(BaseModel):
    """Input contract for ``write_run_sheet``."""

    model_config = ConfigDict(extra="forbid")

    runs: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description=(
            "The runs in the factors' actual units, one dict per run: generate_design's 'design_actual', or the "
            "'runs' recommend_next_step returns. The block and the plots of a run ('Block', 'WholePlot', 'SubPlot', "
            "'Row', 'Column') are kept."
        ),
    )
    factors: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_DESIGN_FACTORS, description=_FACTORS)
    units: Literal["actual", "coded"] = Field(
        "actual", description="Write the settings in actual units, or coded from -1 (low) to +1 (high)."
    )
    labels: Literal["X"] | dict[str, str] | None = Field(None, description=_LABELS)
    responses: list[str] = Field(
        ["y"], max_length=MAX_TOOL_RESPONSES, description="Response columns, written empty for the results."
    )
    file_format: Literal["csv", "xlsx"] = Field(
        "csv", description="'csv' returns the sheet as CSV text; 'xlsx' as a base64-encoded Excel workbook."
    )


class ReadRunSheetInput(BaseModel):
    """Input contract for ``read_run_sheet``."""

    model_config = ConfigDict(extra="forbid")

    csv_text: str | None = Field(None, description="The run sheet as CSV text, with a header row.")
    xlsx_base64: str | None = Field(None, description="The run sheet as a base64-encoded .xlsx or .xls workbook.")
    factors: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_DESIGN_FACTORS, description=_FACTORS)
    labels: Literal["X"] | dict[str, str] | None = Field(None, description=_LABELS)
    units: Literal["auto", "actual", "coded"] = Field(
        "auto",
        description=(
            "The units of the settings. 'auto' reads them as coded when every setting is between -1 and +1 and "
            "some cannot be an actual value, otherwise as actual; the reply says which. That is a guess: state the "
            "units when you know them, above all for a coded sheet with axial runs beyond -1 and +1, which 'auto' "
            "takes for actual."
        ),
    )

    @model_validator(mode="after")
    def _one_source(self) -> ReadRunSheetInput:
        if (self.csv_text is None) == (self.xlsx_base64 is None):
            raise ValueError("Give the run sheet once: as csv_text or as xlsx_base64.")
        return self


@tool_spec(
    name="write_run_sheet",
    description=(
        "Write runs as a run sheet for the people or the system that make them: one row per run in the order "
        "given, numbered in a 'Run' column, the settings in actual or coded units under the factors' names or "
        "labels such as X01..Xnn, and empty response columns to fill in. Returns the sheet as CSV text (or a "
        "base64 .xlsx), its columns, and which factor each column holds. Read the filled sheet back with "
        "read_run_sheet."
    ),
    input_model=WriteRunSheetInput,
    examples="""
    # "Give me the runs as a CSV with columns X01..X12 in real units, for the upload"
        -> ``write_run_sheet(runs=<design_actual>, factors=[...], labels="X", responses=["Hardness"])``
    """,
    category="experiments",
)
def write_run_sheet_tool(spec: WriteRunSheetInput) -> dict[str, Any]:
    """Write the runs as a run sheet."""
    try:
        from process_improve.experiments.factor import Factor  # noqa: PLC0415
        from process_improve.experiments.run_sheet import _without_the_clock, run_sheet  # noqa: PLC0415

        factors = [Factor(**f) for f in spec.factors]
        sheet = run_sheet(spec.runs, factors, units=spec.units, labels=spec.labels, responses=spec.responses)
        output: dict[str, Any] = {
            "columns": list(sheet.columns),
            "factor_columns": sheet.attrs["columns"],
            "n_runs": len(sheet),
        }
        if spec.file_format == "csv":
            output["csv"] = sheet.to_csv(index=False)
        else:
            buf = io.BytesIO()
            sheet.to_excel(buf, index=False, sheet_name="Runs")
            output["xlsx_base64"] = base64.b64encode(_without_the_clock(buf.getvalue())).decode("ascii")
        return clean(output)
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool write_run_sheet failed")
        return {"error": str(e)}


@tool_spec(
    name="read_run_sheet",
    description=(
        "Read a filled run sheet (CSV text or a base64 Excel workbook) back into the factors' own names and "
        "actual units, from the labels (X01..Xnn, or the names) and the units it was written in. Returns 'runs' "
        "(the settings in actual units with the sheet's other columns, such as the responses; 'Run' comes back as "
        "'RunOrder', which is no factor to the other tools), 'runs_coded', "
        "'units_read', 'units_guessed' (true when units='auto' worked them out) and 'factor_columns'. "
        "Settings outside a factor's range come back with a warning under "
        "library_warnings. Pass 'runs' on to recommend_next_step, or to analyze_experiment as its design_matrix, with "
        "the response's name as its response_column. analyze_experiment takes every other column for a factor, so with "
        "two responses, or a column such as an operator's, first keep in each run only the keys of 'factor_columns', "
        "'RunOrder', 'Block', 'WholePlot', 'SubPlot', 'Row', 'Column' and that one response, and make one call for "
        "each response."
    ),
    input_model=ReadRunSheetInput,
    examples="""
    # "Here are the results the site gave back; read them in"
        -> ``read_run_sheet(csv_text="X01,X02,...,Hardness\\n1.1,160,...,92.3\\n...", factors=[...], labels="X")``
    """,
    category="experiments",
)
def read_run_sheet_tool(spec: ReadRunSheetInput) -> dict[str, Any]:
    """Read a filled run sheet."""
    try:
        from process_improve.experiments.factor import Factor  # noqa: PLC0415
        from process_improve.experiments.run_sheet import read_run_sheet, run_sheet  # noqa: PLC0415

        factors = [Factor(**f) for f in spec.factors]
        source: io.StringIO | bytes = (
            io.StringIO(spec.csv_text) if spec.csv_text is not None else base64.b64decode(spec.xlsx_base64 or "")
        )
        runs = read_run_sheet(source, factors, labels=spec.labels, units=spec.units)
        names = [f.name for f in factors]
        coded = run_sheet(runs, factors, units="coded", responses=())[names]
        return clean(
            {
                "runs": runs.to_dict(orient="records"),
                "runs_coded": pd.concat([coded, runs.drop(columns=names)], axis=1).to_dict(orient="records"),
                "units_read": runs.attrs["units"],
                "units_guessed": runs.attrs["units_guessed"],
                "factor_columns": runs.attrs["columns"],
                "n_runs": len(runs),
            }
        )
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool read_run_sheet failed")
        return {"error": str(e)}


_register("write_run_sheet")
_register("read_run_sheet")
