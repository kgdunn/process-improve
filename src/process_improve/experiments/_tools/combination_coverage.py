# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``combination_coverage``, the combinations a set of runs holds, and those only in failing runs."""

from __future__ import annotations

from typing import Annotated, Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.experiments._tools.covering_array import (
    Disallowed,
    HigherStrength,
    Level,
    combination_count,
    stronger_sets,
)
from process_improve.tool_spec import clean, tool_spec

#: The most combinations the tool checks: about 10 s at this many with a disallowed combination, far less without.
MAX_TOOL_COMBINATIONS = 50_000


class CombinationCoverageInput(BaseModel):
    """Input contract for ``combination_coverage``."""

    model_config = ConfigDict(extra="forbid")

    runs: list[Annotated[dict[str, Level], Field(min_length=1, max_length=30)]] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The runs, one dict per run with the same factors in each: "
        "[{'browser': 'chrome', 'system': 'linux'}, ...]. At most 1000 runs of 30 factors.",
    )
    strength: int = Field(2, ge=1, le=3, description="The number of factors in a combination.")
    levels: dict[str, Annotated[list[Level], Field(min_length=1, max_length=1000)]] | None = Field(
        None,
        max_length=30,
        description="The levels of each factor, by its name. The default is the levels found in runs, so a level "
        "that no run holds is not missed unless it is given here.",
    )
    disallowed: list[Disallowed] | None = Field(
        None,
        max_length=100,
        description="Combinations that cannot be run, each a mapping from factor to level or a rule that holds for "
        "the runs that cannot be made, as in covering_array. A combination that no allowed run can hold is not "
        "counted.",
    )
    times: int = Field(
        1, ge=1, le=1000, description="The number of runs that must hold a combination for it to count as held."
    )
    higher_strength: list[HigherStrength] | None = Field(
        None,
        max_length=10,
        description="Sets of factors whose combinations of more factors are counted too, as in covering_array: "
        "[{'factors': ['system', 'browser', 'database'], 'strength': 3}]. Each strength is above `strength` and at "
        "most 4 and the number of factors in its set.",
    )
    passed: list[StrictBool] | None = Field(
        None,
        description="Whether each run passed, in the order of runs. With it, the combinations of up to `strength` "
        "factors, and of up to a set's strength of the factors of each set in `higher_strength`, that are in failing "
        "runs and in no passing run are listed.",
    )


@tool_spec(
    name="combination_coverage",
    description=(
        "Check a set of runs, such as a test plan or a covering array: 'coverage' is the fraction of the combinations "
        "of the levels of any `strength` factors, and of more factors in each set of `higher_strength`, that the "
        "runs hold in at least `times` runs (1.0 for a covering array of that strength, times and higher_strength). "
        "With `passed`, after the runs are made, 'failing_combinations' lists the candidates for the cause of a "
        "failure: each combination of up to `strength` factors (or of up to a set's strength of its factors) found in "
        "failing runs and in no passing run, with 'n_factors' and 'n_failing_runs', fewest factors and most failing "
        "runs first. A candidate is not proof: run it again with the other factors changed to confirm it."
    ),
    input_model=CombinationCoverageInput,
    examples="""
    # "What fraction of the pairs of settings do our 40 regression tests cover?"
        -> ``combination_coverage(runs=[{"browser": "chrome", "system": "linux", ...}, ...], strength=2)``

    # "Runs 3 and 7 failed: which combination is to blame?"
        -> ``combination_coverage(runs=[...], passed=[True, True, True, False, True, True, True, False, ...])``

    # "Are all the triples of browser, system and database in our plan, beside every pair?"
        -> ``combination_coverage(runs=[...], higher_strength=[{"factors": ["browser", "system", "database"],
           "strength": 3}])``
    """,
    category="experiments",
)
def combination_coverage_tool(spec: CombinationCoverageInput) -> dict[str, Any]:
    """Return the coverage of the runs and, with their outcomes, the combinations found only in failing runs."""
    try:
        from process_improve.experiments.covering_arrays import (  # noqa: PLC0415
            combination_coverage,
            failing_combinations,
        )

        changed = next((row for row, run in enumerate(spec.runs) if run.keys() != spec.runs[0].keys()), None)
        if changed is not None:
            return {"error": f"Run {changed} does not name the same factors as run 0. Every run names every factor."}
        design = pd.DataFrame(spec.runs, dtype=object)  # as given: one dtype would read 1 as 1.0
        sizes = {
            str(name): len(spec.levels.get(str(name), [])) if spec.levels else design[name].nunique() for name in design
        }
        stronger = stronger_sets(spec.higher_strength, spec.strength, sizes)
        if isinstance(stronger, str):
            return {"error": stronger}
        higher_strength, n_higher = stronger
        n_combinations = combination_count(list(sizes.values()), spec.strength) + n_higher
        if n_combinations > MAX_TOOL_COMBINATIONS:
            return {
                "error": f"There are {n_combinations:,} combinations of levels to check; the tool "
                f"checks at most {MAX_TOOL_COMBINATIONS:,}. Lower strength, or leave out factors, levels or sets."
            }
        result: dict[str, Any] = {
            "coverage": combination_coverage(
                design,
                spec.strength,
                levels=spec.levels,
                disallowed=spec.disallowed,
                times=spec.times,
                higher_strength=higher_strength,
            ),
            "n_runs": len(design),
        }
        if spec.passed is not None:
            found = failing_combinations(design, spec.passed, spec.strength, higher_strength)
            result["failing_combinations"] = found.to_dict("records")
        return clean(result)
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool combination_coverage failed")
        return {"error": str(e)}


_register("combination_coverage")
