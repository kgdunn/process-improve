# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``covering_array``, runs that hold every combination of the levels of any few factors (#1553)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Hashable
from typing import Annotated, Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictBool, StrictInt

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.tool_spec import clean, tool_spec

#: The most combinations the tool covers: the search takes up to about 15 s at this many.
MAX_TOOL_COMBINATIONS = 5000
#: The most disallowed combinations the tool takes, once each rule is written out as its combinations: the search
#: slows with each one, and 100 of them keep it near the time above.
MAX_TOOL_DISALLOWED = 100

#: The highest strength of a set of factors in ``higher_strength``: counting a set's combinations takes a pass over
#: its subsets, and 4 of 30 factors is 27,405 of them.
MAX_TOOL_HIGHER_STRENGTH = 4

#: A factor's level, as JSON gives it.
Level = StrictBool | StrictInt | FiniteFloat | str
#: A disallowed combination: a mapping from factor to level, or a rule that holds for the runs that cannot be made.
Disallowed = dict[str, Level] | Annotated[str, Field(max_length=500)]


def combination_count(sizes: list[int], strength: int) -> int:
    """Return the number of combinations of the levels of any ``strength`` factors with these numbers of levels."""
    return sum(math.prod(subset) for subset in itertools.combinations(sizes, strength))


class HigherStrength(BaseModel):
    """A set of factors with the strength it needs."""

    model_config = ConfigDict(extra="forbid")

    factors: list[str] = Field(..., min_length=2, max_length=30, description="The names of the factors in the set.")
    strength: StrictInt = Field(
        ..., description="Every combination of the levels of this many factors of the set is in a run."
    )


def stronger_sets(
    entries: list[HigherStrength] | None, strength: int, sizes: dict[str, int]
) -> tuple[list[tuple[list[str], int]], int] | str:
    """Return the ``higher_strength`` pairs of a tool's input, and the number of combinations they add.

    Parameters
    ----------
    entries : list of HigherStrength or None
        The sets of factors of the tool's input.
    strength : int
        The strength of the tool's input, which each set's strength must be above.
    sizes : dict of str to int
        The number of levels of each factor, by its name.

    Returns
    -------
    tuple of (list of tuple, int), or str
        The pairs ``(factors, strength)`` and the number of combinations of levels they add, or
        the error to return when ``strength`` is above the number of factors, or a set's strength
        is not above ``strength``, or is above 4 or its number of factors.
    """
    if not 1 <= strength <= len(sizes):  # the library's own message, before any set's (#1553)
        return f"strength must be a whole number from 1 to the number of factors, {len(sizes)}. Got {strength!r}."
    pairs = [(entry.factors, entry.strength) for entry in entries or []]
    n_combinations = 0
    for factors, higher in pairs:
        if not strength < higher <= min(MAX_TOOL_HIGHER_STRENGTH, len(factors)):
            return (
                f"The strength of {factors} must be above {strength} and at most "
                f"{min(MAX_TOOL_HIGHER_STRENGTH, len(factors))}. Got {higher}."
            )
        n_combinations += combination_count([sizes.get(name, 0) for name in factors], higher)
    return pairs, n_combinations


class CoveringArrayInput(BaseModel):
    """Input contract for ``covering_array``."""

    model_config = ConfigDict(extra="forbid")

    levels: dict[str, Annotated[list[Level], Field(min_length=2, max_length=10)]] = Field(
        ...,
        min_length=1,
        max_length=30,
        description=(
            "The levels of each factor, by its name, 2 to 10 levels each: "
            "{'browser': ['chrome', 'firefox', 'safari'], 'system': ['linux', 'mac', 'windows'], ...}."
        ),
    )
    strength: int = Field(
        2, ge=1, le=3, description="Every combination of the levels of this many factors is in at least `times` runs."
    )
    disallowed: list[Disallowed] | None = Field(
        None,
        max_length=100,
        description="Combinations that cannot be run, each a mapping from factor to level, "
        "[{'browser': 'safari', 'system': 'linux'}], or a rule that holds for the runs that cannot be made, "
        "\"browser == 'safari' and system != 'mac'\" (comparisons ==, !=, <, <=, >, >= of factors with levels, "
        "joined by and, or, not; a factor name that is not a plain word goes in back-ticks). No run holds one. "
        f"At most {MAX_TOOL_DISALLOWED} combinations in all, a rule counting as the combinations it holds for.",
    )
    existing_runs: list[dict[str, Level]] | None = Field(
        None,
        max_length=500,
        description="Runs already made, one dict per run with every factor. The array keeps them first and adds "
        "runs for the combinations they do not hold `times` times.",
    )
    # The search's moves are capped, so without disallowed combinations 3 times takes about as long as 1 at the
    # most combinations above. The greedy start is not capped: with the most disallowed combinations, 3 times
    # took twice as long as 1 (21 s against 10 s for 18 three-level factors and 100 pairs).
    times: int = Field(
        1,
        ge=1,
        le=3,
        description="Each combination is in at least this many runs. 2 or 3 still finds a failure that does not show "
        "every time it is run, or when a run is lost.",
    )
    random_state: int = Field(42, description="Seed of the search. The same seed gives the same runs.")
    higher_strength: list[HigherStrength] | None = Field(
        None,
        max_length=10,
        description="Sets of factors that need a higher strength than the others: "
        "[{'factors': ['system', 'browser', 'database'], 'strength': 3}] holds every combination of the levels of "
        "those three factors, and every combination of `strength` of all the factors. Each strength is above "
        "`strength` and at most 4 and the number of factors in its set.",
    )


@tool_spec(
    name="covering_array",
    description=(
        "Build the runs of a covering array: every combination of the levels of any `strength` factors is in at least "
        "one run (or in `times` runs), in far fewer runs than a factorial. It is a plan for finding a failure that a "
        "combination of settings causes (software configurations, the parts of an assembly, a recipe's ingredients), "
        "not for estimating effects: use generate_design for that. Returns 'design' (one dict per run: existing_runs "
        "first, then the runs added), 'n_runs' and 'lower_bound', a run count that no such array is below; the design "
        "is the smallest there is when n_runs equals it. After the runs, combination_coverage with `passed` lists the "
        "combinations found only in failing runs."
    ),
    input_model=CoveringArrayInput,
    rng={"uses_rng": True, "seed_param": "random_state", "default_seed": 42},
    examples="""
    # "Test every pair of browser, system and locale settings in few runs"
        -> ``covering_array(levels={"browser": ["chrome", "firefox", "safari"],
                "system": ["linux", "mac", "windows"], "locale": ["en", "de", "ja"]})``

    # "Safari only runs on the mac"
        -> ``covering_array(..., disallowed=["browser == 'safari' and system != 'mac'"])``

    # "A failure shows only some of the time: test each pair twice"
        -> ``covering_array(..., times=2)``

    # "Every pair, and every combination of the system, browser and database together"
        -> ``covering_array(..., higher_strength=[{"factors": ["system", "browser", "database"], "strength": 3}])``

    # "We already ran these six configurations: what more is needed?"
        -> ``covering_array(..., existing_runs=[{"browser": "chrome", "system": "linux", "locale": "en"}, ...])``
    """,
    category="experiments",
)
def covering_array_tool(spec: CoveringArrayInput) -> dict[str, Any]:
    """Build a covering array of the given strength."""
    try:
        from process_improve.experiments.covering_arrays import _coded, covering_array  # noqa: PLC0415

        sizes = {name: len(column) for name, column in spec.levels.items()}
        stronger = stronger_sets(spec.higher_strength, spec.strength, sizes)
        if isinstance(stronger, str):
            return {"error": stronger}
        higher_strength, n_higher = stronger
        n_combinations = combination_count(list(sizes.values()), spec.strength) + n_higher
        if n_combinations > MAX_TOOL_COMBINATIONS:
            return {
                "error": f"There are {n_combinations:,} combinations of levels to cover; the tool "
                f"covers at most {MAX_TOOL_COMBINATIONS:,}. Lower strength, or leave out factors or levels."
            }
        values: list[list[Hashable]] = [list(column) for column in spec.levels.values()]
        n_disallowed = len(_coded(spec.disallowed, list(spec.levels), values))
        if n_disallowed > MAX_TOOL_DISALLOWED:
            return {
                "error": f"The disallowed entries hold {n_disallowed:,} combinations of levels; the tool takes at most "
                f"{MAX_TOOL_DISALLOWED}. Write rules that hold for fewer combinations."
            }
        found = covering_array(
            spec.levels,
            strength=spec.strength,
            disallowed=spec.disallowed,
            existing_runs=pd.DataFrame(spec.existing_runs, dtype=object) if spec.existing_runs else None,
            times=spec.times,
            random_state=spec.random_state,
            higher_strength=higher_strength,
        )
        return clean(
            {
                "design": found["design"].to_dict("records"),
                "n_runs": len(found["design"]),
                "lower_bound": found["lower_bound"],
            }
        )
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool covering_array failed")
        return {"error": str(e)}


_register("covering_array")
