# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``augment_design`` (ENG-02)."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.tool_spec import clean, tool_spec


class AugmentDesignInput(BaseModel):
    """Input contract for ``augment_design``."""

    model_config = ConfigDict(extra="forbid")

    existing_design: list[dict[str, Any]] = Field(
        ...,
        min_length=2,
        description=(
            "Current design matrix as list of dicts with factor names as keys "
            "and coded values (-1/+1) as values, or proportions for a mixture design. A categorical factor "
            "takes its labels: replicate, add_center_points (spread evenly over the labels), foldover and "
            "semifold (which swap a two-level factor's labels) take one; the others refuse it. "
            "Levels not centered on 0, such as 0/1, are refused where the new runs are placed about 0 (foldover, "
            "semifold, add_center_points, add_axial_points, upgrade_to_rsm): code them to -1/+1. A fold with fold_on "
            "judges only the factors it names. "
            "Example: [{'A': -1, 'B': -1}, {'A': 1, 'B': -1}, ...]"
        ),
    )
    augmentation_type: Literal[
        "foldover",
        "semifold",
        "add_center_points",
        "add_axial_points",
        "add_runs_optimal",
        "add_runs_space_filling",
        "upgrade_to_rsm",
        "add_blocks",
        "replicate",
    ] = Field(
        ...,
        description="Type of augmentation to apply to the design.",
    )
    target_model: Literal["main_effects", "interactions", "quadratic"] | None = Field(
        None,
        description=(
            "Desired model after augmentation. Used by 'add_runs_optimal' "
            "and 'upgrade_to_rsm'. Default: 'interactions'."
        ),
    )
    n_additional_runs: int | None = Field(
        None,
        ge=1,
        description=(
            "Budget for additional runs. Interpretation depends on type: "
            "number of center points, D-optimal or space-filling runs, replicates, or blocks."
        ),
    )
    fold_on: str | list[str] | None = Field(
        None,
        description=(
            "foldover: the factor, or list of factors, whose signs the new runs switch; omitted folds every "
            "factor. Folding one factor separates its main effect and its two-factor interactions from the other "
            "main effects and two-factor interactions. semifold: the one factor to fold on; omitted picks the best. "
            "Refused for the other augmentations."
        ),
    )
    alpha: str | float | None = Field(
        None,
        description=(
            "Axial distance for add_axial_points or upgrade_to_rsm. "
            "'rotatable', 'face_centered', 'orthogonal', or a numeric value."
        ),
    )
    generators: list[str] | None = Field(
        None,
        description=(
            "Generator strings from the original fractional factorial design "
            "(e.g. ['D=ABC']). Needed for foldover/semifold alias analysis."
        ),
    )
    factor_names: list[str] | None = Field(
        None,
        description=(
            "The factor columns of existing_design. Default: every column except RunOrder and Block, refusing "
            "any that does not look like a factor (such as a measured response, or labels no two runs share). "
            "Name the factors when "
            "the design also carries responses."
        ),
    )
    random_state: int | None = Field(
        42,
        ge=0,
        description=(
            "Seed for the exchange's random starts (add_runs_optimal) and the sample of the region "
            "(add_runs_space_filling). Default 42, for reproducible runs."
        ),
    )
    hard_limits: list[str] | None = Field(
        None,
        description=(
            "Factors whose coded -1 and +1 are limits of the process (a safety limit, an instrument's range): "
            "no new run may set them past those levels. With any named, add_axial_points and upgrade_to_rsm put "
            "the axial runs on the faces (alpha = 1) unless alpha is given, and refuse an alpha above 1."
        ),
    )
    region: dict[str, Any] | None = Field(
        None,
        description=(
            "Limits on the settings that every new run keeps to, as {'factors': [...], 'constraints': [...]}: "
            "pass metadata['region'] from generate_design, whose factors' low and high are the design's -1 and +1. "
            "add_runs_optimal then chooses runs inside the limits, add_center_points moves the center runs to the "
            "region's central setting when the center breaks a limit, and any other new run that breaks a limit "
            "is refused with the run and the limit named."
        ),
    )
    new_runs_block: bool | None = Field(
        None,
        description=(
            "True puts the new runs in a block of their own, as runs made later usually are: each run gains a Block, "
            "and the explanation names the model terms the blocks are confounded with (center runs alone in a "
            "block take the curvature with them). add_runs_optimal then chooses runs with the block effect in the "
            "model. Default: True for upgrade_to_rsm, False otherwise; add_blocks refuses True."
        ),
    )
    method: Literal["maximin", "maxpro"] | None = Field(
        None,
        description=(
            "add_runs_space_filling only: how the new runs are placed. 'maximin' (default) makes the smallest "
            "distance from a new run to any other run as large as possible. 'maxpro' (maximum projection) keeps the "
            "new runs off the levels the existing runs use, in every factor, which suits a model in which only "
            "some factors matter. Refused for the other augmentations."
        ),
    )


@tool_spec(
    name="augment_design",
    description=(
        "Extend or modify an existing experimental design. Supports foldover (separates main effects "
        "from 2-factor interactions: resolution III becomes IV, while 2-factor interactions aliased "
        "through even-length words stay aliased), semifold (half the runs; partially de-aliases the "
        "effects aliased through words containing the fold factor, leaving them correlated), "
        "adding center points (test for curvature), adding axial/star points (upgrade to CCD "
        "for response surface modeling), D-optimal augmentation (add runs to maximize information), "
        "adding space-filling runs (they fill the gaps between the existing runs, with no model in "
        "mind: before a Gaussian-process or machine-learning model), "
        "upgrade to RSM (convert screening design to response surface design), add blocks "
        "(retroactively confound block effects with high-order interactions), and replication "
        "(improve precision estimates). "
        "A mixture design, whose runs are blends with proportions that sum to 1, takes four of these: "
        "add_axial_points adds its axial check blends (each midway between the centroid of the simplex "
        "and a vertex), add_center_points adds runs at the centroid, add_runs_space_filling adds blends that "
        "fill the gaps, and replicate copies the runs; the others are refused. "
        "Always returns the augmented design matrix plus an explanation of what changed in the "
        "alias structure (which effects are now uncorrelated, which are correlated and in what model the runs "
        "estimate them together, and which are still fully aliased) and in the design properties."
    ),
    input_model=AugmentDesignInput,
    examples="""
    # "Fold over my 2^(7-4) screening design to separate the main effects from two-factor interactions"
        -> ``augment_design(existing_design=[...], augmentation_type="foldover",
                generators=["D=AB", "E=AC", "F=BC", "G=ABC"])``

    # "A looks active: separate it and its interactions from the other effects, run as a second block"
        -> ``augment_design(existing_design=[...], augmentation_type="foldover", fold_on="A",
                generators=["D=AB", "E=AC", "F=BC", "G=ABC"], new_runs_block=True)``

    # "Add 5 center points to test for curvature"
        -> ``augment_design(existing_design=[...], augmentation_type="add_center_points",
                n_additional_runs=5)``

    # "Upgrade my screening design to a CCD for response surface modeling"
        -> ``augment_design(existing_design=[...], augmentation_type="upgrade_to_rsm",
                alpha="rotatable", target_model="quadratic")``

    # "Make it a response surface design, but pressure cannot go past 3 bar (coded +1)"
        -> ``augment_design(existing_design=[...], augmentation_type="upgrade_to_rsm",
                hard_limits=["Pressure"])``

    # "Add axial check blends to my simplex-centroid mixture design"
        -> ``augment_design(existing_design=[...], augmentation_type="add_axial_points")``

    # "Add 6 D-optimal runs to improve my design"
        -> ``augment_design(existing_design=[...], augmentation_type="add_runs_optimal",
                n_additional_runs=6, target_model="interactions")``

    # "I ran a 2^3 factorial; add 10 runs spread through the region for a Gaussian-process model"
        -> ``augment_design(existing_design=[...], augmentation_type="add_runs_space_filling",
                n_additional_runs=10, method="maxpro")``

    # "One run could not be made; add 4 runs that keep to the new limit 3*T + 5*D <= 600"
        -> ``augment_design(existing_design=[...], augmentation_type="add_runs_optimal",
                n_additional_runs=4, region={"factors": [...], "constraints": ["3*T + 5*D <= 600"]})``
    """,
    category="experiments",
    rng={"uses_rng": True, "seed_param": "random_state", "default_seed": 42},
)
def augment_design_tool(spec: AugmentDesignInput) -> dict[str, Any]:
    """Augment an existing design."""
    try:
        from process_improve.experiments.augment import augment_design  # noqa: PLC0415

        df = pd.DataFrame(spec.existing_design)
        result = augment_design(
            existing_design=df,
            augmentation_type=spec.augmentation_type,
            target_model=spec.target_model,
            n_additional_runs=spec.n_additional_runs,
            fold_on=spec.fold_on,
            alpha=spec.alpha,
            generators=spec.generators,
            random_state=spec.random_state,
            factor_names=spec.factor_names,
            hard_limits=spec.hard_limits,
            region=spec.region,
            new_runs_block=spec.new_runs_block,
            method=spec.method,
        )
        return clean(result)
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool augment_design failed")
        return {"error": str(e)}


_register("augment_design")
