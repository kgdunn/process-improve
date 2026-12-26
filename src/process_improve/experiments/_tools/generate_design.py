# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``generate_design`` (ENG-02)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from process_improve.experiments._tools import (
    _TOOL_EXPECTED_EXCEPTIONS,
    MAX_DESIGN_FACTORS,
    MAX_TOOL_RUNS,
    _register,
    logger,
)
from process_improve.tool_spec import clean, tool_spec


class GenerateDesignInput(BaseModel):
    """Input contract for ``generate_design``."""

    model_config = ConfigDict(extra="forbid")

    factors: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=MAX_DESIGN_FACTORS,
        description=(
            "List of factor specifications (name, type, low/high or levels, units). Add 'hard_limits': true "
            "when low and high are limits of the process (a safety limit, an instrument's range): a CCD is then "
            "face-centered by default, and a design that would set the factor past them is refused. Add "
            "'min_when_used' to an ingredient with low 0 that is either left out or used at no less than that "
            "amount: no run then sets it between 0 and the minimum. Add 'group' to a mixture component that is "
            "part of a major component which is a blend itself (a fat phase, a sugar phase): the name of that "
            "major component."
        ),
    )
    design_type: (
        Literal[
            "full_factorial",
            "fractional_factorial",
            "plackett_burman",
            "box_behnken",
            "doehlert",
            "regular_simplex",
            "koshal",
            "three_level_screening",
            "ccd",
            "dsd",
            "omars",
            "omars_ilp",
            "d_optimal",
            "i_optimal",
            "a_optimal",
            "e_optimal",
            "g_optimal",
            "k_optimal",
            "alias_optimal",
            "mixture",
            "mixture_screening",
            "simplex_centroid",
            "extreme_vertices",
            "taguchi",
            "main_effects_plan",
            "supersaturated",
            "go_ssd",
            "latin_hypercube",
            "maximin_lhs",
            "uniform",
            "sobol",
            "halton",
            "maximin",
            "audze_eglais",
            "maximum_entropy",
            "imse",
            "maxpro",
            "clustered_maxpro",
        ]
        | None
    ) = Field(
        None,
        description="Design type. If omitted, auto-selected based on factors and budget.",
    )
    budget: int | None = Field(
        None,
        ge=1,
        le=MAX_TOOL_RUNS,
        description="Maximum number of experimental runs.",
    )
    n_center_points: int | None = Field(
        None,
        ge=0,
        le=50,
        description=(
            "Number of center runs in the whole design; they are not replicated with n_replicates, "
            "but for an ORTH-augment DSD's own, which balance its categorical columns. "
            "Default: 3 for factorial, Plackett-Burman, regular simplex, CCD, Box-Behnken and Doehlert designs, "
            "and the design's own for the others. For a DSD or OMARS design, the total number of center runs. "
            "Other design types take no center points."
        ),
    )
    n_replicates: int = Field(
        1,
        ge=1,
        le=50,
        description=(
            "Number of replicates of the design's runs, center runs excepted but for an ORTH-augment DSD's own "
            "(default: 1)."
        ),
    )
    n_blocks: int | None = Field(
        None,
        ge=2,
        description=(
            "Number of blocks. A replicated two-level factorial gives whole replicates to the blocks where it can, "
            "which confounds nothing; a replicate is split by confounding high-order interactions (never a main "
            "effect), named in metadata['blocking']; a fractional factorial whose fraction cannot be split so takes "
            "the best fraction of its size that can, named in metadata['fraction_note']. "
            "A CCD puts its axial runs in one block and its cube runs in the others "
            "(2, 3, 5, ... blocks), and without alpha takes the axial distance that blocks it orthogonally. "
            "Other designs are blocked by exchange. Runs are randomized within blocks."
        ),
    )
    resolution: int | None = Field(
        None,
        ge=3,
        le=8,
        description="Minimum resolution for fractional factorials (3 for III, 4 for IV, 5 for V, ...).",
    )
    generators: list[str] | None = Field(
        None,
        description='Explicit fractional-factorial generators, e.g. ["D=ABC", "E=AC"].',
    )
    alpha: Literal["rotatable", "face_centered", "inscribed", "orthogonal"] | float | None = Field(
        None,
        description="Axial distance for CCD designs: a name or a positive number.",
    )
    cube: Literal["full", "fractional", "plackett_burman"] = Field(
        "full",
        description=(
            "CCD cube portion: the full 2^k factorial, a fractional factorial (resolution V, or Hartley's small "
            "composite design), or k columns of a Plackett-Burman design (a smaller small composite design)."
        ),
    )
    categorical_method: Literal["dsd", "orth"] = Field(
        "dsd",
        description=(
            "For a DSD with two-level categorical factors: 'dsd' (DSD-augment, the default: main effects clear "
            "of second-order effects) or 'orth' (ORTH-augment: main effects orthogonal to each other, for two "
            "more center runs with two or more categorical factors)."
        ),
    )
    model_type: str = Field(
        "interactions",
        description=(
            "Model the optimal, mixture and Koshal designs are built for: 'main_effects', 'interactions' or "
            "'quadratic' (mixtures also accept 'linear', 'special_cubic', 'cubic' and the 'scheffe_*' names). "
            "With mixture components beside process factors these name the polynomial of that order in all of "
            "them ('quadratic' is the Kowalski-Cornell-Vining model); 'scheffe_quadratic + main_effects' adds a "
            "Scheffe model and a process model, and 'scheffe_quadratic * interactions' crosses them. For mixture "
            "components in groups, each group held to a fixed total by a constraint, "
            "'scheffe_quadratic * scheffe_linear' crosses one Scheffe model per group, in the groups' order."
        ),
    )
    constraints: list[str] | None = Field(
        None,
        description=(
            'Inequalities on the factors in actual units, e.g. ["3*T + 5*D <= 600", "400 <= 3*T + 5*D"]. '
            "Enforced by the optimal designs, constrained mixtures and the sobol, halton and maximin designs. "
            "A constraint on mixture components is linear in the proportions, or a ratio of two linear "
            'expressions against a number, e.g. "A / B <= 2.5", where the bounds keep the denominator above zero. '
            "A constraint may also compare a categorical factor with its levels and join comparisons with and, "
            "or, not: \"not (catalyst == 'B' and solvent == 'Y')\" disallows a combination of levels, and "
            "\"not (catalyst == 'B' and T > 180)\" limits T when the catalyst is B (optimal designs only). "
            "A constraint may limit how many factors a run uses, a factor at 0 being left out: "
            '"count_nonzero(A, B, C, D) <= 2", "count_nonzero(A, B, C) == 1" or '
            '"3 <= count_nonzero(A, B, C, ...) <= 5" (optimal designs and constrained mixtures only).'
        ),
    )
    candidates: list[dict[str, Any]] | None = Field(
        None,
        description=(
            "Settings the runs must be chosen from (optimal designs only), one record per candidate, in actual "
            "units: historical operating points, equipment settings, or blends that can be made."
        ),
    )
    fixed_runs: list[dict[str, Any]] | None = Field(
        None,
        description=(
            "Runs to keep (optimal designs only), one record per run, continuous factors in coded [-1, 1] units "
            "and categorical factors as labels. They count towards the budget."
        ),
    )
    hard_to_change: list[str] | None = Field(
        None,
        description=(
            "Names of hard-to-change factors, for a split-plot design: they are set once for each whole plot. "
            "Only the optimal design types build one; any other design_type raises an error."
        ),
    )
    very_hard_to_change: list[str] | None = Field(
        None,
        description=(
            "With hard_to_change, names of a second set of factors that are set for a group of runs, for a design "
            "with two kinds of plot. With crossed=false, a split-split-plot design: these factors are set once for "
            "each whole plot, and the hard_to_change factors once for each subplot inside it. D-, I- or A-optimal "
            "design types only; candidates and blocks raise an error."
        ),
    )
    crossed: bool = Field(
        False,
        description=(
            "true, with hard_to_change and very_hard_to_change, gives a strip-plot (two-way split-plot) design: "
            "the very_hard_to_change factors are set once for each row, the hard_to_change factors once for each "
            "column, and every row meets every column in one run, so budget is rows times columns."
        ),
    )
    orthogonal_array: str | None = Field(
        None,
        description=(
            "For design_type 'taguchi': the orthogonal array to use, such as 'L8' or 'L8(2^7)', in place of the "
            "smallest that holds the factors, for instance an L8 outer array for three noise factors. Factors "
            "take the least aliased columns of their level counts when the array has enough of each count; "
            "otherwise the columns are assigned in order."
        ),
    )
    block_generators: list[str] | None = Field(
        None,
        description=(
            'The interaction words that define the blocks of a two-level full or fractional factorial, e.g. ["ADE", '
            '"BCE"] for four blocks (join names longer than one letter with "*"), in place of the words the library '
            "would choose. n_blocks, when given, must be 2 to the power of their number."
        ),
    )
    potential_terms: str | list[str] | None = Field(
        None,
        description=(
            "For design_type 'd_optimal': terms beyond model_type that may be active although the runs cannot "
            "estimate them all, for a Bayesian D-optimal design. A larger model type ('interactions' or "
            "'quadratic') or the terms by name, an interaction as 'A:B' and a square as 'A^2'. The budget must "
            "cover the model_type terms only. Not with hard_to_change or mixture components."
        ),
    )
    tau: float | None = Field(
        None,
        gt=0,
        description=(
            "With potential_terms only, the prior standard deviation of a potential term's coefficient in units of "
            "the error standard deviation (default 1.0); near 0 the design is the D-optimal one for model_type alone."
        ),
    )
    alias_terms: str | list[str] | None = Field(
        None,
        description=(
            "For design_type 'alias_optimal': the terms left out of model_type whose aliasing with its terms is "
            "made as small as possible, as a larger model type or the terms by name ('A:B', 'A^2'). Default: the "
            "next larger model type. metadata['alias_sum_of_squares'] reports tr(A'A)."
        ),
    )
    min_d_efficiency: float | None = Field(
        None,
        gt=0,
        le=1,
        description=(
            "For design_type 'alias_optimal' only: the least D-efficiency the design may have, as a fraction of the "
            "D-optimal design's for the same model, runs and candidates (default 0.9)."
        ),
    )
    theta: dict[str, float] | None = Field(
        None,
        description=(
            "For design_type 'maximum_entropy' and 'imse': the correlation parameter of each factor, by name, in "
            "1 / (the factor's units squared); a larger value says the response changes faster along that factor."
        ),
    )
    n_groups: int | None = Field(
        None,
        ge=2,
        le=200,  # designs_supersaturated._MAX_ORDER, the largest Hadamard order a GO-SSD is built from
        description=(
            "For design_type 'go_ssd' only: the number of groups, the first (the intercept and the fake factors) "
            "included: 2, or a multiple of 4 up to 200. Default: the most groups the run count allows."
        ),
    )
    face_dimension: int | None = Field(
        None,
        ge=0,
        strict=True,  # a JSON true would otherwise pass as 1
        description=(
            "For design_type 'extreme_vertices' only: the largest dimension of the faces of the region whose "
            "centroids the design takes (1: the edge midpoints, 2: also the centroids of the 2-dimensional faces, "
            "...), from 0 (the vertices alone) to the number of components less one, which adds the overall "
            "centroid. Commercial software calls face_dimension + 1 the design's degree. Default: McLean and "
            "Anderson's design, the vertices, the facet centroids and the centroid."
        ),
    )
    random_state: int = Field(
        42,
        ge=0,
        description="Seed for the run order and any random search (default: 42).",
    )

    @model_validator(mode="after")
    def _settings_that_apply(self) -> GenerateDesignInput:
        """Refuse a setting the design would ignore, rather than return a design made without it."""
        if self.tau is not None and self.potential_terms is None:
            msg = "tau is the prior of the potential_terms' coefficients: give potential_terms with it."
            raise ValueError(msg)
        if self.min_d_efficiency is not None and self.design_type != "alias_optimal":
            msg = f"min_d_efficiency needs design_type='alias_optimal'; got design_type={self.design_type!r}."
            raise ValueError(msg)
        if self.face_dimension is not None and self.design_type != "extreme_vertices":
            msg = f"face_dimension needs design_type='extreme_vertices'; got design_type={self.design_type!r}."
            raise ValueError(msg)
        return self


def _jsonable(value: Any) -> Any:  # noqa: ANN401
    """Turn design metadata into JSON-friendly values: dataclasses and models to dicts, frames to records."""
    import dataclasses  # noqa: PLC0415

    import pandas as pd  # noqa: PLC0415
    from pydantic import BaseModel  # noqa: PLC0415

    if isinstance(value, BaseModel):  # a Factor, as a moved Doehlert design's metadata["factors"] holds
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


@tool_spec(
    name="generate_design",
    description=(
        "Generate an experimental design matrix for a designed experiment. "
        "Supports full factorial, fractional factorial, Plackett-Burman, Box-Behnken, Doehlert, "
        "Central Composite (CCD), Definitive Screening (DSD), D/I/A/E/G/K-optimal, mixture, "
        "OMARS, Taguchi, supersaturated (fewer runs than factors), group-orthogonal supersaturated (go_ssd: "
        "groups of factors orthogonal to each other, analysed with analyze_go_ssd) and space-filling designs "
        "(Latin hypercube, maximin, Audze-Eglais, maximum entropy, MaxPro, uniform, Sobol, Halton, "
        "and clustered MaxPro, which also places categorical factors). Constraints in actual units, "
        "a candidate set, "
        "fixed runs and blocks are supported. "
        "Each factor needs a name and type ('continuous', 'categorical', or 'mixture'); mixture components "
        "beside continuous or categorical process factors get an optimal mixture-process design. "
        "Continuous factors require 'low' and 'high' bounds. Categorical factors require 'levels'. "
        "If design_type is not specified, one is auto-selected based on the number of factors and budget. "
        "Returns the design matrix in both coded (-1/+1) and actual units, run order, and metadata, "
        "including metadata['region'] to pass on to evaluate_design and optimize_responses. "
        "The rows are already in the randomized order to run them: use them as they are listed. "
        "run_order[i] is the place row i had in the standard order, for reference, and is not to be applied again."
    ),
    input_model=GenerateDesignInput,
    rng={"uses_rng": True, "seed_param": "random_state", "default_seed": 42},
    examples="""
    # "Create a 2-factor CCD for Temperature (150-200 degC) and Pressure (1-5 bar)"
        -> ``generate_design(factors=[{"name": "Temperature", "low": 150, "high": 200, "units": "degC"},
                                      {"name": "Pressure", "low": 1, "high": 5, "units": "bar"}],
                             design_type="ccd", alpha="rotatable")``

    # "Screen 7 factors with minimal runs"
        -> ``generate_design(factors=[{"name": "A", "low": -1, "high": 1}, ...7 factors...],
                             design_type="plackett_burman")``

    # "Design 12 runs for Temperature and Dose, with 3*T + 5*D at most 600"
        -> ``generate_design(factors=[{"name": "T", "low": 100, "high": 150},
                                      {"name": "D", "low": 20, "high": 60}],
                             design_type="i_optimal", budget=12, model_type="quadratic",
                             constraints=["3*T + 5*D <= 600"])``

    # "Create a 2^(5-2) fractional factorial at resolution III"
        -> ``generate_design(factors=[{"name": f, "low": -1, "high": 1} for f in "ABCDE"],
                             design_type="fractional_factorial", resolution=3)``
    """,
    category="experiments",
)
def generate_design_tool(spec: GenerateDesignInput) -> dict[str, Any]:
    """Generate an experimental design."""
    try:
        import pandas as pd  # noqa: PLC0415

        from process_improve.experiments.designs import generate_design  # noqa: PLC0415
        from process_improve.experiments.factor import Constraint, Factor  # noqa: PLC0415

        factor_objects = [Factor(**f) for f in spec.factors]
        result = generate_design(
            factors=factor_objects,
            design_type=spec.design_type,
            budget=spec.budget,
            n_center_points=spec.n_center_points,
            n_replicates=spec.n_replicates,
            n_blocks=spec.n_blocks,
            resolution=spec.resolution,
            generators=spec.generators,
            alpha=spec.alpha,
            cube=spec.cube,
            categorical_method=spec.categorical_method,
            constraints=[Constraint(expression=e) for e in spec.constraints] if spec.constraints else None,
            hard_to_change=spec.hard_to_change,
            very_hard_to_change=spec.very_hard_to_change,
            crossed=spec.crossed,
            model_type=spec.model_type,
            fixed_runs=pd.DataFrame(spec.fixed_runs) if spec.fixed_runs else None,
            candidates=pd.DataFrame(spec.candidates) if spec.candidates else None,
            random_state=spec.random_state,
            orthogonal_array=spec.orthogonal_array,
            block_generators=spec.block_generators,
            potential_terms=spec.potential_terms,
            tau=1.0 if spec.tau is None else spec.tau,
            alias_terms=spec.alias_terms,
            min_d_efficiency=0.9 if spec.min_d_efficiency is None else spec.min_d_efficiency,
            theta=spec.theta,
            n_groups=spec.n_groups,
            face_dimension=spec.face_dimension,
        )

        design_coded = result.design.drop(columns=["RunOrder"], errors="ignore")
        design_actual = result.design_actual.drop(columns=["RunOrder"], errors="ignore")

        output: dict[str, Any] = {
            "design_coded": design_coded.to_dict(orient="records"),
            "design_actual": design_actual.to_dict(orient="records"),
            "run_order": result.run_order,
            "design_type": result.design_type,
            "n_runs": result.n_runs,
            "n_factors": result.n_factors,
            "factor_names": result.factor_names,
        }
        if result.generators:
            output["generators"] = result.generators
        if result.defining_relation:
            output["defining_relation"] = result.defining_relation
        if result.resolution is not None:
            output["resolution"] = result.resolution
        if result.alpha is not None:
            output["alpha"] = result.alpha
        # The region (for evaluate_design and optimize_responses), backend, criterion values,
        # blocking, construction and selected candidates.
        output["metadata"] = _jsonable(result.metadata)

        return clean(output)
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool generate_design failed")
        return {"error": str(e)}


_register("generate_design")
