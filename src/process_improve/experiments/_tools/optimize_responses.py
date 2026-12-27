# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``optimize_responses`` (ENG-02)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from process_improve.experiments._expression_text import MAX_EXPRESSION_LENGTH
from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.experiments.optimization import _check_path_base, _coded_point, pareto_weight_count
from process_improve.tool_spec import clean, tool_spec

#: The most weight vectors of a Pareto front, each an optimization (#1682): twice the most points, as the
#: lattice of weights for three responses or more holds the next size up from the points asked for.
_MOST_PARETO_WEIGHTS = 202

#: A coded (low, high) pair, as JSON: exactly two numbers.
_Pair = Annotated[list[float], Field(min_length=2, max_length=2)]
#: A coded setting: a finite number.
_Coded = Annotated[float, Field(allow_inf_nan=False)]

#: The most linear restrictions a call takes: each is parsed, and more than the factors fix them all anyway.
_MOST_RESTRICTIONS = 50


class OptimizeResponsesInput(BaseModel):
    """Input contract for ``optimize_responses``."""

    model_config = ConfigDict(extra="forbid")

    fitted_models: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description=(
            "One or more fitted models: the result of analyze_experiment with 'coefficients' among its "
            "analysis_type values, fitted with coding='coded' (models are evaluated at coded settings, -1 to +1; "
            "one with actual-unit coefficients is refused), can be passed as it is. Each entry must include "
            "'coefficients' (list of "
            "{term, coefficient}) and 'factor_names' (list of strings), and optionally 'response_name'. "
            "stationary_point, canonical_analysis, steepest_ascent/descent and ridge_analysis take exactly one model."
        ),
    )
    goals: list[dict[str, Any]] | None = Field(
        None,
        description=(
            "Per-response optimization goals. Each entry: response (str, matched against the model's "
            "response_name so the two lists need not be in the same order), "
            "goal ('maximize'|'minimize'|'target'|'in_range'), low, high, optional target, "
            "weight, weight_high, importance, shape. Required for 'desirability' method. "
            "For 'desirability', a goal to maximize, minimize or reach a target may leave low or high out "
            "when its model is an analyze_experiment result: the limit is then the least or the greatest "
            "response observed (centered on the target when one is given), and a target left out is the "
            "midpoint of the limits. The limits used are in the result's 'responses'. "
            "Limits and targets are on the scale the model was fitted on: for a model fitted with transform='log' "
            "a limit of 40 is given as log(40), and the result names the scale under 'prediction_scale'. "
            "'in_range' holds that response between low and high and leaves it out of the composite; "
            "at least one goal must be of another kind. "
            "'weight' shapes that response's own desirability ramp; 'importance' sets how much the "
            "response counts relative to the others in the composite. They are different things. "
            "shape ('linear', the default, or 'smooth') picks the curve: 'linear' is 0 at or beyond a limit; "
            "'smooth' has no corner and never reaches 0, takes no weight, and reads low and high as "
            "specification limits: a target scores 1 at the target and 0.37 at each limit (optional 'exponent', "
            "default 2, flattens the top), and maximize or minimize score 0.37 at the limit to stay clear of "
            "and 0.99 at the other (optional 'desirability_at_low' and 'desirability_at_high', each between "
            "0 and 1, replace those two)."
        ),
    )
    method: Literal[
        "desirability",
        "steepest_ascent",
        "steepest_descent",
        "stationary_point",
        "canonical_analysis",
        "ridge_analysis",
        "pareto_front",
    ] = Field(
        "desirability",
        description="Optimization method (default: 'desirability').",
    )
    factor_ranges: dict[str, dict[str, float]] | None = Field(
        None,
        description=(
            'Factor bounds in actual units, e.g. {"Temperature": {"low": 150, "high": 200}}. '
            "Used to convert coded settings to actual units in the output. A coded analyze_experiment result "
            "supplies its own factors' ranges; a range given here must agree with them."
        ),
    )
    step_size: float = Field(
        0.5,
        gt=0.0,
        description=(
            "Euclidean distance in coded units between successive points of a steepest ascent/descent path "
            "(default 0.5)."
        ),
    )
    n_steps: int = Field(
        10,
        ge=1,
        description=(
            "Number of steps along a path: the steepest ascent/descent steps, or the radii reported "
            "by ridge analysis over and above the center (default 10)."
        ),
    )
    response_importance: list[float] | None = Field(
        None,
        description=(
            "Relative importance per response in the composite desirability, aligned with fitted_models. "
            "Overrides the per-goal 'importance'. This is not the per-goal 'weight', which shapes an "
            "individual response's ramp."
        ),
    )
    significance_level: float = Field(
        0.05,
        gt=0.0,
        lt=1.0,
        description="Alpha for intervals reported at the optimum (default 0.05, giving 95% intervals).",
    )
    search_bounds: _Pair | dict[str, _Pair] | None = Field(
        None,
        description=(
            "Coded region to search, as [low, high] applied to every factor, or a mapping from factor "
            "name to its own [low, high]. Defaults to the factorial cube, [-1, 1]. That default suits a "
            "two-level design but understates a central composite design, whose axial runs sit at plus "
            "or minus alpha: pass [-1.41, 1.41] for a two-factor rotatable central composite design so "
            "the search covers the region the experiment actually explored. The corners of that wider box lie beyond "
            "the design's runs: 'beyond_runs' in the result says when a best setting or a stationary point is there."
        ),
    )
    ridge_direction: Literal["maximize", "minimize"] = Field(
        "maximize",
        description="Which ridge method='ridge_analysis' traces (default 'maximize').",
    )
    n_pareto_points: int = Field(
        21,
        ge=2,
        le=101,  # each point is an optimization of its own (#1682)
        description=(
            "Target number of weight vectors for method='pareto_front' (default 21, at most 101). The front "
            "returned is usually smaller, since dominated and duplicate solutions are dropped. The 'nadir' of three "
            "responses or more is an estimate: a point of the front can be worse. For three "
            f"responses or more the lattice of weights can hold more; past {_MOST_PARETO_WEIGHTS} the call is "
            "refused."
        ),
    )
    region: dict[str, Any] | None = Field(
        None,
        description=(
            "Region the optimum must lie in, for 'desirability' and 'pareto_front': pass metadata['region'] "
            "from generate_design, so the recommended settings satisfy the design's constraints (and sum "
            "to 1 for a mixture). The result then reports 'within_region'. For a Scheffe mixture model, "
            "'stationary_point' takes a mixture region too: its limits decide 'inside_design_space'. Without a region, "
            "'desirability' and 'pareto_front' search all blends of a Scheffe model's components (0 or more, summing "
            "to 1) and say so under 'constraint'; a mixture model with process factors needs the region. "
            "'steepest_ascent' and 'steepest_descent' turn along a box region's linear constraints where the path "
            "meets them, and along the ends of a factor with hard_limits; the other ends are no limit. A constraint "
            "that is not linear, a count_nonzero rule, and the gap below a factor's min_when_used are left out of "
            "the path, with a warning that names them."
        ),
    )
    flat_tolerance: float = Field(
        1e-8,
        ge=0.0,
        lt=1.0,
        description=(
            "For 'stationary_point' and 'canonical_analysis': an eigenvalue of the pure-quadratic matrix at most "
            "this fraction of the largest in size is read as zero, so the surface is classified as a ridge along it "
            "(default 1e-8, rounding only). 0.05 reads a small estimated eigenvalue as flat, as the textbooks do; "
            "the result's 'classification_note' says when one is below 5% of the largest."
        ),
    )
    random_state: int = Field(
        42,
        ge=0,
        description=(
            "Seed for the random starting points of 'desirability' and 'pareto_front' (default 42). "
            "Try another seed to check that the optimum does not depend on where the search began."
        ),
    )
    restrictions: list[Annotated[str, Field(min_length=1, max_length=MAX_EXPRESSION_LENGTH)]] | None = Field(
        None,
        min_length=1,
        max_length=_MOST_RESTRICTIONS,
        description=(
            "For 'ridge_analysis' and 'canonical_analysis': linear equalities in the coded settings, such as "
            "['x1 + x2 + x3 == 1'] for the components of a mixture, or 'x3 == 0.08' for one held at a bound. "
            "The ridge is traced, or the surface reduced to canonical form, in the directions that keep them "
            "(Box and Draper 2007, Chapters 19 and 20): the eigenvalues and eigenvectors are then those of T B T', "
            "and the canonical analysis gives each axis's equation in the factors and where it meets each factor's "
            "zero. A Scheffe mixture model takes them when they hold the components' total."
        ),
    )
    focus: dict[str, _Coded] | None = Field(
        None,
        description=(
            "For 'ridge_analysis': the coded point the spheres are centered on, by factor name, as "
            '{"x3": 0.08}, in place of the design center; a factor left out is at 0. To trace the next stage, '
            "give an earlier stage's 'first_bound' point here and add its 'restriction' to 'restrictions'."
        ),
    )
    n_alternatives: int = Field(
        0,
        ge=0,
        le=10,
        description=(
            "For 'desirability': how many other settings that do almost as well to report beside the best, "
            "under 'alternatives': local optima with at least 95% of the best composite desirability, at "
            "least 0.5 apart in coded units. Useful when another setting is cheaper, safer or easier to run."
        ),
    )

    base: dict[str, _Coded] | None = Field(
        None,
        description=(
            "For 'steepest_ascent' and 'steepest_descent': the coded point the path starts from, by factor name, "
            'as {"T": -0.5}, in place of the design center; a factor left out is at 0. The base must keep the '
            "region's limits that the path turns along: give one when the center breaks a limit, or to go on "
            "from a step of an earlier path."
        ),
    )

    @model_validator(mode="after")
    def _base_starts_a_path(self) -> OptimizeResponsesInput:
        """Refuse a base for a method other than a steepest path, or one that names a factor the model lacks."""
        _check_path_base(self.method, self.base)
        names = self.fitted_models[0].get("factor_names")
        # A model without its names, or with names that are not text, is refused by optimize_responses.
        if isinstance(names, list) and all(isinstance(name, str) for name in names):
            _coded_point(self.base, names, "base")
        return self

    @model_validator(mode="after")
    def _front_within_its_cap(self) -> OptimizeResponsesInput:
        """Refuse a Pareto front whose lattice of weights holds more optimizations than the cap."""
        if self.method == "pareto_front":
            count = pareto_weight_count(len(self.fitted_models), self.n_pareto_points)
            if count > _MOST_PARETO_WEIGHTS:
                msg = (
                    f"A Pareto front of {len(self.fitted_models)} responses at n_pareto_points="
                    f"{self.n_pareto_points} takes {count} optimizations; the most is {_MOST_PARETO_WEIGHTS}. "
                    "Ask for fewer points."
                )
                raise ValueError(msg)
        return self


def _as_bounds(
    raw: list[float] | dict[str, list[float]] | None,
) -> tuple[float, float] | dict[str, tuple[float, float]] | None:
    """Convert the JSON-friendly list form into the tuples the library expects."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        return {name: (float(pair[0]), float(pair[1])) for name, pair in raw.items()}
    return (float(raw[0]), float(raw[1]))


@tool_spec(
    name="optimize_responses",
    description=(
        "Find optimal factor settings for one or multiple responses from fitted experimental models. "
        "Supports several methods: 'desirability' (Derringer-Suich desirability functions for single or "
        "multi-response optimization), 'steepest_ascent' / 'steepest_descent' (move along the gradient "
        "of a first-order model), 'stationary_point' (locate the optimum of a second-order model; for a "
        "Scheffe mixture model, the stationary blend on the simplex, its components summing to 1), "
        "'canonical_analysis' (eigenvalue decomposition to classify the response surface shape, also subject "
        "to linear 'restrictions' such as a mixture's total), "
        "'ridge_analysis' (trace the best point on spheres of increasing radius from the center, which is "
        "what to use when the stationary point falls outside the region the experiment covered, or is a "
        "saddle), and 'pareto_front' (the set of non-dominated compromises across two or more responses, "
        "when the trade-off itself is the thing worth seeing rather than one desirability-weighted point). "
        "Each fitted_model must include coefficients and factor_names, which analyze_experiment returns "
        "(with analysis_type='coefficients'), and response_name; its result can be passed as it is. "
        "A two-level categorical factor of such a result takes its two levels only: 'desirability' and "
        "'pareto_front' search each and name the labels under 'levels', and the other methods refuse it unless "
        "'restrictions' hold it at a level. "
        "For desirability, each goal specifies whether to maximize, minimize, or target a value, or to "
        "hold the response within limits ('in_range'). "
        "The desirability result also carries a 'responses' list, pairing each model's coefficients "
        "with its specification limits, which can be passed straight to visualize_doe(plot_type='overlay') "
        "to see the region where every response is simultaneously within specification."
    ),
    input_model=OptimizeResponsesInput,
    rng={"uses_rng": True, "seed_param": "random_state", "default_seed": 42},
    examples="""
    # "Find the stationary point of my quadratic model"
        -> ``optimize_responses(fitted_models=[{"response_name": "yield",
                "coefficients": [{"term": "Intercept", "coefficient": 40},
                    {"term": "A", "coefficient": 5.25}, {"term": "B", "coefficient": -2},
                    {"term": "I(A ** 2)", "coefficient": -3}, {"term": "I(B ** 2)", "coefficient": -1.5},
                    {"term": "A:B", "coefficient": 1.5}],
                "factor_names": ["A", "B"]}],
            method="stationary_point")``

    # "Optimize two responses using desirability"
        -> ``optimize_responses(fitted_models=[model1, model2],
                goals=[{"response": "yield", "goal": "maximize", "low": 30, "high": 50},
                       {"response": "cost", "goal": "minimize", "low": 10, "high": 40}],
                method="desirability")``

    # "Maximize yield, but keep the molecular weight between 3200 and 3400"
        -> ``optimize_responses(fitted_models=[yield_model, mn_model],
                goals=[{"response": "yield", "goal": "maximize", "low": 70, "high": 80},
                       {"response": "mn", "goal": "in_range", "low": 3200, "high": 3400}],
                method="desirability")``

    # "Optimize two responses, counting yield twice as heavily as cost"
        -> ``optimize_responses(fitted_models=[model1, model2],
                goals=[{"response": "yield", "goal": "maximize", "low": 30, "high": 50},
                       {"response": "cost", "goal": "minimize", "low": 10, "high": 40}],
                method="desirability", response_importance=[2.0, 1.0])``

    # "Generate a steepest ascent path from a first-order model"
        -> ``optimize_responses(fitted_models=[model],
                method="steepest_ascent", step_size=0.5, n_steps=8,
                factor_ranges={"Temperature": {"low": 150, "high": 200}})``

    # "The optimum is outside my design space - how good can I get within the region I explored?"
        -> ``optimize_responses(fitted_models=[model], method="ridge_analysis",
                n_steps=10, search_bounds=[-1.41, 1.41])``

    # "Best settings that respect the design's constraint 3*T + 5*D <= 600"
        -> ``optimize_responses(fitted_models=[model],
                goals=[{"response": "yield", "goal": "maximize", "low": 40, "high": 75}],
                factor_ranges={"T": {"low": 100, "high": 150}, "D": {"low": 20, "high": 60}},
                region=<metadata["region"] returned by generate_design>)``

    # "Climb the surface without breaking the design's constraint 3*T + 5*D <= 600"
        -> ``optimize_responses(fitted_models=[model], method="steepest_ascent",
                region=<metadata["region"] returned by generate_design>)``

    # "The canonical axes of my three-component blend, in the plane where the proportions sum to 1"
        -> ``optimize_responses(fitted_models=[scheffe_model], method="canonical_analysis",
                restrictions=["x1 + x2 + x3 == 1"])``

    # "The center of my design breaks the constraint: start the path at a lower temperature"
        -> ``optimize_responses(fitted_models=[model], method="steepest_ascent",
                region=<metadata["region"] returned by generate_design>, base={"T": -0.5})``

    # "Show me the trade-off between yield and cost, not a single weighted answer"
        -> ``optimize_responses(fitted_models=[model1, model2],
                goals=[{"response": "yield", "goal": "maximize"},
                       {"response": "cost", "goal": "minimize"}],
                method="pareto_front", n_pareto_points=21)``
    """,
    category="experiments",
)
def optimize_responses_tool(spec: OptimizeResponsesInput) -> dict[str, Any]:
    """Optimize experimental responses."""
    try:
        from process_improve.experiments.optimization import optimize_responses  # noqa: PLC0415
        from process_improve.experiments.region import DesignRegion  # noqa: PLC0415

        result = optimize_responses(
            fitted_models=spec.fitted_models,
            goals=spec.goals,
            method=spec.method,
            factor_ranges=spec.factor_ranges,
            step_size=spec.step_size,
            n_steps=spec.n_steps,
            response_importance=spec.response_importance,
            significance_level=spec.significance_level,
            search_bounds=_as_bounds(spec.search_bounds),
            ridge_direction=spec.ridge_direction,
            n_pareto_points=spec.n_pareto_points,
            region=DesignRegion.from_dict(spec.region) if spec.region is not None else None,
            random_state=spec.random_state,
            n_alternatives=spec.n_alternatives,
            flat_tolerance=spec.flat_tolerance,
            restrictions=spec.restrictions,
            focus=spec.focus,
            base=spec.base,
        )
        return clean(result)
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool optimize_responses failed")
        return {"error": str(e)}


_register("optimize_responses")
