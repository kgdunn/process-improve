# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``evaluate_design`` (ENG-02)."""

from __future__ import annotations

import re
import warnings
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from process_improve._warnings import user_stacklevel
from process_improve.config import settings
from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.tool_spec import clean, tool_spec

#: The values of each metric that hold a row and a column per term (``alias_matrix``: a row per model term, a
#: column per alias term). With two-factor interactions the terms grow as the square of the factors, so these grow
#: as the fourth power: 20 factors returned 930 KB (#1682).
_MATRICES = {
    "information_matrix": ("xtx", "inverse", "estimate_correlations"),
    "correlation": ("matrix",),
    "column_correlation": ("matrix",),
    "estimate_correlation": ("matrix",),
    "alias_matrix": ("matrix",),
}


def _longer_side(matrix: Any) -> int:  # noqa: ANN401
    """Return the longer side of a matrix given as its rows, or as a dict of rows by term."""
    rows = list(matrix.values()) if isinstance(matrix, dict) else matrix
    if rows is None or len(rows) == 0:
        return 0
    return max(len(rows), len(rows[0]))


def _without_large_matrices(result: dict[str, Any]) -> dict[str, Any]:
    """Leave out of ``result`` each matrix of more terms a side than ``settings.max_formula_terms``, and say so."""
    cap = settings.max_formula_terms
    for metric, keys in _MATRICES.items():
        entry = result.get(metric)
        if not isinstance(entry, dict):
            continue
        dropped = [key for key in keys if _longer_side(entry.get(key)) > cap]
        for key in dropped:
            entry.pop(key)
        if dropped:
            entry["left_out"] = (
                f"{', '.join(dropped)}: more than {cap} terms (settings.max_formula_terms) a side. The summary "
                "values are kept; evaluate fewer factors, or a smaller model, to see the matrix."
            )
    return result


def _warn_of_a_response(runs: pd.DataFrame, bookkeeping: set[str], model: str | None) -> None:
    """Warn of each numeric column with the values of a measured response, not of a factor's settings.

    Such a column has a value of its own in three runs of four or more, and at least twice as many values as any
    other numeric column. A column that *model*, a formula, names is one the caller asked for. A space-filling design
    is not taken for one: where a factor has as many values as runs, so do the other numeric ones. A measured
    covariate beside two-level factors has the values of a response, so the message says what to do with one.
    """
    named = set(re.findall(r"[^\W\d]\w*", model or ""))
    settings_of = runs[[name for name in runs if name not in bookkeeping]]
    values = {str(name): int(n) for name, n in settings_of.select_dtypes("number").nunique().items()}
    for name, n_values in values.items():
        most = max((n for other, n in values.items() if other != name), default=0)
        if name in named or not most or n_values < max(4, 0.75 * len(runs), 2 * most):
            continue
        warnings.warn(
            f"Column {name!r} has {n_values} different values in {len(runs)} runs, where no other numeric column has "
            f"more than {most}, as a measured response has. evaluate_design read it as a factor of the design: if it "
            "is a response, leave it out of design_matrix and ask again; if it is a covariate, name it in a formula "
            "as model.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


class EvaluateDesignInput(BaseModel):
    """Input contract for ``evaluate_design``."""

    model_config = ConfigDict(extra="forbid")

    design_matrix: list[dict[str, Any]] = Field(
        ...,
        min_length=2,
        description=(
            "List of dictionaries, one per experimental run. Each dict maps "
            "factor name to coded value. Example: [{'A': -1, 'B': -1}, ...]. Give the factors only: every column is "
            "read as a factor, but Block, RunOrder, WholePlot and the columns random_effects names. Leave out a "
            "response, which analyze_experiment takes in this list and evaluate_design does not; library_warnings "
            "names a column that has the values of one."
        ),
    )
    model: str | None = Field(
        None,
        min_length=1,
        description=(
            "The model the design is judged for: 'main_effects', 'interactions' (main effects and two-factor "
            "interactions; the default), 'quadratic' (interactions and squares), a Scheffe mixture model "
            "('scheffe_linear', 'scheffe_quadratic', 'scheffe_special_cubic', 'scheffe_cubic'; the default when a "
            "mixture region is given), or a formula over the design's columns, such as 'A + B + C + Block', with a "
            "square written 'I(A ** 2)'. A "
            "column named Block enters the model only when a formula names it, as a categorical factor; one named "
            "RunOrder, only when a formula names it, as a linear trend. Otherwise both are left out, and for more "
            "than one block a note says so and gives the formula that includes them."
        ),
    )
    metric: str | list[str] = Field(
        "d_efficiency",
        description=(
            "One or more metric names to compute. Default: 'd_efficiency'. "
            "Options: d_efficiency, average_prediction_variance, g_efficiency, a_optimality, "
            "e_optimality, information_matrix, estimable_interactions, fds, prediction_variance, "
            "estimation_efficiency (each coefficient's standard error per unit sigma, as a plan states it, and at "
            "sigma when given; and how much longer its confidence interval is than in an orthogonal design), vif, "
            "condition_number, scaled_condition_number, "
            "correlation (between the model's second-order terms, the main effects first taken out of each; "
            "compare_designs reports the plain one, as column_correlation does), "
            "column_correlation (the correlation between every pair of columns: the model's terms "
            "and the terms alias_terms names outside it; what a colour map of correlations draws), "
            "estimate_correlation (correlations between estimated second-order effects, by kind "
            "of pair), power, replicates_for_power (the copies of the design, and the runs, each test needs for "
            "its power at effect_size to reach target_power), "
            "screening_power (Jones and Nachtsheim's study: the average power, at 1, 2 and 3 "
            "sigma or at effect_size, of the test of a linear effect, a quadratic effect or an interaction, each in "
            "the small model an analyst fits to find it; a test whose term is aliased with a second-order term "
            "outside that model, as every main effect of a resolution III fraction is, has no power; ignores the "
            "model: for the power of the model's coefficients use power), "
            "degrees_of_freedom, alias_structure, alias_matrix, "
            "confounding (as alias_structure, full aliases only; notes says when effects are partly aliased), "
            "resolution, defining_relation, clear_effects (the main effects and two-factor interactions that the "
            "model of all of them determines, none a linear combination of the others; a multiple correlation with "
            "them above 0.995, a variance inflation above 100, counts as one; it, alias_structure and confounding "
            "first code each numeric factor about its center, the setting about which the most runs are mirrored, a "
            "tie going to the one nearest the middle of the range; without such a symmetry, as for levels 0, 1 and "
            "10, the clear effects of a small design depend on that origin), "
            "minimum_aberration, moment_aberration. A matrix of more terms a side than the server's formula-term "
            "cap (settings.max_formula_terms) is left out, its summary values kept, and 'left_out' says so."
        ),
    )
    effect_size: float | None = Field(
        None,
        description=(
            "Anticipated model coefficient in coded units for the power calculation, i.e. half the "
            "high-minus-low effect of a two-level factor."
        ),
    )
    alpha: float = Field(
        0.05,
        description="Significance level (default 0.05).",
    )
    sigma: float | None = Field(
        None,
        description=(
            "Estimated noise standard deviation. Null: power, replicates_for_power and screening_power read "
            "effect_size in units of "
            "sigma (sigma = 1), and estimation_efficiency gives the standard errors per unit sigma only."
        ),
    )
    sigma_known: bool = Field(
        False,
        description=(
            "True when sigma is known before the runs and the analysis will use it rather than estimate it from them. "
            "The analyze_experiment tool takes no sigma and always estimates it, so leave this false for an analysis "
            "by that tool; the Python function analyze_experiment has a sigma argument. "
            "The test of each coefficient in power, replicates_for_power and screening_power "
            "then reads the normal, not the t, and a saturated design has a power too; a term of several "
            "columns is still tested whole on the residual. Default false."
        ),
    )
    target_power: float = Field(
        0.8,
        gt=0,
        lt=1,
        description="The power replicates_for_power asks each test to reach (default 0.8), above alpha.",
    )
    region: dict[str, Any] | Literal["cuboidal", "spherical"] | None = Field(
        None,
        description=(
            "Region the prediction-variance metrics (average_prediction_variance, g_efficiency, fds) are taken "
            "over: pass metadata['region'] from generate_design for a constrained or mixture design, or "
            "'cuboidal' (-1 to 1 on each factor) / 'spherical' (the ball of radius sqrt(k), through the cube's "
            "corners). Default: the cube."
        ),
    )
    random_state: int = Field(
        42,
        ge=0,
        description="Seed for the region sampler (default: 42).",
    )
    categorical_coding: Literal["effect", "treatment", "orthogonal"] | None = Field(
        None,
        description=(
            "How a categorical (label) factor is coded. Default (null): orthogonal coding for the metrics "
            "that describe the design, so a design running every level equally often scores 100, and effect "
            "coding for power and VIF, the coding the model is fitted in. 'effect': sum-to-zero effect coding "
            "throughout. 'orthogonal': orthogonal contrasts throughout. 'treatment': 0/1 dummy coding against "
            "the first level. D-, A-, E-optimality, VIF, condition number, power, estimation efficiency, the "
            "correlations and the alias matrix depend on the coding; prediction variance and D rankings do not."
        ),
    )
    alias_terms: Literal["interactions", "quadratic"] = Field(
        "interactions",
        description=(
            "The terms outside the model that alias_matrix and column_correlation are worked against. "
            "'interactions': the two-factor interactions the model leaves out. 'quadratic': those and the "
            "squares of the numeric factors."
        ),
    )
    max_alias_order: int = Field(
        3,
        ge=1,
        description=(
            "For alias_structure: the most factors in an interaction an alias chain lists. Default 3, "
            "interactions of up to three factors; each set of aliased effects is listed once, under its "
            "main effect or two-factor interaction."
        ),
    )
    random_effects: dict[str, float] | None = Field(
        None,
        description=(
            "For runs that share random effects, such as a split-plot design's whole plots or a two-way "
            "split-plot (strip-plot) design's rows and columns: each key the run key that labels a run's group "
            "(e.g. 'WholePlot'), each value that effect's variance over the run variance (1 is a common "
            "assumption). The metrics then use the generalized least squares information X' V^-1 X in place of "
            "X'X. Default: the runs are independent."
        ),
    )


@tool_spec(
    name="evaluate_design",
    description=(
        "Evaluate the quality of an experimental design matrix by computing metrics such as "
        "D-efficiency, G-efficiency, the average prediction variance (I-criterion), VIF, condition "
        "number, alias structure, "
        "confounding pattern, resolution, power, prediction variance, degrees of freedom, "
        "clear effects, and minimum aberration. "
        "The design_matrix should be a list of dictionaries with factor names as keys and "
        "coded values (-1/+1) as values (proportions for a mixture). For a constrained or mixture "
        "design, pass the region from generate_design's metadata so the prediction variance is judged "
        "over the settings the design may use. "
        "Use this after generating a design to check if it meets quality criteria, or to "
        "compare alternative designs."
    ),
    input_model=EvaluateDesignInput,
    rng={"uses_rng": True, "seed_param": "random_state", "default_seed": 42},
    examples="""
    # "What is the D-efficiency of my 2^3 factorial design?"
        -> ``evaluate_design(design_matrix=[{"A":-1,"B":-1,"C":-1}, ...],
                metric="d_efficiency", model="interactions")``

    # "Check VIF and condition number"
        -> ``evaluate_design(design_matrix=[...],
                metric=["vif", "condition_number"], model="interactions")``

    # "How well does my constrained design predict inside its region?"
        -> ``evaluate_design(design_matrix=[...], model="quadratic",
                metric=["average_prediction_variance", "g_efficiency"],
                region=<metadata["region"] returned by generate_design>)``

    # "Are my main effects correlated with each other, or with the two-factor interactions?"
        -> ``evaluate_design(design_matrix=[...],
                metric="column_correlation", model="main_effects")``

    # "My 2^3 was run in two blocks: what are the residual degrees of freedom with the blocks in the model?"
        -> ``evaluate_design(design_matrix=[{"A":-1,"B":-1,"C":-1,"Block":2}, ...],
                metric="degrees_of_freedom", model="A + B + C + Block")``

    # "What is the power to detect an effect of size 2 with noise SD of 1?"
        -> ``evaluate_design(design_matrix=[...],
                metric="power", effect_size=2.0, sigma=1.0)``

    # "How many runs give 90% power for an effect of 2 when the noise SD of 1 is known from past runs?"
        -> ``evaluate_design(design_matrix=[...], metric="replicates_for_power",
                effect_size=2.0, sigma=1.0, sigma_known=True, target_power=0.9)``
    """,
    category="experiments",
)
def evaluate_design_tool(spec: EvaluateDesignInput) -> dict[str, Any]:
    """Evaluate design quality."""
    try:
        from process_improve.experiments._formula import check_term_count  # noqa: PLC0415
        from process_improve.experiments.analysis import _bookkeeping_columns  # noqa: PLC0415
        from process_improve.experiments.designs_mixture_constrained import SCHEFFE_MODELS  # noqa: PLC0415
        from process_improve.experiments.evaluate import evaluate_design  # noqa: PLC0415
        from process_improve.experiments.region import DesignRegion  # noqa: PLC0415

        if spec.model is not None and spec.model not in {"main_effects", "interactions", "quadratic", *SCHEFFE_MODELS}:
            if len(spec.model) > settings.max_formula_chars:
                return {
                    "error": f"model is a formula of {len(spec.model)} characters; the cap is "
                    f"settings.max_formula_chars={settings.max_formula_chars}."
                }
            check_term_count(spec.model)  # evaluate_design checks that the formula is safe to build
        df = pd.DataFrame(spec.design_matrix)
        _warn_of_a_response(df, {*_bookkeeping_columns(df), *(spec.random_effects or {})}, spec.model)
        region = DesignRegion.from_dict(spec.region) if isinstance(spec.region, dict) else spec.region
        result = evaluate_design(
            df,
            model=spec.model,
            metric=spec.metric,
            effect_size=spec.effect_size,
            alpha=spec.alpha,
            sigma=spec.sigma,
            region=region,
            random_state=spec.random_state,
            categorical_coding=spec.categorical_coding,
            random_effects=spec.random_effects,
            alias_terms=spec.alias_terms,
            max_alias_order=spec.max_alias_order,
            sigma_known=spec.sigma_known,
            target_power=spec.target_power,
        )
        return clean(_without_large_matrices(result))
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool evaluate_design failed")
        return {"error": str(e)}


_register("evaluate_design")
