# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``fit_linear_model`` (ENG-02)."""

from __future__ import annotations

import re
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.tool_spec import clean, tool_spec

if TYPE_CHECKING:
    from process_improve.experiments.models import Model

#: What visualize_doe and optimize_responses read of a fit beside its coefficients, as analyze_experiment names it.
_READ_BY_OTHER_TOOLS = (
    "response_name",
    "factor_names",
    "model_summary",
    "coding",
    "factor_coding",
    "factor_levels",
    "mixture_components",
    "constant_total",
    "effects",
    "effect_std_errors",
    "effect_limits",
    "alias_chains",
    "confounded_with_mean",
)

#: Those of them that belong to the model of the coded factors, which can be another model than the one returned.
_OF_THE_EFFECTS = ("effects", "effect_std_errors", "effect_limits", "alias_chains", "confounded_with_mean")

#: shortcut: no effects are given for a model matrix of more cells than this, some 1,300 runs of 37 terms, as the
#: second analysis takes five times as long as the fit; upgrade when a fit this large is one of an experiment.
_MAX_CELLS_ANALYZED = 50_000


def _same_model_when_coded(formula: str, runs: pd.DataFrame, factors: list[str], model: Model) -> bool:
    """Say whether *formula* fits the runs alike once each factor is coded -1/+1, as its effects assume.

    It does not without an intercept, or with an interaction but not the main effects below it: moving a
    factor's origin then gives another model.
    """
    from process_improve.experiments._lm import lm  # noqa: PLC0415
    from process_improve.experiments.analysis import _coefficient_coding  # noqa: PLC0415
    from process_improve.experiments.structures import Expt  # noqa: PLC0415

    coded = runs.assign(**{name: _coefficient_coding(runs[name], None)[0] for name in factors})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted, again = (np.asarray(fit._OLS.fittedvalues) for fit in (model, lm(formula, Expt(coded))))
    return np.allclose(again, fitted, rtol=0.0, atol=1e-8 * (1.0 + float(np.abs(fitted).max())))


def _for_other_tools(formula: str, runs: pd.DataFrame, model: Model) -> dict[str, Any]:
    """Return what the tools that take a fitted model read beside its coefficients, from the same model analyzed.

    ``analyze_experiment`` gives the effects and the units of the factors, by the rules those tools rely on. Where it
    does not fit the model that ``lm`` did, as for a column named ``Block``, which it reads as labels, or the fit is
    a large one, only the units are returned; ``effects_note`` says why there are no effects.
    """
    from process_improve.experiments.analysis import _coefficient_coding, analyze_experiment  # noqa: PLC0415

    response, _, rhs = formula.partition("~")
    factors = [name for name in dict.fromkeys(re.findall(r"[A-Za-z_]\w*", rhs)) if name in runs]
    note = ""
    # A factor of three labels has no one effect: the second is for its levels alone.
    analyses_tried: tuple[list[str], ...] = (["coefficients", "effects"], ["coefficients"])
    if model.nobs * len(model._OLS.params) > _MAX_CELLS_ANALYZED:
        analyses_tried = ()
        note = "the fit is too large for its effects to be worked out here: use analyze_experiment"
    for analyses in analyses_tried:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # what they say of the runs, lm has said
                found = analyze_experiment(
                    runs[[*factors, response.strip()]],
                    response_column=response.strip(),
                    model=formula,
                    analysis_type=analyses,
                    coding="actual",
                )
        except _TOOL_EXPECTED_EXCEPTIONS as error:
            note = note or str(error)
            continue
        same_terms = set(model.get_parameters(drop_intercept=False).index) <= {c["term"] for c in found["coefficients"]}
        if same_terms and found["model_summary"]["df_residual"] == model.df_resid:
            read = {key: found[key] for key in _READ_BY_OTHER_TOOLS if key in found}
            if not any(read.get(key) for key in ("factor_coding", "mixture_components", "constant_total")):
                read["coding"] = "coded"  # the runs are on the coded scale as they stand
            if read.get("factor_coding") and not _same_model_when_coded(formula, runs, factors, model):
                read = {key: value for key, value in read.items() if key not in _OF_THE_EFFECTS}
                note = (
                    "with the factors in these units the model is not the one it is with them coded -1/+1, whose "
                    "effects these would be: keep the intercept and the main effects of each interaction"
                )
            return read | ({"effects_note": note} if note else {})
        note = "analyze_experiment reads these columns as another model, so its effects are not those of this fit"
        break
    coding = {name: how for name in factors if (how := _coefficient_coding(runs[name], None)[1]) is not None}
    names = {"response_name": response.strip(), "factor_names": factors}
    return names | {"coding": "actual" if coding else "coded", "factor_coding": coding, "effects_note": note}


class FitLinearModelInput(BaseModel):
    """Input contract for ``fit_linear_model``."""

    model_config = ConfigDict(extra="forbid")

    formula: str = Field(
        ...,
        description=(
            "Model formula in Wilkinson notation, e.g. 'y ~ A*B*C'. "
            "The left-hand side is the response variable name, the right-hand "
            "side specifies the terms. '*' expands to main effects and all "
            "interactions; ':' denotes a specific interaction; '+' adds terms. "
            "'A**2' is refused: it crosses A with itself, which is A and not its square. For a square, put it in a "
            "column of its own in data and name that column, or use analyze_experiment, which takes 'I(A ** 2)'."
        ),
    )
    data: list[dict[str, Any]] = Field(
        ...,
        min_length=2,
        description=(
            "List of dictionaries, one per experimental run. Each dict must "
            "contain keys for every factor and the response variable referenced "
            "in the formula. A run where one of them is null is left out of the fit, and library_warnings says "
            "how many were. Example: [{'A': -1, 'B': -1, 'y': 45.2}, ...]"
        ),
    )


@tool_spec(
    name="fit_linear_model",
    description=(
        "Fit a linear model to experimental data using a formula specification. "
        "The formula uses Wilkinson notation, e.g. 'y ~ A*B*C' for a full factorial model "
        "with all main effects and interactions. Use 'y ~ A + B' for main effects only, or "
        "'y ~ A*B' for main effects plus the A:B interaction. "
        "The data should be a list of dictionaries, where each dictionary represents one "
        "experimental run with column names as keys. Factor columns should contain -1/+1 "
        "coded values (or real values), and there must be a response column matching the "
        "left-hand side of the formula. "
        "There is no formula for a square here: put it in a column of its own in data and name that column, or use "
        "analyze_experiment, which takes 'I(A ** 2)'. Use analyze_experiment when the model will be drawn or "
        "optimized: visualize_doe takes a column of squares for a factor of its own, held at its middle, so its "
        "contour shows no curvature. "
        "Returns the fitted coefficients, the intercept last, each under 'term' and 'coefficient', and under "
        "'name' and 'estimate' with the same values; r2; and a text summary with the standard errors. "
        "The coefficients are in the units of data: for a factor coded -1/+1, half of its effect. "
        "Also returns 'effects' (the change in the response from the lowest to the highest setting of a term; when "
        "it is missing, effects_note says why), 'model_summary' and 'factor_coding' as analyze_experiment gives "
        "them, so the result as it is can be the analysis_results of visualize_doe (pareto, contour and the other "
        "plots of a fitted model), and, when the factors are coded -1/+1, one of the fitted_models of "
        "optimize_responses."
    ),
    input_model=FitLinearModelInput,
    examples="""
    # "Fit a model y ~ A*B to my 2^2 factorial data"
        -> ``fit_linear_model(formula="y ~ A*B",
                data=[{"A":-1,"B":-1,"y":28}, {"A":1,"B":-1,"y":36},
                      {"A":-1,"B":1,"y":18}, {"A":1,"B":1,"y":31}])``

    # "Fit a main-effects-only model"
        -> ``fit_linear_model(formula="y ~ A + B + C", data=[...])``
    """,
    category="experiments",
)
def fit_linear_model(spec: FitLinearModelInput) -> dict[str, Any]:
    """Fit a linear model to experimental data."""
    try:
        from process_improve.config import settings  # noqa: PLC0415
        from process_improve.experiments._formula import check_term_count  # noqa: PLC0415
        from process_improve.experiments.models import lm, validate_formula_is_safe  # noqa: PLC0415
        from process_improve.experiments.structures import Expt  # noqa: PLC0415

        if len(spec.data) > settings.max_matrix_rows:
            return {
                "error": (
                    f"data has {len(spec.data)} rows; the cap is settings.max_matrix_rows={settings.max_matrix_rows}."
                )
            }
        if len(spec.formula) > settings.max_formula_chars:
            return {
                "error": (
                    f"formula is {len(spec.formula)} chars; the cap is "
                    f"settings.max_formula_chars={settings.max_formula_chars}."
                )
            }

        df = pd.DataFrame(spec.data)

        # Patsy evaluates formula terms as Python expressions, so a formula from an
        # untrusted caller is a code-execution vector. Only allow a plain Wilkinson
        # formula over the columns actually present in the data.
        check_term_count(spec.formula)
        validate_formula_is_safe(spec.formula, df.columns)

        expt_data = Expt(df)
        expt_data.pi_title = None
        expt_data.pi_source = None
        expt_data.pi_units = None

        model = lm(spec.formula, expt_data)

        params = model.get_parameters(drop_intercept=False)
        # The terms keep their positions of before the intercept was among them, so it comes last.
        params = params[sorted(params.index, key=lambda name: name == "Intercept")]
        # "term" and "coefficient" are what the tools that take a fitted model read.
        coefficients = [
            {"name": str(name), "estimate": float(value), "term": str(name), "coefficient": float(value)}
            for name, value in params.items()
        ]

        r2 = float(model._OLS.rsquared)

        smry = model.summary(print_to_screen=False)
        summary_text = str(smry)

        return clean(
            {
                "coefficients": coefficients,
                "r2": r2,
                "summary_text": summary_text,
                **_for_other_tools(spec.formula, df, model),
            }
        )
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool fit_linear_model failed")
        return {"error": str(e)}


_register("fit_linear_model")
