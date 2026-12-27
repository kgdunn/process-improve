# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrapper: ``analyze_experiment`` (ENG-02)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr

from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.tool_spec import clean, tool_spec

# The grid of S costs about 4 s at this many shifts for 2000 runs and 10 terms, and the tool does not return it.
_MAX_SHIFTS = 200

#: The analyses that fit a model of their own, beside the least-squares fit that ``model_summary`` describes.
_OWN_FIT = {"glm": "a generalized linear model", "split_plot": "a model with a random effect of each whole plot"}


def _fit_described(analysis_type: str | list[str], transform: object) -> dict[str, str]:
    """Return the ``fit`` entry of the model summary, where the analyses asked for include one with its own fit."""
    asked = [analysis_type] if isinstance(analysis_type, str) else analysis_type
    others = " and ".join(f"'{name}' ({_OWN_FIT[name]})" for name in _OWN_FIT if name in asked)
    if not others:
        return {}
    response = "the response" if transform is None else "the transformed response"
    return {
        "fit": f"Ordinary least squares on {response}, with every run independent. It is not the fit under {others}: "
        "quote that one's own statistics for it, not these."
    }


class AnalyzeExperimentInput(BaseModel):
    """Input contract for ``analyze_experiment``."""

    model_config = ConfigDict(extra="forbid")

    design_matrix: list[dict[str, Any]] = Field(
        ...,
        min_length=2,
        description=(
            "List of dicts, one per run. Must contain factor columns and "
            "optionally the response column. Any other column is taken for a factor: leave out a second response or an "
            "operator's name. A RunOrder column, the order the runs were made in, is not a factor; "
            "residual_diagnostics checks the residuals for serial dependence in that order, and gives each run's "
            "position in this list, from 0, as its run_labels: to leave a run out and keep the positions of the "
            "others, set its response to null rather than delete it. A Block column of two or more blocks enters "
            "a named model as a fixed effect, one 'Block' row of the ANOVA table, and enters a formula where the "
            "formula names Block; a Scheffe model (scheffe_*), or a formula that does not name it, leaves the "
            "blocks out with a warning. Example: "
            "[{'A': -1, 'B': -1, 'y': 28}, {'A': 1, 'B': -1, 'y': 36}, ...]"
        ),
    )
    response_column: str = Field(
        ...,
        description="Name of the response column in the design_matrix.",
    )
    model: str | None = Field(
        None,
        description=(
            "Model type ('main_effects', 'interactions' default, or 'quadratic') "
            "or an explicit Wilkinson formula string (e.g. 'y ~ A*B', or 'y ~ np.log(A) + B' with an element-wise "
            "numpy transform such as np.log, np.log10, np.sqrt or np.reciprocal). "
            "Write a square as 'I(A ** 2)': 'A**2' crosses A with itself, which is A, and is refused; "
            "'(A + B)**2' is A, B and A:B, without squares. A run where a term has no value, as np.log(A) at an A "
            "below 0, is left out of the fit, and library_warnings names the term and the runs. "
            "Formulas are validated by validate_formula_is_safe at the dispatch site."
        ),
    )
    analysis_type: str | list[str] = Field(
        "anova",
        description=(
            "One or more analysis types to run. Default: 'anova'. "
            "Options: anova, effects, coefficients, significance, "
            "residual_diagnostics, lack_of_fit, curvature_test, "
            "model_selection, box_cox, lenth_method, confidence_intervals, "
            "prediction, confirmation_test, split_plot, glm. Use split_plot for a design "
            "with hard-to-change factors: the others treat every run as independent. Use glm, with a "
            "family, for a response that is a count, a number of successes out of trials, or a positive "
            "amount whose spread grows with its size."
        ),
    )
    significance_level: float = Field(
        0.05,
        description="Significance level (default 0.05).",
    )
    transform: (
        Literal["log", "log10", "sqrt", "inverse", "box_cox"]
        | Annotated[list[StrictStr | StrictInt | StrictFloat], Field(min_length=2, max_length=3)]
        | None
    ) = Field(
        None,
        description=(
            "Optional response transform before fitting: a name, or a list of a name and its parameters. "
            "['power', p]: y ** p (p not 0). ['box_cox', lambda]: Box-Cox at the lambda given, not chosen from "
            "the runs. ['box_cox', lambda, shift]: Box-Cox of y + shift, the shifted family. ['angular', n]: "
            "arcsin(sqrt(y / n)) for counts out of n trials. 'box_cox' alone chooses lambda from the runs, and is "
            "refused when the model leaves fewer than two residual degrees of freedom to choose it by."
        ),
    )
    coding: Literal["actual", "coded", "auto"] | dict[str, dict[str, float]] | None = Field(
        "auto",
        description=(
            "Scale of the coefficients, the confidence_intervals and the glm's coefficients. "
            "'auto' (default; null means the same): 'coded', "
            "but 'actual' for a mixture model and for a term such as I(x ** 0.5) or np.log(x) that has no coded scale. "
            "'actual': the factors as given. 'coded': refitted with each factor "
            "from -1 at its lowest value to +1 at its highest. Or ranges, e.g. {'T': {'low': 150, 'high': 200}}, "
            "that map to -1 and +1, such as a central composite design's cube levels rather than its axial runs. "
            "Coded coefficients are what optimize_responses needs, since it evaluates models at coded settings "
            "and refuses actual-unit coefficients; coded results also carry coefficients_actual, the equation in "
            "the factors' own units. With interactions, a coded main effect is tested at the center of the "
            "design, an actual one where the other factors are zero."
        ),
    )
    new_points: list[dict[str, Any]] | None = Field(
        None,
        description=(
            "New factor settings for prediction or confirmation. In a blocked design, a 'Block' key predicts in "
            "that block; without one, the prediction is for the average block."
        ),
    )
    observed_at_new: list[float] | None = Field(
        None,
        description="Observed values at new_points (for confirmation testing).",
    )
    whole_plot: str | list[str] | None = Field(
        None,
        description=(
            "Column labeling each run's whole plot, for analysis_type='split_plot'. "
            "Default: the 'WholePlot' column that generate_design adds to a split-plot design. "
            "A list of columns gives crossed random effects, as the rows and the columns of a two-way "
            "split-plot (strip-plot) design."
        ),
    )
    family: Literal["binomial", "poisson", "gamma", "gaussian", "inverse_gaussian"] | None = Field(
        None,
        description=(
            "For analysis_type='glm': the distribution of the response. 'poisson' for counts, 'binomial' "
            "for successes out of trials (or 0/1), 'gamma' for a positive amount whose spread grows with its size."
        ),
    )
    link: Literal["logit", "probit", "cloglog", "log", "identity", "inverse", "inverse_squared", "sqrt"] | None = Field(
        None, description="For analysis_type='glm': the link function. Default: the family's canonical link."
    )
    trials: str | float | None = Field(
        None,
        description=(
            "For a binomial glm: the column holding each run's number of trials, or one number for every run; "
            "the response is then the number of successes. Omitted: the response is 0 or 1."
        ),
    )
    box_cox_shifts: Annotated[list[StrictInt | StrictFloat], Field(min_length=2, max_length=_MAX_SHIFTS)] | None = (
        Field(
            None,
            description=(
                f"For analysis_type='box_cox': 2 to {_MAX_SHIFTS} shifts, increasing, each above minus the least "
                "response, to choose together with the power, as the shifted family ((y + shift) ** lambda - 1) / "
                "lambda. box_cox then also returns 'shifted': the power and the shift chosen, and for each convention "
                "the joint region's critical_sse and unshifted_inside, whether a power with no shift lies in it. "
                "The pair is the least minimum inside the range of shifts, as the likelihood has no maximum as the "
                "shift nears minus the least response; with none inside, at_end names the end and there are no "
                "regions: widen the range."
            ),
        )
    )
    weights: str | None = Field(
        None,
        description=(
            "The column holding each run's weight, for weighted least squares: inversely proportional to the run's "
            "error variance, such as the number of observations a response averages. Positive. Omitted: ordinary "
            "least squares. Not with residual_diagnostics, lack_of_fit, curvature_test, model_selection, box_cox, "
            "lenth_method, split_plot or glm."
        ),
    )
    dispersion: Literal["pearson", "deviance", "ml"] | float | None = Field(
        None,
        description=(
            "For analysis_type='glm': how the dispersion is found. Omitted: 1 for binomial and Poisson, Pearson's "
            "estimate otherwise (R's glm), with tests and intervals on the t distribution. 'ml' is the "
            "maximum-likelihood estimate, whose tests keep the normal distribution: read dispersion_note with it."
        ),
    )
    information: Literal["expected", "observed"] = Field(
        "expected",
        description=(
            "For analysis_type='glm': invert the expected information (R's glm) or the observed information "
            "for the covariance of the coefficients. They agree under the canonical link. For "
            "analysis_type='split_plot': the REML information the degrees of freedom use, expected (R's pbkrtest) "
            "or observed (R's lmerTest)."
        ),
    )
    df_method: Literal["satterthwaite", "kenward_roger"] = Field(
        "satterthwaite",
        description=(
            "For analysis_type='split_plot' (or a design in random blocks, named as the whole plots): "
            "'kenward_roger' adjusts the standard errors for the uncertainty in the variance components and "
            "scales the F tests, as commercial software does."
        ),
    )
    effect_direction: Literal["cox", "piepel"] = Field(
        "cox",
        description=(
            "For the effects of a mixture model: the line each component moves along through the centroid of the "
            "design's blends. 'cox': the other components keep their proportions to each other. 'piepel': they keep "
            "the proportions of what each holds above its lower bound, so with lower bounds the line covers the "
            "component's whole range. The same with no lower bounds."
        ),
    )
    criterion: Literal["aicc", "aic", "bic", "p_value"] = Field(
        "aicc",
        description=(
            "For analysis_type='model_selection': what the stepwise search goes by. An information criterion keeps "
            "the model that scores lowest. 'p_value' enters and removes terms by the p-value of each term's partial "
            "F test, and reports familywise_error_rate: how often the same search selects a term from pure noise on "
            "these runs."
        ),
    )
    direction: Literal["forward", "backward", "mixed"] | None = Field(
        None,
        description=(
            "For criterion='p_value': 'forward' enters terms from none, 'backward' removes them from all, and "
            "'mixed' (the default) goes forward and removes a term whose p-value rises above p_leave."
        ),
    )
    p_enter: float | None = Field(
        None,
        gt=0,
        lt=1,
        description=(
            "For criterion='p_value', forward or mixed: a term enters while its p-value is below this. Default: "
            "significance_level. The result's p_enter_for_significance_level is the value that holds the "
            "familywise error rate at significance_level."
        ),
    )
    p_leave: float | None = Field(
        None,
        gt=0,
        lt=1,
        description=(
            "For criterion='p_value', backward or mixed: a term leaves while its p-value is above this. Default: "
            "significance_level. A mixed search needs p_enter <= p_leave."
        ),
    )


@tool_spec(
    name="analyze_experiment",
    description=(
        "Fit a model to experimental data and run statistical analyses. "
        "Supports ANOVA, effects, coefficients with p-values (the levels that the contrasts of a factor of labels are "
        "between, in their order, are under factor_levels, and those of a number taken as a category, C(x), under "
        "numeric_levels: visualize_doe reads both; the components of a mixture are under mixture_components, or a "
        "total that the runs keep under constant_total: send them back with the coefficients to optimize_responses and "
        "visualize_doe), significance testing "
        "(with a factor of labels, partially_tested_terms gives, for each listed term that the runs separate from the "
        "others only in part, the df_tested of its df_term degrees of freedom), "
        "residual diagnostics (Shapiro-Wilk, Durbin-Watson, Breusch-Pagan, Cook's distance, and, when design_matrix "
        "has a RunOrder column, the residuals' lag-1 autocorrelation in run order with a note when successive runs "
        "look serially dependent), "
        "lack-of-fit test, curvature test (center points vs factorial points, compared within the blocks), "
        "stepwise model selection with effect heredity (AICc by default, AIC or BIC, or by p-value: forward, "
        "backward or mixed, with the search's own error rate on pure noise), Box-Cox transformation (its "
        "lambda is null, with a note, when the model leaves fewer than two residual degrees of freedom or fits every "
        "run exactly), "
        "Lenth's method (PSE for unreplicated factorials), confidence intervals, "
        "prediction with prediction intervals, confirmation run testing (of a design in blocks: new runs with no Block "
        "are judged as runs of a new block, and confirmed is null, with a note, when fewer than three blocks say how "
        "much blocks differ), and the REML analysis of "
        "split-plot designs (hard-to-change factors) with Satterthwaite degrees of freedom, and "
        "generalized linear models (logistic, Poisson, gamma) with Wald tests, odds ratios, goodness of fit "
        "and intervals for the fitted means. For a logistic or Poisson model, separation is there when the "
        "terms split the outcomes completely (all pass or all fail at a setting, say). It lists "
        "terms_without_finite_estimate, whose coefficients and p-values are null, and terms_whose_removal_ends_it, "
        "which may be empty. It is not evidence of an effect: in a small design a response that no factor affects "
        "often separates too. More units per run (trials), replicates or fewer terms give an answer. "
        "Always returns a model summary with R-squared, adj-R-squared, pred-R-squared, and adequate precision. "
        "model_summary is always of the least-squares fit, for glm and split_plot too: its 'fit' then says so, and "
        "the statistics of the glm or split-plot model are under 'glm' or 'split_plot'. "
        "Factor columns may be coded (-1/+1) or in actual units; either way the coefficients come back on the "
        "-1/+1 scale by default (coding='auto'), as optimize_responses needs, and coding='actual' keeps the "
        "factors' own scale. "
        "The response can be in a separate column or included in design_matrix."
    ),
    input_model=AnalyzeExperimentInput,
    examples="""
    # "Run ANOVA on my 2^2 factorial experiment"
        -> ``analyze_experiment(design_matrix=[{"A":-1,"B":-1,"y":28}, ...],
                response_column="y", analysis_type="anova")``

    # "Check residual diagnostics and lack of fit"
        -> ``analyze_experiment(design_matrix=[...], response_column="y",
                analysis_type=["residual_diagnostics", "lack_of_fit"])``

    # "Use Lenth's method on my unreplicated factorial"
        -> ``analyze_experiment(design_matrix=[...], response_column="y",
                analysis_type="lenth_method")``

    # "Fit my experiment in actual units, then find the best settings"
        -> ``analyze_experiment(design_matrix=[{"T":150,"P":1,"y":10}, ...],
                response_column="y", analysis_type="coefficients")``,
           then pass the result to ``optimize_responses``

    # "Analyze my split-plot experiment; temperature was hard to change"
        -> ``analyze_experiment(design_matrix=[...], response_column="y",
                analysis_type="split_plot")``

    # "Stepwise regression at the 5% level: which terms matter?"
        -> ``analyze_experiment(design_matrix=[...], response_column="y",
                analysis_type="model_selection", criterion="p_value")``

    # "Each run made 1000 coupons; model how many were redeemed"
        -> ``analyze_experiment(design_matrix=[...], response_column="redeemed",
                analysis_type="glm", family="binomial", trials=1000)``
    """,
    category="experiments",
)
def analyze_experiment_tool(spec: AnalyzeExperimentInput) -> dict[str, Any]:
    """Analyze experimental data."""
    try:
        from process_improve.experiments.analysis import analyze_experiment  # noqa: PLC0415

        df = pd.DataFrame(spec.design_matrix)
        np_df = pd.DataFrame(spec.new_points) if spec.new_points else None

        result = analyze_experiment(
            design_matrix=df,
            response_column=spec.response_column,
            model=spec.model,
            analysis_type=spec.analysis_type,
            significance_level=spec.significance_level,
            transform=tuple(spec.transform) if isinstance(spec.transform, list) else spec.transform,
            coding=spec.coding,
            new_points=np_df,
            observed_at_new=spec.observed_at_new,
            whole_plot=spec.whole_plot,
            family=spec.family,
            link=spec.link,
            trials=spec.trials,
            dispersion=spec.dispersion,
            information=spec.information,
            df_method=spec.df_method,
            criterion=spec.criterion,
            direction=spec.direction,
            p_enter=spec.p_enter,
            p_leave=spec.p_leave,
            weights=spec.weights,
            effect_direction=spec.effect_direction,
            box_cox_shifts=spec.box_cox_shifts,
        )
        result["model_summary"] |= _fit_described(spec.analysis_type, spec.transform)
        # The inverse of X'X is for feasible_region, which no tool calls: a term's worth of numbers squared that
        # an agent would only have to read past.
        result.pop("unscaled_covariance", None)
        # The S grid, a value for each of about 600 powers at each shift, is for drawing the regions' contours.
        for key in ("lambdas", "shifts", "sse_grid"):
            result.get("box_cox", {}).get("shifted", {}).pop(key, None)
        return clean(result)
    except _TOOL_EXPECTED_EXCEPTIONS as e:
        logger.exception("Tool analyze_experiment failed")
        return {"error": str(e)}


_register("analyze_experiment")
