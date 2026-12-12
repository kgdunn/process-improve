# (c) Kevin Dunn, 2010-2026. MIT License.
"""MCP tool wrappers: ``nonlinear_design`` and ``fit_nonlinear``, runs for a nonlinear model and its fit (#1555)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from process_improve.experiments._expression_text import MAX_EXPRESSION_LENGTH
from process_improve.experiments._tools import _TOOL_EXPECTED_EXCEPTIONS, _register, logger
from process_improve.tool_spec import clean, tool_spec

#: The most factors a tool call takes.
MAX_TOOL_FACTORS = 3

#: The most runs a design tool call chooses.
MAX_TOOL_NEW_RUNS = 30

#: The most levels of a categorical factor in a design tool call: the search tries every level of each run.
MAX_TOOL_LEVELS = 20

#: The most n_runs x parameters^2 x factors a design tool call takes. The search's time grows about as that
#: product: at 200 the slowest measured call (a model differenced for want of a formula for its slopes) took
#: about 3 s, and 4 parameters in 2 factors with 30 runs (2400) took 30 s.
MAX_TOOL_WORK = 200

#: The most parameters a model of a tool call has.
MAX_TOOL_PARAMETERS = 8

#: The most rows of parameter values, the number ``fit_nonlinear`` returns; the time grows with the rows.
MAX_TOOL_PARAMETER_VALUES = 256

#: The most runs a tool call reads: the fixed runs of a design, or the runs of a fit.
MAX_TOOL_RUNS = 500
#: The most constraints between the factors a design tool call takes.
MAX_TOOL_CONSTRAINTS = 10

_MODEL = (
    "The mean of the response, an expression in the factors' and parameters' names with numbers, + - * / ** and "
    "abs, sqrt, exp, log, log10. For a binomial response it is the probability of a success, for a Poisson "
    "response the expected count. Example: 'v_max * substrate / (k_m + substrate)'."
)
_FACTORS = (
    f"The factors, at most {MAX_TOOL_FACTORS}, as for generate_design: continuous "
    "{'name': 'substrate', 'low': 0, 'high': 10, 'units': 'mM'}, whose runs lie between low and high, or "
    "categorical {'name': 'catalyst', 'type': 'categorical', 'levels': ['A', 'B']}, which the model compares "
    "with a level: (catalyst == 'A') is 1 at that level and 0 at the others. A categorical factor has at most "
    f"{MAX_TOOL_LEVELS} levels."
)
_RESPONSE = "The distribution of the response: 'normal' (the same variance at every run), 'binomial' or 'poisson'."
# pandas < 3 raises OverflowError for an integer beyond a float, even where it is asked to coerce
_REFUSED: tuple[type[BaseException], ...] = (*_TOOL_EXPECTED_EXCEPTIONS, OverflowError)


class PriorInput(BaseModel):
    """A parameter's prior distribution, with the two numbers its distribution needs."""

    model_config = ConfigDict(extra="forbid")

    distribution: Literal["normal", "lognormal", "uniform"] = Field(
        ...,
        description="'normal' takes mean and sd; 'lognormal' median and sd_log, for a positive parameter; "
        "'uniform' low and high.",
    )
    mean: FiniteFloat | None = None
    sd: FiniteFloat | None = None
    median: FiniteFloat | None = None
    sd_log: FiniteFloat | None = Field(None, description="The standard deviation of the parameter's logarithm.")
    low: FiniteFloat | None = None
    high: FiniteFloat | None = None


class NonlinearDesignInput(BaseModel):
    """Input contract for ``nonlinear_design``."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1, max_length=MAX_EXPRESSION_LENGTH, description=_MODEL)
    factors: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_TOOL_FACTORS, description=_FACTORS)
    parameter_priors: dict[str, FiniteFloat | PriorInput] | None = Field(
        None,
        min_length=1,
        max_length=MAX_TOOL_PARAMETERS,
        description=(
            "What is known about each parameter, by name: a number (the best guess, taken as exact, which gives "
            "the locally D-optimal design), or a distribution such as {'distribution': 'lognormal', 'median': 1.5, "
            "'sd_log': 0.5}. Give this or parameter_values."
        ),
    )
    parameter_values: list[dict[str, FiniteFloat]] | None = Field(
        None,
        min_length=1,
        max_length=MAX_TOOL_PARAMETER_VALUES,
        description=(
            "The prior as a table: one dict per set of parameter values, each with the same weight, such as the "
            "'parameter_values' that fit_nonlinear returns. Give this or parameter_priors."
        ),
    )
    n_runs: int = Field(
        ...,
        ge=1,
        le=MAX_TOOL_NEW_RUNS,
        description=f"The number of runs to choose. n_runs x parameters^2 x factors may be at most {MAX_TOOL_WORK}.",
    )
    response: Literal["normal", "binomial", "poisson"] = Field("normal", description=_RESPONSE)
    fixed_runs: list[dict[str, Any]] | None = Field(
        None,
        min_length=1,
        max_length=MAX_TOOL_RUNS,
        description=(
            "Runs made already, one dict each with every factor; other keys are not read. The design adds n_runs "
            "to them. To add runs after a fit, pass the fit's parameter_values and its runs here."
        ),
    )
    random_state: int = Field(42, ge=0, description="Seed of the search's starts and the run order.")
    constraints: list[Annotated[str, Field(min_length=1, max_length=MAX_EXPRESSION_LENGTH)]] | None = Field(
        None,
        min_length=1,
        max_length=MAX_TOOL_CONSTRAINTS,
        description=(
            f"At most {MAX_TOOL_CONSTRAINTS} inequalities between the factors, in their own units, that every "
            "chosen run keeps to: ['temperature + 20 * time <= 400']. The model must be defined over the whole "
            "of the factors' ranges all the same."
        ),
    )
    prior_information: bool = Field(
        False,
        description=(
            "Add the prior's own information (the inverse of each prior's variance) to the runs'. "
            "It matters when the prior tells about as much as the runs; then fewer runs than parameters may be "
            "asked for. Every parameter's prior must vary. Leave it false when the prior is fit_nonlinear's "
            "parameter_values for fixed_runs: the fit holds those runs' information already."
        ),
    )
    sigma: FiniteFloat | None = Field(
        None,
        gt=0,
        description=(
            "The standard deviation of a normal response, which weighs the prior's information against the runs': "
            "needed with prior_information for a normal response, and refused otherwise."
        ),
    )

    @model_validator(mode="after")
    def _one_prior(self) -> NonlinearDesignInput:
        """Take the prior one way, not two, and no more parameters in a table than in a mapping."""
        if (self.parameter_priors is None) == (self.parameter_values is None):
            raise ValueError("Give parameter_priors or parameter_values, not both and not neither.")
        if any(len(row) > MAX_TOOL_PARAMETERS for row in self.parameter_values or []):
            raise ValueError(f"A row of parameter_values may hold at most {MAX_TOOL_PARAMETERS} parameters.")
        crowded = next(
            (f for f in self.factors if isinstance(f.get("levels"), list) and len(f["levels"]) > MAX_TOOL_LEVELS), None
        )
        if crowded is not None:
            raise ValueError(
                f"Factor {crowded.get('name')!r} has {len(crowded['levels'])} levels; a tool call takes at most "
                f"{MAX_TOOL_LEVELS}, as the search tries every level of each run. Call nonlinear_design from Python."
            )
        n_parameters = len(self.parameter_priors or {}) or max(len(row) for row in self.parameter_values or [{}])
        work = self.n_runs * n_parameters**2 * len(self.factors)
        if work > MAX_TOOL_WORK:
            raise ValueError(
                f"n_runs x parameters^2 x factors is {self.n_runs} x {n_parameters}^2 x {len(self.factors)} = {work}; "
                f"a tool call takes at most {MAX_TOOL_WORK}, as the search's time grows with it. Ask for fewer runs, "
                "or call nonlinear_design from Python."
            )
        return self


@tool_spec(
    name="nonlinear_design",
    description=(
        "Choose the runs that tell the most about the parameters of a nonlinear model, such as a rate law, a "
        "decay curve or a dose-response curve, from what is known of the parameters before the runs: the "
        "Bayesian D-optimal design (locally D-optimal when each parameter is one number). Not for a model "
        "linear in its coefficients: use generate_design. Returns 'design' (the runs, in a random order), "
        "'support_points' (the distinct settings with 'n_runs' at each), 'expected_log_determinant' (the "
        "criterion), 'd_efficiency_lower_bound' (1 means no choice of the runs is better) and 'parameters'."
    ),
    input_model=NonlinearDesignInput,
    examples="""
    # "Where should I measure the rate to fit a Michaelis-Menten curve? Vmax is about 2, Km about 1.5."
        -> ``nonlinear_design(model="v_max * substrate / (k_m + substrate)",
                factors=[{"name": "substrate", "low": 0, "high": 10}],
                parameter_priors={"v_max": 2.0, "k_m": {"distribution": "lognormal", "median": 1.5, "sd_log": 0.5}},
                n_runs=6)``

    # "Runs of a rate law in temperature and time, where temperature + 20 x time may not exceed 400"
        -> ``nonlinear_design(..., constraints=["temperature + 20 * time <= 400"])``
    # "Add four runs to these, after fitting them"
        -> ``fit_nonlinear(...)``, then ``nonlinear_design(..., parameter_values=<its parameter_values>,
                fixed_runs=<the runs>, n_runs=4)``
    """,
    category="experiments",
    rng={"uses_rng": True, "seed_param": "random_state", "default_seed": 42},
)
def nonlinear_design_tool(spec: NonlinearDesignInput) -> dict[str, Any]:
    """Choose the runs of a design for a nonlinear model."""
    try:
        from process_improve.experiments import Factor, nonlinear_design  # noqa: PLC0415

        if spec.parameter_values is not None:
            priors: Any = pd.DataFrame(spec.parameter_values)
        else:
            priors = {
                name: prior if isinstance(prior, float) else prior.model_dump(exclude_none=True)
                for name, prior in (spec.parameter_priors or {}).items()
            }
        found = nonlinear_design(
            spec.model,
            [Factor(**factor) for factor in spec.factors],
            priors,
            n_runs=spec.n_runs,
            response=spec.response,
            fixed_runs=None if spec.fixed_runs is None else pd.DataFrame(spec.fixed_runs, dtype=object),
            random_state=spec.random_state,
            constraints=spec.constraints,
            prior_information=spec.prior_information,
            sigma=spec.sigma,
        )
        return clean(
            found
            | {
                "design": found["design"].to_dict("records"),
                "support_points": found["support_points"].to_dict("records"),
            }
        )
    except _REFUSED as e:
        logger.exception("Tool nonlinear_design failed")
        return {"error": str(e)}


_register("nonlinear_design")


class FitNonlinearInput(BaseModel):
    """Input contract for ``fit_nonlinear``."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1, max_length=MAX_EXPRESSION_LENGTH, description=_MODEL)
    factors: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_TOOL_FACTORS, description=_FACTORS)
    runs: list[dict[str, Any]] = Field(
        ...,
        min_length=2,
        max_length=MAX_TOOL_RUNS,
        description=(
            f"The runs made, at most {MAX_TOOL_RUNS}, one dict each: every factor and the response. Example: "
            "[{'substrate': 1.0, 'rate': 0.65}, {'substrate': 10.0, 'rate': 1.78}, ...]"
        ),
    )
    response_column: str = Field(
        ...,
        description="The key of the response in runs: a measurement, the fraction of successes (0 or 1 for one "
        "trial) for a binomial response, or a count for a Poisson one.",
    )
    start: dict[str, FiniteFloat] = Field(
        ...,
        min_length=1,
        max_length=MAX_TOOL_PARAMETERS,
        description="The value of each parameter the fit starts from, by name: the best guess before the runs.",
    )
    response: Literal["normal", "binomial", "poisson"] = Field("normal", description=_RESPONSE)


@tool_spec(
    name="fit_nonlinear",
    description=(
        "Fit a nonlinear model to the runs by maximum likelihood (least squares for a normal response), ready "
        "to add runs with nonlinear_design. Returns 'estimates', 'standard_errors' and 'covariance' of the "
        "parameters, 'fitted' (the model's mean at each run, in the order of runs), 'deviance', 'residual_sd' "
        "(None for a binomial or Poisson response), and 'parameter_values' (256 sets of values spread over the "
        "estimates' approximate distribution: nonlinear_design takes them as parameter_values)."
    ),
    input_model=FitNonlinearInput,
    examples="""
    # "Fit Vmax and Km to these rates"
        -> ``fit_nonlinear(model="v_max * substrate / (k_m + substrate)",
                factors=[{"name": "substrate", "low": 0, "high": 10}],
                runs=[{"substrate": 1.0, "rate": 0.65}, {"substrate": 10.0, "rate": 1.78}, ...],
                response_column="rate", start={"v_max": 2.0, "k_m": 1.5})``
    """,
    category="experiments",
)
def fit_nonlinear_tool(spec: FitNonlinearInput) -> dict[str, Any]:
    """Fit a nonlinear model to the runs."""
    try:
        from process_improve.experiments import Factor, fit_nonlinear  # noqa: PLC0415

        found = fit_nonlinear(
            spec.model,
            [Factor(**factor) for factor in spec.factors],
            pd.DataFrame(spec.runs, dtype=object),
            spec.response_column,
            spec.start,
            response=spec.response,
        )
        return clean(
            found
            | {
                "estimates": found["estimates"].to_dict(),
                "standard_errors": found["standard_errors"].to_dict(),
                "covariance": found["covariance"].to_dict(),
                "fitted": found["fitted"].tolist(),
                "parameter_values": found["parameter_values"].to_dict("records"),
            }
        )
    except _REFUSED as e:
        logger.exception("Tool fit_nonlinear failed")
        return {"error": str(e)}


_register("fit_nonlinear")
