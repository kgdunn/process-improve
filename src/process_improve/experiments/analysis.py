# (c) Kevin Dunn, 2010-2026. MIT License.

"""Experiment analysis: fit models, ANOVA, diagnostics, residuals.

Provides :func:`analyze_experiment`, the main analytical workhorse for
designed experiments (Tool 3 in the DOE tool architecture).

Uses statsmodels and scipy for the heavy lifting, with thin custom code
for lack-of-fit, curvature test, Lenth's method, pred-R², adequate
precision, and confirmation run testing.
"""

from __future__ import annotations

import itertools
import keyword
import logging
import numbers
import re
import warnings
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype
from patsy import ModelDesc, dmatrix
from statsmodels.regression.linear_model import RegressionResultsWrapper

from process_improve._warnings import user_stacklevel

# ENG-02: the per-analysis implementations now live in ``_analyses``; they are
# re-exported here so the ``analyze_experiment`` dispatcher (and external
# importers such as ``tests/test_sec09`` reaching for ``_run_residual_diagnostics``)
# keep working unchanged.
from process_improve.experiments._analyses._shared import (
    EXACT_FIT_NOTE,
    _compute_adequate_precision,
    _no_intercept_note,
    _press_and_deviation,
    _sums_of_squares,
    _without_blocks,
    average_fitted_variance,
    fit_weights,
    has_bare_block,
    is_block_term,
    least_squares,
    precision_note,
    residual_is_rounding,
    with_block_contrasts,
    with_error,
)
from process_improve.experiments._analyses.aliasing import alias_chains_of, chain_reduced_fit
from process_improve.experiments._analyses.box_cox import _run_box_cox, check_alpha
from process_improve.experiments._analyses.curvature import _run_curvature_test
from process_improve.experiments._analyses.diagnostics import _run_residual_diagnostics
from process_improve.experiments._analyses.glm import INFORMATIONS, GlmSpec, check_glm_options, run_glm
from process_improve.experiments._analyses.lack_of_fit import _run_lack_of_fit, pure_error
from process_improve.experiments._analyses.lenth import _run_lenth_method
from process_improve.experiments._analyses.mixture import (
    BLEND_SUM_TOLERANCE,
    EFFECT_DIRECTIONS,
    _mixture_components,
    component_limits,
    components_off_the_coded_scale,
    run_mixture_anova,
    run_mixture_effects,
    run_mixture_lenth,
    run_mixture_significance,
    spans_constant,
    warn_if_the_components_are_a_guess,
    what_the_runs_hold,
)
from process_improve.experiments._analyses.model_selection import (
    _Formula,
    _PValues,
    _run_model_selection,
    selection_rule,
)
from process_improve.experiments._analyses.ols_extractors import (
    _joint_inference,
    _run_anova,
    _run_coefficients,
    _run_confidence_intervals,
    _run_effects,
    _run_significance,
    _run_significance_of_labels,
    has_labels,
)
from process_improve.experiments._analyses.prediction import (
    NewBlock,
    _run_confirmation_test,
    _run_prediction,
    new_block,
)
from process_improve.experiments._analyses.split_plot import (
    DF_METHODS,
    SplitPlotSpec,
    _readable,
    run_split_plot,
    sum_coded,
    sum_coding_env,
)
from process_improve.experiments._analyses.transforms import transform_response, validate_transform
from process_improve.experiments._formula import (
    block_levels,
    check_term_count,
    drop_incomplete_runs,
    model_terms_at_runs,
    one_line,
    pairwise_rhs,
    real_names,
    stand_ins_for,
    suggest_identifier,
    validate_contrast_levels,
    validate_identifiers_are_safe,
    with_stand_ins,
)
from process_improve.experiments.designs_mixture_constrained import SCHEFFE_MODELS, scheffe_formula_rhs
from process_improve.experiments.designs_mixture_process import ReducedRankFormula
from process_improve.experiments.designs_utils import (
    BLOCK_COL,
    COLUMN_COL,
    RESERVED_COLUMN_NAMES,
    ROW_COL,
    SUB_PLOT_COL,
    WHOLE_PLOT_COL,
)
from process_improve.experiments.factor import DesignResult
from process_improve.experiments.models import validate_formula_is_safe, validate_identifier_is_safe
from process_improve.experiments.structures import Expt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Formula builder
# ---------------------------------------------------------------------------

#: Model names :func:`build_formula` expands; anything else is a formula or a raw RHS.
_NAMED_MODELS = ("main_effects", "interactions", "quadratic", *SCHEFFE_MODELS)


def build_formula(
    response: str,
    factors: list[str],
    model: str | None = None,
    categorical: Collection[str] = (),
) -> str:
    """Build a patsy/statsmodels formula string.

    Parameters
    ----------
    response : str
        Name of the response column.
    factors : list[str]
        Factor column names.
    model : str or None
        ``"main_effects"``, ``"interactions"``, ``"quadratic"``, a Scheffé mixture
        model (``"scheffe_linear"``, ``"scheffe_quadratic"``,
        ``"scheffe_special_cubic"``, ``"scheffe_cubic"``), or an explicit formula string.  *None*
        defaults to ``"interactions"``.
    categorical : Collection[str]
        Factors that are categorical. ``"quadratic"`` adds no square for them, since a
        category has no square.

    Returns
    -------
    str
        A formula like ``"Y ~ A + B + A:B"``.
    """
    if model is None:
        model = "interactions"

    if "~" in str(model):
        return model

    joined = " + ".join(factors)

    if model == "main_effects":
        rhs = joined
    elif model == "interactions":
        rhs = pairwise_rhs(factors)
    elif model == "quadratic":
        squared = " + ".join(f"I({f} ** 2)" for f in factors if f not in categorical)
        rhs = pairwise_rhs(factors) + (f" + {squared}" if squared else "")
    elif model in SCHEFFE_MODELS:
        # Mixture components sum to 1, so the intercept is dropped; the fit holds the implicit
        # constant (see _as_mixture), which keeps R-squared and the model df centered.
        rhs = scheffe_formula_rhs(factors, model)
    else:
        # Treat as raw RHS
        rhs = model

    return f"{response} ~ {rhs}"


# ---------------------------------------------------------------------------
# Fitted model container
# ---------------------------------------------------------------------------


@dataclass
class AnalysisResult:
    """Internal, unused container.

    Retained for backwards compatibility with any external caller that
    imports the name from this module. :func:`analyze_experiment` returns
    a plain :class:`dict` (see its ``Returns`` section), not an instance of
    this class, so downstream code that expects the return type of
    ``analyze_experiment`` should key into that dict rather than access
    attributes here.
    """

    ols_result: RegressionResultsWrapper = None
    formula: str = ""
    results: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Analysis-type dispatch registry
# ---------------------------------------------------------------------------

_ANALYSIS_REGISTRY: dict[str, str] = {
    "anova": "anova",
    "effects": "effects",
    "coefficients": "coefficients",
    "significance": "significance",
    "residual_diagnostics": "residual_diagnostics",
    "lack_of_fit": "lack_of_fit",
    "curvature_test": "curvature_test",
    "model_selection": "model_selection",
    "box_cox": "box_cox",
    "lenth_method": "lenth_method",
    "confidence_intervals": "confidence_intervals",
    "prediction": "prediction",
    "confirmation_test": "confirmation_test",
    "split_plot": "split_plot",
    "glm": "glm",
}


# ---------------------------------------------------------------------------
# Preparing the data and the model
# ---------------------------------------------------------------------------


def _assemble_data(
    design_matrix: pd.DataFrame | DesignResult,
    responses: pd.DataFrame | pd.Series | None,
    response_column: str | None,
) -> tuple[pd.DataFrame, str]:
    """Join the responses onto the design and name the response column to analyze."""
    df = (design_matrix.design if isinstance(design_matrix, DesignResult) else design_matrix).copy()
    if isinstance(responses, pd.Series):
        if responses.name is None:
            if response_column is None:
                raise ValueError(
                    "responses is an unnamed Series; give it a name (responses.rename('y')) or pass response_column."
                )
            responses = responses.rename(response_column)
        responses = responses.to_frame()
    if responses is not None:
        for col in responses.columns:
            df[col] = responses[col].values

    if response_column is not None:
        return df, response_column
    if responses is None:
        raise ValueError("Must provide either 'responses' or 'response_column'.")
    return df, responses.columns[0]


def _is_numeric(column: pd.Series) -> bool:
    """Whether patsy treats ``column`` as numeric (booleans and strings are categorical)."""
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)


def _looks_like_mixture(df: pd.DataFrame, factor_cols: list[str]) -> bool:
    """Whether every run's factor settings are proportions that sum to 1, to within ``BLEND_SUM_TOLERANCE``."""
    if len(factor_cols) < 2 or not all(_is_numeric(df[c]) for c in factor_cols):
        return False
    values = df[factor_cols].to_numpy(dtype=float)
    finite = values[np.isfinite(values).all(axis=1)]
    if finite.size == 0:
        return False
    in_unit_interval = bool(np.all((finite >= -1e-9) & (finite <= 1 + 1e-9)))
    return in_unit_interval and bool(np.allclose(finite.sum(axis=1), 1.0, rtol=0.0, atol=BLEND_SUM_TOLERANCE))


def _as_mixture(
    ols_result: RegressionResultsWrapper, df: pd.DataFrame, factor_cols: list[str], model: str
) -> tuple[RegressionResultsWrapper, bool]:
    """Return the fit, holding a constant when it is a mixture model, and whether to analyze it as one.

    A mixture model has no intercept: the components sum to 1, so their terms make up the
    constant, and R², the model df and the overall F are taken about the mean. statsmodels finds
    that constant by an exact rank test, which blends printed to three decimals (sums of 0.999 or
    1.001) fail. So it is decided here: a fit with no intercept, on blends that sum to 1 to within
    ``BLEND_SUM_TOLERANCE``, holds the constant when its terms span the constant as closely. The fit
    is analyzed as a mixture model (its linear blending tested as one block) for a Scheffe model,
    and for a formula that holds the constant over components alone.
    """
    pure = _looks_like_mixture(df, factor_cols)
    components = factor_cols if pure else _mixture_components(df, factor_cols)
    if not pure:
        warn_if_the_components_are_a_guess(df, factor_cols)
    holds = bool(components) and spans_constant(ols_result)
    if holds and not ols_result.k_constant:
        sums = df[components].to_numpy(dtype=float).sum(axis=1)
        # statsmodels' rank test can miss the constant on blends that sum to 1 in floating point too.
        if not np.allclose(sums, 1.0, rtol=0.0, atol=1e-9):
            warnings.warn(
                f"The blends sum to between {sums.min():.6g} and {sums.max():.6g}, not to 1 exactly, as "
                "proportions rounded for printing do. The fit is taken to hold a constant, as a mixture model does: "
                "r_squared, df_model and the overall F are about the mean, and df_model is one less than the number "
                "of terms.",
                category=UserWarning,
                stacklevel=user_stacklevel(),
            )
        ols_result = least_squares(ols_result.model.formula, df, fit_weights(ols_result), hasconst=True)
    elif model in SCHEFFE_MODELS and not ols_result.k_constant:
        warnings.warn(
            f"The components do not sum to 1 to within {BLEND_SUM_TOLERANCE:g} in every run, so the Scheffe model "
            "holds no constant: r_squared, df_model and the overall F are about zero, not about the mean.",
            category=UserWarning,
            stacklevel=user_stacklevel(),
        )
    return ols_result, model in SCHEFFE_MODELS or (model not in _NAMED_MODELS and pure and holds)


def _coded_formula(formula: str, df: pd.DataFrame, factor_cols: list[str]) -> str:
    """Return ``formula``, beside mixture components with each categorical factor coded in ``L - 1`` columns.

    A model of mixture components has no intercept, so patsy would give a categorical
    factor a column for every level wherever the term below it is absent, and those
    columns would add up to ones the blends already span (see
    :class:`~process_improve.experiments.designs_mixture_process.ReducedRankFormula`).
    Any other formula is returned as it is.
    """
    categorical = [c for c in factor_cols if not _is_numeric(df[c])]
    if not categorical or not _mixture_components(df, factor_cols):
        return formula
    return ReducedRankFormula(formula, categorical)


def _references(rhs: str, column: str) -> bool:
    """Whether the formula right-hand side ``rhs`` names the data column ``column``."""
    return re.search(rf"(?<![\w.]){re.escape(column)}(?!\w)", rhs) is not None


def _polynomial_in(rhs: str, numeric: list[str]) -> bool:
    """Whether every term of ``rhs`` is a product of whole powers of the numeric factors ``numeric``.

    Only then does coding each numeric factor to -1/+1 re-express every term in the terms
    of the same model: ``A``, ``I(A ** 2)`` or ``I(A * B)``, coded, lie in the span of the
    terms the model already has below them. An ``I()`` term of any other shape can change
    what it means, or have no value at all: ``I(z2 - 0.2 * z1)`` is no longer orthogonal
    to ``z1`` once ``z2`` is centered, and ``I(x ** 0.5)`` or ``I(1 / x)`` is undefined
    where the coded ``x`` is negative or zero. A categorical ``C(A)`` keeps its levels.
    """
    monomial = re.compile(r"I\((\w+(?: \*\* \d+)?(?: \* \w+(?: \*\* \d+)?)*)\)")
    for factor in itertools.chain.from_iterable(term.factors for term in ModelDesc.from_formula(rhs).rhs_termlist):
        code = factor.name()
        if code.startswith("C(") or not any(_references(code, col) for col in numeric):
            continue
        match = monomial.fullmatch(code)
        if not set(re.findall(r"[A-Za-z_]\w*", match[1]) if match else [code]) <= set(numeric):
            return False
    return True


def _resolve_model(
    df: pd.DataFrame,
    model: str | None,
    response_col: str,
    reported_response: str,
    factor_cols: list[str],
) -> tuple[str, list[str]]:
    """Settle the model to fit, and the factor columns it uses.

    ``None`` becomes ``"scheffe_quadratic"`` for mixture data (every run's settings sum
    to 1) and ``"interactions"`` otherwise. An explicit formula must model the response
    being analyzed, and is rewritten to the stand-in name when that response is a Python
    keyword. For a formula or a raw right-hand side, only the columns it names are factors.
    """
    if model is None:
        return ("scheffe_quadratic" if _looks_like_mixture(df, factor_cols) else "interactions"), factor_cols
    if model in _NAMED_MODELS:
        return model, factor_cols
    rhs = model
    if "~" in model:
        lhs, rhs = (side.strip() for side in model.split("~", 1))
        if lhs not in (response_col, reported_response):
            # A call such as np.log(y) is a transform of the response, which ``transform`` makes.
            other = (
                "and transform the response with transform=, such as 'log'"
                if "(" in lhs
                else f"or pass response_column={lhs!r}"
            )
            raise ValueError(
                f"The formula models {lhs!r}, but the response being analyzed is {reported_response!r}. "
                f"Write the formula as '{reported_response} ~ ...', {other}."
            )
        model = f"{response_col} ~ {rhs}"
    return model, [c for c in factor_cols if _references(rhs, c)]


def _stand_in_factors(
    df: pd.DataFrame, model: str, response_col: str, factor_cols: list[str]
) -> tuple[pd.DataFrame, str, list[str], dict[str, str]]:
    """Put each factor whose name the model calls under a stand-in name, as the response is (#986).

    A factor named ``I`` hides patsy's ``I()`` in every square term, and one named ``C`` hides
    ``C()`` (see :func:`~process_improve.experiments._formula.stand_ins_for`); a factor the model only
    names keeps its name. Returns the data, the model and the factor columns under the stand-ins,
    and each real name mapped to its stand-in, through which the results are read back.
    """
    hidden = stand_ins_for(build_formula(response_col, factor_cols, model), df.columns)  # clear of every column
    stand_ins = {name: stand_in for name, stand_in in hidden.items() if name in factor_cols}
    if not stand_ins:
        return df, model, factor_cols, stand_ins
    model = model if model in _NAMED_MODELS else with_stand_ins(model, stand_ins)
    renamed = df.rename(columns=stand_ins)
    if isinstance(renamed, Expt) and (region := renamed.pi_region):  # a design's region names the factors too
        renamed.pi_region = region | {
            "factors": [f | {"name": stand_ins.get(f["name"], f["name"])} for f in region["factors"]],
            "constraints": [
                c | {"expression": with_stand_ins(c["expression"], stand_ins)} for c in region["constraints"]
            ],
        }
    return renamed, model, [stand_ins.get(c, c) for c in factor_cols], stand_ins


_Named = TypeVar("_Named")


def _under_stand_ins(value: _Named, stand_ins: Mapping[str, str]) -> _Named:
    """Return the caller's ranges per factor, or new points, keyed by the factors' stand-in names."""
    if isinstance(value, pd.DataFrame):
        return cast("_Named", value.rename(columns=stand_ins))
    if isinstance(value, Mapping):
        return cast("_Named", {stand_ins.get(name, name): entry for name, entry in value.items()})
    return value


def _estimable_default(
    df: pd.DataFrame,
    requested: str | None,
    model: str,
    factor_cols: list[str],
    rhs_of: Callable[[str], str],
) -> tuple[str, str, list[str]]:
    """Fit the default interactions model as far as the design can estimate it.

    A design that never ran some combination of two factors' levels (a missing cell, as
    constraints on categorical factors leave) cannot estimate those two factors'
    interaction in full, whatever its size: those interactions are left out and the rest
    are fitted (see :func:`_interactions_the_cells_lose`). A regular fraction aliases its
    interactions in whole chains (``A:B + C:D``), and the analyses test one column per
    chain, so the interactions model stays. A 12-run Plackett-Burman design for eight
    factors only partly aliases its 28 interactions with everything else: no chains form,
    the 37-term model has rank 12, and a fit would report a coefficient for every term,
    most of them arbitrary. Then the main-effects model is fitted. All of this is for the
    default only; a model the caller names is fitted as named. ``rhs_of`` gives the
    right-hand side of a named model's formula.

    Returns
    -------
    tuple[str, str, list[str]]
        The model to fit, a note saying what was done ("" when nothing was), and the
        interactions to leave out of its formula.
    """
    if requested is not None or model != "interactions" or len(factor_cols) < 2:
        return model, "", []

    def matrix(rhs: str) -> tuple[np.ndarray, list[str]]:
        coded = _coded_model_matrix(df, rhs, factor_cols, "interactions")
        return np.asarray(coded, dtype=float), [str(c) for c in coded.columns]

    def estimable(rhs: str) -> bool:
        exog, names = matrix(rhs)
        leaders = [names.index(chain[0][0]) for chain in alias_chains_of(exog, names)]
        return bool(np.linalg.matrix_rank(exog[:, leaders]) == len(leaders))

    full = rhs_of("interactions")
    exog, names = matrix(full)
    if np.linalg.matrix_rank(exog) == exog.shape[1]:
        return model, "", []  # every term is estimable
    lost = _interactions_the_cells_lose(df, factor_cols)
    if lost and estimable(f"{full} - {' - '.join(lost)}"):
        note = (
            f"The default interactions model was fitted without {', '.join(lost)}: "
            f"{_missing_cells_text(df, lost)}, so no design over the combinations this one ran can estimate "
            f"{'that interaction' if len(lost) == 1 else 'those interactions'} in full. Pass model='interactions' "
            "to fit it anyway."
        )
        warnings.warn(note, category=UserWarning, stacklevel=user_stacklevel())
        return model, note, lost
    if estimable(full):
        return model, "", []  # exactly aliased in chains, which the analyses test once each
    main = matrix(rhs_of("main_effects"))[0]
    if np.linalg.matrix_rank(main) < main.shape[1]:
        return model, "", []  # a supersaturated design: the main-effects model is not estimable either
    note = (
        f"The default interactions model has {len(names)} terms, of which this design can estimate "
        f"{np.linalg.matrix_rank(exog)}, and its interactions are not aliased in whole chains, so the main-effects "
        "model was fitted instead. Pass model='interactions' to fit it anyway, or analysis_type='model_selection' "
        "to choose the interactions the data support."
    )
    warnings.warn(note, category=UserWarning, stacklevel=user_stacklevel())
    return "main_effects", note, []


def _without_terms(formula: str, terms: list[str]) -> str:
    """Return ``formula`` with ``terms`` subtracted: the interactions a missing cell costs, in a named model."""
    return f"{formula} - {' - '.join(terms)}" if terms else formula


def _interactions_the_cells_lose(df: pd.DataFrame, factor_cols: list[str]) -> list[str]:
    """Return the two-factor interactions the combinations of levels this design ran cannot estimate in full.

    Each pair of factors is judged on its own: its main effects and interaction, fitted to
    the distinct combinations of the two that were run. A pair whose cells are all there
    (every pair of a Plackett-Burman design shows all four) estimates its interaction,
    however few the runs. A pair with a cell missing does not: catalyst at 3 levels and
    solvent at 2 with one pair never run leave 5 cells for the 6 coefficients, and no
    number of runs over those 5 cells changes that. So does a continuous factor held at
    one value on some level of the other, as two amounts are when no run uses both.
    """
    lost = []
    for first, second in itertools.combinations(factor_cols, 2):
        cells = df[[first, second]].drop_duplicates().reset_index(drop=True)
        pair = np.asarray(
            _coded_model_matrix(cells, f"{first} + {second} + {first}:{second}", [first, second], "interactions"),
            dtype=float,
        )
        if np.linalg.matrix_rank(pair) < pair.shape[1]:
            lost.append(f"{first}:{second}")
    return lost


def _missing_cells_text(df: pd.DataFrame, lost: list[str]) -> str:
    """Say why each lost interaction is lost: combinations of levels never run, or two factors never both raised."""
    parts = []
    for term in lost:
        first, second = term.split(":")
        if _is_numeric(df[first]) and _is_numeric(df[second]):
            both = (df[first] > df[first].min()) & (df[second] > df[second].min())
            if not both.any():  # as a limit on how many factors a run uses leaves them
                parts.append(f"no run has {first} and {second} both above their lowest values")
                continue
        if _is_numeric(df[first]) or _is_numeric(df[second]):
            parts.append(f"{term} has a factor that takes one value on a level of the other")
            continue
        seen = set(df[[first, second]].itertuples(index=False, name=None))
        missing = [
            f"{first} = {a!r} with {second} = {b!r}"
            for a in sorted(df[first].unique(), key=str)
            for b in sorted(df[second].unique(), key=str)
            if (a, b) not in seen
        ]
        parts.append(f"no run has {'; '.join(missing)}")
    return "; ".join(parts)


def _response_column(df: pd.DataFrame, response_col: str) -> tuple[pd.DataFrame, str]:
    """Check the response column's name; return the data and the name to fit it under.

    User-supplied names are interpolated into the patsy formula, so anything that is not a plain
    identifier is refused before it can become an injection vector (SEC-14). "yield" is the
    commonest response in chemistry, and a Python keyword, which a formula cannot name; a column
    named C, I or Q hides patsy's function of that name, so I(x1 ** 2) fails. Such a response is
    fitted under a stand-in name, and the caller reports the real one.
    """
    validate_identifier_is_safe(response_col)
    if response_col not in df.columns:
        raise ValueError(f"Response column '{response_col}' not found in data.")
    if keyword.iskeyword(response_col) or response_col in {"C", "I", "Q"}:
        stand_in = _stand_in(response_col, df.columns)
        return df.rename(columns={response_col: stand_in}), stand_in
    return df, response_col


def _factor_columns(df: pd.DataFrame, non_factors: Collection[str | None]) -> list[str]:
    """Return the columns of ``df`` not in ``non_factors``: the factors, each a name a formula can hold."""
    factor_cols = [c for c in df.columns if c not in non_factors]
    validate_identifiers_are_safe(factor_cols)
    for col in factor_cols:
        if keyword.iskeyword(col):
            raise ValueError(
                f"Factor column {col!r} is a Python keyword, which a model formula cannot use; "
                f"rename it, for example to {suggest_identifier(col)!r}."
            )
    return factor_cols


def _stand_in(name: str, taken: pd.Index) -> str:
    """Return a name a formula can hold for the response: ``name_``, else ``name_1``, ``name_2``, ...

    The stand-in never gains a second underscore, which the formula check refuses as dunder access (#1002).
    """
    alias, k = f"{name}_", 0
    while alias in taken:
        k += 1
        alias = f"{name}_{k}"
    return alias


def _check_response_scale(response: pd.Series, name: str) -> None:
    """Refuse a response whose sums of squares cannot be held in double precision (#1005).

    Every test, R-squared and p-value is unchanged when the response is divided by a constant,
    so the remedy is a change of units; past this size ``n * max(y)**2`` overflows.
    """
    largest = float(np.max(np.abs(response.to_numpy(dtype=float))))
    if largest > np.sqrt(np.finfo(float).max / len(response)):
        raise ValueError(
            f"The response {name!r} is too large in its units to analyze: its sums of squares overflow, as its "
            f"largest value is {largest:.3g}. Divide it by a power of 10 and analyze it again; the tests, "
            "R-squared and p-values do not change."
        )


def _top_level_terms(rhs: str) -> list[str]:
    """Split a formula's right-hand side at the ``+`` signs outside parentheses."""
    terms, depth, start = [], 0, 0
    for i, char in enumerate(rhs):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if char == "+" and depth == 0:
            terms.append(rhs[start:i].strip())
            start = i + 1
    terms.append(rhs[start:].strip())
    return terms


def _add_block_term(df: pd.DataFrame, formula: str, model: str) -> tuple[pd.DataFrame, str, tuple[str, ...]]:
    """Add the blocks to the model as a fixed effect when the design has more than one block.

    Block-to-block differences left out of the model go into the residual and mask real
    effects (Montgomery, *Design and Analysis of Experiments*, chapter 7). The blocks
    enter as sum-coded contrast columns, ``Block1`` to ``Block{b-1}`` for ``b`` blocks
    (numbered blocks in numeric order, the last block coded -1 in every column). In an explicit
    formula the blocks are levels wherever ``Block`` stands (#1236): a term of its own becomes the
    contrasts, put first, and in a product each bare ``Block`` is written as them
    (:func:`with_block_contrasts`), so ``Block*A`` and ``Block + A + Block:A`` are one model and
    ``Block:A`` is a difference in A's effect for each block but one, never the block's number
    times A. ``C(Block)`` is levels already, and is left to patsy. A Scheffe mixture model, and an
    explicit formula that does not name ``Block``, are not changed; a warning says the blocks are
    not modeled.

    Returns
    -------
    tuple[pandas.DataFrame, str, tuple[str, ...]]
        The data with the contrast columns added, the formula, and the contrast names.
    """
    if BLOCK_COL not in df.columns or df[BLOCK_COL].nunique() < 2:
        return df, formula, ()
    response, rhs = formula.split(" ~ ", 1)
    if model in SCHEFFE_MODELS or model not in _NAMED_MODELS:
        terms = _top_level_terms(rhs)
        if model in SCHEFFE_MODELS or not has_bare_block(rhs):
            if not _references(rhs, BLOCK_COL):
                kind = "a Scheffe mixture model" if model in SCHEFFE_MODELS else "an explicit formula"
                warnings.warn(
                    f"The design has a {BLOCK_COL!r} column, but blocks are not added to {kind}, so block-to-block "
                    "differences stay in the residual. Drop the column to silence this, or name it in the formula.",
                    category=UserWarning,
                    stacklevel=user_stacklevel(),
                )
            return df, formula, ()
        # The contrasts go in front, and patsy reads "Block1 + -1 + x" as a model with an intercept: a formula
        # that opens with -1 says so with 0, which drops the intercept wherever it stands.
        kept = ["0" if term.replace(" ", "") == "-1" else term for term in terms if term != BLOCK_COL]
        rhs = " + ".join(kept)

    levels = block_levels(df[BLOCK_COL])
    names: list[str] = []
    for k in range(1, len(levels)):
        name = f"{BLOCK_COL}{k}"
        while name in df.columns:
            name += "_"
        names.append(name)
    df = df.assign(**_block_contrasts(df[BLOCK_COL], levels, names))
    rhs = with_block_contrasts(rhs, names)
    return df, f"{response} ~ {' + '.join([*names, *([rhs] if rhs else [])])}", tuple(names)


def _block_contrasts(blocks: pd.Series, levels: list[Any], names: Sequence[str]) -> dict[str, np.ndarray]:
    """Return the sum contrasts of some blocks: 1 in the block a contrast is for, -1 in the last, else 0."""
    return {
        name: np.where(blocks == level, 1.0, np.where(blocks == levels[-1], -1.0, 0.0))
        for name, level in zip(names, levels[:-1], strict=True)
    }


def _whole_plot_columns(df: pd.DataFrame, whole_plot: str | Sequence[str] | None, types: list[str]) -> tuple[str, ...]:
    """Name the columns of whole-plot labels: one, or several groupings (a design with two kinds of plot).

    A single name is :func:`_whole_plot_column`'s, and so is ``None``, unless the data has the
    two columns of a design with two kinds of plot (:func:`_two_plot_columns`). Several names must
    each be a column of the data, once each.
    """
    if whole_plot is None and (found := _two_plot_columns(df)):
        if "split_plot" not in types:
            _warn_of_ignored_plots(found, types)
        return found
    if whole_plot is None or isinstance(whole_plot, str):
        return (_whole_plot_column(df, whole_plot, types),)
    names = tuple(whole_plot)
    missing = [name for name in names if name not in df.columns]
    if not names or missing or len(set(names)) < len(names):
        raise ValueError(
            f"whole_plot={list(names)!r} must name one or more different columns of the data; "
            f"{', '.join(map(repr, missing)) or 'none'} missing."
        )
    return names


def _bookkeeping_columns(df: pd.DataFrame) -> tuple[str, ...]:
    """Return the columns of some runs that are never factors: the reserved ones, and a pair of plot columns."""
    return (*RESERVED_COLUMN_NAMES, *(_two_plot_columns(df) or ()))


def _two_plot_columns(df: pd.DataFrame) -> tuple[str, str] | None:
    """Name the two plot columns that ``generate_design`` adds to a design with two kinds of plot, or ``None``.

    ``SubPlot`` beside ``WholePlot`` is a split-split-plot design's when each subplot is in one
    whole plot. ``Row`` and ``Column`` are a strip-plot design's when one other column changes
    only from row to row, and another only from column to column: as factors, ``Row`` and
    ``Column`` would be aliased with those. In any other data these three names are factors.
    """
    if {WHOLE_PLOT_COL, SUB_PLOT_COL} <= set(df.columns):
        nested = df.groupby(SUB_PLOT_COL)[WHOLE_PLOT_COL].nunique().max() == 1
        return (WHOLE_PLOT_COL, SUB_PLOT_COL) if nested else None
    if {ROW_COL, COLUMN_COL} <= set(df.columns) and WHOLE_PLOT_COL not in df.columns:
        others = df.drop(columns=[ROW_COL, COLUMN_COL])
        varies = (others != others.iloc[0]).any()
        set_by = [(others.groupby(df[c]).nunique(dropna=False).max() == 1) & varies for c in (ROW_COL, COLUMN_COL)]
        return (ROW_COL, COLUMN_COL) if all(found.any() for found in set_by) else None
    return None


def _warn_of_ignored_plots(columns: tuple[str, ...], types: list[str]) -> None:
    """Warn that an analysis by ordinary least squares treats the runs of a plot as independent."""
    named = f"{' and '.join(map(repr, columns))} column{'s' if len(columns) > 1 else ''}"
    warnings.warn(
        f"The runs are grouped into whole plots by the {named}, but analysis_type={types} fits "
        "ordinary least squares, which treats every run as independent: whole-plot (hard-to-change) effects "
        "then look more significant than they are, and subplot effects less. Add 'split_plot' to "
        "analysis_type for the REML analysis, or drop the column to silence this.",
        category=UserWarning,
        stacklevel=user_stacklevel(),
    )


def _whole_plot_column(df: pd.DataFrame, whole_plot: str | None, types: list[str]) -> str:
    """Name the column of whole-plot labels; warn when the analysis would treat its runs as independent.

    ``whole_plot`` names the column; by default it is ``WholePlot``, which
    ``generate_design`` adds to a split-plot design, and which need not be present
    unless ``analysis_type="split_plot"`` is asked for. Every other analysis is ordinary
    least squares, which treats each run as independent, so a design with whole plots
    gets a warning.
    """
    column = WHOLE_PLOT_COL if whole_plot is None else whole_plot
    if column not in df.columns:
        if whole_plot is not None:
            raise ValueError(f"whole_plot={whole_plot!r} is not a column of the data.")
        if "split_plot" in types:
            raise ValueError(
                f"analysis_type='split_plot' needs each run's whole plot: a {WHOLE_PLOT_COL!r} column, as "
                "generate_design adds to a split-plot design, or whole_plot='<column>' naming one."
            )
        return column
    if "split_plot" not in types:
        _warn_of_ignored_plots((column,), types)
    return column


def _safe_formula_data(
    formula: str, df: pd.DataFrame, factor_cols: list[str], stand_ins: Mapping[str, str]
) -> pd.DataFrame:
    """Refuse an unsafe formula, and give a numpy term the factors as floats.

    Patsy evaluates formula terms as Python, so a custom ``model`` string is a code-execution vector: only a
    safe Wilkinson formula is permitted, with I()/Q() (the ``quadratic`` shorthand needs it) and a curated list
    of numpy functions over the data columns. ``np.reciprocal`` of an integer column divides in integers, so
    1 / 2 would be 0.
    """
    validate_formula_is_safe(formula, df.columns, allow_transforms=True, allow_numpy=True, stand_ins=stand_ins)
    if "np." not in formula:
        return df
    return df.astype({c: float for c in factor_cols if _is_numeric(df[c]) and is_integer_dtype(df[c])})


def _check_formula(
    formula: str,
    df: pd.DataFrame,
    stand_ins: Mapping[str, str],
    weights_col: str | None = None,
    roles: set[str | None] | None = None,
) -> None:
    """Refuse a contrast level that ``df`` lacks, and a formula beyond ``settings.max_formula_terms`` terms (SEC-19).

    ``lm`` refuses both as well. A weights column that is also a term of the formula, or one of the
    other ``roles`` (the response, the blocks, the whole plots, the trials), is refused too, and so
    is a term that is infinite at a run, as ``np.log(x)`` where ``x`` is 0, which the fit would fail on.
    A run where a term is NaN, as a Becker term ``I(x1*x2/(x1 + x2))`` at a vertex, is left out of the
    fit with a warning, as a run with a missing setting is.
    """
    validate_contrast_levels(formula, df)
    check_term_count(formula)  # again, with the blocks that a named model gains
    columns = model_terms_at_runs(formula.split("~", 1)[1], df, sum_coding_env(), stand_ins)
    infinite = np.isinf(columns.to_numpy(dtype=float))
    if infinite.any():
        term = real_names(str(columns.columns[infinite.any(axis=0)][0]), stand_ins)
        runs = columns.index[infinite.any(axis=1)].tolist()
        raise ValueError(
            f"The term {term} is infinite at the run(s) labelled {runs[:5]}{' and more' if len(runs) > 5 else ''}, "
            "as np.log(x) is where x is 0. Leave those runs out, or shift the factor, as in np.log(x + 1)."
        )
    if weights_col is not None and (
        weights_col in (roles or set()) or weights_col in re.findall(r"[A-Za-z_]\w*", formula.split("~", 1)[1])
    ):
        raise ValueError(
            f"The weights column {weights_col!r} is also the response, the blocks, the whole plots, the trials or "
            "a term of the model; weight the runs by a column of their own."
        )


def _code_factor(column: pd.Series) -> tuple[pd.Series, dict[str, Any] | None]:
    """Code one factor to -1/+1 for effects, returning the coded column and how it was coded.

    A numeric column already in coded units (symmetric about zero, with levels at -1
    and +1) is left alone. Any other numeric column is mapped from its own minimum and
    maximum to -1 and +1. A two-level categorical factor gets -1 for its first level (in
    sorted order) and +1 for its second; one with more levels has no single effect.
    """
    if _is_numeric(column):
        low, high = float(column.min()), float(column.max())
        coded_already = np.isclose(low, -high) and bool(np.isclose(np.abs(column.to_numpy(dtype=float)), 1.0).any())
        if high == low or coded_already:
            return column, None
        return (column - (high + low) / 2) / ((high - low) / 2), {"low": low, "high": high}
    levels = sorted(column.unique(), key=str)
    if len(levels) != 2:
        raise ValueError(
            f"Effects need two-level factors, but {column.name!r} has {len(levels)} levels, so it has no single "
            "effect. Use analysis_type='anova' or 'coefficients' for it."
        )
    return column.map({levels[0]: -1.0, levels[1]: 1.0}).astype(float), {"low": levels[0], "high": levels[1]}


def _coefficient_coding(
    column: pd.Series, bounds: Mapping[str, float] | None
) -> tuple[pd.Series, dict[str, Any] | None]:
    """Code one factor for the coded coefficients: from the range given, else as for the effects.

    A categorical factor without exactly two levels is left as it is: in a named model it
    is sum-coded in the formula instead.
    """
    if bounds is not None:
        low, high = _coding_range(str(column.name), bounds)
        return (column - (high + low) / 2) / ((high - low) / 2), {"low": low, "high": high}
    if not _is_numeric(column) and column.nunique() != 2:
        return column, None
    return _code_factor(column)


def _coding_range(name: str, bounds: object) -> tuple[float, float]:
    """Read one factor's ``{"low": ..., "high": ...}`` coding range, checking it is finite and increasing."""
    pair = [bounds.get(key) for key in ("low", "high")] if isinstance(bounds, Mapping) else []
    values = [float(v) for v in pair if isinstance(v, numbers.Real)]
    if len(values) == 2 and np.isfinite(values).all() and values[0] < values[1]:
        return values[0], values[1]
    raise ValueError(f"coding[{name!r}] must be {{'low': ..., 'high': ...}} with finite low < high; got {bounds!r}.")


def _resolve_coding(
    coding: object, df: pd.DataFrame, factor_cols: list[str], mixture: bool, rhs: str
) -> str | Mapping[str, Mapping[str, float]]:
    """Check ``coding`` and return the scale it means: ``"actual"``, ``"coded"``, or ranges per numeric factor.

    ``"auto"``, the default, is ``"coded"`` except for a fit analyzed as a mixture model
    (``mixture``, from :func:`_as_mixture`: a Scheffe model, or a formula over blends alone
    that holds the constant), for data with mixture components beside process factors none
    of which is recorded between 0 and 1 (see :func:`components_off_the_coded_scale`), and
    for a model ``rhs`` that is not a polynomial in the factors (see :func:`_polynomial_in`):
    components have no coded scale, and ``I(x ** 0.5)`` none where the coded ``x`` is
    negative, so these keep ``"actual"``. ``None`` means ``"auto"``.
    """
    components = components_off_the_coded_scale(df, factor_cols)
    polynomial = _polynomial_in(rhs, [c for c in factor_cols if _is_numeric(df[c])])
    if coding is None or coding == "auto":
        return "actual" if mixture or components or not polynomial else "coded"
    resolved: str | Mapping[str, Mapping[str, float]]
    if isinstance(coding, Mapping):
        for name, bounds in coding.items():
            if name not in factor_cols:
                raise ValueError(
                    f"coding gives a range for {name!r}, which is not a factor; the factors are {factor_cols}."
                )
            if not _is_numeric(df[str(name)]):
                raise ValueError(
                    f"coding gives a range for {name!r}, a categorical factor; give ranges for numeric ones."
                )
            _coding_range(name, bounds)
        resolved = coding
    elif coding in ("actual", "coded"):
        resolved = str(coding)
    else:
        raise ValueError(f"coding must be 'actual', 'coded', 'auto', or a dict of factor ranges; got {coding!r}.")
    if resolved != "actual" and mixture:
        raise ValueError(
            "A Scheffe mixture model has no coded scale: its components are proportions that sum to 1, and "
            "coding each one from -1 to +1 would break that. Use coding='actual', or 'auto'."
        )
    if resolved != "actual" and components:
        raise ValueError(
            f"The mixture components {components} have no coded scale: they are proportions that sum to 1, and "
            "coding each one from -1 to +1 would break that. Use coding='actual', or 'auto', and give the process "
            "factors in the units the coefficients should be in."
        )
    if resolved != "actual" and not polynomial:
        raise ValueError(
            "This model has a term that is not a product of whole powers of the factors, such as "
            "I(x ** 0.5), np.log(x) or I(z2 - 0.2 * z1), which has no coded scale: on the factors coded to -1/+1 it is "
            "undefined or means another term. Use coding='actual', or 'auto'."
        )
    return resolved


@dataclass
class _Fit:
    """A fitted model and what the analyses need from the call that made it."""

    ols: RegressionResultsWrapper
    df: pd.DataFrame
    raw_response: pd.Series
    response_col: str
    factor_cols: list[str]
    model: str
    blocks: tuple[str, ...]
    transform_info: dict[str, Any]
    alpha: float
    whole_plot: str | tuple[str, ...] = WHOLE_PLOT_COL
    df_method: str = "satterthwaite"
    #: The direction a mixture component's effect is read along: Cox's or Piepel's.
    effect_direction: str = "cox"
    coding: str | Mapping[str, Mapping[str, float]] = "actual"
    _coded: tuple[RegressionResultsWrapper, dict[str, Any]] | None = None
    _coefficient_fit: RegressionResultsWrapper | None = None
    _reduced: tuple[RegressionResultsWrapper, dict[str, str]] | None = None
    glm: dict[str, Any] = field(default_factory=dict)
    #: The largest model model_selection may reach: the model asked for, which is ``model`` unless the
    #: default interactions model was not estimable and main effects were fitted instead.
    searched_model: str | None = None
    #: What model_selection goes by: an information criterion, or the rule of a search by p-value.
    selection: str | _PValues = "aicc"
    #: The response's name as the caller gave it; ``response_col`` can be a stand-in for a keyword.
    response_name: str = ""
    #: The error standard deviation known before the runs, which the standard errors use instead of the
    #: residual's (#789 B6); None for the residual's.
    sigma: float | None = None
    #: The ``error`` asked for: ``"pure_error"``, an error variance estimated elsewhere with its degrees of freedom,
    #: or None for the residual's (#789 B11). :attr:`error` works it out.
    error_given: str | tuple[float, int] | None = None
    weights: str | None = None
    #: Whether the fit is analyzed as a mixture model: a Scheffe model, or a formula that holds the constant
    #: over mixture components alone (see :func:`_as_mixture`).
    mixture: bool = False

    @cached_property
    def error(self) -> tuple[float, int] | None:
        """The error the standard errors and t tests use instead of the residual's, as ``(variance, df)``.

        ``"pure_error"`` is the mean square of the replicated runs, grouped as the lack-of-fit test groups them.
        None for the residual's own.
        """
        given = self.error_given
        if not isinstance(given, str):
            return None if given is None else (float(given[0]), int(given[1]))
        if self.weights:
            raise ValueError(
                "error='pure_error' is the mean square of the replicated runs, unweighted; with weights, give "
                "error=(variance, df), the variance of a run of weight 1."
            )
        sum_of_squares, df = pure_error(self.df, self.response_col, self.group_cols)
        if df == 0:
            raise ValueError(
                f"error='pure_error' needs replicated runs, and no two runs share their settings of {self.group_cols}."
            )
        if sum_of_squares <= 0:
            raise ValueError(
                "The replicated runs give the same response, so their pure error is 0, and no test can be read "
                "against it: give error=(variance, df) from other runs."
            )
        return sum_of_squares / df, df

    @property
    def group_cols(self) -> list[str]:
        """Columns identifying replicated runs: the factors, within each block when the model has the blocks.

        The model has the blocks as the contrasts :func:`_add_block_term` adds, or wherever its
        formula refers to the block column itself (``C(Block)``, ``C(Block, Treatment(1))``).
        Pooled across blocks, the replicates' block-to-block difference would count as pure
        error although the model already fits it, and the lack of fit would go negative (#968).
        """
        rhs = self.ols.model.formula.split("~", 1)[1]
        blocked = self.blocks or (BLOCK_COL in self.df.columns and _references(rhs, BLOCK_COL))
        return [*self.factor_cols, BLOCK_COL] if blocked and BLOCK_COL not in self.factor_cols else self.factor_cols

    def coded(self) -> tuple[RegressionResultsWrapper, dict[str, Any]]:
        """Return the model refitted on factors coded to -1/+1, the scale the effects are defined on.

        A model that is not a polynomial in the factors (see :func:`_polynomial_in`) has no
        such scale once a numeric factor is coded, so it raises ``ValueError``, as an explicit
        coded ``coding`` does for it.
        """
        if self._coded is None:
            coded_df = self.df.copy()
            coding: dict[str, Any] = {}
            for col in self.factor_cols:
                coded_df[col], how = _code_factor(self.df[col])
                if how is not None:
                    coding[col] = how
            numeric = [c for c in self.factor_cols if _is_numeric(self.df[c])]
            if set(coding) & set(numeric) and not _polynomial_in(self.ols.model.formula.split("~", 1)[1], numeric):
                raise ValueError(
                    "Effects are measured between each factor's -1 and +1 settings, but this model has a term that "
                    "is not a product of whole powers of the factors, such as I(x ** 0.5), np.log(x) or "
                    "I(z2 - 0.2 * z1), which has no coded scale: on the factors coded to -1/+1 it is undefined or "
                    "means another term. Use analysis_type='coefficients' for its coefficients in the factors' own "
                    "units, or 'anova'."
                )
            if coding:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # the rank warning was already given for the fit
                    refit = least_squares(self.ols.model.formula, coded_df, fit_weights(self.ols))
                self._coded = (refit, coding)
            else:
                self._coded = (self.ols, {})
        return self._coded

    def centered(self) -> RegressionResultsWrapper:
        """Return the fit with each numeric factor coded to -1/+1, so that its terms are tested at the center.

        In a model with an interaction or a square, a lower-order term is tested where the
        terms above it are zero. On the factors as given that is wherever their units put
        zero (0 degC, say, far outside the experiment, and somewhere else again in kelvin);
        coded, it is the center of the design. Only numeric factors are coded, so the term
        names do not change. The fit itself is kept for a mixture model and for data with
        mixture components beside process factors, whose components are proportions, and
        when coding would change the model rather than re-express it, as for an interaction
        without its main effects or a term that is not a product of whole powers of
        the factors (see :func:`_polynomial_in`). When the units are so unequal that
        the fit as given lost rank in floating point, the coded fit, which has not, is used.
        """
        numeric = [c for c in self.factor_cols if _is_numeric(self.df[c])]
        coded_df = self.df.copy()
        for col in numeric:
            coded_df[col] = _code_factor(self.df[col])[0]
        if (
            self.model in SCHEFFE_MODELS
            or components_off_the_coded_scale(self.df, self.factor_cols)
            or coded_df[numeric].equals(self.df[numeric])
            or not _polynomial_in(self.ols.model.formula.split("~", 1)[1], numeric)
        ):
            return self.ols
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the rank warning was already given for the fit
            refit = least_squares(self.ols.model.formula, coded_df, fit_weights(self.ols))
        scale = 1.0 + float(np.abs(self.ols.fittedvalues).max())
        same_model = np.allclose(refit.fittedvalues, self.ols.fittedvalues, rtol=0.0, atol=1e-8 * scale)
        return refit if same_model or _rank(refit) > _rank(self.ols) else self.ols

    def components(self) -> dict[str, Any]:
        """Return the entries of the result that say whether the fit is to blends, as far as the runs show it.

        A model of process factors without an intercept has the form of a Scheffe model, so its form does not say.
        A named Scheffe model fitted to proportions rounded so far that their sums miss 1 says so by its name.
        """
        pure = _looks_like_mixture(self.df, self.factor_cols)
        if found := list(self.factor_cols if pure else _mixture_components(self.df, self.factor_cols)):
            return {"mixture_components": found}
        no_intercept = not any(name == "Intercept" for name in self.ols.model.exog_names)
        held = what_the_runs_hold(self.df, self.factor_cols, scheffe_form=no_intercept)
        total = held.get("constant_total")
        rounded = total is not None and total["low"] is not None and 0.8 < total["low"] <= total["high"] < 1.2
        named = self.model in SCHEFFE_MODELS
        return {} if named and (rounded or held.get("mixture_components") == []) else held

    def factor_coding(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Return the data on the coefficients' coded scale, and how each factor not already on it was coded."""
        ranges = self.coding if isinstance(self.coding, Mapping) else {}
        coded_df = self.df.copy()
        coding: dict[str, Any] = {}
        for col in self.factor_cols:
            coded_df[col], how = _coefficient_coding(self.df[col], ranges.get(col))
            if how is not None:
                coding[col] = how
        return coded_df, coding

    def coefficient_formula(self) -> str:
        """Return the formula of the coded coefficients: in a named model, a factor of 3 or more labels sum-coded."""
        several = [c for c in self.factor_cols if not _is_numeric(self.df[c]) and self.df[c].nunique() > 2]
        if several and self.model in _NAMED_MODELS:
            return sum_coded(self.ols.model.formula, several)
        return self.ols.model.formula

    def coefficient_fit(self) -> RegressionResultsWrapper:
        """Return the fit the coefficients are read from: the fit itself, or its refit on the coded scale."""
        if self.coding == "actual":
            return self.ols
        if self._coefficient_fit is None:
            coded_df, coding = self.factor_coding()
            formula = self.coefficient_formula()
            if not coding and formula == self.ols.model.formula:
                self._coefficient_fit = self.ols
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # the rank warning was already given for the fit
                    self._coefficient_fit = least_squares(
                        formula, coded_df, fit_weights(self.ols), eval_env=sum_coding_env()
                    )
                _warn_if_not_reparametrised(self.ols, self._coefficient_fit)
        return self._coefficient_fit

    def reduced(self) -> tuple[RegressionResultsWrapper, dict[str, str]]:
        """Return the centered fit on one column per alias chain, with the chain name of each retained column."""
        if self._reduced is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._reduced = chain_reduced_fit(self.centered())
        return self._reduced


def _effects(fit: _Fit, *, lenth: bool) -> dict[str, Any]:
    """Effects, or Lenth's method on them, from the -1/+1 coded refit."""
    coded, coding = fit.coded()
    if lenth:  # Lenth's method estimates the error from the effects themselves
        result = _run_lenth_method(coded, fit.alpha, blocks=fit.blocks)
    else:
        result = _run_effects(with_error(coded, fit.sigma, fit.error), blocks=fit.blocks, alpha=fit.alpha)
    if coding:
        result["effects_coding"] = coding
    return result


def _significance(fit: _Fit) -> dict[str, Any]:
    """Return the terms by their tests at the center of the design: t-tests, or tests of whole factors of labels."""
    if has_labels(fit.ols):
        return _run_significance_of_labels(with_error(fit.centered(), fit.sigma, fit.error), fit.alpha, fit.blocks)
    reduced, labels = fit.reduced()
    return _run_significance(with_error(reduced, fit.sigma, fit.error), fit.alpha, labels=labels, blocks=fit.blocks)


def _rank(fit: RegressionResultsWrapper) -> int:
    return int(getattr(fit.model, "rank", np.linalg.matrix_rank(fit.model.exog)))


def _warn_if_not_reparametrised(fit: RegressionResultsWrapper, coded: RegressionResultsWrapper) -> None:
    """Warn when the coded refit fits differently from the fit itself, saying which one to doubt.

    Coding a factor shifts its origin and rescales it. In a hierarchical model that only
    re-expresses the same fit, so the fitted values agree. They differ for one of two
    reasons. Factors in units of very different size (pascals beside kelvin, say) can make
    the fit as given lose rank in floating point, which coding the factors repairs. Or the
    model is not hierarchical: with ``A:B`` and no ``B``, or ``I(A**2)`` and no ``A``, it
    spans a different space once ``A`` and ``B`` are centered.
    """
    scale = 1.0 + float(np.abs(fit.fittedvalues).max())
    if np.allclose(coded.fittedvalues, fit.fittedvalues, rtol=0.0, atol=1e-8 * scale):
        return
    if _rank(coded) > _rank(fit):
        message = (
            f"The factors' units are scaled so differently that the fit as given lost rank in floating point "
            f"({_rank(fit)} of {_rank(coded)} columns), so it, its model_summary and the analyses other than the "
            "coefficients are unreliable; the coded coefficients are not affected. Code the factors to -1/+1 "
            "before analyzing."
        )
    else:
        message = _NOT_THE_SAME_MODEL
    warnings.warn(message, category=UserWarning, stacklevel=user_stacklevel())


_NOT_THE_SAME_MODEL = (
    "On the coded scale this model fits the data differently, so the coded coefficients do not describe "
    "the fit in model_summary. A model with an interaction or a square but not the main effects below it "
    "is not the same model once its factors are centered; add those main effects, or use coding='actual'."
)


def _coefficients(fit: _Fit, analysis: str) -> dict[str, Any]:
    """Return the coefficients, or their confidence intervals, on the scale ``coding`` asks for."""
    ols = fit.coefficient_fit()
    shown = with_error(ols, fit.sigma, fit.error)
    extract = _run_coefficients if analysis == "coefficients" else _run_confidence_intervals
    result = extract(shown, fit.alpha)
    for row in result[analysis]:
        row["term"] = _readable(row["term"])
    result["coding"] = "actual" if fit.coding == "actual" else "coded"
    if not fit.mixture and (coding := fit.factor_coding()[1]):
        result["factor_coding"] = coding
    result |= fit.components()
    result |= _levels_fitted(fit)
    if analysis == "coefficients":
        result |= _joint_inference(shown, fit.alpha, _readable)
        # The covariance of the estimates over the error variance, in their order: with the residual mean square
        # it gives the scatter of a new run about its prediction, which feasible_region reads from here.
        result["unscaled_covariance"] = np.asarray(ols.normalized_cov_params, dtype=float).tolist()
        if ols is not fit.ols:
            # The equation in the factors' own units, for whoever needs to evaluate it there.
            actual = with_error(fit.ols, fit.sigma, fit.error)
            result["coefficients_actual"] = _run_coefficients(actual, fit.alpha)["coefficients"]
    return result


def _levels_fitted(fit: _Fit) -> dict[str, dict[str, list[Any]]]:
    """Return the levels of the model's categories, in the order the fit codes them and as the runs give them.

    They are what the contrasts of the coefficients mean, for whoever evaluates the model from its result.
    A factor of labels, and the blocks, are under ``factor_levels``; a numeric factor that the formula takes as
    a category, ``C(x)``, is under ``numeric_levels``. Each is left out when the model has none.
    """
    data = fit.ols.model.data
    info = getattr(data, "model_spec", None) or data.design_info  # design_info before statsmodels 0.15
    found: dict[str, list[Any]] = {}
    if fit.blocks:
        found[BLOCK_COL] = block_levels(fit.df[BLOCK_COL])
    for factor, how in info.factor_infos.items():
        column = re.match(r"(?:C\(\s*)?([A-Za-z_]\w*)\s*(?:[,)]|$)", factor.code)
        if how.type == "categorical" and column and column.group(1) in fit.df:
            found[column.group(1)] = list(how.categories)
    plain = {name: [v.item() if isinstance(v, np.generic) else v for v in levels] for name, levels in found.items()}
    numeric = {name for name in plain if name != BLOCK_COL and _is_numeric(fit.df[name])}
    levels = {
        "factor_levels": {name: given for name, given in plain.items() if name not in numeric},
        "numeric_levels": {name: given for name, given in plain.items() if name in numeric},
    }
    return {key: given for key, given in levels.items() if given}


def _split_plot(fit: _Fit, points: pd.DataFrame | None) -> dict[str, Any]:
    """REML analysis with the whole plots as a random effect; categorical factors sum-coded in a named model.

    The result carries the names and the scale of its coefficients, as ``"coefficients"`` does, so
    it can be passed to ``optimize_responses`` as a fitted model. The fit is on the runs as given:
    its coefficients are coded when the factors are already coded, and in actual units otherwise.
    """
    formula = fit.ols.model.formula
    if fit.model in _NAMED_MODELS and fit.model not in SCHEFFE_MODELS:
        formula = sum_coded(formula, [c for c in fit.factor_cols if not _is_numeric(fit.df[c])])
    spec = SplitPlotSpec(
        whole_plot=fit.whole_plot,
        alpha=fit.alpha,
        blocks=fit.blocks,
        df_method=fit.df_method,
        information=fit.glm["information"],
    )
    result = run_split_plot(fit.df, formula, spec, new_points=points)
    coding = fit.factor_coding()[1] if not fit.mixture else {}
    result["split_plot"] = {
        "response_name": fit.response_name or fit.response_col,
        "factor_names": list(fit.factor_cols),
        "coding": "actual" if coding or fit.mixture else "coded",  # a mixture's proportions have no coded scale
        **({"factor_coding": coding} if coding else {}),
        **fit.components(),
        **result["split_plot"],
    }
    return result


def _mixture_handlers(fit: _Fit) -> dict[str, Callable[[], dict[str, Any]]]:
    """Analyses that differ for a Scheffe mixture model, keyed by analysis type."""
    return {
        "anova": lambda: _noted(run_mixture_anova(fit.ols, fit.factor_cols), _no_intercept_note(fit.ols)),
        "significance": lambda: run_mixture_significance(fit.ols, fit.factor_cols, fit.alpha),
        "effects": lambda: run_mixture_effects(
            with_error(fit.ols, fit.sigma, fit.error),
            fit.factor_cols,
            fit.effect_direction,
            component_limits(getattr(fit.df, "pi_region", None), fit.factor_cols),
        ),
        "lenth_method": run_mixture_lenth,
    }


def _searched_formula(fit: _Fit) -> _Formula | None:
    """Return an explicit formula as model_selection searches it, less its blocks; None for a named model.

    The search is over the formula's own terms: a term the formula has, a square among them, is one the search
    may keep, and no other comes in. One analyzed as a mixture model, or one without an intercept over mixture
    components beside process factors that holds the constant, is searched as a Scheffe model is: its linear
    blending terms stay in, and there is no intercept, which the blends already make up (#1129, #1169).
    """
    if fit.model in _NAMED_MODELS:
        return None
    terms = ModelDesc.from_formula(fit.model).rhs_termlist
    own = [t for t in terms if t.factors and not _references(t.name(), BLOCK_COL)]
    components = _mixture_components(fit.df, fit.factor_cols)
    return _Formula(
        [tuple(factor.name() for factor in t.factors) for t in own],
        mixture=fit.mixture or (bool(components) and spans_constant(fit.ols)),
        intercept=any(not t.factors for t in terms),
    )


def _block_terms(fit: _Fit) -> list[str]:
    """Return the terms that fit the blocks, which model_selection keeps in every model it scores.

    They are the contrast columns :func:`_add_block_term` made, and the terms of an explicit formula that name
    the block column themselves (``C(Block)``, ``Block:A``). The formula's own ``Block`` term is not among the
    second where the contrasts stand in its place.
    """
    if fit.model in _NAMED_MODELS:
        return list(fit.blocks)
    terms = ModelDesc.from_formula(fit.model).rhs_termlist
    own = [t.name() for t in terms if t.factors and _references(t.name(), BLOCK_COL)]
    return [*fit.blocks, *(name for name in own if not (fit.blocks and name == BLOCK_COL))]


def _in_blocks(points: pd.DataFrame, fit: _Fit) -> pd.DataFrame:
    """Give each new point the block contrasts of the block its ``Block`` column names.

    A point that names no block (no ``Block`` column, or a missing value in it) and does not give
    the contrast columns itself has them at zero: it is predicted for the average over the blocks.
    """
    if not fit.blocks or BLOCK_COL not in points:
        return points.assign(**{b: 0.0 for b in fit.blocks if b not in points})
    levels = block_levels(fit.df[BLOCK_COL])  # in the order _add_block_term coded them
    named = points[BLOCK_COL]
    unknown = sorted({str(v) for v in named.dropna() if v not in set(levels)})
    if unknown:
        raise ValueError(
            f"new_points names the blocks {unknown}, which the runs do not have: {list(map(str, levels))}."
        )
    return points.assign(**_block_contrasts(named, levels, fit.blocks))


def _in_a_new_block(points: pd.DataFrame, fit: _Fit) -> NewBlock | None:
    """Return the new points, as the caller gave them, that name no block of a model that has blocks, if any do."""
    if not fit.blocks or (BLOCK_COL not in points and set(fit.blocks) <= set(points)):
        return None
    unnamed = points[BLOCK_COL].isna().to_numpy() if BLOCK_COL in points else np.ones(len(points), dtype=bool)
    if not unnamed.any():
        return None
    levels = block_levels(fit.df[BLOCK_COL])
    contrasts = np.column_stack(list(_block_contrasts(pd.Series(levels), levels, fit.blocks).values()))
    return new_block(with_error(fit.ols, fit.sigma, fit.error), unnamed, contrasts, fit.blocks)


def _at_known_labels(points: pd.DataFrame, fit: _Fit) -> pd.DataFrame:
    """Return the new points with each factor of labels in the runs' own type, refusing a label that no run has.

    Points copied from the study's rows can carry a category whose runs were left out, which the model
    does not have (see :func:`analyze_experiment`), and patsy asks for the same categories.
    """
    own = {c: fit.df[c] for c in fit.factor_cols if c in points and not _is_numeric(fit.df[c])}
    for name, column in own.items():
        known = set(column)
        unknown = sorted({str(v) for v in points[name].dropna() if v not in known})
        if unknown:
            raise ValueError(
                f"new_points sets {name} to {unknown}, which no run has: {sorted(map(str, known))}. A label without "
                "runs has no estimate to predict from."
            )
    return points.assign(
        **{
            name: points[name].astype(column.dtype if isinstance(column.dtype, pd.CategoricalDtype) else object)
            for name, column in own.items()
        }
    )


#: What the intervals of a prediction leave out when its point names no block.
_FOR_THE_AVERAGE_BLOCK = (
    "A point that names no block of the study is predicted for the average block, and its prediction interval is for a "
    "run there. A run made in a new block also differs by the shift of that block, which the interval does not hold; "
    "analysis_type='confirmation_test' judges such runs with it."
)


def _handlers(
    fit: _Fit,
    new_points: pd.DataFrame | None,
    observed_at_new: list[float] | None,
    box_cox_shifts: Sequence[float] | None = None,
) -> dict[str, Callable[[], dict[str, Any]]]:
    """Every analysis, keyed by analysis type, each run only when requested."""
    points = None if new_points is None else _in_blocks(_at_known_labels(new_points, fit), fit)
    if points is not None:  # as the runs are, for np.reciprocal (see analyze_experiment)
        points = points.astype({c: float for c in fit.factor_cols if c in points and is_integer_dtype(points[c])})
    weighted = points is not None and fit.weights in points.columns
    unnamed = None if new_points is None else _in_a_new_block(new_points, fit)

    def prediction() -> dict[str, Any]:
        if points is None:
            return {"prediction": {"error": "new_points is required for prediction."}}
        known = with_error(fit.ols, fit.sigma, fit.error)
        weights = _run_weights(points, fit.weights) if weighted else None
        found = _run_prediction(known, points, fit.alpha, fit.transform_info, weights)
        return found | ({"prediction_note": _FOR_THE_AVERAGE_BLOCK} if unnamed else {})

    def confirmation() -> dict[str, Any]:
        if points is None or observed_at_new is None:
            return {"confirmation_test": {"error": "new_points and observed_at_new are required."}}
        known = with_error(fit.ols, fit.sigma, fit.error)
        weights = _run_weights(points, fit.weights) if weighted else None
        return _run_confirmation_test(known, points, observed_at_new, fit.alpha, fit.transform_info, weights, unnamed)

    def curvature() -> dict[str, Any]:
        # Factors in their own units have their center and two-level runs where the coefficients' coding puts
        # them (#1678); mixture components, proportions that sum to 1, have no coded scale.
        mixture = fit.mixture or components_off_the_coded_scale(fit.df, fit.factor_cols)
        coded = None if mixture else fit.factor_coding()[0]
        return _run_curvature_test(
            fit.df, fit.response_col, fit.factor_cols, fit.alpha, group_cols=fit.group_cols, coded_df=coded
        )

    def box_cox() -> dict[str, Any]:
        raw = fit.df.assign(**{fit.response_col: fit.raw_response})
        return _run_box_cox(raw, fit.response_col, exog=fit.ols.model.exog, alpha=fit.alpha, shifts=box_cox_shifts)

    handlers: dict[str, Callable[[], dict[str, Any]]] = {
        "anova": lambda: _noted(
            _run_anova(fit.reduced()[0], labels=fit.reduced()[1], blocks=fit.blocks), _no_intercept_note(fit.ols)
        ),
        "effects": lambda: _effects(fit, lenth=False),
        "coefficients": lambda: _coefficients(fit, "coefficients"),
        "significance": lambda: _significance(fit),
        "residual_diagnostics": lambda: _run_residual_diagnostics(fit.ols, fit.df.get("RunOrder")),
        "lack_of_fit": lambda: _run_lack_of_fit(fit.ols, fit.df, fit.response_col, fit.group_cols, fit.alpha),
        "curvature_test": curvature,
        "model_selection": lambda: _run_model_selection(
            fit.df,
            fit.response_col,
            fit.factor_cols,
            model=fit.searched_model or fit.model,
            criterion=fit.selection,
            formula=_searched_formula(fit),
            blocks=_block_terms(fit),
        ),
        "box_cox": box_cox,
        "lenth_method": lambda: _effects(fit, lenth=True),
        "confidence_intervals": lambda: _coefficients(fit, "confidence_intervals"),
        "prediction": prediction,
        "confirmation_test": confirmation,
        "split_plot": lambda: _split_plot(fit, points),
        "glm": lambda: {"glm": _glm(fit, points)},
    }
    if fit.mixture:
        # The usual ANOVA, significance and effects test each blending coefficient
        # against zero, which means nothing for a mixture.
        handlers.update(_mixture_handlers(fit))
    elif components_off_the_coded_scale(fit.df, fit.factor_cols):
        handlers.update(dict.fromkeys(("effects", "lenth_method"), _no_effects_beside_components))
    return handlers


def _glm(fit: _Fit, points: pd.DataFrame | None) -> dict[str, Any]:
    """Return the GLM of the runs as given, with its coefficients on the scale ``coding`` asks for.

    On the coded scale the model is refitted for its coefficients alone, coded as ``"coefficients"``
    codes them, so the two name the same terms. The fit's means, tests and predictions are those of
    the runs as given: the coded refit re-expresses the same model.
    """
    spec = GlmSpec(**fit.glm)
    result = run_glm(fit.df, fit.ols.model.formula, spec, alpha=fit.alpha, new_points=points)
    result["coding"] = "actual" if fit.coding == "actual" else "coded"
    result |= fit.components()
    if fit.coding == "actual":
        _warn_of_separation(result)
        return result
    coded_df, coding = fit.factor_coding()
    formula = fit.coefficient_formula()
    if coding or formula != fit.ols.model.formula:
        coded = run_glm(coded_df, formula, spec, alpha=fit.alpha, as_given=(fit.ols.model.formula, fit.df))
        refit, given = ([row["predicted"] for row in found["fitted"]] for found in (coded, result))
        # Where the results separate, each search stops at its own small distance from 0 or 1.
        if not np.allclose(refit, given, rtol=1e-6, atol=1e-6 if "separation" in result else 1e-10):
            warnings.warn(_NOT_THE_SAME_MODEL, category=UserWarning, stacklevel=user_stacklevel())
        result["coefficients_actual"] = result["coefficients"]
        result |= {key: _readable_terms(coded[key]) for key in _GLM_BY_TERM if key in coded}
    if coding:
        result["factor_coding"] = coding
    _warn_of_separation(result)
    return result


#: The entries of a generalized linear model that name its terms, and so depend on how the factors are coded.
_GLM_BY_TERM = ("coefficients", "separation")


def _readable_terms(entry: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]] | dict[str, Any]:
    """Return an entry of :data:`_GLM_BY_TERM` with its terms named as the coefficients of the other analyses are."""
    if isinstance(entry, list):
        return [row | {"term": _readable(row["term"])} for row in entry]
    named = {key: [_readable(name) for name in names] for key, names in entry.items() if key.startswith("terms_")}
    return entry | named | {"note": _readable(entry["note"])}


def _warn_of_separation(result: dict[str, Any]) -> None:
    """Warn, once for the two scales, that the results separate, so that some coefficients have no finite estimate."""
    if "separation" in result:
        warnings.warn(result["separation"]["note"], category=UserWarning, stacklevel=user_stacklevel())


def _no_effects_beside_components() -> dict[str, Any]:
    """Refuse effects for data with mixture components beside process factors."""
    raise ValueError(
        "Effects are measured between each factor's -1 and +1 settings, and mixture components, which are "
        "proportions that sum to 1, have none. Use analysis_type='coefficients' for the blending coefficients "
        "in proportions, or 'anova'."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_experiment(  # noqa: PLR0913
    design_matrix: pd.DataFrame | DesignResult,
    responses: pd.DataFrame | pd.Series | None = None,
    model: str | None = None,
    analysis_type: str | list[str] = "anova",
    significance_level: float = 0.05,
    transform: str | tuple[Any, ...] | None = None,
    coding: str | Mapping[str, Mapping[str, float]] | None = "auto",
    new_points: pd.DataFrame | None = None,
    observed_at_new: list[float] | None = None,
    response_column: str | None = None,
    whole_plot: str | Sequence[str] | None = None,
    family: str | None = None,
    link: str | None = None,
    trials: str | float | Sequence[float] | None = None,
    dispersion: str | float | None = None,
    information: str = "expected",
    df_method: str = "satterthwaite",
    sigma: float | None = None,
    error: str | tuple[float, int] | None = None,
    criterion: str = "aicc",
    direction: str | None = None,
    p_enter: float | None = None,
    p_leave: float | None = None,
    weights: str | None = None,
    effect_direction: str = "cox",
    box_cox_shifts: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Fit models, run ANOVA, compute effects, diagnose residuals.

    Parameters
    ----------
    design_matrix : DataFrame or DesignResult
        Factor settings per run.  May also contain the response column(s). A
        :class:`~process_improve.experiments.factor.DesignResult` from ``generate_design``
        stands for its ``design``, the runs in coded units, and needs *responses*, one for
        each run in the order of its rows. A
        ``RunOrder`` column, which every generated design carries, is not a factor: it
        is the order the runs were made in, and ``"residual_diagnostics"`` checks the
        residuals for serial dependence in that order. A ``Block`` column with two or more blocks
        is added to the named non-mixture models as a fixed effect (sum-coded contrast
        columns ``Block1``, ...; one ``"Block"`` row in the ANOVA), so block-to-block
        differences do not inflate the error; drop the column to analyze without it. An
        explicit formula gets the same fixed effect where it names ``Block`` as a term
        (``"y ~ Block + A + B + A:B"``). Pure error, for the lack of fit and the curvature
        test, is taken within blocks whenever the model has the blocks, in either form or
        written ``C(Block)``, ``C(Block, Treatment(1))`` and so on.
        A ``WholePlot`` column, which ``generate_design`` adds to a split-plot design,
        labels each run's whole plot: it is used by ``analysis_type="split_plot"``,
        and any other analysis warns that it treats the runs as independent.
        Runs with a missing response or factor setting are left out, with a warning.
        A factor named like a function the model calls, as ``I`` in a model with squares,
        is fitted under a stand-in name and reported under its own.
        Which factors are mixture components beside process factors is read from the region that
        the runs of a generated design carry (``pi_region`` of an ``Expt``); in other runs they
        are the numeric factors between 0 and 1 that sum to 1 in every run, with a warning when
        more than one set of factors does.
    responses : DataFrame, Series, or None
        Response column(s).  If *None*, ``response_column`` must name a
        column already present in *design_matrix*. When a DataFrame with
        more than one column is passed, only the first column is analyzed;
        the rest are added to the working frame but ignored by every
        subsequent step. Use ``response_column`` to pick a specific column
        explicitly. An unnamed Series takes the name ``response_column``.
    model : str or None
        ``"main_effects"``, ``"interactions"``, ``"quadratic"``, a Scheffé mixture
        model (``"scheffe_linear"``, ``"scheffe_quadratic"``,
        ``"scheffe_special_cubic"``, ``"scheffe_cubic"``, fitted without an intercept since the
        components sum to 1), an explicit formula whose left-hand side is the
        response, or *None*: ``"scheffe_quadratic"`` when every run's factor
        settings are proportions summing to 1, and ``"interactions"`` otherwise.
        Blends that sum to 1 only to within 0.01, as proportions printed to three
        decimals do, are blends too, with a warning. A formula with no intercept, over
        blends alone, whose terms make up the constant is analyzed as a Scheffé model.
        That default becomes ``"main_effects"``, with a warning and
        ``model_summary["model_note"]``, when the design cannot estimate the
        interactions and does not alias them in whole chains (a Plackett-Burman or
        definitive screening design); ``"model_selection"`` still searches the
        interactions. The model may expand to at most ``settings.max_formula_terms`` terms.
        A formula may transform a factor with ``I()`` or with an element-wise numpy function,
        such as ``np.log(x)``, ``np.log10(x)``, ``np.sqrt(x)`` or ``np.reciprocal(x)``. A term
        that is infinite at a run, as ``np.log(x)`` where ``x`` is 0, raises ``ValueError``; a run
        where a term is NaN, as ``np.log(x)`` where ``x`` is below 0, is left out of the fit,
        with a warning that names the term and the runs. A square is ``I(x ** 2)``: ``x ** 2``
        crosses ``x`` with itself, which is ``x``, and is refused.
    analysis_type : str or list[str]
        One or more of: ``"anova"``, ``"effects"``, ``"coefficients"``,
        ``"significance"``, ``"residual_diagnostics"``, ``"lack_of_fit"``,
        ``"curvature_test"``, ``"model_selection"``, ``"box_cox"``,
        ``"lenth_method"``, ``"confidence_intervals"``, ``"prediction"``,
        ``"confirmation_test"``, ``"split_plot"``, ``"glm"``.

        The ANOVA uses Type II sums of squares (reported as ``anova_type``). Each row has
        ``percent_of_total``, its sum of squares as a percent of the total that ``r_squared``
        uses; with correlated terms the rows need not add to 100. With ``"coefficients"`` also
        asked for, ``anova_note`` names each term of one degree of freedom whose row has another
        p-value than the t-test of its coefficient, which adjusts it for every other term: in a
        design that is not orthogonal, or with ``coding="actual"``. The ANOVA
        and significance test each term at the center of the design: they are computed
        with the numeric factors coded to -1/+1, so they do not depend on the factors'
        units. On the factors as given, a main effect alongside its interaction or square
        would be tested where those are zero (0 degC, say), and so would differ between
        degC and kelvin. A model that coding would change, such as an interaction without
        its main effects or a term that is not a product of whole powers of the
        factors (``I(x ** 0.5)``, ``np.log(x)``, ``I(z2 - 0.2 * z1)``), is tested as given. The
        ANOVA and significance list exactly aliased numeric terms once, as their alias chain
        (``"A:B + C:D"``), as the effects do; the coefficients keep one entry per term.
        With numeric factors, ``"significance"`` reads the coefficients' t-tests, each term adjusted for
        every other. With a factor of labels it gives each term one verdict, whatever its number of
        labels, on what its columns hold that no other term can reproduce, the blocks among them
        (Type III, with sum-to-zero contrasts, so averaged over the labels). The ANOVA is Type II, so
        the two can differ when the runs are not balanced. In a Scheffé model the linear blending terms
        take the place of the intercept, and are not listed. Terms that are aliased whole are one entry
        there too, their alias chain, where the ANOVA has a row without a test for each. A term that the
        others reproduce, by no single chain, is in ``not_estimable_terms``: fit a smaller model, such as
        ``"main_effects"``, to test it. One that they reproduce in part is tested on the rest:
        ``partially_tested_terms``, there only when it has a term, gives its ``df_tested`` and the
        ``df_term`` it has alone, and ``significance_note`` says that the terms are not all separate.
        A factor nested in another, whose levels each fall in one of that other's, leaves
        the model matrix short of full rank: the ANOVA then tests each term on the
        degrees of freedom it adds, gives a term that adds none no test, and says so in
        ``anova_note``, naming the strata for
        :func:`~process_improve.experiments.multistratum_anova`. Effects and Lenth's
        method use the factors coded to -1/+1: a numeric factor not already coded is
        mapped from its own minimum and maximum, and a two-level categorical factor
        from its first level to its second (sorted); the mapping is reported under
        ``effects_coding``. An effect is the change in response from the lowest to the
        highest value of its model column: twice the coefficient for a main effect or
        interaction, the coefficient itself for a square such as ``I(A**2)``. With residual
        degrees of freedom, a ``sigma`` or an ``error``, the effects have ``effect_std_errors``, and
        ``effect_limits``: the individual and Bonferroni limits at ``significance_level`` for a chart
        of effects, and the degrees of freedom they use. A model with
        a term that is not a product of whole powers of the factors has no coded
        scale, so its effects and Lenth's method raise ``ValueError`` unless its numeric
        factors are already coded. Lenth's method takes the effects as separate estimates
        of one variance. When the model's columns are not orthogonal in the design (a
        Plackett-Burman design fitted with interactions, a supersaturated design, a
        factorial that lost a run), its coefficients are not, so the columns are first
        rotated to orthogonal contrasts: they enter one at a time, main effects first,
        each time the one with the largest contrast beside those already entered (forward
        selection), then the interactions of the main effects that entered first, each
        made orthogonal to those before it, and a term that adds nothing beside them is
        left out. ``lenth_method`` then has ``contrasts="orthogonal"``, its ``effects``
        are in the order of entry with ``adjusted_for_earlier_terms`` on each,
        ``left_out`` names the terms not entered, and ``lenth_note`` explains. When the
        main effects are orthogonal to each other, the order changes none of their
        contrasts and ``ME`` and ``SME`` are Lenth's (``margins="lenth"``). When they are
        not (a supersaturated design, a lost run), forward selection makes the largest
        contrasts larger than chance alone would, so ``ME`` and ``SME`` are the quantiles
        of the same analysis over 20,000 responses of pure noise on the same runs
        (``margins="simulated"``; Westfall, Young and Lin, 1998): the false-alarm rates
        are the significance level, for one contrast and for a whole analysis. The
        simulated responses are a fixed table, so one design always has the same margins.
        Each effect also has its ``t_ratio``, the contrast over the pseudo standard error,
        with a ``p_value`` (one ratio that large) and a ``p_value_simultaneous`` (the
        largest ratio of an analysis that large) from 20,000 analyses of pure noise (Ye and
        Hamada, 2000), and ``t_ratio_margins`` gives that null's quantiles at the
        significance level: 2.16 and 4.24 for 15 contrasts at 0.05, where Lenth's t
        quantiles, which ``ME`` and ``SME`` keep as published, are 2.57 and 5.22. For the
        t-ratio every contrast is put on one variance; the effects of a design with
        squares do not have one, and ``lenth_note`` then says to read the t-ratios.
        The curvature test uses pure error from the replicated runs. It compares the center with the
        two-level runs within the blocks and at the same labels of a categorical factor, whose center
        points are those with every numeric factor at 0; ``curvature_test`` has a ``note`` when that
        makes the ``difference`` another than that of the two means, and an ``error`` when no block holds
        both kinds of run.

        Each of the ``"coefficients"`` carries its ``std_error``, ``t_value``, ``p_value``, its
        interval ``ci_low`` to ``ci_high`` at the ``confidence_level`` of 1 - ``significance_level``,
        and its ``standardised_coefficient``: the coefficient
        times the standard deviation of its column of the model matrix, over the standard
        deviation of the response (the "beta" coefficient, MYSTAT's STD COEF). It has no
        units, so terms in different units compare; the intercept's is 0. Like the
        coefficient, it depends on ``coding`` when the model has interactions or squares.
        The ``"coefficients"`` analysis also gives ``estimate_correlations``, the correlation
        of each pair of estimates, from :math:`(X'X)^{-1}` alone, and
        ``joint_confidence_region``: its ``sum_of_squares`` bounds the values of all the
        coefficients together at ``1 - significance_level``, :math:`S_R (1 + p F / (n - p))`
        with :math:`S_R` the ``residual_sum_of_squares`` (Box, Hunter and Hunter, eq. 14.45);
        with a ``sigma``, :math:`S_R` plus sigma squared times the upper chi-square point on
        :math:`p` degrees of freedom; with an ``error``, :math:`S_R + p s^2 F`, its variance
        :math:`s^2` with ``F`` on its degrees of freedom. It gives ``unscaled_covariance`` too,
        :math:`(X'X)^{-1}` itself as rows of numbers in the order of the coefficients: with
        ``model_summary`` it is what :func:`~process_improve.experiments.feasible_region` works the
        scatter of a new run from, so that function takes the result as it is.

        ``"residual_diagnostics"`` tests the residuals for normality (Shapiro-Wilk),
        independence (Durbin-Watson) and constant variance (Breusch-Pagan), and gives each
        run's leverage, Cook's distance and studentized residuals, with ``run_labels``, each
        run's row label in ``design_matrix`` (its index), so that a run left out for a missing
        value does not move the others. A label that JSON cannot write, such as a ``Timestamp``,
        is given as its text, and a ``note`` says when the index repeats a label. The Breusch-Pagan
        statistic is Koenker's, the runs times the R² of the squared residuals on the model matrix; its
        ``p_value`` is the fraction of responses of pure noise on the same runs whose statistic is as
        large, since the usual chi-squared distribution rejects a constant variance far too often in a
        small design run in duplicate. It draws 1,000 to 10,000 responses, the most where the p-value is
        small, and 1,000 above 10,000 runs; the draws are fixed by the design, and the order of the rows
        does not matter. They add about a twentieth to the time of a call for these diagnostics alone,
        and up to a half where the p-value is small. Where the statistic has one
        value whatever the responses are, both are ``None`` and a ``note`` says so. A model that fits every
        run exactly has no residual to test, so every test is ``None``, with a ``note``. Its ``durbin_watson`` is
        worked in the rows' order. With a ``RunOrder`` column, its ``run_order`` entry holds
        the residuals' lag-1 autocorrelation in run order, with its standard error 1/sqrt(N),
        and the Durbin-Watson statistic in run order, and ``positions``, each residual's place in
        the run order, which the residuals-vs-order plot draws; a ``note`` says when the autocorrelation
        is more than twice its standard error, a sign that successive runs are serially
        dependent, which is why Box, Hunter and Hunter randomize the run order. Without one,
        ``run_order["known"]`` is ``False``.

        ``"box_cox"`` chooses the power of the response by the profile likelihood of the model:
        ``lambda``, its interval ``lambda_ci`` and a ``recommendation``. The model must leave two
        residual degrees of freedom or more, and not fit every run exactly: with fewer, some power
        takes the residuals to zero whatever the responses are. These are ``None`` otherwise, and a
        ``note`` says why.

        ``"split_plot"`` is for a design whose hard-to-change factors change only
        between whole plots. Every other analysis is ordinary least squares, which
        treats the runs as independent, so it makes the whole-plot effects look more
        significant than they are and the subplot effects less. This one fits the
        model with a random whole-plot effect, by REML, and tests each term on
        Satterthwaite's denominator degrees of freedom, so a whole-plot term is judged
        against the whole-plot error and a subplot term against the run-to-run error.
        In a balanced design this is the classical split-plot ANOVA. The tests are
        marginal (Type III), with every categorical factor coded to sum-to-zero
        contrasts for them whatever coding the formula gives it, so a main effect is
        averaged over the factors it interacts with. The coefficients are in the
        formula's coding; a named model sum-codes its categorical factors. The result,
        under ``"split_plot"``, has the ``variance_components`` (``whole_plot``,
        ``residual`` and their ratio ``eta``, which a split-plot design is built
        for), the ``error_df`` of the two strata, ``coefficients`` and per-term
        ``tests`` (each with its ``df``, ``stratum`` and p-value), and the
        ``significant_terms``. The degrees of freedom use the expected information,
        so they equal Kenward and Roger's (as R's pbkrtest gives them); R's lmerTest
        uses the observed information, and gives slightly larger ones in an
        unbalanced design. ``df_method="kenward_roger"`` also applies Kenward and
        Roger's inflation of the standard errors and their scaling of the F tests, and
        ``information="observed"`` computes the df from the observed information: the
        two together are the analysis some commercial software prints. In a balanced design all of these agree. A
        design run in random blocks is analyzed the same way, the blocks named as the
        whole plots. With ``new_points``, the result also has ``predictions`` from the
        generalized least-squares fit: the ``predicted`` mean with its ``std_error``,
        ``df`` and interval (``ci_low``, ``ci_high``), and the interval for one new
        run there (``pi_low``, ``pi_high``, with ``pi_std_error`` and ``pi_df``), which
        falls in a new whole plot, so its variance adds every variance component. The
        result carries ``response_name``, ``factor_names`` and ``coding`` as
        ``"coefficients"`` does, so it can be passed to ``optimize_responses`` as a
        fitted model. The fit is made on the runs as given: its coefficients are coded
        when the factors are already coded, and in actual units otherwise.
        ``"glm"`` fits a generalized linear model of the ``family`` given, for a response that
        is a count of defects (``"poisson"``), a number of successes out of a number of
        ``trials`` (``"binomial"``) or a positive amount whose spread grows with its size
        (``"gamma"``). The coefficients are found by maximum likelihood and have Wald
        tests, which read the normal distribution where the dispersion is known, as for a count, and the t
        on the residual degrees of freedom where it is estimated (``reference_distribution`` says which);
        the interval for a mean is worked on the linear predictor's scale and carried through the
        inverse link, so it stays in range. The result, under ``"glm"``, has the
        ``coefficients`` on the scale ``coding`` asks for, named as ``"coefficients"`` names them
        (with ``exp_coefficient``, an odds ratio or a rate ratio, under a logit or log link; on the
        coded scale it compares a level of a factor of labels with the geometric mean over the
        levels, and with ``coding="actual"`` with the first level, as before 2.9.0), the ``log_likelihood``,
        ``deviance`` and ``pearson_chi2``, the ``goodness_of_fit`` tests (Hosmer and Lemeshow's
        for the binomial family; Pearson's and the deviance's have a p-value only where the dispersion is
        known, as for a count, and ``goodness_of_fit_note`` says so otherwise), and the ``fitted`` mean of
        each run with its interval; with ``new_points``, ``predictions`` there as well. When a term
        decides the outcome, as when every unit fails at one label of a factor, its coefficient has no
        finite estimate: the result then has ``separation``, with a warning. It names the
        ``terms_without_finite_estimate``, whose coefficients, standard errors and tests are ``None``, and
        the ``terms_whose_removal_ends_it``: those without which the results do not separate, which may be none.
        Neither the size of such an effect nor a p-value can be estimated from the runs, and that they
        separate is not evidence of an effect: in a small design a response that no factor affects often
        does so too. Replicate the runs, give the passes out of ``trials``, or fit fewer terms.
        With a single pass or fail in each run the Wald test of a small design has little power, so a large
        p-value there is no evidence of no effect. Eight such runs of three factors cannot give a small one at
        all: the least of a main effect over every outcome is 0.178. Counts out of ``trials``, or replicates,
        give the test power.
        A ``dispersion`` to estimate, ``"pearson"`` or ``"deviance"``, is not estimated where the
        results separate: it is ``None``, as is every standard error, and ``dispersion_note`` says why.
        See :func:`~process_improve.experiments._analyses.glm.run_glm`.
        ``"model_selection"`` searches the terms of the model for those the data support, one
        term entering or leaving at a time under effect heredity: an interaction is in the
        model only with its main effects, and a square only with its main effect. The blocks
        stay in. The search goes by AICc unless ``criterion`` says otherwise. The result, under
        ``"model_selection"``, has the ``selected_terms`` and the ``selected_formula``, the
        ``candidate_model`` searched, the ``criterion``, and the ``r_squared``,
        ``r_squared_adj`` and ``n_terms`` of the model selected; an information criterion adds
        its ``criterion_value`` and the ``direction`` the search started in. With
        ``criterion="p_value"`` the result has the ``direction`` and the thresholds used
        (``p_enter``, ``p_leave``), the ``steps`` taken (the ``term`` that entered or left at
        each, its ``action`` and its ``p_value``), and two numbers about the search itself.
        ``familywise_error_rate`` is the fraction of responses of pure noise, on these runs,
        from which the same search selects at least one term: it is found from 2,000 seeded
        responses, so its standard error is 0.011 at most. ``p_enter_for_significance_level``
        is the ``p_enter`` at which that fraction is ``significance_level`` (None going
        backward). See :mod:`~process_improve.experiments._analyses.model_selection`.
    significance_level : float
        Default 0.05. Used by every test's ``significant`` flag and every interval.
    transform : str, tuple or None
        ``"log"`` (natural), ``"log10"``, ``"sqrt"``, ``"inverse"``, ``"box_cox"``, or ``None``;
        or a transform with a chosen parameter, as a tuple:

        - ``("power", p)``: ``y**p``, for a power ``p`` other than 0 (for 0, use ``"log"``), of a
          response that is 0 or more (above 0 for a negative ``p``), whatever ``p``.
        - ``("box_cox", lambda)``: Box-Cox at the ``lambda`` given, not chosen from the runs.
        - ``("box_cox", lambda, shift)``: Box-Cox of ``y + shift``, the shifted family.
        - ``("angular", n)``: for counts ``y`` out of ``n`` trials, the angle whose squared sine is
          ``y / n``, in degrees, with Bartlett's end values: a count of 0 is taken as 1/4 and one of
          ``n`` as ``n - 1/4``.

        The two logs give the same F tests and p-values; the sums of squares, coefficients and
        predictions are on the scale chosen. The model is
        fitted on the transformed response, so predictions and intervals are on that
        scale (reported as ``prediction_scale`` / ``scale``), and confirmation runs are
        transformed the same way before they are compared. ``"box_cox"`` alone chooses ``lambda``
        by the profile likelihood of the model, and raises ``ValueError`` when the runs cannot choose one:
        when the model leaves fewer than two residual degrees of freedom, where some power takes the
        residuals to zero whatever the responses are, or fits every run exactly. A response outside the transform's
        domain raises ``ValueError``, and so does a parameter that takes it past double precision.
    coding : {"auto", "actual", "coded"}, dict or None, default "auto"
        The scale of the ``"coefficients"``, the ``"confidence_intervals"`` and the
        ``"glm"``'s coefficients; the other analyses do not use it.

        - ``"auto"`` (default): ``"coded"``, except for a Scheffe mixture model (a keyword,
          or a formula analyzed as one), whose components are proportions, and a model with
          a term that is not a product of whole powers of the factors, such as
          ``I(x ** 0.5)`` or ``np.log(x)``; these keep ``"actual"``, and asking for another scale raises
          ``ValueError``. ``None`` means the same.
          Before 2.0.0 the default was ``"actual"``; pass it to keep the factors' own scale.
        - ``"actual"``: the factors as given.
        - ``"coded"``: the model refitted with each numeric factor mapped from its minimum
          and maximum to -1 and +1 (a factor already in coded units is left as it is), a
          two-level categorical factor from its first level to its second, as for the
          effects, and, in a named model, a categorical factor with more levels given
          sum-to-zero contrasts.
        - A dict such as ``{"T": {"low": 150, "high": 200}}``: as ``"coded"``, but each
          factor it names is mapped from that range, the same form as
          ``optimize_responses``' ``factor_ranges``. Use it when the data's extremes are not
          the levels that should be -1 and +1, such as a central composite design's axial
          runs.

        Whenever the coefficients are refitted on the coded scale, the result also holds
        them on the factors' own scale, as ``coefficients_actual``: the equation to use for
        predictions in actual units. Before 2.9.0 the ``"glm"`` did not use ``coding``: its
        coefficients were the ``"actual"`` ones, a factor of labels treatment coded.

        On the coded scale a coefficient is half the change in response across its factor's
        range, and in a model with interactions a main effect is tested at the center of the
        design. On the actual scale it is tested where the other factors are zero, which can
        be far outside the experiment (0 degC, say), so its sign and p-value can differ.
        ``optimize_responses`` evaluates models at coded settings, so pass it coded
        coefficients. The result reports the scale as ``coding``, and, as ``factor_coding``,
        the ``low`` and ``high`` that map to -1 and +1 for each factor not already coded. The levels of
        each factor of labels in the model, and of its blocks, are under ``factor_levels``, in the order
        the contrasts code them; those of a numeric factor taken as a category, ``C(x)``, are under
        ``numeric_levels``. The factors that are the components of a mixture, whose settings sum to 1 in
        every run, are under ``mixture_components``, an empty list when the runs show that the factors move
        freely. Runs that hold another total of the factors, as those of components in percent do, have it
        under ``constant_total`` instead: its ``factors``, and the ``low`` and ``high`` of their total.
    new_points : DataFrame or None
        For prediction or confirmation testing, and for the predictions of
        ``"split_plot"`` and ``"glm"``. In a blocked model, a point is predicted in the
        block its ``Block`` column names, one of the runs' blocks; a point that names no
        block (no ``Block`` column, or a missing value in it), and does not give the block
        contrast columns, is predicted for the average block, and ``prediction_note`` says that the
        interval leaves out the shift of a new one. ``"confirmation_test"`` takes such runs to be made in one
        new block: their intervals hold the variation between the study's blocks too, and ``note``
        says so. With fewer than three blocks, or with an interaction of the blocks in the model, that
        variation is not known and ``confirmed`` is ``None``.
    observed_at_new : list[float] or None
        Observed values at *new_points* (for confirmation testing), one per row.
    response_column : str or None
        Name of the response column when it lives inside *design_matrix*.
    whole_plot : str, sequence of str, or None
        The column labeling each run's whole plot, for ``"split_plot"``. ``None``
        (default) uses the ``WholePlot`` column when there is one. The column is never
        a factor. Several columns are several random effects. They can be crossed: the
        rows and the columns of a two-way split-plot (strip-plot) design, whose runs share
        a row's first-stage setting and a column's second-stage processing. They can be
        nested: the whole plots of a split-split-plot design and the subplots inside them.
        The result then has one variance component, error df and set of BLUPs per column,
        named by it. ``None`` also finds the two columns that ``generate_design`` adds to
        such a design: ``SubPlot`` beside ``WholePlot`` when each subplot is in one whole
        plot, and ``Row`` and ``Column`` when one other column changes only from row to
        row and another only from column to column.
    family : str or None
        For ``"glm"``: ``"binomial"``, ``"poisson"``, ``"gamma"``, ``"gaussian"`` or
        ``"inverse_gaussian"``.
    link : str or None
        For ``"glm"``: ``"logit"``, ``"probit"``, ``"cloglog"``, ``"log"``, ``"identity"``,
        ``"inverse"``, ``"inverse_squared"`` or ``"sqrt"``. ``None`` (default) uses the family's
        canonical link.
    trials : str, float, sequence of float or None
        For a binomial ``"glm"``: the number of trials of each run, whose response is then its
        number of successes. A column of *design_matrix* (never a factor), one number for every
        run, or one per run. ``None`` (default) takes the response as 0 or 1.
    dispersion : {"pearson", "deviance", "ml"}, float or None
        For ``"glm"``: how the dispersion is found. ``None`` (default) fixes it at 1 for the
        binomial and Poisson families and estimates it by Pearson's statistic over the residual
        degrees of freedom for the others, as R's ``glm`` does; ``"ml"`` estimates it by maximum
        likelihood, as some commercial software does. A number fixes it there.
    information : {"expected", "observed"}
        For ``"glm"``: whether the covariance of the coefficients inverts the expected
        information (default, as R does) or the observed information (as some commercial software does).
        The two are the same under each family's canonical link. For ``"split_plot"``: the
        REML information the degrees of freedom are computed from, the expected (default,
        as R's pbkrtest does) or the observed (as R's lmerTest does).
    df_method : {"satterthwaite", "kenward_roger"}
        For ``"split_plot"``: ``"satterthwaite"`` (default) tests each term on
        Satterthwaite's df with the model-based standard errors; ``"kenward_roger"`` adjusts
        the covariance of the estimates for the uncertainty in the variance components and
        scales the F tests, as Kenward and Roger (1997) do. A single coefficient's df are the
        same either way.
    sigma : float or None
        The error standard deviation when it is known before these runs, from past records
        or earlier experiments. The standard errors of the ``"coefficients"``, ``"effects"``,
        ``"confidence_intervals"``, ``"significance"``, ``"prediction"`` and
        ``"confirmation_test"`` then use it instead of the residual, and their tests and
        intervals read the normal distribution, not the t, since sigma is not estimated from
        the runs: each ``t_value`` is a z value. A saturated design gets standard errors this
        way too. The ANOVA, the lack-of-fit test, Lenth's method and a mixture model's
        ``"significance"`` keep the residual. Give sigma in the units of the
        response as it is fitted, after ``transform``. None (the default) uses the residual.
    error : "pure_error", tuple of (float, int), or None
        An error variance estimated from runs other than the residual's, with its degrees of
        freedom: ``(variance, df)`` from earlier runs or another fit (the residual mean square of
        a larger model, say), or ``"pure_error"``, the mean square of the replicated runs, within
        each block when the model has the blocks. Runs are replicates when they share the settings
        of the model's factors, as in the lack-of-fit test: runs that differ only in a factor left
        out of the model count as replicates, and the factor's effect then inflates the error. The
        analyses that ``sigma`` changes then use it instead of the residual, and their tests and
        intervals read the t distribution on its degrees of freedom; a saturated design gets
        standard errors this way too. Give the variance in the units of the response as it is
        fitted, after ``transform``. Not with ``sigma``, and ``"pure_error"`` not with ``weights``.
        None (the default) uses the residual.
    criterion : {"aicc", "aic", "bic", "p_value"}
        For ``"model_selection"``: what the search goes by. An information criterion
        (``"aicc"``, the default) keeps the model that scores lowest. ``"p_value"`` enters and
        removes terms by the p-value of each term's partial F test: the test of what the term
        adds to the model that holds the others.
    direction : {"forward", "backward", "mixed"} or None
        For ``criterion="p_value"``. ``"forward"`` starts from no term and enters the term with
        the smallest p-value while that is below ``p_enter``. ``"backward"`` starts from every
        term the runs estimate and removes the term with the largest p-value while that is
        above ``p_leave``. ``"mixed"``, which None means, goes forward and after each entry
        removes any term whose p-value has risen above ``p_leave``.
    p_enter, p_leave : float or None
        For ``criterion="p_value"``: the two thresholds, each ``significance_level`` when None.
        ``"forward"`` uses ``p_enter`` alone and ``"backward"`` ``p_leave`` alone; ``"mixed"``
        needs ``p_enter <= p_leave``. A search takes the best of many tests at each step, so
        from pure noise it selects a term more often than ``p_enter`` says: the result's
        ``familywise_error_rate`` is how often on these runs.
    weights : str or None
        The column of *design_matrix* that holds each run's weight, for a fit by weighted least
        squares: a run's weight is inversely proportional to its error variance, as the number
        of observations is for a response that is their average. The column is not a factor, a
        term of ``model``, the response, the blocks, the whole plots or the trials. Each weight
        must be positive; a run with no weight is left out, with a warning. The fit minimises
        the weighted residual sum of squares, and ``model_summary`` reports it, with the
        weighted residual mean square (the variance of a run of weight 1), R-squared about the
        weighted mean, and ``weights`` naming the column. ``sigma`` is then the standard
        deviation of a run of weight 1, and a new point of ``"prediction"`` or
        ``"confirmation_test"`` is a run of the weight in its own ``weights`` column, or of
        weight 1 without one. The ``"anova"``,
        ``"effects"``, ``"coefficients"``, ``"significance"``, ``"confidence_intervals"``,
        ``"prediction"`` and ``"confirmation_test"`` use the weighted fit; the other analyses,
        and ``transform="box_cox"``, raise ``ValueError`` with weights. None (the default) fits
        by ordinary least squares.
    effect_direction : {"cox", "piepel"}
        For the ``"effects"`` of a mixture model: the line each component moves along through
        the reference blend, the centroid of the design's distinct blends. Along ``"cox"``
        (default; Cox 1971) the other components keep their proportions to each other. Along
        ``"piepel"`` (Piepel 1982) they keep the proportions of what each holds above its lower
        bound, the least of it in the design: Cox's direction in the L-pseudocomponents. With
        no lower bounds the two are the same. With lower bounds alone, Piepel's line covers a
        component's whole range, where Cox's leaves the region part of the way; the result's
        ``effect_range`` gives the span each effect is over, and ``effect_direction`` the
        direction. The runs of a design from ``generate_design`` carry its region
        (``pi_region`` of the design's ``Expt``, which a column assigned to it leaves as it is),
        and each span then stays inside it. Other runs give only the range of each single component, so an
        end of a span can be a blend that a limit on several components together rules out;
        ``effects_note`` says which holds. Other models take no direction, and the option does nothing for them.
    box_cox_shifts : Sequence[float] or None
        For ``"box_cox"``, which must be in ``analysis_type``: the shifts to search together with
        the power, for the shifted family ``((y + shift)**lambda - 1) / lambda`` of Box and Draper
        (2007, Section 8.4). Two or more, increasing, each above minus the least response and at
        most a million times the response's range. ``"box_cox"`` then also returns ``shifted``:
        the power and the shift chosen together, and for each convention the joint region's
        ``critical_sse`` and ``unshifted_inside``, whether a power with no shift lies in it. The
        likelihood has no maximum as the shift nears minus the least response, so the pair is the
        least minimum inside the range of shifts; with none, ``at_end`` names the end it is at and
        there are no regions. With a response of 0 or less, ``shifted`` stands beside the
        ``error``. None (the default) chooses the power alone.

    Returns
    -------
    dict[str, Any]
        Results keyed by analysis type. Always includes ``"response_name"``,
        ``"factor_names"`` (the factor columns, in order), so that the result
        with ``"coefficients"`` can be passed to ``optimize_responses`` as a
        fitted model, and ``"model_summary"`` with the keys:

        - ``formula`` - the resolved patsy formula that was fitted.
        - ``model`` - the model fitted: a model name, or ``"formula"``.
        - ``transform`` - the response transform's name, or ``None``; with its parameters:
          ``box_cox_lambda`` for Box-Cox and ``box_cox_shift`` when one is given, ``power_exponent`` for
          ``"power"`` and ``angular_trials`` for ``"angular"``.
        - ``r_squared`` - R^2 of the fit.
        - ``r_squared_adj`` - adjusted R^2.
        - ``r_squared_pred`` - prediction R^2 (leave-one-out style).
        - ``adequate_precision`` - signal-to-noise ratio: the range of the fitted values
          over the square root of ``average_fitted_variance``. Box and Wetz's check reads a
          fitted surface only when its fitted values change by several standard errors;
          below 4, the threshold commercial software uses for this ratio, ``model_note`` says the surface
          is not estimated precisely enough to read its contours or its optimum.
        - ``average_fitted_variance`` - the average variance of the fitted values over the
          runs, p s²/n with s² the residual mean square (p sigma²/n with a ``sigma``): the
          runs' leverages sum to p, the number of terms the model estimates, whatever the
          design (Box and Wetz). Its square root is the fitted values' average standard error.
          With ``weights`` it is the average of the fitted values' own variances, which
          p s²/n no longer gives.
        - ``n_obs`` - number of observations used to fit.
        - ``response_min``, ``response_max`` - the least and the greatest response the
          model was fitted to, on the scale it was fitted on. ``optimize_responses``
          takes a goal's limits from them when the goal gives none.
        - ``n_terms`` - number of columns in the model matrix.
        - ``model_rank`` - rank of the model matrix with the numeric
          factors coded to -1/+1, the number of terms the design can
          estimate whatever the units; less than ``n_terms`` implies
          aliasing / rank deficiency.
        - ``rank_deficient`` - ``True`` if ``model_rank < n_terms``.
        - ``ill_conditioned`` - ``True`` if, in the factors' own units, the
          model matrix lost rank in floating point although the design did
          not: the units are too unequal, and the fit is unreliable.
        - ``df_model`` - model degrees of freedom.
        - ``df_residual`` - residual degrees of freedom.
        - ``mse_residual`` - mean squared error of the residuals; ``std_dev_residual`` - its
          square root, the residual standard deviation (``None`` with no residual degrees of
          freedom).
        - ``press`` - the prediction sum of squares: each run's residual when the fit leaves
          it out, squared and summed, from which ``r_squared_pred`` is computed (``None`` when
          a run has a leverage of 1).
        - ``prior_sigma`` - the ``sigma`` given, when one is: the standard errors,
          ``adequate_precision`` and ``average_fitted_variance`` use it, not the square root of
          ``mse_residual``.
        - ``error_variance`` and ``error_df`` - the ``error`` given, when one is, with
          ``"pure_error"`` worked out: the standard errors, ``adequate_precision`` and
          ``average_fitted_variance`` use it, not ``mse_residual``.
        - ``f_statistic`` and ``f_p_value`` - the overall F test of the model against the
          intercept alone (against zero, on uncorrected sums of squares, with no intercept).
        - ``log_likelihood``, ``aic`` and ``bic`` - the Gaussian log-likelihood and the criteria
          that count the error variance as a parameter, as R's ``AIC`` does; ``aic_step``,
          n ln(RSS/n) + 2p, as R's ``step`` prints it. ``None``, as ``aicc`` is, for a model that fits
          every run exactly, saturated or not: its likelihood has no bound.
        - ``ss_total``, ``ss_mean`` and ``ss_total_uncorrected`` - the total sum of squares
          about the mean, the correction for the mean (n times the mean squared), and the
          crude total, the sum of the squared responses, which is the other two added. With
          ``weights`` each run's square counts by its weight, about the weighted mean, and the
          correction is the sum of the weights times the mean squared.
        - ``ss_model`` - the model's sum of squares on the basis of ``r_squared`` and
          ``f_statistic``: about the mean, or about zero for a model whose terms do not span
          a constant; ``ss_model_uncorrected`` - the sum of the squared fitted values, the
          model's sum about zero; ``ss_residual`` - the residual sum of squares.
        - ``coefficient_of_variation`` - 100 times the residual standard deviation over the
          mean response, in percent; ``None`` when the mean is zero.
        - With blocks in the model, ``ss_blocks`` (the blocks' sum of squares, fitted first)
          and ``r_squared_without_blocks``, ``r_squared_adj_without_blocks`` and
          ``r_squared_pred_without_blocks``: the three R-squared values over the total less
          the blocks' sum of squares, as commercial software reports them.
        - ``weights``, the column the runs were weighted by, only with ``weights``.
        - ``model_note``, only when there is something to say: how the default model was
          changed to one the design can estimate (see ``model``), and that
          ``adequate_precision`` is below 4.

        Notes from individual analyses are kept apart, as ``anova_note``,
        ``effects_note``, ``lenth_note``, ``significance_note`` and
        ``split_plot_note``. The ``model_summary`` is of the least-squares fit, also
        for ``"split_plot"``.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments.analysis import analyze_experiment
    >>> df = pd.DataFrame({
    ...     "A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1],
    ...     "y": [28, 36, 18, 31],
    ... })
    >>> result = analyze_experiment(df, response_column="y", analysis_type="coefficients")
    >>> result["coefficients"][0]["term"]
    'Intercept'

    With the error standard deviation known from earlier runs, the four runs, which leave
    no residual, still give each coefficient a standard error, sigma over the square root of 4:

    >>> known = analyze_experiment(df, response_column="y", analysis_type="coefficients", sigma=2.0)
    >>> [round(row["std_error"], 6) for row in known["coefficients"]]
    [1.0, 1.0, 1.0, 1.0]
    """
    df, response_col = _assemble_data(design_matrix, responses, response_column)

    reported_response = response_col
    df, response_col = _response_column(df, response_col)

    # Factor columns = everything except the response and the design-bookkeeping
    # columns. A DesignResult carries "RunOrder" (and optionally "Block"); if a
    # caller passes the whole design frame with the response joined, these must
    # not become factors. This mirrors evaluate_design's filtering so the two
    # public consumers agree on what counts as a factor.
    types = [analysis_type] if isinstance(analysis_type, str) else list(analysis_type)
    unknown = [t for t in types if t not in _ANALYSIS_REGISTRY]
    if unknown:
        available = sorted(_ANALYSIS_REGISTRY.keys())
        raise ValueError(f"Unknown analysis_type(s): {unknown}. Available: {available}")
    if box_cox_shifts is not None and "box_cox" not in types:
        raise ValueError("box_cox_shifts are searched by the 'box_cox' analysis; add it to analysis_type.")
    glm = {"family": family, "link": link, "trials": trials, "dispersion": dispersion, "information": information}
    _check_options(df_method, sigma, error, significance_level, effect_direction)
    whole_plot_cols, trials_col, weights_col = _side_columns(df, whole_plot, types, transform, glm, weights)

    _NON_FACTOR_COLS = {
        response_col,
        *RESERVED_COLUMN_NAMES,
        *whole_plot_cols,
        trials_col,
        weights_col,
    }
    factor_cols = _factor_columns(df, _NON_FACTOR_COLS)

    model = None if model is None else one_line(model)
    if model is not None and model not in _NAMED_MODELS:
        check_term_count(model)
    requested_model = model
    model, factor_cols = _resolve_model(df, model, response_col, reported_response, factor_cols)
    df, model, factor_cols, stand_ins = _stand_in_factors(df, model, response_col, factor_cols)
    coding, new_points = _under_stand_ins(coding, stand_ins), _under_stand_ins(new_points, stand_ins)
    used = [
        response_col,
        *factor_cols,
        *([BLOCK_COL] if BLOCK_COL in df.columns else []),
        *(whole_plot_cols if "split_plot" in types else []),
        *([trials_col] if trials_col else []),
        *([weights_col] if weights_col else []),
    ]
    df = drop_incomplete_runs(df, used)
    # A label no run has left is a column of zeros in the model, which costs the fit its rank. So is a block.
    of_labels = [c for c in (*factor_cols, BLOCK_COL) if c in df and isinstance(df[c].dtype, pd.CategoricalDtype)]
    df = df.assign(**{c: df[c].cat.remove_unused_categories() for c in of_labels})
    _check_response_scale(df[response_col], reported_response)

    categorical = [c for c in factor_cols if not _is_numeric(df[c])]
    searched_model = model  # what model_selection searches, even when the default falls back below
    model, model_note, left_out = _estimable_default(
        df,
        requested_model,
        model,
        factor_cols,
        lambda m: build_formula(response_col, factor_cols, m, categorical).split("~", 1)[1],
    )
    formula = _without_terms(build_formula(response_col, factor_cols, model, categorical), left_out)
    check_term_count(formula)
    df = _safe_formula_data(formula, df, factor_cols, stand_ins)
    df, formula, blocks = _add_block_term(df, formula, model)
    _check_formula(
        formula, df, stand_ins, weights_col, {response_col, BLOCK_COL, WHOLE_PLOT_COL, *whole_plot_cols, trials_col}
    )

    raw_response = df[response_col].astype(float)
    rhs = formula.split("~", 1)[1]
    transformed, transform_info = transform_response(
        raw_response.to_numpy(),
        transform,
        exog=lambda: np.asarray(dmatrix(_coded_formula(rhs, df, factor_cols), df), dtype=float),
    )
    df[response_col] = transformed
    ols_result, mixture = _as_mixture(
        least_squares(_coded_formula(formula, df, factor_cols), df, _run_weights(df, weights_col)),
        df,
        factor_cols,
        model,
    )
    coding = _resolve_coding(coding, df, factor_cols, mixture, rhs)
    logger.debug("analyze_experiment: fitted %r on %d observations; analyses=%s", formula, len(df), types)

    fit = _Fit(
        ols=ols_result,
        df=df,
        raw_response=raw_response,
        response_col=response_col,
        factor_cols=factor_cols,
        model=model,
        blocks=blocks,
        transform_info=transform_info,
        alpha=significance_level,
        whole_plot=whole_plot_cols if len(whole_plot_cols) > 1 else whole_plot_cols[0],
        df_method=df_method,
        effect_direction=effect_direction,
        coding=coding,
        glm=glm,
        searched_model=searched_model,
        selection=selection_rule(criterion, direction, p_enter, p_leave, significance_level),
        response_name=reported_response,
        sigma=sigma,
        error_given=error,
        mixture=mixture,
        weights=weights_col,
    )
    results: dict[str, Any] = {
        # So the result can be passed to optimize_responses as a fitted model as it is.
        "response_name": reported_response,
        "factor_names": list(factor_cols),
        "model_summary": _with_model_note(
            _model_summary(ols_result, formula, reported_response, model, transform_info)
            | _without_blocks(ols_result, blocks)
            | _estimability(ols_result, _design_rank(df, rhs, factor_cols, model))
            | _fitted_noise(ols_result, sigma, fit.error)
            | ({"weights": weights} if weights_col else {}),
            model_note,
            exact=sigma is None and error is None and residual_is_rounding(ols_result),
        ),
    }

    handlers = _handlers(fit, new_points, observed_at_new, box_cox_shifts)
    for t in types:
        results.update(handlers[t]())
    if "model_selection" in results:
        chosen = results["model_selection"]
        for key in ("selected_formula", "candidate_model"):  # a mixture formula is searched as itself
            chosen[key] = chosen[key].replace(f"{response_col} ~", f"{reported_response} ~", 1)
    return real_names(_untested_where_exact(_noted(results, _unlike_t_tests(results, fit)), ols_result), stand_ins)


def _side_columns(
    df: pd.DataFrame,
    whole_plot: str | Sequence[str] | None,
    types: list[str],
    transform: str | tuple[Any, ...] | None,
    glm: dict[str, Any],
    weights: str | None,
) -> tuple[tuple[str, ...], str | None, str | None]:
    """Check the transform, a generalized linear model's options and the weights; return the side columns.

    They are the whole-plot, trials and weights columns, none of which is a factor.
    """
    validate_transform(transform)
    if "split_plot" in types and glm["information"] not in INFORMATIONS:
        raise ValueError(
            f"information must be one of {', '.join(map(repr, INFORMATIONS))}; got {glm['information']!r}."
        )
    return (
        _whole_plot_columns(df, whole_plot, types),
        _trials_column(df, glm, types, transform),
        _weights_column(df, weights, types, transform),
    )


def _fitted_noise(
    ols_result: RegressionResultsWrapper, sigma: float | None, error: tuple[float, int] | None
) -> dict[str, Any]:
    """Return the fitted values' average variance, and with a prior ``sigma`` or an ``error`` adequate precision.

    Both are worked from the residual mean square unless ``sigma`` (#797 R1) or ``error`` (#789 B11) is
    given; ``adequate_precision`` then replaces the one ``_model_summary`` worked from the residual.
    """
    if sigma is not None:
        variance, given = float(sigma) ** 2, {"prior_sigma": float(sigma)}
    elif error is not None:
        variance, given = error[0], {"error_variance": error[0], "error_df": error[1]}
    else:
        return {"average_fitted_variance": average_fitted_variance(ols_result)}
    return given | {
        "adequate_precision": _compute_adequate_precision(ols_result, variance),
        "average_fitted_variance": average_fitted_variance(ols_result, variance),
    }


def _with_model_note(summary: dict[str, Any], model_note: str | None, *, exact: bool) -> dict[str, Any]:
    """Return the model summary with its ``model_note``: why the default model changed, and a fit too imprecise to read.

    The second is :func:`precision_note` of the summary's ``adequate_precision`` (#797 R1), read
    against the prior sigma when one is given. A model that is ``exact`` has neither: the note says so.
    """
    if exact:
        return summary | {"model_note": " ".join(filter(None, [model_note, EXACT_FIT_NOTE]))}
    notes = [note for note in (model_note, precision_note(summary["adequate_precision"])) if note]
    return summary | ({"model_note": " ".join(notes)} if notes else {})


def _check_options(
    df_method: str, sigma: float | None, error: object, significance_level: float, effect_direction: str
) -> None:
    """Raise ``ValueError`` for a df method or an effect direction not offered, a bad sigma or error, or a bad level."""
    check_alpha(significance_level)
    if effect_direction not in EFFECT_DIRECTIONS:
        raise ValueError(
            f"effect_direction must be one of {', '.join(map(repr, EFFECT_DIRECTIONS))}; got {effect_direction!r}."
        )
    if df_method not in DF_METHODS:
        raise ValueError(f"df_method must be one of {', '.join(map(repr, DF_METHODS))}; got {df_method!r}.")
    if sigma is not None and not (
        isinstance(sigma, numbers.Real) and not isinstance(sigma, bool) and np.isfinite(sigma) and sigma > 0
    ):
        raise ValueError(
            f"sigma must be a positive number, the error standard deviation known before these runs; got {sigma!r}."
        )
    if error is not None and sigma is not None:
        raise ValueError(
            "Give sigma, an error known before the runs, or error, one estimated from other runs; not both."
        )
    if error is not None and not (error == "pure_error" if isinstance(error, str) else _variance_and_df(error)):
        raise ValueError(
            "error must be 'pure_error' or (variance, df): a positive variance, and its degrees of freedom, a whole "
            f"number above 0; got {error!r}."
        )


def _variance_and_df(error: object) -> bool:
    """Whether ``error`` is a pair of a positive, finite variance and a whole number of degrees of freedom above 0."""
    if isinstance(error, str) or not isinstance(error, Sequence) or len(error) != 2:
        return False
    real = [
        isinstance(x, numbers.Real) and not isinstance(x, bool) and np.isfinite(float(x)) and float(x) > 0
        for x in error
    ]
    return all(real) and float(error[1]).is_integer()


def _trials_column(
    df: pd.DataFrame, glm: dict[str, Any], types: list[str], transform: str | tuple[Any, ...] | None
) -> str | None:
    """Check a generalized linear model's options; return the column holding the trials, if one does."""
    if "glm" not in types:
        return None
    family, trials = glm["family"], glm["trials"]
    check_glm_options(family, glm["link"], glm["dispersion"], glm["information"])
    if transform is not None:
        raise ValueError(
            "A generalized linear model relates the mean to the factors through its link; "
            "fit the response as it is, without a transform."
        )
    if trials is not None and family != "binomial":
        raise ValueError(f"trials are for the binomial family, not {family!r}.")
    if isinstance(trials, str):
        validate_identifier_is_safe(trials)
        if trials not in df.columns:
            raise ValueError(f"The trials column {trials!r} is not in the data.")
        return trials
    return None


#: The analyses a weighted fit does not reach: each works from the runs, or a refit of them, unweighted.
_UNWEIGHTED_ANALYSES = (
    "residual_diagnostics",
    "lack_of_fit",
    "curvature_test",
    "model_selection",
    "box_cox",
    "lenth_method",
    "split_plot",
    "glm",
)


def _refuse_weights(types: Sequence[str]) -> None:
    """Refuse the analyses of a weighted fit that work from the runs unweighted."""
    unweighted = [t for t in types if t in _UNWEIGHTED_ANALYSES]
    if unweighted:
        raise ValueError(
            f"{', '.join(map(repr, unweighted))} cannot use weights: each works from the runs unweighted. "
            "Analyze without weights for it."
        )


def _weights_column(
    df: pd.DataFrame, weights: str | None, types: list[str], transform: str | tuple[Any, ...] | None
) -> str | None:
    """Check the ``weights`` column and the analyses asked for with it; return the column, if one is named."""
    if weights is None:
        return None
    if not isinstance(weights, str):
        raise TypeError(f"weights must name a column of the data; got {type(weights).__name__}.")
    validate_identifier_is_safe(weights)
    if weights not in df.columns:
        raise ValueError(f"The weights column {weights!r} is not in the data.")
    _refuse_weights(types)
    if transform == "box_cox":
        raise ValueError("transform='box_cox' chooses its power from the runs unweighted, so it cannot use weights.")
    return weights


def _run_weights(df: pd.DataFrame, weights_col: str | None) -> pd.Series | None:
    """Return each run's weight from the ``weights`` column, checked to be positive and finite; None without one."""
    if weights_col is None:
        return None
    values = pd.to_numeric(df[weights_col], errors="coerce").astype(float)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Every weight in {weights_col!r} must be a positive number.")
    return values


def _design_rank(df: pd.DataFrame, rhs: str, factor_cols: list[str], model: str) -> int:
    """Return how many terms the design can estimate: the model matrix's rank with numeric factors coded.

    The rank of the model matrix in the factors' own units can come out lower than the
    design's in floating point when the units are very unequal (pascals beside kelvin)
    or a span is tiny next to its distance from zero. Coding each numeric factor to
    -1/+1 removes both without changing which terms the runs can separate, as long as
    the coding re-expresses the model (see :func:`_coding_re_expresses`). A model that is
    not hierarchical can span other columns once coded: ``A:B`` without ``A`` and ``B``,
    which coded varies where ``A * B`` is the same in every run, or a factor nested in
    another through the other's 0/1 indicators, ``I1:B + I2:B``, which coded are
    ``(2*I1 - 1)*B`` and its negative. Its rank is then its own, of its columns as given
    scaled to unit length, which no choice of units changes. A mixture model's components
    are proportions and are not coded. A model that is not a polynomial in the factors
    (see :func:`_polynomial_in`) is ranked as given too: ``I(x ** 0.5)`` has no value where
    the coded ``x`` is negative.
    """
    as_given = _unit_columns(np.asarray(dmatrix(rhs, df, return_type="dataframe"), dtype=float))
    if model not in SCHEFFE_MODELS and not _polynomial_in(rhs, [c for c in factor_cols if _is_numeric(df[c])]):
        return int(np.linalg.matrix_rank(as_given))
    coded = np.asarray(_coded_model_matrix(df, rhs, factor_cols, model), dtype=float)
    rank = int(np.linalg.matrix_rank(coded))
    if model in SCHEFFE_MODELS or _coding_re_expresses(df, rhs, factor_cols, coded):
        return rank
    return int(np.linalg.matrix_rank(as_given))


#: The golden ratio, whose multiples give each factor a different second coding (see :func:`_coding_re_expresses`).
_GOLDEN_RATIO = (1 + 5**0.5) / 2


def _coding_re_expresses(df: pd.DataFrame, rhs: str, factor_cols: list[str], coded: np.ndarray) -> bool:
    """Whether coding the numeric factors re-expresses the model, rather than changing it.

    A hierarchical model spans the same columns whatever each factor's origin and scale:
    ``(A - a)*(B - b)`` lies in the span of 1, ``A``, ``B`` and ``A:B``. Another model's span
    moves with them, and the factors' own units are one more origin and scale. Comparing the
    coded columns with those as given cannot tell the two apart, since it is the columns as
    given that may have lost rank in floating point. So the model matrix ``coded`` is compared
    with a second coding instead, as well conditioned as the first: the i-th numeric factor's
    -1/+1 coding ``x`` becomes ``(1 + g) * (x + g)``, with ``g`` the fractional part of ``i``
    times the golden ratio. A span that moves keeps to this coding only if the runs line up
    with it by chance. When the coded columns already span every run, no coding can add to
    them, the comparison cannot tell, and the model is taken as changed.
    """
    rank = int(np.linalg.matrix_rank(coded))
    if rank == len(coded):
        # shortcut: a saturated design is then ranked as given, which a span tiny next to its distance from zero can
        # lower; compare the codings on more points than the runs if such a design is met.
        return False
    second = df.copy()
    numeric = [col for col in factor_cols if _is_numeric(df[col])]
    for i, col in enumerate(numeric, start=1):
        g = i * _GOLDEN_RATIO % 1
        second[col] = (1 + g) * (_code_factor(df[col])[0] + g)
    moved = _unit_columns(
        np.asarray(dmatrix(_coded_formula(rhs, second, factor_cols), second, return_type="dataframe"), dtype=float)
    )
    both = np.hstack([_unit_columns(coded), moved])
    return int(np.linalg.matrix_rank(moved)) == rank == int(np.linalg.matrix_rank(both))


def _unit_columns(matrix: np.ndarray) -> np.ndarray:
    """Return a matrix with each column scaled to unit length, so its rank does not depend on the units."""
    norms = np.linalg.norm(matrix, axis=0)
    return matrix / np.where(norms > 0, norms, 1.0)


def _coded_model_matrix(df: pd.DataFrame, rhs: str, factor_cols: list[str], model: str) -> pd.DataFrame:
    """Return the model matrix of ``rhs`` with each numeric factor coded to -1/+1 (a mixture's left as is)."""
    coded = df.copy()
    if model not in SCHEFFE_MODELS:
        for col in factor_cols:
            if _is_numeric(df[col]):
                coded[col] = _code_factor(df[col])[0]
    return dmatrix(_coded_formula(rhs, coded, factor_cols), coded, return_type="dataframe")


def _estimability(ols_result: RegressionResultsWrapper, design_rank: int) -> dict[str, Any]:
    """Return how many of the model's terms the design can estimate, warning when it cannot, or the units cannot."""
    # A rank-deficient model matrix is still "fitted" by the pseudo-inverse, and a
    # coefficient is reported for every requested term, but only `model_rank` of them
    # are determined by the data: the rest are one arbitrary solution out of infinitely
    # many. Economical designs that carry structured aliasing (definitive screening,
    # OMARS and other foldovers) land here routinely, so say so rather than letting the
    # caller read confident-looking output. The rank is the design's, from the coded
    # factors; when the factors' own units lose rank in floating point as well, that is
    # a separate warning, so as not to blame the design for the units.
    n_terms = int(np.shape(ols_result.model.exog)[1])
    model_rank = design_rank
    fit_rank = int(getattr(ols_result.model, "rank", np.linalg.matrix_rank(ols_result.model.exog)))
    rank_deficient = model_rank < n_terms
    ill_conditioned = fit_rank < model_rank
    if ill_conditioned:
        message = (
            f"The design can estimate all {model_rank} of its independent terms, but in the factors' units the "
            f"model matrix lost rank in floating point ({fit_rank} of {model_rank}): the units are very unequal, "
            "or a factor's span is tiny next to its distance from zero. The fit, its coefficients, model_summary "
            "and the analyses built on it are numerically unreliable. Code the factors to -1/+1 (or shift and "
            "rescale them) before analyzing."
        )
        logger.warning("analyze_experiment: %s", message)
        warnings.warn(message, category=RuntimeWarning, stacklevel=user_stacklevel())
    if rank_deficient:
        message = (
            f"The model matrix has {n_terms} terms but rank {model_rank}, so "
            f"{n_terms - model_rank} of them are not estimable from this design. A "
            "coefficient is still reported for every term, but those are one solution "
            "out of infinitely many: predictions at the design points are unaffected, "
            "while individual coefficients and predictions elsewhere are not "
            "determined. Fit fewer terms, or add runs."
        )
        logger.warning("analyze_experiment: %s", message)
        warnings.warn(message, category=RuntimeWarning, stacklevel=user_stacklevel())
    return {
        "n_terms": n_terms,
        "model_rank": model_rank,
        "rank_deficient": rank_deficient,
        "ill_conditioned": ill_conditioned,
    }


def _model_summary(
    ols_result: RegressionResultsWrapper,
    formula: str,
    reported_response: str,
    model: str,
    transform_info: dict[str, Any],
) -> dict[str, Any]:
    """Fit statistics of the fitted model."""
    with np.errstate(divide="ignore", invalid="ignore"):  # a fit of every run has no residual degrees of freedom
        r_squared_adj = float(ols_result.rsquared_adj)
    press = _press_and_deviation(ols_result)
    return {
        # Report the formula under the caller's response name, not the fitted alias.
        "formula": f"{reported_response} ~{formula.split('~', 1)[1]}",
        "model": model if model in _NAMED_MODELS else "formula",
        **transform_info,
        "r_squared": float(ols_result.rsquared),
        "r_squared_adj": r_squared_adj,
        "r_squared_pred": press.pop("r_squared_pred"),
        "adequate_precision": _compute_adequate_precision(ols_result),
        "n_obs": int(ols_result.nobs),
        "response_min": float(ols_result.model.endog.min()),
        "response_max": float(ols_result.model.endog.max()),
        "df_model": int(ols_result.df_model),
        "df_residual": int(ols_result.df_resid),
        "mse_residual": float(ols_result.mse_resid),
        **press,
        **_sums_of_squares(ols_result),
        **_fit_criteria(ols_result),
    }


def _noted(anova: dict[str, Any], note: str | None) -> dict[str, Any]:
    """Return an ANOVA result with ``note`` added to its ``anova_note``, when there is a note and a table."""
    if note is None or not anova.get("anova_table"):
        return anova
    return anova | {"anova_note": f"{anova['anova_note']} {note}" if anova.get("anova_note") else note}


def _untested_where_exact(results: dict[str, Any], ols_result: RegressionResultsWrapper) -> dict[str, Any]:
    """Return the results with no F ratio in the ANOVA of a model that fits every run exactly, and a note."""
    if not results.get("anova_table") or not residual_is_rounding(ols_result):
        return results
    untested = [row | {"F": None, "p_value": None} for row in results["anova_table"]]
    return _noted(results | {"anova_table": untested}, EXACT_FIT_NOTE)


def _unlike_t_tests(results: dict[str, Any], fit: _Fit) -> str | None:
    """Return a note naming each term of one degree of freedom whose ANOVA row and coefficient t-test differ.

    The two are one test when the term is orthogonal to the others. Otherwise, or with the coefficients in the
    factors' own units, they adjust the term for different terms, and a reader shown two p-values for one term
    needs to know which question each answers (#1679). With a known ``sigma`` the coefficients are z-tests, with
    an ``error`` they read another error than the ANOVA's, and a mixture's ANOVA tests blending terms, so none is
    compared.
    """
    if fit.sigma is not None or fit.error is not None or fit.mixture or "coefficients" not in results:
        return None
    if residual_is_rounding(fit.ols):  # neither is a test
        return None
    t_tests = {row["term"]: row["p_value"] for row in results["coefficients"]}
    unlike = []
    for row in results.get("anova_table", []):
        anova, t_test = row["p_value"], t_tests.get(row["source"])
        if row["df"] != 1 or is_block_term(row["source"], (*fit.blocks, BLOCK_COL)) or anova is None or t_test is None:
            continue
        shown = f"{anova:.2g}", f"{t_test:.2g}"
        # Printed alike, or alike but for rounding error, the two are one test to the reader.
        if shown[0] != shown[1] and not np.isclose(anova, t_test, rtol=1e-4, atol=0.0):
            unlike.append(f"{row['source']} ({shown[0]} and {shown[1]})")
    if not unlike:
        return None
    return (
        f"The ANOVA table and the t-tests of the coefficients give different p-values for {', '.join(unlike)}. "
        "The ANOVA row tests the term adjusted for the terms that do not contain it; the t-test tests the "
        "coefficient, on the scale of the coefficients table, adjusted for every other term."
    )


def _fit_criteria(ols_result: RegressionResultsWrapper) -> dict[str, float | None]:
    """Return the overall F test of the model and its likelihood criteria, as R's summary, AIC and step give them.

    The F test compares the model with the intercept alone (with no intercept, with zero, on the
    uncorrected sums of squares, as R does). ``aic`` and ``bic`` count the error variance among the
    parameters, -2 ln L + 2(p + 1), as R's ``AIC`` and the library's model selection do;
    ``aic_step`` is n ln(RSS/n) + 2p, which R's ``step`` and ``extractAIC`` print. The two
    AICs differ by a constant for a given number of runs, so they rank models alike. ``aicc``
    corrects ``aic`` for a small number of runs, AIC + 2k(k + 1)/(n - k - 1) with k = p + 1, as commercial
    software and the library's model selection compute it; it is ``None`` when n <= p + 2, where the
    correction is undefined.

    A model that fits every run exactly, saturated or not, has no finite likelihood: it grows without bound as the
    error variance falls to zero. The criteria are then ``None``, not numbers made from the rounding of the
    residuals, which always favored that model, and the F test is not a number.
    """
    if ols_result.df_resid <= 0 or residual_is_rounding(ols_result):
        unbounded = dict.fromkeys(("log_likelihood", "aic", "aicc", "bic", "aic_step"))
        return {"f_statistic": float("nan"), "f_p_value": float("nan")} | unbounded
    n, p = float(ols_result.nobs), float(ols_result.df_model + ols_result.k_constant)
    rss = max(float(ols_result.ssr), 1e-300)
    # A weighted fit's likelihood adds half the logs of the weights, as R's logLik does; ordinary ones are 1.
    log_likelihood = -n / 2 * (np.log(2 * np.pi * rss / n) + 1) + 0.5 * float(np.sum(np.log(ols_result.model.weights)))
    with np.errstate(divide="ignore", invalid="ignore"):
        f_statistic, f_p_value = float(ols_result.fvalue), float(ols_result.f_pvalue)
    aic, k = -2 * log_likelihood + 2 * (p + 1), p + 1  # k counts the error variance among the parameters
    return {
        "f_statistic": f_statistic,
        "f_p_value": f_p_value,
        "log_likelihood": float(log_likelihood),
        "aic": float(aic),
        "aicc": float(aic + 2 * k * (k + 1) / (n - k - 1)) if n - k - 1 > 0 else None,
        "bic": float(-2 * log_likelihood + np.log(n) * (p + 1)),
        "aic_step": float(n * np.log(rss / n) + 2 * p),
    }
