# (c) Kevin Dunn, 2010-2026. MIT License.

"""ANOVA, significance and effects for Scheffe mixture models.

In a mixture the components sum to 1, so a component's blending coefficient is not
compared with zero: ``beta_i = 0`` says only that a pure blend of component ``i``
gives a response of zero, which is rarely a question anyone asks. The questions that
mean something are:

- **Do the components blend differently at all?** The linear block is tested as one
  hypothesis, ``beta_1 = beta_2 = ... = beta_q``, which is the mixture analog of
  testing every main effect at once (Cornell, *Experiments with Mixtures*).
- **Is there non-linear blending?** Each ``x_i x_j`` (and ``x_i x_j x_k``) term is
  tested against zero, as in any regression; those hypotheses are meaningful.

Effects are reported in the Cox direction by default: component ``i`` moves along the
line through a reference blend on which the other components keep their relative
proportions, and the effect is the change in the fitted model's response over the
feasible span of that line (Cox 1971; Cornell 2002, section 5.10). It is computed from
the full fitted model, so the non-linear blending terms count too; for the linear model
on the whole simplex it reduces to ``beta_i - mean(beta_j, j != i)``. The "effect = 2 x
coefficient" of a coded factor, and Lenth's method built on it, have no meaning for
mixtures and are not computed.

In the Piepel direction (Piepel 1982, section 4) the other components keep the relative
proportions of what each holds above its lower bound: it is the Cox direction in the
L-pseudocomponents ``(x_i - a_i) / (1 - sum(a))``. With no lower bounds the two are the
same line. With lower bounds alone, through the centroid of the region, Piepel's line is
the component's axis of the region: it runs over the component's whole range, where
Cox's line leaves the region part of the way.

References
----------
Cox, D. R. (1971). A note on polynomial response functions for mixtures. Biometrika,
58(1), 155-159.

Piepel, G. F. (1982). Measuring component effects in constrained mixture experiments.
Technometrics, 24(1), 29-39.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from patsy import DesignInfo, NAAction, build_design_matrices
from statsmodels.regression.linear_model import RegressionResultsWrapper

from process_improve._linalg import relative_tolerance
from process_improve._warnings import user_stacklevel
from process_improve.experiments._analyses._shared import has_error_variance, with_percent_of_total
from process_improve.experiments._analyses.ols_extractors import has_labels, inseparable_note, marginal_tests
from process_improve.experiments._count_rules import count_rules, without_count_rules
from process_improve.experiments.designs_mixture_constrained import mixture_inequalities
from process_improve.experiments.designs_mixture_process import split_constraints
from process_improve.experiments.designs_utils import BLEND_SUM_TOLERANCE
from process_improve.experiments.factor import Factor, FactorType, as_constraints

#: The directions a component's effect is read along: Cox's, and Piepel's.
EFFECT_DIRECTIONS = ("cox", "piepel")


#: The most sets of columns the search for a mixture's components keeps at one time.
_MOST_SETS = 20_000


def _sets_that_blend(settings: np.ndarray) -> list[np.ndarray]:
    """Return the sets of two or more columns of *settings*, all in 0 to 1, whose sum is 1 in every run.

    Each set is a mask of the columns. A column of zeros adds nothing to a sum, so it is in every set. Columns that are
    only ever 0 or 1 blend nothing: they are the indicators of a categorical factor. Every set within
    ``BLEND_SUM_TOLERANCE`` of 1 blends, but only the ones as close to 1 as the closest, to twice its distance, are
    returned: a small process setting beside the components leaves the sum in the tolerance too. The set to use is
    first: the largest, and of those the one whose columns come first.
    """
    runs = np.unique(settings, axis=0)
    empty = ~runs.any(axis=0)
    masks, sums = np.zeros((1, runs.shape[1]), dtype=bool), np.zeros((1, len(runs)))
    to_come = runs[:, ::-1].cumsum(axis=1)[:, ::-1]  # what this column and the later ones can add
    for j in np.flatnonzero(~empty):
        with_j = masks.copy()
        with_j[:, j] = True
        masks, sums = np.vstack([masks, with_j]), np.vstack([sums, sums + runs[:, j]])
        rest = to_come[:, j] - runs[:, j]
        kept = (sums <= 1 + BLEND_SUM_TOLERANCE).all(axis=1) & (sums + rest >= 1 - BLEND_SUM_TOLERANCE).all(axis=1)
        masks, sums = masks[kept], sums[kept]
        if len(masks) > _MOST_SETS:
            # shortcut: with dozens of columns in 0 to 1 only the set of all of them is tried, as before #1989;
            # a design's own region, which names the components, has no such limit.
            masks, sums = np.ones((1, runs.shape[1]), dtype=bool), runs.sum(axis=1)[None, :]
            break
    away = np.abs(sums - 1.0).max(axis=1, initial=0.0)
    blends = [
        (gap, mask | empty)
        for gap, mask in zip(away, masks, strict=True)
        if gap <= BLEND_SUM_TOLERANCE and mask.sum() > 1 and not np.isin(runs[:, mask], (0.0, 1.0)).all()
    ]
    closest = min((gap for gap, _ in blends), default=0.0)
    alike = [mask for gap, mask in blends if gap <= max(2.0 * closest, _NOTHING)]
    return sorted(alike, key=lambda mask: (-int(mask.sum()), np.flatnonzero(mask).tolist()))


def component_sets(df: pd.DataFrame, factor_cols: list[str]) -> list[list[str]]:
    """Return the sets of factors that can be the mixture components beside other factors, the one to use first.

    The region that the runs of a design carry (``pi_region`` of an ``Expt``) says which factors are components and
    which are process factors, and its components are the one set when they are all among the factors and sum to 1 in
    every run. Where nothing is said of a factor, the sets are searched for among the numeric ones whose settings all
    lie between 0 and 1: any two or more that sum to 1 in every run (see :func:`_sets_that_blend`), with at least one
    other factor beside them. So a process factor is told from the components whatever units it is recorded in.
    """
    numeric = [c for c in factor_cols if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    values = df[numeric].to_numpy(dtype=float)
    values = values[np.isfinite(values).all(axis=1)]
    if values.size == 0:
        return []
    types = {f["name"]: f.get("type") for f in (getattr(df, "pi_region", None) or {}).get("factors", [])}
    said = [name for name, kind in types.items() if kind == FactorType.mixture.value]
    if said and set(said) <= set(numeric):
        totals = values[:, [numeric.index(c) for c in said]].sum(axis=1)
        if np.allclose(totals, 1.0, rtol=0.0, atol=BLEND_SUM_TOLERANCE):
            return [[c for c in numeric if c in said]] if len(said) < len(factor_cols) else []
    fractions = [
        c
        for c, column in zip(numeric, values.T, strict=True)
        if np.all((column >= -1e-9) & (column <= 1 + 1e-9)) and types.get(c, "mixture") == FactorType.mixture.value
    ]
    if len(fractions) < 2:
        return []
    found = _sets_that_blend(values[:, [numeric.index(c) for c in fractions]])
    sets = [[c for c, chosen in zip(fractions, mask, strict=True) if chosen] for mask in found]
    return [] if sets and len(sets[0]) == len(factor_cols) else sets


def _mixture_components(df: pd.DataFrame, factor_cols: list[str]) -> list[str]:
    """Return the factors that are mixture components beside other factors, or none: see :func:`component_sets`."""
    return next(iter(component_sets(df, factor_cols)), [])


def components_off_the_coded_scale(df: pd.DataFrame, factor_cols: list[str]) -> list[str]:
    """Return the mixture components beside process factors when none of those has its own settings in 0 to 1, or none.

    Data with such components keep their coefficients in the factors' own units, and have no effects between the -1
    and +1 settings of a factor.

    shortcut: with a process factor in 0 to 1 the coefficients stay on the coded scale, though the fit is that of a
    mixture: ``optimize_responses`` evaluates models at coded settings alone, and would refuse them in other units.
    Return every component once it evaluates a mixture-process model in actual units.
    """
    components = _mixture_components(df, factor_cols)
    beside = [
        c
        for c in factor_cols
        if c not in components
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and df[c].min() >= -_NOTHING
        and df[c].max() <= 1 + _NOTHING
    ]
    return [] if beside else components


def warn_if_the_components_are_a_guess(df: pd.DataFrame, factor_cols: list[str]) -> None:
    """Warn which factors were taken as the mixture components, when another set of them sums to 1 as well."""
    sets = component_sets(df, factor_cols)
    if len(sets) < 2:
        return
    others = " and ".join(f"({', '.join(names)})" for names in sets[1:3]) + (", among others," if len(sets) > 3 else "")
    warnings.warn(
        f"The factors {', '.join(sets[0])} were taken as the components of the mixture, since they sum to 1 in every "
        f"run, but {others} would do as well: the runs do not say which are components and which are process factors. "
        "The design of generate_design carries that with its runs. For other runs, make them an Expt and set its "
        "pi_region to DesignRegion(factors).to_dict(), with type='mixture' for each component.",
        category=UserWarning,
        stacklevel=user_stacklevel(),
    )


#: A total of the factors is constant to rounding, or nearly so, when it varies over the runs by no more than this
#: fraction of what the factor that varies the most adds to it, and the factors move freely from the last one up.
#: The factors of a designed experiment give 1 or more, and proportions rounded to one decimal up to 0.7 (2,000
#: blends of 3, 4 and 5 parts): between nearly constant and free the runs do not say which they are.
_CONSTANT, _NEARLY_CONSTANT, _FREE = 1e-6, 0.2, 0.75


def what_the_runs_hold(df: pd.DataFrame, factor_cols: list[str], *, scheffe_form: bool) -> dict[str, Any]:
    """Return what the runs show of a total that the numeric factors keep, as entries of a fit's result.

    - ``{"mixture_components": [...]}``: factors between 0 and 1 whose settings sum to 1 in every run.
    - ``{"mixture_components": []}``: the factors move freely, so a model of them is of process factors. No sum of
      the factors' columns, each times a constant, is the same in every run or nearly so: a factorial has none.
    - ``{"constant_total": {...}}``: another sum is the same in every run, such as that of components in percent, or
      for a model of *scheffe_form* nearly so. It has the ``factors`` in the sum, and the ``low`` and ``high`` of
      their total over the runs, both ``None`` for factors that enter the sum with different weights.
    - Nothing: the runs do not show it, as a design with no more runs than factors, or proportions rounded to one
      decimal, whose total moves less than free factors move it and more than a held total moves.
    """
    numeric = [c for c in factor_cols if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    values = df[numeric].to_numpy(dtype=float)
    values = np.unique(values[np.isfinite(values).all(axis=1)], axis=0)
    varies = np.ptp(values, axis=0) > 0 if len(values) else np.zeros(len(numeric), dtype=bool)
    names, values = [name for name, moves in zip(numeric, varies, strict=True) if moves], values[:, varies]
    if len(names) < 2:
        return {"mixture_components": []}
    if np.isin(values, (0.0, 1.0)).all():  # the indicators of a categorical factor's levels, or a factorial
        return {} if np.allclose(values.sum(axis=1), 1.0) else {"mixture_components": []}
    weights, _, rank, _ = np.linalg.lstsq(values, np.ones(len(values)), rcond=None)
    parts = np.ptp(values * weights, axis=0)
    spread = np.ptp(values @ weights) / parts.max() if parts.max() > 0 else np.inf
    # A bound is met to rounding. Proportions to one decimal move their total by 0.2 of a part that runs from 0 to
    # 1: the least squares put that a hair above or below the bound by the processor and by the units of the runs.
    rounding = relative_tolerance(1.0)
    if spread > _NEARLY_CONSTANT + rounding:
        return {"mixture_components": []} if spread >= _FREE - rounding else {}
    exact = spread <= _CONSTANT
    tolerance = _CONSTANT if exact else _NEARLY_CONSTANT
    held = np.flatnonzero(parts > (tolerance + rounding) * parts.max())
    alike = bool(np.ptp(weights[held]) <= tolerance * np.abs(weights).max())
    # With no more runs than factors some weights always give a constant; equal ones are no accident.
    if not (alike and (exact or scheffe_form)) and not (exact and len(values) > rank):
        return {}
    factors, total = [names[j] for j in held], values[:, held].sum(axis=1)
    if alike and values[:, held].min() >= -1e-9 and np.allclose(total, 1.0, rtol=0.0, atol=BLEND_SUM_TOLERANCE):
        return {"mixture_components": factors}
    low, high = (float(total.min()), float(total.max())) if alike else (None, None)
    return {"constant_total": {"factors": factors, "low": low, "high": high}}


def spans_constant(ols_result: RegressionResultsWrapper) -> bool:
    """Whether a fit with no intercept has terms that make up the constant to within ``BLEND_SUM_TOLERANCE``.

    A mixture model's terms do, since the components sum to 1. statsmodels finds that constant by
    an exact rank test, which blends printed to three decimals (sums of 0.999 or 1.001) fail, so a
    fit that passes this test is refitted with ``hasconst=True``: R², the model df and the overall
    F are then about the mean.
    """
    if "Intercept" in ols_result.model.exog_names:
        return False
    exog = np.asarray(ols_result.model.exog, dtype=float)
    ones = np.ones(len(exog))
    gap = ones - exog @ np.linalg.lstsq(exog, ones, rcond=None)[0]
    return float(np.abs(gap).max()) <= BLEND_SUM_TOLERANCE


def _linear_names(ols_result: RegressionResultsWrapper, components: list[str]) -> list[str]:
    """Return the linear blending terms: the components, or else the terms that add up to the constant.

    A formula can blend pseudo-components, as ``I(x1 + x2 + x3) + x4``, whose terms are not the
    components themselves. Its linear blending terms are then the ones that carry a weight near 1
    in the least-squares combination of the terms that gives the constant; a non-linear blending
    term carries a weight near 0.
    """
    names = [str(n) for n in ols_result.params.index]
    if all(c in names for c in components):
        return list(components)
    exog = np.asarray(ols_result.model.exog, dtype=float)
    weights = np.linalg.lstsq(exog, np.ones(len(exog)), rcond=None)[0]
    return [name for name, weight in zip(names, weights, strict=True) if abs(weight) > 0.5]


def _linear_block_test(ols_result: RegressionResultsWrapper, linear: list[str]) -> dict[str, Any] | None:
    """F-test of ``beta_1 = ... = beta_q`` over the linear blending coefficients; None for one term alone."""
    if len(linear) < 2:
        return None
    names = [str(n) for n in ols_result.params.index]
    restrictions = np.zeros((len(linear) - 1, len(names)))
    last = names.index(linear[-1])
    for row, component in enumerate(linear[:-1]):
        restrictions[row, names.index(component)] = 1.0
        restrictions[row, last] = -1.0
    test = ols_result.f_test(restrictions)
    f_value = float(np.squeeze(test.fvalue))
    df = len(linear) - 1
    return {
        "source": "Linear mixture",
        "df": df,
        "sum_sq": f_value * df * float(ols_result.mse_resid),
        "mean_sq": f_value * float(ols_result.mse_resid),
        "F": f_value,
        "p_value": float(test.pvalue),
    }


def _nonlinear_terms(ols_result: RegressionResultsWrapper, linear: list[str]) -> list[str]:
    return [str(n) for n in ols_result.params.index if str(n) not in linear]


def run_mixture_anova(ols_result: RegressionResultsWrapper, components: list[str]) -> dict[str, Any]:
    """Mixture ANOVA: the linear blending block, each non-linear blending term, and the residual."""
    if ols_result.df_resid <= 0:
        return {"anova_table": [], "anova_note": "Saturated model - no residual degrees of freedom for ANOVA."}
    mse = float(ols_result.mse_resid)
    linear = _linear_names(ols_result, components)
    block = _linear_block_test(ols_result, linear)
    rows = [] if block is None else [block]
    for term in _nonlinear_terms(ols_result, linear):
        t = float(ols_result.tvalues[term])
        rows.append(
            {
                "source": term,
                "df": 1,
                "sum_sq": t**2 * mse,
                "mean_sq": t**2 * mse,
                "F": t**2,
                "p_value": float(ols_result.pvalues[term]),
            }
        )
    rows.append(
        {
            "source": "Residual",
            "df": int(ols_result.df_resid),
            "sum_sq": float(ols_result.ssr),
            "mean_sq": mse,
            "F": None,
            "p_value": None,
        }
    )
    return {
        "anova_table": with_percent_of_total(rows, ols_result),
        "anova_note": (
            "Mixture model: the linear blending terms are tested together (H0: all components blend "
            "equally), not each against zero. Non-linear blending terms are tested individually."
        ),
    }


def run_mixture_significance(
    ols_result: RegressionResultsWrapper, components: list[str], alpha: float = 0.05
) -> dict[str, Any]:
    """Significant non-linear blending terms, and whether the components blend differently at all.

    With a process factor of labels each term has one verdict, by :func:`~.ols_extractors.marginal_tests`:
    given all the others, the linear blending terms among them, which hold the constant in place of an intercept.
    """
    terms = _linear_names(ols_result, components)
    linear = _linear_block_test(ols_result, terms) if ols_result.df_resid > 0 else None
    pvals = ols_result.pvalues
    partial: dict[str, dict[str, int]] = {}
    if has_labels(ols_result):
        by_term, partial = marginal_tests(ols_result, untested=terms)
        pvals = pd.Series(by_term, dtype=float)
    nonlinear = [str(t) for t in pvals.index if str(t) not in terms]
    result: dict[str, Any] = {
        "significant_terms": [t for t in nonlinear if pvals[t] < alpha],
        "not_significant_terms": [t for t in nonlinear if pvals[t] >= alpha],
        "not_estimable_terms": [t for t in nonlinear if not np.isfinite(pvals[t])],
        "linear_blending_differs": None if linear is None else bool(linear["p_value"] < alpha),
        "linear_blending_p_value": None if linear is None else linear["p_value"],
        "significance_level": alpha,
        **({"partially_tested_terms": partial} if partial else {}),
    }
    if has_labels(ols_result) and linear is not None and (partial or result["not_estimable_terms"]):
        result["significance_note"] = inseparable_note(ols_result, result, "scheffe_linear")
    return result


#: A proportion this small is rounding, not something a component holds.
_NOTHING = 1e-9
#: A blend passes a limit, a row of unit length, only by more than this: the rounding of a computed vertex.
_ROUNDING = 1e-12


def _origin(low: np.ndarray, direction: str) -> np.ndarray:
    """Return the blend the proportions are counted from: the lower bounds for Piepel's direction, else zero.

    Lower bounds that leave nothing to blend (they sum to 1, to rounding) give zero as well.
    """
    return low if direction == "piepel" and low.sum() < 1.0 - _NOTHING else np.zeros_like(low)


#: The straight limits of a region of blends, ``a @ x <= b``: one row of ``a`` and one entry of ``b`` for each.
Limits = tuple[np.ndarray, np.ndarray]


def component_limits(region: dict[str, Any] | None, components: list[str]) -> tuple[Limits | None, bool]:
    """Return the straight limits of a region's *components*, their columns in that order, and whether it is in pieces.

    *region* is the dict form of a :class:`~process_improve.experiments.region.DesignRegion`. Without one, or for one
    whose mixture components are not the *components*, there are no limits. A ``min_when_used`` or a limit on how
    many components a blend uses puts the region in pieces; the straight limits are those of the pieces together.
    """
    factors = [Factor(**factor) for factor in (region or {}).get("factors", [])]
    parts = [f for f in factors if f.type == FactorType.mixture]
    names = [f.name for f in parts]
    if region is None or sorted(names) != sorted(components):
        return None, False
    others = [f for f in factors if f.type != FactorType.mixture]
    constraints, _ = split_constraints(as_constraints(region.get("constraints")) or [], parts, others)
    a_mat, b_vec = mixture_inequalities(parts, without_count_rules(constraints))
    in_pieces = bool(count_rules(constraints, parts)) or any(f.min_when_used is not None for f in parts)
    return (a_mat[:, [names.index(c) for c in components]], b_vec), in_pieces


def effect_span(
    reference: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    i: int,
    direction: str = "cox",
    limits: Limits | None = None,
) -> tuple[float, float]:
    """Feasible span of ``x_i`` on its line through ``reference``, within the component bounds and the *limits*.

    Where the line meets the *limits* at the reference blend alone, or nowhere, the span is that blend.
    """
    origin = _origin(low, direction)
    total = 1.0 - origin.sum()
    above = reference - origin
    rest = total - above[i]
    start, stop = float(low[i]), float(high[i])
    for j, held in enumerate(above):
        if j == i or held <= _NOTHING:  # a component that holds nothing here does not move, so it sets no limit
            continue
        # x_j - origin_j = held * (total - (x_i - origin_i)) / rest must stay within component j's bounds.
        start = max(start, origin[i] + total - (high[j] - origin[j]) * rest / held)
        stop = min(stop, origin[i] + total - (low[j] - origin[j]) * rest / held)
    if limits is None:
        return float(start), float(stop)
    a_mat, b_vec = limits
    first, last = (effect_blend(reference, low, i, end, direction) for end in (start, stop))
    past, change = a_mat @ first - b_vec, a_mat @ (last - first)
    # A limit is cut at only where an end passes it by more than rounding, so the bounds alone change no digit.
    entering, leaving = (change < 0) & (past > _ROUNDING), (change > 0) & (past + change > _ROUNDING)
    enter = float((-past[entering] / change[entering]).max(initial=0.0))
    leave = float((-past[leaving] / change[leaving]).min(initial=1.0))
    if (leave - enter) * (stop - start) <= _NOTHING:
        return float(reference[i]), float(reference[i])
    return float(start + enter * (stop - start)), float(stop - (1.0 - leave) * (stop - start))


def effect_blend(reference: np.ndarray, low: np.ndarray, i: int, x_i: float, direction: str = "cox") -> np.ndarray:
    """Return the blend on component ``i``'s line through ``reference`` where the component equals ``x_i``.

    Along Cox's direction the other components keep their proportions to each other. Along Piepel's they
    keep the proportions of what each holds above its lower bound ``low``.
    """
    origin = _origin(low, direction)
    total = 1.0 - origin.sum()
    above = reference - origin
    blend = origin + above * (total - (x_i - origin[i])) / (total - above[i])
    blend[i] = x_i
    return blend


#: How the note of the effects describes each direction.
_DIRECTION_NOTES = {
    "cox": "Cox direction (the other components keeping their relative proportions)",
    "piepel": (
        "Piepel direction (the other components keeping the relative proportions of what each holds above "
        "its least in the design)"
    ),
}


def cox_reference(blends: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the reference blend of some runs, and the least and the most of each component in them.

    The reference blend is the centroid of the distinct blends, each scaled to sum to 1.
    """
    blends = blends.astype(float)
    distinct = blends.round(10).drop_duplicates().to_numpy()
    reference = (distinct / distinct.sum(axis=1, keepdims=True)).mean(axis=0)
    return reference, blends.min().to_numpy(), blends.max().to_numpy()


def _span_note(limits: Limits | None, in_pieces: bool, unmoved: list[str], not_of_the_runs: bool = False) -> str:
    """Say what limits the spans the effects are over."""
    if limits is None:
        why = (
            "the centroid of the runs is outside the region their design was made for, so that region is not theirs"
            if not_of_the_runs
            else "the region of the design is not known here"
        )
        return (
            f"Only the range that each single component takes in the runs limits a span: {why}, so an end of a span "
            "can be a blend that a limit on several components together rules out."
        )
    note = "Each span lies inside the region the design was made for."
    if in_pieces:
        note = (
            "Each span lies inside the straight limits of the region the design was made for, but can hold blends "
            "that a min_when_used or a limit on the number of components used rules out."
        )
    if unmoved:
        note += (
            f" The region leaves {', '.join(unmoved)} no span along this direction, so there is no effect to read: "
            "it is given as 0, with no standard error."
        )
    return note


def run_mixture_effects(
    ols_result: RegressionResultsWrapper,
    components: list[str],
    direction: str = "cox",
    region: tuple[Limits | None, bool] = (None, False),
) -> dict[str, Any]:
    """Effects of the components along their Cox or Piepel directions, from the full fitted model.

    The reference blend is the centroid of the distinct blends in the design, which is
    the simplex centroid for a symmetric design over the whole simplex. Each component
    is moved over the span of its line that stays within the range every component
    takes in the design and, with the limits of the design's *region* (from
    :func:`component_limits`), inside that region. Without them a limit on several
    components together is not seen, and an end of a span can lie outside it; the note
    of the effects says which holds. Runs whose blends were written over keep the region
    of their design: where the reference blend is outside it, it is not the region of
    these runs, and the effects are those of runs with none. The effect is the fitted
    response at the end of that span minus the response at its start.

    For ``direction="piepel"`` the lower bounds are the least of each component in the design.
    """
    # The components themselves, so that a formula of pseudo-components is moved along them too.
    linear = list(components)
    reference, low, high = cox_reference(ols_result.model.data.frame[linear])

    data = ols_result.model.data
    # The formula's patsy DesignInfo: statsmodels 0.15 holds it as model_spec, 0.14 (Pyodide's) as design_info.
    info = getattr(data, "model_spec", None) or data.design_info
    # No prior sigma and no residual degrees of freedom, no variance: statsmodels would divide by zero.
    covariance = np.asarray(ols_result.cov_params(), dtype=float) if has_error_variance(ols_result) else None

    effects: dict[str, float] = {}
    std_errors: dict[str, float | None] = {}
    spans: dict[str, list[float]] = {}
    limits, in_pieces = region
    # The centroid of blends inside straight limits is inside them; printing to two decimals can pass one by 0.01.
    stale = limits is not None and float((limits[0] @ reference - limits[1]).max(initial=0.0)) > BLEND_SUM_TOLERANCE
    if stale:
        limits = None
    unmoved = []
    for i, component in enumerate(linear):
        start, stop = effect_span(reference, low, high, i, direction, limits)
        ends = pd.DataFrame([effect_blend(reference, low, i, end, direction) for end in (start, stop)], columns=linear)
        predicted = np.asarray(ols_result.predict(ends), dtype=float)
        effects[component] = float(predicted[1] - predicted[0])
        std_errors[component] = None if covariance is None else _contrast_std_error(ols_result, info, ends, covariance)
        spans[component] = [start, stop]
        if limits is not None and start == stop:
            std_errors[component] = None
            unmoved.append(component)
    return {
        "effects": effects,
        "effect_std_errors": std_errors,
        "effect_direction": direction,
        "effect_reference": {c: float(v) for c, v in zip(linear, reference, strict=True)},
        "effect_range": spans,
        "effects_note": (
            "Mixture model: each effect is the change in the fitted response as the component moves along "
            f"its {_DIRECTION_NOTES[direction]} through the "
            f"reference blend, over the span listed in effect_range. {_span_note(limits, in_pieces, unmoved, stale)} "
            "Non-linear blending terms are included. "
            "effect_std_errors gives each effect's standard error (from sigma or the error when one is given), "
            "None when there is no error variance or the design cannot estimate the effect."
        ),
    }


def _contrast_std_error(
    ols_result: RegressionResultsWrapper,
    info: DesignInfo,
    ends: pd.DataFrame,
    covariance: np.ndarray,
) -> float | None:
    """Return the standard error of the fitted response at the second blend of *ends* minus that at the first.

    The difference is a contrast of the coefficients: the model's row at one blend minus its row at the other.
    It has a standard error only when the design estimates it: the contrast lies in the span of the model
    matrix's rows. A row that cannot be evaluated (NaN) is kept, not dropped, and gives None.
    """
    matrix = build_design_matrices([info], ends, NA_action=NAAction(NA_types=[]))[0]
    rows = pd.DataFrame(np.asarray(matrix), columns=info.column_names)
    start, stop = rows[ols_result.model.exog_names].to_numpy(dtype=float)
    contrast = stop - start
    exog = np.asarray(ols_result.model.exog, dtype=float)
    if not np.all(np.isfinite(contrast)) or not np.allclose(
        contrast @ np.linalg.pinv(exog) @ exog, contrast, atol=1e-8 * max(1.0, float(np.abs(contrast).max()))
    ):
        return None
    variance = float(contrast @ covariance @ contrast)
    return math.sqrt(variance) if variance >= 0 else None


def run_mixture_lenth() -> dict[str, Any]:
    """Lenth's method is for coded two-level factors; refuse it for mixtures, with the reason."""
    return {
        "lenth_method": None,
        "lenth_note": (
            "Lenth's method needs effects of coded two-level factors; mixture components have none. "
            "Use the mixture ANOVA (analysis_type='anova') instead."
        ),
    }
