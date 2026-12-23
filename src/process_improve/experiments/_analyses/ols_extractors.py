# (c) Kevin Dunn, 2010-2026. MIT License.
"""Thin extractors over a fitted OLS result: ANOVA, effects, coefficients,
significance, and confidence intervals (ENG-02).

The ANOVA takes a fit with one column per alias chain
(:func:`~.aliasing.chain_reduced_fit`) and a ``labels`` map that renames each chain's
leader to the chain, so exactly aliased terms are tested once, as in the effects and the significance.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import DesignInfo
from scipy import stats
from statsmodels.regression.linear_model import RegressionResultsWrapper

from process_improve._linalg import is_negligible
from process_improve.experiments.designs_utils import BLOCK_COL

from ._shared import has_error_variance, is_block_term, with_percent_of_total
from .aliasing import _chain_label, alias_chains_of, estimable_effects
from .diagnostics import _orthonormal
from .split_plot import sum_coded_matrix

_SATURATED_NOTE = (
    "Saturated model - no residual degrees of freedom, so no term can be tested. "
    "Use analysis_type='lenth_method' for an unreplicated two-level design, or fit fewer terms."
)


def _block_rows(ols_result: RegressionResultsWrapper, blocks: tuple[str, ...]) -> list[dict[str, Any]]:
    """One ANOVA row for each block term, by the F-test that all its columns are zero.

    ``Block`` tests the shifts between the blocks; ``Block:A``, the differences in A's effect from block to
    block (#1236). Each has one degree of freedom fewer than the number of blocks, times the term's others.
    """
    names = [str(n) for n in ols_result.model.exog_names]
    groups: dict[str, list[int]] = {}
    for column, name in enumerate(names):
        parts = name.split(":")
        if any(part in blocks for part in parts):
            source = ":".join(BLOCK_COL if part in blocks else part for part in parts)
            groups.setdefault(re.sub(r"\[[^]]*\]", "", source), []).append(column)
    mse = float(ols_result.mse_resid)
    rows = []
    for source, columns in groups.items():
        test = ols_result.f_test(np.eye(len(names))[columns])
        f_value = float(np.squeeze(test.fvalue))
        rows.append(
            {
                "source": source,
                "df": len(columns),
                "sum_sq": f_value * len(columns) * mse,
                "mean_sq": f_value * mse,
                "F": f_value,
                "p_value": float(test.pvalue),
            }
        )
    return rows


def _least_squares(columns: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Return the residual sum of squares of ``y`` on ``columns``, and the rank of ``columns``."""
    if columns.shape[1] == 0:
        return float(y @ y), 0
    coefficients, _, rank, _ = np.linalg.lstsq(columns, y, rcond=None)
    residuals = y - columns @ coefficients
    return float(residuals @ residuals), int(rank)


def _design_info(ols_result: RegressionResultsWrapper) -> DesignInfo:
    """Return the formula's patsy ``DesignInfo``: statsmodels 0.15 holds it as model_spec, 0.14 (Pyodide's) not."""
    data = ols_result.model.data
    return getattr(data, "model_spec", None) or data.design_info


def _term_columns(ols_result: RegressionResultsWrapper) -> dict[str, tuple[frozenset, np.ndarray]]:
    """Return each model term's factors and columns, by the term's name, the intercept's factors empty.

    The columns are found by name, so a fit with columns dropped (one per alias chain, as
    :func:`~.aliasing.chain_reduced_fit` leaves) keeps only the columns it has.
    """
    info = _design_info(ols_result)
    exog = np.asarray(ols_result.model.wexog, dtype=float)  # whitened: each run's row times the root of its weight
    position = {str(name): k for k, name in enumerate(ols_result.model.exog_names)}
    terms = {}
    for term in info.terms:
        found = [position[name] for name in info.column_names[info.slice(term)] if name in position]
        terms[term.name()] = (frozenset(term.factors), exog[:, found])
    return terms


def _type_ii_by_rank(ols_result: RegressionResultsWrapper, blocks: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    """Type II sums of squares of a model whose matrix lacks full rank, each on the degrees of freedom it adds.

    A factor nested in another, such as the times of spinning within each square of Davies's
    yarn experiment (#789 B7), has columns that lie in that other factor's. statsmodels' Type
    II table then counts every column as a degree of freedom, and its rows can exceed the
    total. Here each term's sum of squares is the drop in the residual sum of squares when it
    joins the terms that do not contain it, on the rise in rank it brings. A term that adds no
    rank cannot be tested, and a term that adds less than its columns is tested on what it adds.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        The table, laid out as ``anova_lm``'s with a ``Residual`` row, and one sentence for each
        term that cannot be tested on all its columns.
    """
    y = np.asarray(ols_result.model.wendog, dtype=float)  # whitened, as the columns are; ordinary fits are unchanged
    rss, rank = _least_squares(np.asarray(ols_result.model.wexog, dtype=float), y)
    df_resid = len(y) - rank
    mse = rss / df_resid
    terms = _term_columns(ols_result)
    rows, notes = {}, []
    for name, (factors, columns) in terms.items():
        if not factors or is_block_term(name, blocks):
            continue
        kept = [other for other_factors, other in terms.values() if not factors <= other_factors]
        reduced = np.hstack(kept) if kept else columns[:, :0]
        rss_reduced, rank_reduced = _least_squares(reduced, y)
        rss_added, rank_added = _least_squares(np.hstack([reduced, columns]), y)
        df, width = rank_added - rank_reduced, columns.shape[1]
        sum_sq = max(rss_reduced - rss_added, 0.0) if df > 0 else 0.0
        f_value = sum_sq / df / mse if df > 0 else np.nan
        rows[name] = (df, sum_sq, f_value, stats.f.sf(f_value, df, df_resid) if df > 0 else np.nan)
        if df == 0:
            notes.append(_untestable_note(name, terms))
        elif df < width:
            notes.append(
                f"{name} is tested on {df} of its {width} degrees of freedom: the rest lie in the columns of the "
                "terms it is adjusted for."
            )
    rows["Residual"] = (df_resid, rss, np.nan, np.nan)
    table = pd.DataFrame.from_dict(rows, orient="index", columns=["df", "sum_sq", "F", "PR(>F)"])
    return table, notes


def _untestable_note(name: str, terms: dict[str, tuple[frozenset, np.ndarray]]) -> str:
    """Say why term ``name`` adds no degrees of freedom: which terms' columns span its own, and the strata to use."""
    factors, columns = terms[name]
    intercept = [other for other_factors, other in terms.values() if not other_factors]

    def spans(other: np.ndarray) -> bool:
        base = np.hstack([*intercept, other])
        return int(np.linalg.matrix_rank(np.hstack([base, columns]))) == int(np.linalg.matrix_rank(base))

    within = [
        other_name
        for other_name, (other_factors, other) in terms.items()
        if other_factors and other_name != name and not factors <= other_factors and spans(other)
    ]
    if not within:
        return (
            f"{name} cannot be tested: its columns lie in those of the other terms together, so adjusting it for them "
            "leaves it no degrees of freedom."
        )
    strata = " + ".join(f"{name}/{other}" for other in within)
    return (
        f"{name} cannot be tested: its columns lie in those of {' and '.join(within)}, as a factor's do when another "
        "is nested in it, so adjusting it for them leaves it no degrees of freedom. The other rows are adjusted for "
        f'it. multistratum_anova(..., strata="{strata}") gives the nested sums of squares.'
    )


def _run_anova(
    ols_result: RegressionResultsWrapper,
    anova_type: int = 2,
    labels: dict[str, str] | None = None,
    blocks: tuple[str, ...] = (),
) -> dict[str, Any]:
    """ANOVA table via statsmodels, with Type II sums of squares by default.

    Type II tests each term adjusted for every term that does not contain it, so a main
    effect is not adjusted for its own interactions. In an orthogonal design this equals
    the Type III (fully adjusted) test that the coefficient t-tests make; in a
    non-orthogonal one the two can differ, and the type used is reported under
    ``anova_type``. The ``blocks`` contrast columns are tested together, as one
    ``"Block"`` row with one degree of freedom fewer than the number of blocks, and so are
    the columns of each interaction with them, as one ``"Block:A"`` row (:func:`_block_rows`).

    When the model matrix lacks full rank, as with a factor nested in another, the Type II
    rows are worked out on the rank each term adds (:func:`_type_ii_by_rank`), and
    ``anova_note`` names each term that cannot be tested on all its columns.
    """
    if ols_result.df_resid <= 0:
        return {"anova_table": [], "anova_note": _SATURATED_NOTE}
    labels = labels or {}
    notes: list[str] = []
    exog = np.asarray(ols_result.model.exog, dtype=float)
    if anova_type == 2 and np.linalg.matrix_rank(exog) < exog.shape[1]:
        table, notes = _type_ii_by_rank(ols_result, blocks)
    else:
        table = sm.stats.anova_lm(ols_result, typ=anova_type)
    records = []
    for idx, row in table.iterrows():
        if is_block_term(str(idx), blocks):
            continue
        df = float(row.get("df", 0))
        sum_sq = float(row.get("sum_sq", 0))
        records.append(
            {
                "source": labels.get(str(idx), str(idx)),
                "df": int(df),
                "sum_sq": sum_sq,
                "mean_sq": sum_sq / df if df > 0 else None,
                "F": float(row["F"]) if "F" in row and pd.notna(row.get("F")) else None,
                "p_value": (float(row["PR(>F)"]) if "PR(>F)" in row and pd.notna(row.get("PR(>F)")) else None),
            }
        )
    records[:0] = _block_rows(ols_result, blocks)
    records = with_percent_of_total(records, ols_result)
    result = {"anova_table": records, "anova_type": "I" * anova_type if anova_type <= 3 else str(anova_type)}
    if notes:
        result["anova_note"] = " ".join(notes)
    return result


def _run_effects(
    ols_result: RegressionResultsWrapper,
    blocks: tuple[str, ...] = (),
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Effects of the factors: each coefficient times the span of its coded model column.

    ``ols_result`` must be fitted on factors coded to -1/+1, as
    :func:`analyze_experiment` arranges. An effect is then the change in response
    from the lowest to the highest value of its model column: twice the coefficient
    for a main effect or interaction (Box, Hunter and Hunter, chapter 5), and the
    coefficient itself for a square, whose column runs from 0 to 1.

    Also returns ``effect_std_errors`` (the coefficient standard error times
    the same span) when residual degrees of freedom or a prior sigma are available;
    consumers such as the Pareto plot use this to draw effect-level error bars.
    With them comes ``effect_limits``, the limits a chart of effects draws at
    ``alpha`` (#1679): ``individual`` and ``bonferroni`` give each effect's limit, its
    standard error times the critical value ``individual_critical`` (two-sided, at ``alpha``)
    or ``bonferroni_critical`` (at ``alpha`` over the ``n_effects`` effects), on the
    ``df`` residual degrees of freedom. With a prior sigma the critical values are
    the normal's and ``df`` is None.

    Exactly aliased terms are reported as one effect per alias chain, named
    ``"A:B + C:D"``, since the design determines only their sum (#16). The
    chains are listed under ``alias_chains``, and terms aliased with the
    intercept under ``confounded_with_mean``; both keys appear only when
    there is aliasing. The ``blocks`` contrasts, and chains they lead, are not
    factor effects and are left out.
    """
    estimable = estimable_effects(ols_result)
    keep = [label for label in estimable.coefficients.index if not is_block_term(label, blocks)]
    spans = estimable.spans[keep]
    result: dict[str, Any] = {"effects": (spans * estimable.coefficients[keep]).to_dict()}
    if estimable.std_errors is not None:
        result["effect_std_errors"] = {str(k): float(spans[k] * estimable.std_errors[k]) for k in keep}
        result["effect_limits"] = _effect_limits(ols_result, result["effect_std_errors"], alpha)
    chains = {label: members for label, members in estimable.chains.items() if label in keep}
    if chains:
        result["alias_chains"] = chains
    if estimable.confounded_with_mean:
        result["confounded_with_mean"] = estimable.confounded_with_mean
    return result


def _effect_limits(ols_result: RegressionResultsWrapper, std_errors: dict[str, float], alpha: float) -> dict[str, Any]:
    """Return the individual and Bonferroni limits of a chart of effects: each standard error times a critical value."""
    known = getattr(ols_result, "prior_sigma", None) is not None  # sigma is not estimated: the normal's quantiles
    df = None if known else int(ols_result.df_resid)
    n_effects = len(std_errors)

    def critical(level: float) -> float:
        return float(stats.norm.ppf(1 - level / 2) if df is None else stats.t.ppf(1 - level / 2, df))

    individual_critical, bonferroni_critical = critical(alpha), critical(alpha / max(n_effects, 1))
    return {
        "alpha": alpha,
        "df": df,
        "n_effects": n_effects,
        "individual_critical": individual_critical,
        "bonferroni_critical": bonferroni_critical,
        "individual": {name: individual_critical * error for name, error in std_errors.items()},
        "bonferroni": {name: bonferroni_critical * error for name, error in std_errors.items()},
    }


def _standardised(ols_result: RegressionResultsWrapper) -> np.ndarray:
    """Each coefficient in standard deviations of the response per standard deviation of its model column.

    The coefficient times the standard deviation of its column of the model matrix, over the
    standard deviation of the response: unitless, so terms in different units compare. The
    intercept's column does not vary, so its standardized coefficient is zero. Not a number when
    the response does not vary. In a weighted fit each run counts by its weight in the standard
    deviations, as a run that averages n readings counts as n of them.
    """
    columns = np.asarray(ols_result.model.exog, dtype=float)
    response = np.asarray(ols_result.model.endog, dtype=float)
    if len(response) < 2 or np.ptp(response) == 0:  # a spread needs two values that differ
        return np.full(columns.shape[1], np.nan)
    weights = np.asarray(ols_result.model.weights, dtype=float)  # ones for ordinary least squares

    def spread(values: np.ndarray) -> np.ndarray:  # the denominator cancels in the ratio, so need not be n - 1
        return np.sqrt(weights @ (values - np.average(values, axis=0, weights=weights)) ** 2)

    return np.asarray(ols_result.params, dtype=float) * spread(columns) / spread(response)


def _run_coefficients(ols_result: RegressionResultsWrapper, alpha: float = 0.05) -> dict[str, Any]:
    """Coefficients with standard errors, t-values, p-values, CIs at level 1 - alpha and standardized coefficients."""
    with np.errstate(divide="ignore", invalid="ignore"):  # a fit of every run has no error to give a standard error
        ci = ols_result.conf_int(alpha=alpha)
        summary_df = pd.DataFrame(
            {
                "coefficient": ols_result.params,
                "std_error": ols_result.bse,
                "t_value": ols_result.tvalues,
                "p_value": ols_result.pvalues,
                "ci_low": ci[0],
                "ci_high": ci[1],
                "standardised_coefficient": _standardised(ols_result),
            }
        )
    records = []
    for name, row in summary_df.iterrows():
        records.append(
            {
                "term": str(name),
                "coefficient": float(row["coefficient"]),
                "std_error": float(row["std_error"]),
                "t_value": float(row["t_value"]),
                "p_value": float(row["p_value"]),
                "ci_low": float(row["ci_low"]),
                "ci_high": float(row["ci_high"]),
                "standardised_coefficient": float(row["standardised_coefficient"]),
            }
        )
    return {"coefficients": records, "confidence_level": 1.0 - alpha}


def _joint_inference(
    ols_result: RegressionResultsWrapper, alpha: float, rename: Callable[[str], str] = str
) -> dict[str, Any]:
    r"""Return the correlations of the estimates, and the contour of their joint confidence region (#789 B10).

    The correlation of two estimates is their covariance over the product of their standard
    errors, so it comes from :math:`(X'X)^{-1}` alone, whatever the error variance. The joint
    :math:`1 - \alpha` confidence region of all :math:`p` coefficients is the set of values whose
    residual sum of squares is at most :math:`S_R (1 + p F / (n - p))`, with :math:`F` the upper
    :math:`\alpha` point on :math:`p` and :math:`n - p` degrees of freedom (Box, Hunter and Hunter,
    eq. 14.45); with a prior sigma it is :math:`S_R + \sigma^2 \chi^2`, on :math:`p` degrees of
    freedom, and with an error variance :math:`s^2` estimated on :math:`\nu` degrees of freedom elsewhere,
    :math:`S_R + p s^2 F`, with :math:`F` on :math:`p` and :math:`\nu`. The residual's own case is the last
    with :math:`s^2 = S_R / (n - p)`. ``rename`` turns a model column's name into the name the coefficient table shows.
    """
    unscaled = np.asarray(ols_result.normalized_cov_params, dtype=float)
    spread = np.sqrt(np.diag(unscaled))
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = unscaled / np.outer(spread, spread)
    correlation[np.diag_indices_from(correlation)] = np.where(spread > 0, 1.0, np.nan)
    names = [rename(str(name)) for name in ols_result.model.exog_names]
    p, df, ssr = int(ols_result.model.rank), int(ols_result.df_resid), float(ols_result.ssr)
    prior = getattr(ols_result, "prior_sigma", None)
    if prior is not None:
        bound = ssr + prior**2 * float(stats.chi2.ppf(1 - alpha, p))
    elif df > 0:
        bound = ssr + p * float(ols_result.scale) * float(stats.f.ppf(1 - alpha, p, df))
    else:  # no error to scale the region by
        bound = float("nan")
    return {
        "estimate_correlations": {
            a: {b: float(correlation[i, j]) for j, b in enumerate(names)} for i, a in enumerate(names)
        },
        "joint_confidence_region": {
            "sum_of_squares": bound,
            "residual_sum_of_squares": ssr,
            "confidence_level": 1 - alpha,
        },
    }


def _significance_columns(ols_result: RegressionResultsWrapper) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Return each term's columns with the factors of labels sum-coded, and the chain each leader's name stands for.

    Terms of numeric factors alone that are exact aliases are one entry, the chain's leader; a term
    aliased with the intercept has none. An alias that involves labels stays: it is seen in the rank.
    """
    info = _design_info(ols_result)
    columns = {name: found for name, (_, found) in _term_columns(ols_result).items()}
    summed = sum_coded_matrix(info, ols_result.model.data.frame)
    if summed is not None:
        root = np.sqrt(np.asarray(ols_result.model.weights, dtype=float))[:, None]  # ones for ordinary least squares
        slices = summed.design_info.term_slices.values()
        columns = {name: root * np.asarray(summed)[:, place] for name, place in zip(columns, slices, strict=True)}
    labelled = {factor for factor, how in info.factor_infos.items() if how.type == "categorical"}
    numeric = [t.name() for t in info.terms if not labelled & set(t.factors) and columns[t.name()].shape[1] == 1]
    chains = alias_chains_of(np.hstack([columns[name] for name in numeric]), numeric) if numeric else []
    for chain in chains:
        for name, _ in chain[1:]:
            del columns[name]
    return columns, {chain[0][0]: _chain_label(chain) for chain in chains if chain[0][0] != "Intercept"}


def _estimable_parts(
    columns: dict[str, np.ndarray], order: dict[str, int]
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], dict[str, int]]:
    """Return the part of each term the runs can estimate, and the aliases of the terms that have some.

    The terms are taken by the number of their factors, in the model's order. One that lies in the
    terms before it is left out, and one that lies in them in part keeps the rest of its columns' space.
    What is kept has full rank and spans what all the terms do, so a term that the runs can tell from
    all the others stays whole. The split is of the space the columns span, not of the columns, so it
    does not depend on how the labels sort.

    Returns
    -------
    tuple[dict[str, numpy.ndarray], dict[str, list[str]], dict[str, int]]
        The basis of each term's part, of no columns for a term left out; for each term kept, the
        later terms whose effect is partly or wholly in it; and the rank of each term alone.
    """
    parts: dict[str, np.ndarray] = {}
    aliases: dict[str, list[str]] = {}
    ranks: dict[str, int] = {}
    before = np.empty((len(next(iter(columns.values()))), 0))  # an orthonormal basis of the terms kept so far
    for name in sorted(columns, key=order.__getitem__):
        basis = _orthonormal(columns[name])
        ranks[name] = basis.shape[1]
        left = basis - before @ (before.T @ basis)
        _, sines, directions = np.linalg.svd(left, full_matrices=False)  # sines of the angles to the terms before
        inside = is_negligible(sines, 1.0)
        if inside.any():
            shared = basis @ directions[inside].T
            weights = np.linalg.lstsq(np.hstack(list(parts.values())), shared, rcond=None)[0]
            at = 0
            for earlier, part in parts.items():
                if not is_negligible(weights[at : at + part.shape[1]], 1.0).all():
                    aliases.setdefault(earlier, []).append(name)
                at += part.shape[1]
        parts[name] = basis @ directions[~inside].T if inside.any() else basis
        before = np.hstack([before, _orthonormal(left @ directions[~inside].T)])
    return parts, aliases, ranks


def _term_p_values(ols_result: RegressionResultsWrapper) -> tuple[dict[str, float], dict[str, list[str]], list[str]]:
    """Return each term's p-value under its name or its chain's, the aliases of each, and the terms tested in part.

    The test is the marginal (Type III) one: the drop in the residual sum of squares when the term
    joins all the others, with the factors of labels in sum-to-zero contrasts, against the fit's
    error. On one degree of freedom it is the coefficient's t-test. Under the treatment contrasts
    patsy gives a factor by default, a coefficient beside its interaction is the effect at the
    factor's first label alone.

    Where the runs cannot tell some terms apart, the tests are made in the one model of full rank that
    :func:`_estimable_parts` gives. A term that keeps nothing there has the p-value NaN, and so has
    every term of a fit without an error; the effect of its columns is in the terms it is an alias of.
    """
    columns, chains = _significance_columns(ols_result)
    order = {term.name(): len(term.factors) for term in _design_info(ols_result).terms}
    parts, aliases, ranks = _estimable_parts(columns, order)
    shown = {name: chains.get(name, name) for name in parts if name != "Intercept"}
    y = np.asarray(ols_result.model.wendog, dtype=float)
    rss = _least_squares(np.hstack(list(parts.values())), y)[0]
    known = getattr(ols_result, "prior_sigma", None) is not None
    p_values: dict[str, float] = {}
    for name in columns:
        if name not in shown:
            continue
        df = parts[name].shape[1]
        p_value = np.nan
        if df > 0 and has_error_variance(ols_result):
            rss_without = _least_squares(np.hstack([part for other, part in parts.items() if other != name]), y)[0]
            with np.errstate(divide="ignore", invalid="ignore"):  # a fit of every run has no error to divide by
                ratio = max(rss_without - rss, 0.0) / np.float64(ols_result.scale)
            p_value = stats.chi2.sf(ratio, df) if known else stats.f.sf(ratio / df, df, ols_result.df_resid)
        p_values[shown[name]] = float(p_value)
    named = {shown[name]: [shown[other] for other in found] for name, found in aliases.items() if name in shown}
    in_part = [
        f"{shown[name]} ({parts[name].shape[1]} of {ranks[name]})"
        for name in shown
        if 0 < parts[name].shape[1] < ranks[name]
    ]
    return p_values, named, in_part


def _alias_note(aliases: dict[str, list[str]], in_part: list[str]) -> str:
    """Say which terms a verdict cannot be told from, and which terms are tested on part of their columns."""
    listed = "; ".join(f"{name} from {', '.join(others)}" for name, others in aliases.items())
    note = (
        f"These runs cannot tell some terms apart: {listed}. The verdict on the first of each is on it with the "
        "others taken as absent, so a significant one can be the effect of its aliases."
    )
    if in_part:
        note += f" Tested on the degrees of freedom the other terms leave it: {', '.join(in_part)}."
    return note


def _run_significance(
    ols_result: RegressionResultsWrapper, alpha: float = 0.05, blocks: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Split the terms into significant and not significant, and list those that cannot be tested.

    Each term of the model has one verdict, under the name its ANOVA row has: a factor of several
    labels is one term, and so is a chain of aliased numeric terms (see :func:`_term_p_values`). A term
    whose p-value is not a number (no residual degrees of freedom, or a term the design cannot
    estimate) is listed under ``not_estimable_terms`` rather than left out of both lists, and
    ``significance_note`` names the aliases of each verdict that has some. The ``blocks`` contrasts are
    not listed.
    """
    p_values, aliases, in_part = _term_p_values(ols_result)
    named = [(n, p) for n, p in p_values.items() if not is_block_term(n, blocks)]
    aliases = {name: found for name, found in aliases.items() if not is_block_term(name, blocks)}
    result: dict[str, Any] = {
        "significant_terms": [n for n, p in named if p < alpha],
        "not_significant_terms": [n for n, p in named if p >= alpha],
        "not_estimable_terms": [n for n, p in named if not np.isfinite(p)],
        "significance_level": alpha,
    }
    if not has_error_variance(ols_result):
        result["significance_note"] = _SATURATED_NOTE
    elif aliases:
        result["significance_note"] = _alias_note(aliases, in_part)
    return result


def _run_confidence_intervals(ols_result: RegressionResultsWrapper, alpha: float = 0.05) -> dict[str, Any]:
    """Confidence intervals for coefficients."""
    ci = ols_result.conf_int(alpha=alpha)
    records = [
        {
            "term": str(name),
            "ci_low": float(ci.loc[name, 0]),
            "ci_high": float(ci.loc[name, 1]),
        }
        for name in ci.index
    ]
    return {"confidence_intervals": records, "confidence_level": 1.0 - alpha}
