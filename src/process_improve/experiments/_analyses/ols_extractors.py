# (c) Kevin Dunn. MIT License.
"""Thin extractors over a fitted OLS result: ANOVA, effects, coefficients,
significance, and confidence intervals (ENG-02).

The ANOVA and the significance of numeric factors take a fit with one column per alias chain
(:func:`~.aliasing.chain_reduced_fit`) and a ``labels`` map that renames each chain's
leader to the chain, so exactly aliased terms are tested once, as in the effects.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import DesignInfo, EvalFactor, ModelDesc
from scipy import stats
from statsmodels.regression.linear_model import RegressionResultsWrapper

from process_improve.experiments.designs_utils import BLOCK_COL

from ._shared import EXACT_FIT_NOTE, critical_value, has_error_variance, is_block_term, with_percent_of_total
from .aliasing import ALIASED_SINE, _chain_label, estimable_effects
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


def _has_part_of_a_term(ols_result: RegressionResultsWrapper) -> bool:
    """Whether the fit has some columns of a term and not the others, which were dropped as aliases.

    So it is with the interaction of a factor of labels when a combination has no runs. statsmodels' tables
    find a term's columns by their place in the formula's full matrix, and then read past the end of this one.
    """
    info, held = _design_info(ols_result), set(ols_result.model.exog_names)
    kept = [[name in held for name in info.column_names[info.slice(term)]] for term in info.terms]
    return any(any(columns) and not all(columns) for columns in kept)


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
    terms, info = _term_columns(ols_result), _design_info(ols_result)
    widths = {term.name(): len(info.column_names[info.slice(term)]) for term in info.terms}  # with those dropped
    rows, notes = {}, []
    for name, (factors, columns) in terms.items():
        if not factors or is_block_term(name, blocks):
            continue
        kept = [other for other_factors, other in terms.values() if not factors <= other_factors]
        reduced = np.hstack(kept) if kept else columns[:, :0]
        rss_reduced, rank_reduced = _least_squares(reduced, y)
        rss_added, rank_added = _least_squares(np.hstack([reduced, columns]), y)
        df, width = rank_added - rank_reduced, widths[name]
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

    When the model matrix lacks full rank, as with a factor nested in another, or the fit has part
    of a term only, as when a combination of a factor of labels has no runs, the Type II
    rows are worked out on the rank each term adds (:func:`_type_ii_by_rank`), and
    ``anova_note`` names each term that cannot be tested on all its columns.
    """
    if ols_result.df_resid <= 0:
        return {"anova_table": [], "anova_note": _SATURATED_NOTE}
    labels = labels or {}
    notes: list[str] = []
    exog = np.asarray(ols_result.model.exog, dtype=float)
    if anova_type == 2 and (np.linalg.matrix_rank(exog) < exog.shape[1] or _has_part_of_a_term(ols_result)):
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
    individual_critical = critical_value(ols_result, alpha)
    bonferroni_critical = critical_value(ols_result, alpha / max(n_effects, 1))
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
    elif has_error_variance(ols_result):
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


def has_labels(ols_result: RegressionResultsWrapper) -> bool:
    """Whether the model has a factor of labels: a categorical column, or a numeric one taken as levels, ``C(T)``."""
    return any(how.type == "categorical" for how in _design_info(ols_result).factor_infos.values())


def _sum_coded_columns(ols_result: RegressionResultsWrapper) -> dict[str, np.ndarray]:
    """Return each term's columns, its factors of labels in sum-to-zero contrasts, a 2-label factor -1 then +1.

    The sign is the one the effects have, so an alias chain has the same name in both.
    """
    info = _design_info(ols_result)
    summed = sum_coded_matrix(info, ols_result.model.data.frame)
    if summed is None:
        columns = {name: found for name, (_, found) in _term_columns(ols_result).items()}
    else:
        root = np.sqrt(np.asarray(ols_result.model.weights, dtype=float))[:, None]  # ones for ordinary least squares
        places = summed.design_info.term_slices.values()
        columns = {t.name(): root * np.asarray(summed)[:, place] for t, place in zip(info.terms, places, strict=True)}
    # patsy's Sum gives the first label +1; a factor that brings its own contrast (a subclass) gives it -1 already.
    pairs = {f for f, how in info.factor_infos.items() if type(f) is EvalFactor and len(how.categories or ()) == 2}
    return {t.name(): (-1.0) ** sum(f in pairs for f in t.factors) * columns[t.name()] for t in info.terms}


def _outside(basis: np.ndarray, others: list[np.ndarray]) -> np.ndarray:
    """Return an orthonormal basis of what ``basis``, itself orthonormal, holds beyond the span of ``others``.

    A direction at less than ``ALIASED_SINE`` to that span is in it, as two columns that close are aliased for
    :func:`~.aliasing.alias_chains_of`: the lists, the effects and the ANOVA then name the same chains.
    """
    if not others or basis.shape[1] == 0:
        return basis
    span = _orthonormal(np.hstack(others))
    left = basis - span @ (span.T @ basis)
    left -= span @ (span.T @ left)  # once more, for the digits the first subtraction lost
    directions, sines, _ = np.linalg.svd(left, full_matrices=False)  # sines of the angles to that span
    return directions[:, sines > ALIASED_SINE]


def _alias_groups(columns: dict[str, np.ndarray], bases: dict[str, np.ndarray], order: list[str]) -> list[list[str]]:
    """Return the terms grouped by the space they span, each group led by its term of fewest factors.

    ``order`` is the terms as the formula has them, which breaks a tie between two leaders.
    """
    groups: list[list[str]] = []
    for name in sorted(columns, key=lambda term: (term != "Intercept", term.count(":"), order.index(term))):
        rank = bases[name].shape[1]
        for group in groups:
            same_rank = rank > 0 and bases[group[0]].shape[1] == rank
            if same_rank and _outside(bases[name], [bases[group[0]]]).shape[1] == 0:
                group.append(name)
                break
        else:
            groups.append([name])
    return groups


def marginal_tests(
    ols_result: RegressionResultsWrapper, blocks: tuple[str, ...] = (), untested: Collection[str] = ()
) -> tuple[dict[str, float], dict[str, dict[str, int]]]:
    """Return the p-value of each term of a model with a factor of labels, and the terms tested in part.

    A term has one verdict, under the name of its ANOVA row, whatever its number of labels. It is
    tested on what its columns hold that no other term of the model can reproduce, the blocks and the
    intercept among them: the extra sum of squares of the term given all the others (Type III), with the
    factors of labels in sum-to-zero contrasts, against the fit's error. The test depends on the spaces
    the terms span alone, and so not on the order of the terms, nor on that of the labels. Under the
    treatment contrasts patsy gives a factor by default, a coefficient beside its interaction is the
    effect at the factor's first label alone (#1969).

    Terms that span one space are one entry, the alias chain (``A:B + C:D``), tested given the terms
    outside it. A term that the others reproduce wholly, but no single chain does, or that is aliased with
    the blocks or the intercept, has the p-value NaN, and so has every term of a fit without an error.
    One that they reproduce in part is tested on the rest, and is in the second dict with its degrees of
    freedom: ``df_tested`` of the ``df_term`` it has alone. The terms named ``untested``, as a mixture's
    linear blending terms, which make up its constant, are among the others but have no entry.
    """
    columns = _sum_coded_columns(ols_result)
    bases = {name: _orthonormal(found) for name, found in columns.items()}
    order = [term.name() for term in ModelDesc.from_formula(str(ols_result.model.formula)).rhs_termlist]
    y = np.asarray(ols_result.model.wendog, dtype=float)
    known = getattr(ols_result, "prior_sigma", None) is not None
    p_values: dict[str, float] = {}
    partial: dict[str, dict[str, int]] = {}
    leaders: dict[str, str] = {}
    for group in _alias_groups(columns, bases, order):
        fixed = [name for name in group if name in {"Intercept", *untested} or is_block_term(name, blocks)]
        if fixed:  # the effect of the others is that of the blocks, or of the mean
            for name in set(group) - set(fixed):
                leaders[name], p_values[name] = name, np.nan
            continue
        lead = columns[group[0]]
        signs = [float(np.sum(lead * columns[name])) if lead.shape[1] == 1 else 1.0 for name in group]
        entry = _chain_label(list(zip(group, signs, strict=True)))
        leaders[entry] = group[0]
        own = _outside(bases[group[0]], [basis for name, basis in bases.items() if name not in group])
        df = own.shape[1]
        if df == 0 or not has_error_variance(ols_result):
            p_values[entry] = np.nan
            continue
        with np.errstate(divide="ignore", invalid="ignore"):  # a fit of every run has no error to divide by
            ratio = float(np.sum((own.T @ y) ** 2)) / np.float64(ols_result.scale)
        p_values[entry] = float(stats.chi2.sf(ratio, df) if known else stats.f.sf(ratio / df, df, ols_result.df_resid))
        if df < bases[group[0]].shape[1]:
            partial[entry] = {"df_tested": df, "df_term": bases[group[0]].shape[1]}
    names = list(columns)  # the order of the ANOVA's rows
    entries = sorted(leaders, key=lambda entry: names.index(leaders[entry]))
    return {entry: p_values[entry] for entry in entries}, partial


def _run_significance_of_labels(
    ols_result: RegressionResultsWrapper, alpha: float = 0.05, blocks: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Split the terms of a model with a factor of labels by their p-values (:func:`marginal_tests`).

    ``partially_tested_terms`` is there only when it has a term, and ``significance_note`` says when the
    runs cannot separate every term.
    """
    p_values, partial = marginal_tests(ols_result, blocks)
    result = _significance_lists(list(p_values.items()), alpha, ols_result)
    if partial:
        result["partially_tested_terms"] = partial
    if has_error_variance(ols_result) and (partial or result["not_estimable_terms"]):
        result["significance_note"] = inseparable_note(ols_result, result, "main_effects", blocks)
    return result


def inseparable_note(
    ols_result: RegressionResultsWrapper, result: dict[str, Any], smaller: str, blocks: tuple[str, ...] = ()
) -> str:
    """Say which of the lists of ``result`` hold terms the runs cannot separate, and which model would.

    The model ``smaller``, of the factors alone, is named only when it tests a factor that this one cannot.
    """
    lists = []
    if result["not_estimable_terms"]:
        lists.append("the terms in not_estimable_terms have no test of their own")
    if "partially_tested_terms" in result:
        lists.append("the terms in partially_tested_terms are tested on part of their degrees of freedom")
    note = f"These runs cannot separate every term of this model: {', and '.join(lists)}."
    if not result["not_estimable_terms"]:
        return note
    factors = {
        name: _orthonormal(found)
        for name, found in _sum_coded_columns(ols_result).items()
        if is_block_term(name, blocks) or (":" not in name and not name.startswith("I("))
    }
    helps = any(
        _outside(factors[name], [found for other, found in factors.items() if other != name]).shape[1] > 0
        for name in factors.keys() & set(result["not_estimable_terms"])
    )
    example = f", for example model='{smaller}'" if helps else ""
    return f"{note} To test those that have none, fit a model without the terms they are confounded with{example}."


def _significance_lists(
    named: list[tuple[str, float]], alpha: float, ols_result: RegressionResultsWrapper
) -> dict[str, Any]:
    """Return the terms by their p-values: below ``alpha``, not below it, and not a number."""
    result: dict[str, Any] = {
        "significant_terms": [n for n, p in named if p < alpha],
        "not_significant_terms": [n for n, p in named if p >= alpha],
        "not_estimable_terms": [n for n, p in named if not np.isfinite(p)],
        "significance_level": alpha,
    }
    if not has_error_variance(ols_result):
        result["significance_note"] = _SATURATED_NOTE if ols_result.df_resid <= 0 else EXACT_FIT_NOTE
    return result


def _run_significance(
    ols_result: RegressionResultsWrapper,
    alpha: float = 0.05,
    labels: dict[str, str] | None = None,
    blocks: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Split the terms of a model of numeric factors into significant and not significant, by their t-tests.

    A term whose p-value is not a number (no residual degrees of freedom, or a term the
    design cannot estimate) is listed under ``not_estimable_terms`` rather than left out
    of both lists. The ``blocks`` contrasts are not listed. A model with a factor of labels goes to
    :func:`_run_significance_of_labels`.
    """
    labels = labels or {}
    pvals = ols_result.pvalues.drop("Intercept", errors="ignore")
    named = [(labels.get(str(n), str(n)), float(p)) for n, p in pvals.items() if not is_block_term(str(n), blocks)]
    return _significance_lists(named, alpha, ols_result)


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
