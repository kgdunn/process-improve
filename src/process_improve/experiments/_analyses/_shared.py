# (c) Kevin Dunn, 2010-2026. MIT License.
"""Always-on model-summary helpers used by :func:`analyze_experiment` (ENG-02)."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from numpy.typing import ArrayLike
from patsy import ModelDesc, Term
from scipy import stats
from statsmodels.regression.linear_model import OLS, OLSResults, RegressionResultsWrapper

from process_improve._linalg import is_negligible, relative_tolerance
from process_improve.experiments.designs_utils import BLOCK_COL


def least_squares(
    formula: str, data: pd.DataFrame, weights: pd.Series | None = None, **kwargs: object
) -> RegressionResultsWrapper:
    """Fit ``formula`` by ordinary least squares, or by weighted least squares when ``weights`` are given.

    The weights are matched to the runs by their labels in ``data``: a run without one is left out, as a
    refit leaves out the runs the fit it repeats left out.
    """
    if weights is None:
        return smf.ols(formula, data=data, **kwargs).fit()
    return smf.wls(formula, data=data, weights=weights.reindex(data.index).to_numpy(dtype=float), **kwargs).fit()


def fit_weights(ols_result: RegressionResultsWrapper) -> pd.Series | None:
    """Return the weights of a weighted least-squares fit by the runs' labels, to refit it alike; None for OLS."""
    model = ols_result.model
    return None if isinstance(model, OLS) else pd.Series(model.weights, index=model.data.row_labels, dtype=float)


def _run_weights(ols_result: RegressionResultsWrapper) -> np.ndarray:
    """Return each run's weight: 1 for ordinary least squares, whose model holds ones."""
    return np.asarray(ols_result.model.weights, dtype=float)


#: A leverage this close to 1 is 1 but for rounding. A leverage that is only near 1 (0.999) is kept:
#: the t distribution holds for it exactly.
_LEVERAGE_OF_ONE = 1e-10


def _press(ols_result: RegressionResultsWrapper) -> float:
    """Return the prediction sum of squares: each run's residual when the fit leaves it out, squared and summed.

    A weighted fit's residuals are weighted, each by the square root of its run's weight, which is
    ordinary least squares on the whitened runs (statsmodels gives the influence of that fit only).
    Not a number when a run has a leverage of 1: the fit without it cannot predict it.
    """
    fit = ols_result
    if fit_weights(ols_result) is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the rank warning was already given for the fit
            fit = sm.OLS(ols_result.model.wendog, ols_result.model.wexog).fit()
    influence = fit.get_influence()
    # Such a run's left-out residual is 0 over 0, which rounding can turn into any number.
    if (1 - influence.hat_matrix_diag < _LEVERAGE_OF_ONE).any():
        return float("nan")
    return float(np.sum(influence.resid_press**2))


def _weighted_mean(ols_result: RegressionResultsWrapper) -> float:
    """Return the response's mean, each run counted by its weight."""
    return float(np.average(np.asarray(ols_result.model.endog, dtype=float), weights=_run_weights(ols_result)))


def _press_and_deviation(ols_result: RegressionResultsWrapper) -> dict[str, float | None]:
    """Return PRESS, the predicted R² from it and the residual standard deviation (#1679).

    The predicted R² is over the total sum of squares about the mean; weighted, if the fit is.
    """
    press = _press(ols_result)
    y = np.asarray(ols_result.model.endog, dtype=float)
    ss_total = float(np.sum(_run_weights(ols_result) * (y - _weighted_mean(ols_result)) ** 2))
    return {
        "r_squared_pred": 1.0 - press / ss_total if ss_total != 0 else 0.0,
        "std_dev_residual": float(np.sqrt(ols_result.mse_resid)) if ols_result.df_resid > 0 else None,
        "press": press if np.isfinite(press) else None,
    }


def with_percent_of_total(rows: list[dict[str, Any]], ols_result: RegressionResultsWrapper) -> list[dict[str, Any]]:
    """Add to each ANOVA row its sum of squares as a percent of the total, as reports print it (#1679).

    The total is on the basis of ``r_squared``: about the mean, or about zero for a model whose terms do
    not span a constant. Sequential (type I) rows and the residual add to 100; adjusted rows need not.
    """
    total = float(ols_result.ess) + float(ols_result.ssr)

    def percent(sum_sq: float | None) -> float | None:
        return 100.0 * sum_sq / total if total > 0 and sum_sq is not None and np.isfinite(sum_sq) else None

    return [{**row, "percent_of_total": percent(row["sum_sq"])} for row in rows]


def _sums_of_squares(ols_result: RegressionResultsWrapper) -> dict[str, float | None]:
    """Return the fit's sums of squares, corrected and crude, and the coefficient of variation (#789 B1).

    Sources print the totals in two conventions: about the mean, and the crude sum of the
    squared responses, which adds the correction for the mean, n times the mean squared.
    ``ss_model`` is on the basis ``r_squared`` and the overall F test use: about the mean,
    or about zero for a model whose terms do not span a constant. ``ss_model_uncorrected``
    is the sum of the squared fitted values, the model's sum about zero in either case. In a
    weighted fit each run's square is counted by its weight, about the weighted mean.
    """
    y = np.asarray(ols_result.model.endog, dtype=float)
    fitted = np.asarray(ols_result.fittedvalues, dtype=float)
    weights = _run_weights(ols_result)
    mean = _weighted_mean(ols_result)
    ss_mean = float(weights.sum()) * mean**2
    ss_total = float(np.sum(weights * (y - mean) ** 2))
    deviation = float(np.sqrt(ols_result.mse_resid)) if ols_result.df_resid > 0 else float("nan")
    return {
        "ss_total": ss_total,
        "ss_mean": ss_mean,
        "ss_total_uncorrected": float((weights * y) @ y),
        "ss_model": float(ols_result.ess),
        "ss_model_uncorrected": float((weights * fitted) @ fitted),
        "ss_residual": float(ols_result.ssr),
        "coefficient_of_variation": 100.0 * deviation / mean if mean != 0 and np.isfinite(deviation) else None,
    }


def _without_blocks(ols_result: RegressionResultsWrapper, blocks: tuple[str, ...]) -> dict[str, float | None]:
    """Return R², adjusted R² and prediction R² over the total less the blocks' sum of squares (#789 B1).

    Commercial software reports these for a blocked design: the blocks are fitted first, and
    their sum of squares is taken out of the total, so R² measures what the model explains
    of the variation within blocks. Empty when no block contrast is in the model.
    """
    names = [str(name) for name in ols_result.model.exog_names]
    columns = [names.index(name) for name in blocks if name in names]
    if not columns:
        return {}
    y = np.asarray(ols_result.model.endog, dtype=float)
    exog = np.asarray(ols_result.model.exog, dtype=float)
    weights = _run_weights(ols_result)
    root = np.sqrt(weights)  # each run's row scaled by the root of its weight: weighted least squares
    blocks_only = np.column_stack([np.ones(len(y)), exog[:, columns]])
    coefficients, _, rank, _ = np.linalg.lstsq(root[:, None] * blocks_only, root * y, rcond=None)
    # the total less the blocks' sum of squares
    within = float(np.sum(weights * (y - blocks_only @ coefficients) ** 2))
    df_within, df_resid = len(y) - int(rank), float(ols_result.df_resid)
    rss = float(ols_result.ssr)
    defined = within > 0 and df_resid > 0  # else the blocks explain every difference, or nothing is left to test
    return {
        "ss_blocks": float(np.sum(weights * (y - _weighted_mean(ols_result)) ** 2)) - within,
        "r_squared_without_blocks": 1.0 - rss / within if defined else None,
        "r_squared_adj_without_blocks": 1.0 - (rss / df_resid) / (within / df_within) if defined else None,
        "r_squared_pred_without_blocks": 1.0 - _press(ols_result) / within if defined else None,
    }


def _no_intercept_note(ols_result: RegressionResultsWrapper) -> str | None:
    """Say, for a model with no intercept term, that its ANOVA rows do not add up to a model sum of squares."""
    if "Intercept" in ols_result.model.exog_names:
        return None
    return (
        "The model has no intercept term, so its rows do not add up to a model sum of squares: each is adjusted for "
        "the other terms, and a row's percent_of_total can be above 100. model_summary gives the model's sum of "
        "squares about zero, ss_model_uncorrected, beside ss_total_uncorrected, and on the basis of r_squared, "
        "ss_model."
    )


def average_fitted_variance(ols_result: RegressionResultsWrapper, variance: float | None = None) -> float:
    """Return the average variance of the fitted values over the runs, p variance/n (#797 R1).

    The leverages of the runs sum to p, the number of terms the model estimates (the rank of
    its matrix), so the average is p variance/n whatever the design (Box and Wetz).
    ``variance`` is the error variance: the residual mean square unless one is given. In a
    weighted fit it is the variance of a run of weight 1, and each fitted value's variance is
    x'(X'WX)^-1 x times it, averaged here over the runs.
    """
    error = float(ols_result.mse_resid) if variance is None else variance
    if fit_weights(ols_result) is None:
        return int(ols_result.model.rank) * error / int(ols_result.nobs)
    exog = np.asarray(ols_result.model.exog, dtype=float)
    unscaled = np.asarray(ols_result.normalized_cov_params, dtype=float)
    return float(np.einsum("ij,jk,ik->", exog, unscaled, exog)) * error / int(ols_result.nobs)


def _compute_adequate_precision(ols_result: RegressionResultsWrapper, variance: float | None = None) -> float:
    """Return adequate precision: the range of the fitted values over their average standard error.

    The average standard error is the square root of :func:`average_fitted_variance`, with
    the same ``variance``. Infinite when the fit leaves no error at all.
    """
    noise = np.sqrt(average_fitted_variance(ols_result, variance))
    if noise == 0:
        return float("inf")
    return float(np.ptp(np.asarray(ols_result.fittedvalues, dtype=float)) / noise)


#: Adequate precision below this is noted as too low to read the fitted surface (#797 R1). Box and Wetz's
#: check asks that the fitted values change over the region by several times their average standard error
#: before the surface is read. The threshold of 4 is the one commercial software uses for the same ratio.
ADEQUATE_PRECISION = 4.0


def precision_note(adequate_precision: float) -> str | None:
    """Say when the fitted values change over the runs by less than :data:`ADEQUATE_PRECISION` standard errors.

    None when the ratio reaches the threshold, or is not a number: with no residual and no prior
    sigma there is no standard error to compare the change with.
    """
    if not adequate_precision < ADEQUATE_PRECISION:
        return None
    return (
        f"Adequate precision is {adequate_precision:.3g}: the fitted values change over the runs by less than "
        f"{ADEQUATE_PRECISION:g} times their average standard error, so the fitted surface is not estimated "
        "precisely enough to read its contours or its optimum (Box and Wetz's check, at the "
        f"threshold of {ADEQUATE_PRECISION:g} that commercial software uses)."
    )


def with_error(
    ols_result: RegressionResultsWrapper, sigma: float | None, error: tuple[float, int] | None = None
) -> RegressionResultsWrapper:
    """Return ``ols_result`` with its standard errors from an error other than its residual (#789 B6, B11).

    The coefficients do not change. Their covariance becomes the error variance times (X'X)⁻¹. With a
    prior ``sigma`` the tests and intervals read the normal distribution, since sigma is not estimated
    from these runs. With an ``error`` of ``(variance, df)``, estimated from other runs or another fit,
    they read the t distribution on its ``df``. A saturated fit, which has no residual, gets standard
    errors either way. ``ols_result`` itself is returned when both are None, unless the model fits every
    run exactly (:func:`residual_is_rounding`): its error variance is then not a number, as a saturated fit's is.
    """
    params, unscaled = np.asarray(ols_result.params), np.asarray(ols_result.normalized_cov_params)
    if sigma is not None:
        other = OLSResults(ols_result.model, params, unscaled, use_t=False)
        other.scale = float(sigma) ** 2  # set after construction, which clears the cache the scale is kept in
        other.prior_sigma = float(sigma)
    elif error is not None:
        other = OLSResults(ols_result.model, params, unscaled, use_t=True)
        # The t tests, intervals and predictions read the scale and df_resid; the residual's own sums do not.
        other.scale, other.df_resid = float(error[0]), int(error[1])
    elif residual_is_rounding(ols_result):
        other = OLSResults(ols_result.model, params, unscaled, use_t=True)
        other.scale = float("nan")
    else:
        return ols_result
    return RegressionResultsWrapper(other)


def has_error_variance(ols_result: RegressionResultsWrapper) -> bool:
    """Return whether the fit has an error variance to test its terms against: a prior sigma, or degrees of freedom.

    A fit of every run exactly has the second and no error all the same: see :func:`with_error`.
    """
    known = getattr(ols_result, "prior_sigma", None) is not None
    return known or (int(ols_result.df_resid) > 0 and bool(np.isfinite(ols_result.scale)))


def fits_exactly(residuals: ArrayLike, response: ArrayLike) -> bool:
    """Return whether the residuals are rounding error, so that the fit has no error to judge anything by.

    They are when each is negligible beside the spread of the response, or beside the response itself where it
    does not vary, or is no larger than the last digits of the response's largest value.
    """
    y = np.asarray(response, dtype=float)
    spread = y - y.mean() if np.ptp(y) > 0 else y
    last_digits = 100 * np.finfo(float).eps
    return bool(is_negligible(residuals, spread).all() or is_negligible(residuals, y, rtol=last_digits).all())


def residual_is_rounding(ols_result: RegressionResultsWrapper) -> bool:
    """Return whether the model fits every run exactly with degrees of freedom to spare: it then shows no error.

    Results worked out from a formula, and results that are all the same, are like this. The residual mean square
    is the square of a rounding error, and a standard error, test or criterion made from it is no estimate.
    """
    return int(ols_result.df_resid) > 0 and fits_exactly(ols_result.resid, ols_result.model.endog)


#: What a result says beside the tests it does not give, when :func:`residual_is_rounding`.
EXACT_FIT_NOTE = (
    "The model fits every run exactly, so the runs show no error, and no standard error, interval or test can be made "
    "from it: they are None or not a number. Results worked out from a formula are like this, and so are results that "
    "are all the same."
)


def critical_value(ols_result: RegressionResultsWrapper, alpha: float) -> float:
    """Return the two-sided critical value at ``alpha`` that the fit's tests and intervals read.

    It is the normal's when the error is a prior sigma, which is not estimated, and otherwise the t's on the
    error's degrees of freedom. Not a number when the fit has no error variance (:func:`has_error_variance`).
    """
    if not has_error_variance(ols_result):
        return float("nan")
    known = getattr(ols_result, "prior_sigma", None) is not None
    return float(stats.norm.isf(alpha / 2) if known else stats.t.isf(alpha / 2, ols_result.df_resid))


def is_block_term(label: str, block_names: tuple[str, ...] | list[str]) -> bool:
    """Whether a term, or an alias chain led by one, is a block contrast, or one of its interactions (``Block1:A``)."""
    return any(part in block_names for part in label.split(" ", 1)[0].split(":"))


def _block_factor(term: Term) -> bool:
    """Whether a patsy term has the block column itself among its factors: ``Block``, not ``Block1`` or ``C(Block)``."""
    return any(factor.name() == BLOCK_COL for factor in term.factors)


def has_bare_block(rhs: str) -> bool:
    """Whether a formula's right-hand side names the block column in a term, outside ``C()`` and ``I()``."""
    return any(_block_factor(term) for term in ModelDesc.from_formula(rhs).rhs_termlist)


def with_block_contrasts(rhs: str, contrasts: Sequence[str]) -> str:
    """Write each term that names ``Block`` with its contrast columns instead, ``(Block1 + Block2):A`` (#1236).

    The blocks are levels wherever they stand: ``Block:A`` is then a difference in A's effect for each block but
    one, and ``Block*A`` is ``Block + A + Block:A``, as patsy expands a product of factors. Left as the number of
    the block, ``Block*A`` fitted a straight line across the blocks. The formula is expanded first, so a term holds
    ``Block`` once and its contrasts never multiply each other. ``C(Block)`` is levels already, and is left as is.
    """
    terms = ModelDesc.from_formula(rhs).rhs_termlist
    if not contrasts or not any(_block_factor(term) for term in terms):
        return rhs
    levels = f"({' + '.join(contrasts)})"
    written = [
        ":".join(levels if factor.name() == BLOCK_COL else factor.name() for factor in term.factors)
        for term in terms
        if term.factors
    ]
    intercept = any(not term.factors for term in terms)
    return " + ".join([*([] if intercept else ["0"]), *written])


def as_settings(frame: pd.DataFrame, runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the settings of ``frame`` with those that differ by rounding made equal, column by column.

    A setting can come back from coding and decoding with its last digits changed, and rows are told to be
    replicates by equal settings. Two numbers are one setting when they are apart by no more than rounding beside
    the range of their column, or by the last digits of its largest value. A fixed number of decimals was a
    different rule in each unit: a pressure of 1e-9 to 5e-9 bar was one setting. ``runs`` gives the range where the
    rows of ``frame`` are few, such as three new runs at one setting. A missing setting stays missing.
    """
    out = frame.copy()
    for name in frame.columns:
        if not pd.api.types.is_float_dtype(frame[name]):
            continue
        values = frame[name].to_numpy(dtype=float)
        every = values
        if runs is not None and name in runs and pd.api.types.is_numeric_dtype(runs[name]):
            every = np.concatenate([values, runs[name].to_numpy(dtype=float)])
        found = np.unique(every[np.isfinite(every)])
        if not found.size:
            continue
        apart = max(relative_tolerance(np.ptp(found)), 8 * np.finfo(float).eps * float(np.abs(found).max()))
        first = found[np.concatenate([[True], np.diff(found) > apart])]  # the least value of each setting
        known = np.isfinite(values)
        out[name] = np.where(
            known, first[np.searchsorted(first, np.where(known, values, 0.0), side="right") - 1], values
        )
    return out
