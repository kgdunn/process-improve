"""(c) Kevin Dunn, 2010-2026. MIT License.

A robust fit of any linear model by iteratively reweighted least squares (Box and Draper, 2007,
Section 3.13 and Appendix 3A; Section 7.5 for a model with blocks).
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from process_improve._warnings import user_stacklevel
from process_improve.experiments._formula import one_line
from process_improve.experiments._lm import lm
from process_improve.experiments.analysis import (
    _add_block_term,
    _factor_columns,
    _is_numeric,
    _resolve_model,
    _response_column,
    build_formula,
    drop_incomplete_runs,
)
from process_improve.experiments.designs_utils import BLOCK_COL, WHOLE_PLOT_COL
from process_improve.experiments.structures import Expt

#: The tuning value each weight function takes by default: the t weight's degrees of freedom, and
#: the Huber and bisquare constants that give 95% efficiency when the errors are normal.
_DEFAULT_TUNING = {"t": 5.0, "huber": 1.345, "bisquare": 4.685}
#: The iterations stop when no weight changes by more than this.
_WEIGHT_TOLERANCE = 1e-10
_MOST_ITERATIONS = 500
#: The scale of the residuals for the Huber and bisquare weights: the median absolute residual
#: over this, which is the standard deviation for normal errors.
_MEDIAN_TO_SD = 0.6745
#: A leverage is taken as at most this, so that a run the model fits by itself has a finite adjusted residual.
_MOST_LEVERAGE = 0.9999
#: A scale this small, relative to the largest response, is rounding: the model fits the runs exactly.
_EXACT_FIT = 1e-12


def robust_fit(
    design_matrix: pd.DataFrame,
    response: str,
    model: str = "interactions",
    weight: str = "t",
    tuning: float | None = None,
) -> dict[str, Any]:
    r"""Fit a linear model by iteratively reweighted least squares, so that an outlying run counts for less.

    Each iteration fits weighted least squares, then gives each run the weight :math:`w(r_u/s)`
    of its residual :math:`r_u` over the scale :math:`s`, until no weight changes. The fit starts
    from ordinary least squares, and the bisquare weight from the Huber fit, because a weight that
    falls to zero can lock on to a poor start.

    * ``"t"``: :math:`w = (f + 1)/(f + r^2/s^2)`, Box and Draper's Eq. (3.13.22), the weight of the
      maximum likelihood fit when the errors follow a t distribution on :math:`f` degrees of
      freedom. :math:`s^2 = \sum w r^2/(n - p)` at each step. A smaller :math:`f` allows more
      outlying runs; :math:`f = \infty` is ordinary least squares.
    * ``"huber"``: :math:`w = \min(1, c/|r/s|)`, with each residual over :math:`\sqrt{1 - h_u}`, as
      a run of high leverage :math:`h_u` pulls the fit to itself, and :math:`s` the median of their
      sizes over 0.6745, leaving out the :math:`p - 1` smallest, which a model of :math:`p` terms
      can hold near zero whatever the noise (DuMouchel and O'Brien, 1989).
    * ``"bisquare"``: :math:`w = (1 - (r/cs)^2)^2` inside :math:`c s`, and 0 beyond, with the
      same residuals and :math:`s`: a run far enough out takes no part in the fit.

    The standard errors are those of weighted least squares at the final weights,
    :math:`(Z'WZ)^{-1} s^2` with :math:`s^2 = \sum w r^2/\nu` (Box and Draper, Section 3.13), where
    :math:`\nu` is the runs of positive weight less the model's terms. They treat the weights as
    known; for the Huber and bisquare weights they can run below the asymptotic standard errors of
    the M-estimate.

    Parameters
    ----------
    design_matrix : pandas.DataFrame
        The runs: one column per factor and the response in ``response``, as
        :func:`~process_improve.experiments.analyze_experiment` takes them. ``RunOrder``, ``Block``
        and ``WholePlot`` are not factors; a ``Block`` column of two or more blocks enters the
        model as ``analyze_experiment`` adds it. A run with a missing value that the model uses is
        left out, with a warning.
    response : str
        The column of ``design_matrix`` that holds the response.
    model : str
        ``"main_effects"``, ``"interactions"`` or ``"quadratic"`` in the factors, a right-hand side
        such as ``"x1 + x2 + I(x1 ** 2)"``, or a whole formula ``"y ~ ..."``. Unlike
        ``analyze_experiment``'s default, ``"interactions"`` is fitted as named: a model whose terms
        the runs cannot all estimate is refused.
    weight : {"t", "huber", "bisquare"}
        The weight function.
    tuning : float or None
        The t weight's degrees of freedom :math:`f`, or the constant :math:`c` of the Huber or
        bisquare weight; positive, and ``math.inf`` gives ordinary least squares. ``None`` takes
        5, 1.345 or 4.685.

    Returns
    -------
    dict
        ``estimates``
            The coefficients, a ``Series`` by term.
        ``standard_errors``
            Their standard errors, a ``Series`` by term.
        ``weights``
            The final weight of each run, a ``Series`` on the index of the runs fitted. With the t
            weight a run fitted closely weighs more than 1, up to :math:`(f + 1)/f`.
        ``residual_sd``
            :math:`s`, from the weighted residuals as above; ``nan`` with no degree of freedom left.
        ``residual_df``
            :math:`\nu`, the degrees of freedom of ``residual_sd``.
        ``iterations``
            The weighted fits after the first, ordinary least squares (or Huber's, for the bisquare
            weight).
        ``converged``
            Whether the weights stopped changing within 500 iterations. If not, a
            ``ConvergenceWarning`` says so and the last fit is returned.

    Raises
    ------
    ValueError
        For an unknown weight, a tuning value that is not positive, a response column that is
        missing or holds a value that is not a finite number, a formula for another response, a
        model with no residual degree of freedom or with terms the runs cannot all estimate, and a
        bisquare fit whose runs of positive weight cannot.

    References
    ----------
    Box, G. E. P. and Draper, N. R. (2007), *Response Surfaces, Mixtures, and Ridge Analyses*,
    2nd edition, Wiley, Section 3.13, Appendix 3A and Section 7.5.

    DuMouchel, W. H. and O'Brien, F. L. (1989), "Integrating a robust option into a multiple
    regression computing environment", *Computer Science and Statistics: Proceedings of the 21st
    Symposium on the Interface*, 297-301.

    Examples
    --------
    >>> import pandas as pd
    >>> runs = pd.DataFrame({"x": [4.1, 4.5, 4.7, 4.8, 5.1, 5.3, 5.6, 5.8, 6.2, 6.5, 7.0],
    ...                      "y": [24, 25, 30, 32, 39, 40, 58, 48, 48, 54, 63]})
    >>> fit = robust_fit(runs, "y", "x", weight="t", tuning=1)
    >>> int(fit["weights"].idxmin())  # the run with 13 added to its response
    6
    """
    if weight not in _DEFAULT_TUNING:
        raise ValueError(f"weight must be one of {sorted(_DEFAULT_TUNING)}; got {weight!r}.")
    tuning = _DEFAULT_TUNING[weight] if tuning is None else float(tuning)
    if not tuning > 0:  # also refuses nan
        raise ValueError(f"tuning must be positive (math.inf for ordinary least squares); got {tuning!r}.")
    ols = _least_squares_fit(design_matrix, response, model)
    exog = np.asarray(ols.model.exog, dtype=float)
    endog = np.asarray(ols.model.endog, dtype=float)
    n_runs, n_terms = exog.shape
    if n_runs <= n_terms:
        raise ValueError(f"The model has {n_terms} terms and the fit {n_runs} runs: no residual degree of freedom.")
    if (rank := np.linalg.matrix_rank(exog)) < n_terms:
        raise ValueError(
            f"The runs can estimate only {rank} of the model's {n_terms} terms, so its coefficients are not "
            "determined: fit fewer terms."
        )

    start = np.ones(n_runs)
    if weight == "bisquare":
        start = _reweighted(exog, endog, "huber", _DEFAULT_TUNING["huber"], start)[1]
    estimates, weights, iterations, converged = _reweighted(exog, endog, weight, tuning, start)
    if not converged:
        warnings.warn(
            f"The {weight} weights still changed after {_MOST_ITERATIONS} iterations; the last fit is returned.",
            ConvergenceWarning,
            stacklevel=user_stacklevel(),
        )

    if np.linalg.matrix_rank(exog[weights > 0]) < n_terms:
        left_out = list(pd.Index(ols.model.data.row_labels)[weights == 0])
        raise ValueError(
            f"The bisquare weights leave out the runs {left_out}, and the others cannot estimate every term of "
            "the model: fit fewer terms, or take the Huber weight."
        )
    residuals = endog - exog @ estimates
    residual_df = int(np.count_nonzero(weights > 0)) - n_terms
    variance = float(weights @ residuals**2) / residual_df if residual_df > 0 else math.nan
    covariance = np.linalg.pinv(exog.T @ (exog * weights[:, None])) * variance
    terms = list(ols.model.exog_names)
    return {
        "estimates": pd.Series(estimates, index=terms),
        "standard_errors": pd.Series(np.sqrt(np.diag(covariance)), index=terms),
        "weights": pd.Series(weights, index=ols.model.data.row_labels, name="weight"),
        "residual_sd": math.sqrt(variance),
        "residual_df": residual_df,
        "iterations": iterations,
        "converged": converged,
    }


def _least_squares_fit(design_matrix: pd.DataFrame, response: str, model: str) -> RegressionResultsWrapper:
    """Return the ordinary least squares fit of ``model``, with the factors and blocks ``analyze_experiment`` takes."""
    df, response_col = _response_column(design_matrix.copy(), response)
    given = df[response_col]
    values = pd.to_numeric(given, errors="coerce")
    if pd.api.types.is_bool_dtype(given) or (values.isna() & given.notna()).any() or np.isinf(values).any():
        raise ValueError(f"The response {response!r} must be a finite number in each run, or missing.")
    df[response_col] = values.astype(float)
    factor_cols = _factor_columns(df, {response_col, "RunOrder", BLOCK_COL, WHOLE_PLOT_COL})
    model, factor_cols = _resolve_model(df, one_line(model), response_col, response, factor_cols)
    df = drop_incomplete_runs(df, [response_col, *factor_cols, *([BLOCK_COL] if BLOCK_COL in df.columns else [])])
    categorical = [c for c in factor_cols if not _is_numeric(df[c])]
    df, formula, _ = _add_block_term(df, build_formula(response_col, factor_cols, model, categorical), model)
    return lm(formula, Expt(df))._OLS


def _reweighted(
    exog: np.ndarray, endog: np.ndarray, weight: str, tuning: float, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Iterate weighted least squares from ``weights``; return the estimates, weights, iterations and convergence."""
    n_runs, n_terms = exog.shape
    leverage = np.sum(np.linalg.qr(exog)[0] ** 2, axis=1)
    adjustment = 1 / np.sqrt(1 - np.minimum(leverage, _MOST_LEVERAGE))
    exact = _EXACT_FIT * float(np.max(np.abs(endog)))
    for iteration in range(_MOST_ITERATIONS):
        estimates = _weighted_fit(exog, endog, weights)
        residuals = endog - exog @ estimates
        if weight == "t":
            scale = math.sqrt(weights @ residuals**2 / (n_runs - n_terms))
        else:
            residuals = residuals * adjustment
            scale = float(np.median(np.sort(np.abs(residuals))[n_terms - 1 :])) / _MEDIAN_TO_SD
        if scale <= exact:  # the model fits every run (or, for the median, most of them) exactly
            return estimates, weights, iteration, True
        updated = _weight_of(residuals / scale, weight, tuning)
        if np.max(np.abs(updated - weights)) <= _WEIGHT_TOLERANCE:
            return estimates, updated, iteration, True
        weights = updated
    return _weighted_fit(exog, endog, weights), weights, _MOST_ITERATIONS, False


def _weighted_fit(exog: np.ndarray, endog: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the weighted least squares estimates."""
    root = np.sqrt(weights)
    return np.linalg.lstsq(exog * root[:, None], endog * root, rcond=None)[0]


def _weight_of(scaled: np.ndarray, weight: str, tuning: float) -> np.ndarray:
    """Return the weight of each scaled residual."""
    if weight == "t":
        # (f + 1)/(f + z^2), written so that f = inf gives 1 rather than inf/inf
        return 1 / (1 + (scaled**2 - 1) / (tuning + 1))
    size = np.abs(scaled)
    if weight == "huber":
        return np.minimum(1.0, tuning / np.maximum(size, np.finfo(float).tiny))
    return np.where(size < tuning, (1 - (scaled / tuning) ** 2) ** 2, 0.0)
