# (c) Kevin Dunn, 2010-2026. MIT License.
"""F tests between nested models: the extra sum of squares (#789 B2), and of stated coefficients (#789 B12).

:func:`compare_models` tests a model against a fuller one fitted to the same runs, as R's
``anova(reduced, full)`` does. :func:`group_test` tests a group of a model's terms together,
with the smaller model built by leaving them out. Neither reads an ANOVA table, so a group of
terms is tested at once, however many rows of a table it would span. :func:`compare_to_values`
tests stated values of some of a model's coefficients, and gives their joint confidence region.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import ModelDesc
from scipy import stats
from statsmodels.regression.linear_model import GLS, WLS, RegressionResultsWrapper

from process_improve.experiments._formula import one_line, refuse_self_crossing
from process_improve.experiments._lm import Model, lm

__all__ = ["compare_models", "compare_to_values", "group_test"]

Fitted: TypeAlias = Model | RegressionResultsWrapper


def _results(model: Fitted) -> RegressionResultsWrapper:
    """Return the least-squares results of a model from :func:`lm`, or the results themselves."""
    return model._OLS if isinstance(model, Model) else model


def _spans(larger: np.ndarray, smaller: np.ndarray) -> bool:
    """Whether every column of ``smaller`` is a combination of the columns of ``larger``.

    Each column is scaled to unit length first, so the answer does not depend on the units
    the factors are in (a square in pascals beside an intercept of ones).
    """
    both = _unit_length(np.hstack([larger, smaller]))
    return bool(np.linalg.matrix_rank(both) == np.linalg.matrix_rank(both[:, : larger.shape[1]]))


def _unit_length(columns: np.ndarray) -> np.ndarray:
    """Scale each column to unit length, so a rank does not depend on the factors' units."""
    norms = np.linalg.norm(columns, axis=0)
    return columns / np.where(norms > 0, norms, 1.0)


def _ms_error(fit: RegressionResultsWrapper) -> float:
    """Return the residual mean square, refused when the fit is exact: an F against no error is not a test."""
    # An exact fit leaves a residual of rounding (about 1e-30), not 0, so it is judged against the response's size.
    if fit.ssr <= 1e-20 * float(fit.model.wendog @ fit.model.wendog):
        raise ValueError(
            "The residual sum of squares is 0: the model fits every run exactly, so nothing is left to test against."
        )
    return float(fit.ssr) / float(fit.df_resid)


def compare_models(reduced: Fitted, full: Fitted, error: Fitted | None = None) -> dict[str, float]:
    """Test a model against a fuller one fitted to the same runs: the extra-sum-of-squares F test.

    The sum of squares is the reduced model's residual sum of squares less the full model's, on
    the difference of their residual degrees of freedom. It is tested against the full model's
    residual mean square, or against that of ``error``, a third model that contains the full
    one, as commercial software tests a mixture's linear blending against the residual of the
    quadratic model. With the full model saturated in the design's factors, the test is the
    test of lack of fit against pure error.

    Parameters
    ----------
    reduced : Model or RegressionResultsWrapper
        The smaller model, from :func:`lm` or a statsmodels least-squares fit. Every column of
        its model matrix must be a combination of the full model's columns.
    full : Model or RegressionResultsWrapper
        The fuller model, fitted to the same runs of the same response.
    error : Model or RegressionResultsWrapper, optional
        A model that contains the full one, whose residual mean square is the denominator.

    Returns
    -------
    dict[str, float]
        ``ss``, ``df`` and ``ms`` of the difference; ``f`` and ``p_value``; and ``ss_error``,
        ``df_error`` and ``ms_error``, the denominator's.

    Raises
    ------
    ValueError
        If the models are not fitted to the same runs of the same response (a missing value in
        a column only one of them uses drops that run from it alone), the reduced model is not
        nested in the full one, or the full one in ``error``, the full model has no more
        estimable terms than the reduced one, or the denominator has no residual degrees of
        freedom or a residual sum of squares of 0.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments import compare_models, lm
    >>> runs = pd.DataFrame({"A": [-1, 1, -1, 1, 0, 0], "B": [-1, -1, 1, 1, 0, 0], "y": [3, 5, 4, 7, 4.6, 4.9]})
    >>> found = compare_models(lm("y ~ A + B", runs), lm("y ~ A * B", runs))
    >>> found["df"], round(found["ss"], 4), round(found["f"], 3)
    (1, 0.25, 11.111)
    """
    smaller, fuller = _results(reduced), _results(full)
    denominator = fuller if error is None else _results(error)
    if not all(np.array_equal(other.model.endog, smaller.model.endog) for other in (fuller, denominator)):
        raise ValueError(
            "The models must be fitted to the same runs of the same response; a missing value in a column "
            "only one model uses drops that run from that model alone."
        )
    if not _spans(fuller.model.exog, smaller.model.exog):
        why = (
            "the full model is nested in it, so pass the smaller model first"
            if _spans(smaller.model.exog, fuller.model.exog)
            else "some of its columns are not combinations of the full model's"
        )
        raise ValueError(f"The reduced model is not nested in the full one: {why}.")
    if not _spans(denominator.model.exog, fuller.model.exog):
        raise ValueError("The error model must contain the full model, or the two sums of squares are not independent.")
    df = round(float(smaller.df_resid - fuller.df_resid))
    if df < 1:
        raise ValueError("The full model estimates no more terms than the reduced one, so there is nothing to test.")
    ss_error, df_error = float(denominator.ssr), float(denominator.df_resid)
    if df_error < 1:
        raise ValueError("The model the difference is tested against has no residual degrees of freedom.")
    ss = float(smaller.ssr - fuller.ssr)
    f = ss / df / _ms_error(denominator)
    return {
        "ss": ss,
        "df": df,
        "ms": ss / df,
        "f": f,
        "p_value": float(stats.f.sf(f, df, df_error)),
        "ss_error": ss_error,
        "df_error": df_error,
        "ms_error": ss_error / df_error,
    }


def _factors(term: Any) -> frozenset[str]:  # noqa: ANN401 - a patsy Term
    """Return a patsy term's factors, so that ``A:B`` and ``B:A`` are the same term."""
    return frozenset(factor.code for factor in term.factors)


def _named_term(name: str) -> frozenset[str]:
    """Return the factors of one term named as in a formula: ``"A"``, ``"B:A"``, ``"I(A ** 2)"`` or ``"Intercept"``."""
    name = one_line(name)
    refuse_self_crossing(name)
    terms = ModelDesc.from_formula(f"~ 0 + {'1' if name == 'Intercept' else name}").rhs_termlist
    if len(terms) != 1:
        raise ValueError(f"{name!r} is not one term; name each term of the group on its own.")
    return _factors(terms[0])


def _refit(model: Fitted, formula: str) -> Fitted:
    """Fit ``formula`` the way ``model`` was fitted, to the runs it used: those with no missing value it reads."""
    data = _results(model).model.data
    used = np.ones(len(data.frame), dtype=bool)
    used[getattr(data, "missing_row_idx", None) or []] = False
    runs = data.frame.iloc[used]
    return lm(formula, runs) if isinstance(model, Model) else smf.ols(formula, data=runs).fit()


def group_test(model: Fitted, terms: str | Sequence[str]) -> dict[str, Any]:
    """Test a group of a model's terms together: the model against itself without them.

    The F test of :func:`compare_models`, with the reduced model built by leaving ``terms`` out
    of ``model`` and fitted to the same runs, such as the first-order terms of a quadratic
    model, or the interactions an analysis pools. A categorical factor's main effect left out
    beside its interaction tests nothing, since the interaction's columns then span it, as in R.

    Parameters
    ----------
    model : Model or RegressionResultsWrapper
        A model from :func:`lm`, or a statsmodels least-squares fit made from a formula.
    terms : str or Sequence[str]
        The terms to test, each named as in the formula: ``"A"``, ``"A:B"`` (or ``"B:A"``),
        ``"I(A ** 2)"``, ``"Intercept"``.

    Returns
    -------
    dict[str, Any]
        What :func:`compare_models` returns, with the ``reduced`` formula it built and the
        ``terms`` tested.

    Raises
    ------
    TypeError
        If the model was not fitted from a formula.
    ValueError
        If ``terms`` is empty, names a term the model does not have, or names several terms in
        one string; and as :func:`compare_models` raises.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments import group_test, lm
    >>> runs = pd.DataFrame({"A": [-1, 1, -1, 1, 0, 0], "B": [-1, -1, 1, 1, 0, 0], "y": [3, 5, 4, 7, 4.6, 4.9]})
    >>> found = group_test(lm("y ~ A * B", runs), ["A:B"])
    >>> found["reduced"], found["df"], round(found["ss"], 4)
    ('y ~ A + B', 1, 0.25)
    """
    terms = [terms] if isinstance(terms, str) else list(terms)
    if not terms:
        raise ValueError("Name at least one term to test.")
    formula = getattr(_results(model).model, "formula", None)
    if formula is None:
        raise TypeError("group_test needs a model fitted from a formula, by lm or the statsmodels formula API.")
    description = ModelDesc.from_formula(formula)
    present = {_factors(term) for term in description.rhs_termlist}
    wanted = {name: _named_term(name) for name in terms}
    if missing := [name for name, factors in wanted.items() if factors not in present]:
        names = [term.name() for term in description.rhs_termlist]
        raise ValueError(f"The model has no term {missing}; its terms are {names}.")
    kept = [term for term in description.rhs_termlist if _factors(term) not in wanted.values()]
    reduced = ModelDesc(description.lhs_termlist, kept).describe()
    return compare_models(_refit(model, reduced), model) | {"reduced": reduced, "terms": terms}


def compare_to_values(model: Fitted, values: Mapping[str, float], alpha: float = 0.05) -> dict[str, Any]:
    r"""Test stated values of some of a model's coefficients together, and give their joint confidence region.

    With :math:`b` the estimates of the :math:`q` coefficients named, :math:`\beta_0` their stated
    values and :math:`V` the block of :math:`(Z'Z)^{-1}` that belongs to them, the sum of squares
    of the hypothesis is :math:`(b - \beta_0)' V^{-1} (b - \beta_0)` on :math:`q` degrees of
    freedom. Its mean square over the residual mean square :math:`s^2` is :math:`F` on :math:`q`
    and :math:`\nu`, the residual's degrees of freedom (Box and Draper, 2007, Sections 3.5 to 3.7). The
    coefficients not named are estimated freely; with only the named ones in the model,
    :math:`V^{-1}` is :math:`Z'Z` itself.

    Turned around, the values the test does not reject at ``alpha`` are the joint confidence
    region of the named coefficients, the ellipsoid
    :math:`(b - \beta)' V^{-1} (b - \beta) \le q s^2 F(q, \nu; 1 - \alpha)`.

    Parameters
    ----------
    model : Model or RegressionResultsWrapper
        A model from :func:`lm`, or a statsmodels least-squares fit (ordinary, weighted or
        generalized) with its usual covariance, and with a residual.
    values : Mapping[str, float]
        The stated value of each coefficient tested, named as the model's coefficients are:
        ``"Intercept"``, ``"A"``, ``"A:B"``, ``"I(A ** 2)"``.
    alpha : float
        The significance level of the region; the region holds the coefficients with
        confidence ``1 - alpha``.

    Returns
    -------
    dict[str, Any]
        ``ss``, ``df`` and ``ms`` of the hypothesis; ``f`` and ``p_value``; ``ss_error``,
        ``df_error`` and ``ms_error``, the residual's; ``estimates``, each named coefficient's
        estimate; and ``region``, the joint confidence region: its ``level``, its ``matrix``
        :math:`V^{-1}` as a DataFrame and its ``bound``. When every coefficient is named,
        ``ss_about_values`` and ``df_about_values`` are also given: the sum of squares of the
        observations about the stated model, :math:`\sum (y - Z\beta_0)^2` (weighted as the fit
        is), on :math:`n` degrees of freedom, which is the residual's sum of squares plus the
        hypothesis's.

    Raises
    ------
    ValueError
        If no value is stated, a name is not one of the model's coefficients, a value is not a
        finite number, ``alpha`` is not between 0 and 1, the fit is not least squares or has a
        robust covariance, the model's columns are not independent (its coefficients are then not
        unique), or it has no residual degrees of freedom or a residual of 0.

    Examples
    --------
    Box and Draper's (2007) three observations, Table 3.5: :math:`\theta_1 = 0.5` and
    :math:`\theta_2 = 1.0` tested together.

    >>> import pandas as pd
    >>> from process_improve.experiments import compare_to_values, lm
    >>> runs = pd.DataFrame({"z2": [0.8, 0.2, -0.4], "y": [4, 1, 1]})
    >>> found = compare_to_values(lm("y ~ z2", runs), {"Intercept": 0.5, "z2": 1.0})
    >>> round(found["ss"], 2), found["df"], round(found["f"], 2), round(found["ss_about_values"], 2)
    (6.69, 2, 2.23, 8.19)
    """
    fit = _results(model)
    # A fit made from arrays has its estimates in an array: the names are the model's.
    names = list(fit.model.exog_names)
    stated = pd.Series(values, dtype=float)
    if stated.empty:
        raise ValueError("State a value for at least one coefficient.")
    if stated.index.has_duplicates:
        raise ValueError(f"State each coefficient once; got {list(stated.index)}.")
    if missing := [name for name in stated.index if name not in names]:
        raise ValueError(f"The model has no coefficient {missing}; its coefficients are {names}.")
    if not np.isfinite(stated.to_numpy()).all():
        raise ValueError(f"Each stated value must be a finite number; got {stated.to_dict()}.")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
    # A robust covariance, or a fit that is not least squares, has no (Z'Z)^-1 of its own to test with.
    if not isinstance(fit.model, (GLS, WLS)) or getattr(fit, "cov_type", "nonrobust") != "nonrobust":
        raise ValueError("Test stated values on a least-squares fit with its usual covariance, not a robust one.")
    if np.linalg.matrix_rank(_unit_length(fit.model.exog)) < len(names):
        raise ValueError("The model's columns are not independent, so its coefficients are not unique to test.")
    df_error = float(fit.df_resid)
    if df_error < 1:
        raise ValueError("The model has no residual degrees of freedom to test against.")

    named = list(stated.index)
    at = [names.index(name) for name in named]
    estimates = np.asarray(fit.params, dtype=float)
    matrix = np.linalg.inv(np.asarray(fit.normalized_cov_params, dtype=float)[np.ix_(at, at)])
    difference = estimates[at] - stated.to_numpy()
    ss, df, ms_error = float(difference @ matrix @ difference), len(named), _ms_error(fit)
    f = ss / df / ms_error
    found: dict[str, Any] = {
        "ss": ss,
        "df": df,
        "ms": ss / df,
        "f": f,
        "p_value": float(stats.f.sf(f, df, df_error)),
        "ss_error": float(fit.ssr),
        "df_error": df_error,
        "ms_error": ms_error,
        "estimates": {name: float(estimates[i]) for name, i in zip(named, at, strict=True)},
        "region": {
            "level": 1 - alpha,
            "matrix": pd.DataFrame(matrix, index=named, columns=named),
            "bound": df * ms_error * float(stats.f.ppf(1 - alpha, df, df_error)),
        },
    }
    if len(named) == len(names):
        # The whitened runs, so a weighted fit's total is the weighted residual plus the hypothesis.
        about = fit.model.wendog - fit.model.wexog @ stated[names].to_numpy()
        found["ss_about_values"], found["df_about_values"] = float(about @ about), len(about)
    return found
