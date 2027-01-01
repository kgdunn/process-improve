# (c) Kevin Dunn. MIT License. Based on own private work over the years.
"""Confidence limits and ellipse geometry for the multivariate package (ENG-01).

Holds the statistical limits used to flag unusual observations in a fitted PCA /
PLS / TPLS / multiblock model: the Hotelling's T2 limit, the squared prediction
error (SPE) limit and its underlying calculation, the per-component score limit,
and the T2 confidence-ellipse coordinates. Depends only on
:mod:`process_improve.multivariate._common`.
"""

from __future__ import annotations

import typing
import warnings
from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import boxcox
from scipy.stats import beta as beta_dist
from scipy.stats import chi2, f
from scipy.stats import t as t_dist
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from .._linalg import is_negligible
from ..univariate.metrics import _check_probability
from ._common import effective_rows, epsqrt, fitted_rows, user_stacklevel, weighted_variance

#: The rows a limit can judge (#978, #1971): the rows the model was fitted to, or new rows.
JudgedRows = Literal["fitted", "new"]

#: What ``judged_rows=None`` resolves to. It becomes ``"fitted"`` in 3.0, as announced in 2.4.0 (#978).
_JUDGED_ROWS_BY_DEFAULT: JudgedRows = "new"


def _judged_rows(judged_rows: JudgedRows | None) -> JudgedRows:
    """Return the kind of row ``judged_rows`` names, with ``None`` resolved to the default."""
    if judged_rows is None:
        return _JUDGED_ROWS_BY_DEFAULT
    if judged_rows not in ("fitted", "new"):
        raise ValueError(f'judged_rows must be "fitted", "new" or None; got {judged_rows!r}.')
    return judged_rows


def _t2_limit(conf_level: float, n_components: int, n_rows: float, judged_rows: JudgedRows) -> float:
    """Return the T² limit for validated arguments; see :func:`hotellings_t2_limit`."""
    if n_components == 0:
        # With no components T2 is zero for every observation, and so is its limit: the
        # formulas below tend to 0 as A -> 0, but scipy cannot evaluate an F or a beta
        # distribution with a first shape of 0 and returned NaN.
        return 0.0
    if n_components == n_rows:
        return float("inf")  # pragma: no mutate - float('INF') is the same value
    if judged_rows == "new":
        return (
            n_components
            * (n_rows - 1)
            * (n_rows + 1)
            / (n_rows * (n_rows - n_components))
            * f.isf((1 - conf_level), n_components, n_rows - n_components)
        )
    # A fitted row's T² can never exceed (N - 1)^2 / N. With N = A + 1 every fitted row sits
    # exactly there, the limit of the beta law as its second shape (N - A - 1) / 2 tends to 0.
    bound = (n_rows - 1) ** 2 / n_rows
    if n_rows == n_components + 1:
        return bound
    return bound * beta_dist.isf(1 - conf_level, n_components / 2, (n_rows - n_components - 1) / 2)


def judged_rows_note(conf_level: float, n_components: int, n_rows: float, judged_rows: JudgedRows | None) -> str | None:
    """Return the text of the warning that ``judged_rows=None`` gives, or ``None`` when it gives none (#978).

    A call warns only when its number changes in 3.0: when ``judged_rows`` is ``None`` and the
    limit for fitted rows differs from the limit for new rows. Arguments are as validated by
    :func:`hotellings_t2_limit`.
    """
    if judged_rows is not None:
        return None
    new = _t2_limit(conf_level, n_components, n_rows, "new")
    fitted = _t2_limit(
        conf_level,
        n_components,
        n_rows,
        "fitted",  # pragma: no mutate - _t2_limit reads any value but "new" as the rows fitted to
    )
    if new == fitted:
        return None
    return (
        f"Hotelling's T² limit: judged_rows=None gives the F limit for new rows ({new:.4g} here) until 3.0, "
        f"and from 3.0 the beta limit for the rows the model was fitted to ({fitted:.4g} here), as announced "
        'in 2.4.0. Pass judged_rows="fitted" to judge the rows the model was fitted to (hotellings_t2_, a '
        'score plot, outlier detection), or judged_rows="new" to judge rows it was not fitted to; either '
        "silences this warning."
    )


def hotellings_t2_limit(
    conf_level: float = 0.95,
    n_components: int = 0,
    n_rows: float = 0,
    *,
    judged_rows: JudgedRows | None = None,
) -> float:
    """Return the Hotelling's T2 value at the given level of confidence.

    The rows a model was fitted to and new rows need different limits (#978). Both the center and
    the spread of the scores are estimated from the ``N`` fitted rows. A fitted row took part in
    both, so it sits closer to the center and cannot look extreme: its T² never exceeds
    ``(N - 1)^2 / N``. A new row took part in neither. For ``A`` components:

    - ``judged_rows="fitted"``: ``((N - 1)^2 / N) * Beta(A/2, (N - A - 1)/2)``, the law of a fitted
      row's T² (Tracy, Young and Mason, 1992).
    - ``judged_rows="new"``: ``A (N^2 - 1) / (N (N - A)) * F(A, N - A)``, the law of a new row's T².

    Some software gives ``A (N - 1) / (N - A) * F(A, N - A)``, which leaves the factor ``(N + 1) / N``
    out of the limit for new rows: with 54 rows it is 1.8% lower.

    Both are exact when the ``A`` scores are a fixed set of normal variables whose center and
    spread are estimated from the ``N`` rows. The loadings of a PCA or a PLS model are estimated
    from the same rows, so for its scores each is an approximation that improves as ``N`` grows.

    Parameters
    ----------
    conf_level : float, optional
        Fractional confidence limit, less than 1.00; by default 0.95
    n_components : int
        Number of components in the fitted multivariate model.
    n_rows : int or float
        Number of rows (observations) used to fit the model. Must be > 0. For a weighted fit it
        is the effective number of rows, which need not be whole (#1149).
    judged_rows : {"fitted", "new"} or None, optional
        Which rows the limit judges: ``"fitted"``, the rows the model was fitted to (the values
        in ``hotellings_t2_``, the points of a score plot); or ``"new"``, rows it was not fitted
        to (the T² from ``diagnose`` or ``project``, a monitored batch). ``None``, the default,
        gives the ``"new"`` limit until 3.0 and the ``"fitted"`` one from 3.0. Until then it warns
        with a :class:`FutureWarning` whenever the two differ; passing either value silences it.

    Returns
    -------
    float
        The Hotelling's T2 limit at the given level of confidence. Returns
        ``0.0`` when ``n_components == 0`` and ``inf`` when ``n_components == n_rows``. For
        fitted rows with ``n_rows == n_components + 1``, where every fitted row's T² is
        ``(N - 1)^2 / N``, it returns that value.

    Raises
    ------
    ValueError
        If ``conf_level`` is outside (0, 1), if ``n_rows`` is not positive,
        if ``n_components`` is negative, if ``n_components`` exceeds
        ``n_rows`` (which would otherwise return a silent NaN from a negative
        F denominator degrees of freedom), or if ``judged_rows`` is not one of
        its values.

    References
    ----------
    Tracy, N. D., Young, J. C. and Mason, R. L., "Multivariate control charts for individual
    observations", Journal of Quality Technology, 24(2), 88-95, 1992.
    """
    _check_probability("conf_level", conf_level)
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive; got {n_rows}.")
    if n_components < 0:
        raise ValueError(f"n_components must be non-negative; got {n_components}.")
    if n_components > n_rows:
        # Beyond equality the F denominator degrees of freedom go negative and
        # scipy returns NaN, so the caller silently receives a limit that no
        # value can ever exceed. A model cannot have more components than
        # observations, so this is a bad call, not a degenerate model.
        raise ValueError(
            f"n_components ({n_components}) cannot exceed n_rows ({n_rows}); "
            "a model cannot have more components than observations."
        )
    kind = _judged_rows(judged_rows)
    note = judged_rows_note(conf_level, n_components, n_rows, judged_rows)
    if note is not None:
        warnings.warn(note, FutureWarning, stacklevel=user_stacklevel())
    return _t2_limit(conf_level, n_components, n_rows, kind)


def spe_as_new_rows(
    spe_values: np.ndarray | pd.Series, t2_values: np.ndarray | pd.Series, weights: np.ndarray | None = None
) -> np.ndarray:
    """Return the SPE each fitted row would have, about, had the model been fitted without it (#1971).

    The loadings are the least-squares fit of the data on the scores, so a row pulls them toward
    itself by its leverage ``h = 1/N + T²/(N - 1)``, and the residual of a row left out of a
    least-squares fit is its fitted residual over ``1 - h``. That leaves out the move of the
    row's own score, a second-order term.

    Parameters
    ----------
    spe_values, t2_values : np.ndarray or pd.Series of shape (n_samples,)
        The SPE and Hotelling's T² of the fitted rows, over the same components.
    weights : np.ndarray or None, optional
        The row weights of a weighted fit, as in :func:`spe_calculation`.

    Returns
    -------
    np.ndarray of shape (n_samples,)
        ``NaN`` for a row of leverage 1: it has a component to itself, so
        its residual is 0 whatever its values, and says nothing about a new row's.
    """
    spe, t2 = np.asarray(spe_values, dtype=float), np.asarray(t2_values, dtype=float)
    weights = np.ones(spe.size) if weights is None else weights
    n_rows = effective_rows(weights)
    kept = 1.0 - weights / weights.sum() * (1.0 + t2 * n_rows / (n_rows - 1))
    return spe / np.where(kept > epsqrt, kept, np.nan)  # pragma: no mutate - >= differs only at exactly epsqrt


def spe_limit_for(
    judged_rows: JudgedRows,
    spe_values: np.ndarray | pd.Series,
    t2_values: np.ndarray | pd.Series,
    conf_level: float,
    weights: np.ndarray | None = None,
) -> float:
    """Return the SPE limit for the kind of row judged, from the fitted rows' SPE and T²; see :func:`spe_limit`."""
    if judged_rows not in ("fitted", "new"):
        raise ValueError(f'judged_rows must be "fitted" or "new"; got {judged_rows!r}.')
    _check_probability("conf_level", conf_level)
    spe, t2 = np.asarray(spe_values, dtype=float), np.asarray(t2_values, dtype=float)
    if judged_rows == "new":
        # A row with nothing observed has no SPE, and had no part in the fit
        spe, t2, weights = _known(spe, spe, t2, weights)
        spe = spe_as_new_rows(spe, t2, weights)
    spe, weights = _known(spe, spe, weights)
    if judged_rows == "new" and spe.size < 2:
        # As many components as the rows allow: no residual says what a new row's is
        return float("inf")  # pragma: no mutate - float('INF') is the same value
    return spe_calculation(spe, conf_level=conf_level, weights=weights)


def _known(spe: np.ndarray, *of_each_row: np.ndarray | None) -> tuple[typing.Any, ...]:
    """Return each array without the rows that have no SPE, and ``None`` for ``None``."""
    known = ~np.isnan(spe)
    return tuple(None if values is None else values[known] for values in of_each_row)


def spe_limit(model: BaseEstimator, conf_level: float = 0.95, *, judged_rows: JudgedRows = "fitted") -> float:
    """Return the squared prediction error limit at the given level of confidence.

    The rows a model was fitted to and new rows need different limits, as for Hotelling's T²
    (:func:`hotellings_t2_limit`). The loadings were chosen to make the residuals of the fitted
    rows small, so a new row's SPE is larger. By default the limit judges the fitted rows.
    With 30 rows of 20 variables and 3 components, a new row in control lies beyond that 95%
    limit about 20% of the time, and beyond the one for new rows about 7%.

    Parameters
    ----------
    model : BaseEstimator
        A fitted multivariate model exposing ``spe_`` and ``hotellings_t2_``
        (e.g. a fitted PCA or PLS instance). The last column of each is used,
        that of all the components fitted.
    conf_level : float, optional
        Fractional confidence limit, less than 1.00; by default 0.95
    judged_rows : {"fitted", "new"}, optional
        Which rows the limit judges: ``"fitted"``, the default, the rows the model was fitted to
        (the values in ``spe_``); or ``"new"``, rows it was not fitted to (the SPE from
        ``diagnose``, a monitored batch). The limit for new rows is fitted to ``SPE / (1 - h)``,
        with ``h = 1/N + T²/(N - 1)`` the leverage of a fitted row: close to the SPE each would
        have were the model fitted without it. It does not see the center and spread the data
        were scaled by, nor how much a limit fitted to few rows varies, so with fewer than
        about 50 rows it is still low: about 7% to 8% of new rows lie beyond the 95% limit with
        30 rows, and 10% with 15 rows of 6 variables, against 23% for the default.

    Returns
    -------
    float
        The SPE limit at the requested confidence level, on the same square-root
        scale as entries of ``model.spe_`` (see :func:`spe_calculation` for the
        chi-square approximation underlying it). Compare an observation's
        ``spe_`` value directly against the returned limit. With no more than ``A + 1``
        rows every fitted row lies on the model, and the limit for new rows is ``inf``.

    Raises
    ------
    ValueError
        If ``conf_level`` is outside (0, 1), or ``judged_rows`` is not one of its values.
    """
    check_is_fitted(model, "spe_")  # pragma: no mutate - None checks the same fitted state

    recorded_when_new = getattr(
        model,
        "_RECORDED_WHEN_NEW",
        False,  # pragma: no mutate - the if below reads None as False
    )
    if judged_rows == "new" and recorded_when_new:
        judged_rows = "fitted"  # the rows of an adaptive model's spe_ were new to it when they were judged
    return spe_limit_for(
        judged_rows,
        model.spe_.iloc[:, -1],
        model.hotellings_t2_.iloc[:, -1],
        conf_level,
        weights=getattr(model, "_row_weights", None),  # a weighted fit's, over the rows it used (#1149)
    )


def spe_calculation(spe_values: np.ndarray, conf_level: float = 0.95, weights: np.ndarray | None = None) -> float:
    """Return a limit for SPE (squared prediction error) at the given level of confidence.

    Parameters
    ----------
    spe_values : array-like
        The SPE values to set the limit from, one per observation, on the scale of
        ``model.spe_``: those after any number of components. NaN, the SPE of a row with
        nothing observed, is left out.
    conf_level : float, optional
        The confidence level, by default 0.95, i.e. the 95% confidence level.
    weights : np.ndarray or None, optional
        The row weights of a weighted fit, ``PLS(sample_weight=...)`` or ``PRM``: the mean and
        the variance of the squared SPE are then taken over the rows of positive weight, in their
        weights, so weights of 0 and 1 give the limit of the fit to the rows of weight 1 (#1149).

    Returns
    -------
    float
        The SPE limit at the requested confidence level, on the square-root scale
        (directly comparable to entries of ``model.spe_``, which are stored on the same
        scale). Observations above it have a different correlation structure than those
        used to build the model.

    Notes
    -----
    The limit is the weighted chi-square approximation matched to the mean
    and the variance of the squared SPE values (Box, 1954), which Nomikos and
    MacGregor (1995) adopted for batch monitoring. It is not the
    Jackson-Mudholkar (1979) limit, which needs the eigenvalues of the
    residual covariance matrix. When the squared SPE values have no relative
    spread (a perfect-fit training set where ``A == K``, or an all-equal SPE
    column), the approximation degenerates. In that case
    the limit falls back to ``sqrt(center_spe)``: there is no spread to
    bound, so any value above the center is by construction out of family.
    See SEC-21 (#270), sub-item 3.

    The degeneracy test is on the coefficient of variation of the squared
    SPE, which is dimensionless, so it is unaffected by the units the data
    happen to be in. An earlier version compared the variance of the squared
    SPE (an SPE^4 quantity) against an absolute tolerance, which fired on
    well-scaled data whose SPE values were merely small in magnitude.
    """
    _check_probability("conf_level", conf_level)

    # The limit is for the squares (i.e. the sum of the squared errors)
    # I.e. `spe_values` are square-rooted outside this function, so undo that.
    # As an array: a Series skips a NaN in its mean and variance, where an array's are NaN (#1986).
    values = np.asarray(spe_values, dtype=float) ** 2
    if weights is None:
        values = values[~np.isnan(values)]
        if values.size < 2:  # one row, or none, has no variance to set a limit from
            return np.nan
        center_spe = float(values.mean())
        variance_spe = float(values.var(ddof=1))
    else:
        weights = np.where(np.isnan(values), 0.0, weights)  # a row with nothing observed has no SPE, nor weight
        used = weights > 0
        center_spe = float(weights[used] @ values[used] / weights[used].sum())
        variance_spe = float(weighted_variance(values, weights))
    # A perfect-fit training set (A == K) or all-equal SPE values produces
    # ``variance_spe == 0`` or ``center_spe == 0``, which would divide by
    # zero below and yield NaN limits silently. Return the center as the
    # limit -- there is no spread to bound, so anything above the center
    # is by definition out of family. SEC-21 (#270) sub-item 3.
    #
    # The degeneracy test must be RELATIVE. ``variance_spe`` is in SPE^4
    # units and ``center_spe`` in SPE^2, so comparing either against the
    # absolute ``epsqrt`` (the previous behavior) made the test depend on
    # the units of the data: SPE values a thousand times smaller tripped the
    # guard despite having exactly the same relative spread, and the returned
    # "95% limit" was then the RMS SPE, which around 42 percent of the
    # training data exceeded. The coefficient of variation of the squared SPE
    # is dimensionless and unchanged by rescaling.
    if center_spe <= 0.0:
        # Every SPE is exactly zero: a perfect fit.
        return 0.0
    relative_spread = float(np.sqrt(variance_spe)) / center_spe
    if relative_spread <= epsqrt:  # pragma: no mutate - differs from < only at exact equality
        return float(np.sqrt(center_spe))
    g = variance_spe / (2 * center_spe)
    h = (2 * (center_spe**2)) / variance_spe
    # Report square root again as SPE limit
    return np.sqrt(chi2.ppf(conf_level, h) * g)


def _spe_exponent(model: BaseEstimator) -> float:
    """Return the power of the squared SPE that is close to normal (Jackson and Mudholkar, 1979).

    It is ``1 - 2 theta_1 theta_3 / (3 theta_2^2)``, with ``theta_i`` the sum of the ``i``-th powers of the
    eigenvalues of the residuals' covariance: 1/3, the cube root of a chi-square, when they are all equal, and
    lower when a few directions hold most of what is left.

    With as many columns as rows or more, the eigenvalues of a sample are far more unequal than those of the
    covariance, and the sums of their squares and cubes too large. The sums are then the unbiased ones for
    normal residuals on ``N - 1 - A`` degrees of freedom.
    """
    residuals = getattr(model, "_x_residuals", None)
    if residuals is None:  # a model pickled before the residuals were kept
        return 1 / 3
    singular = np.linalg.svd(residuals, compute_uv=False)  # pragma: no mutate - None reads as False
    eigenvalues = singular**2
    eigenvalues = eigenvalues / eigenvalues.max()
    theta_1, theta_2, theta_3 = (float((eigenvalues**power).sum()) for power in (1, 2, 3))
    n_rows, n_columns = residuals.shape
    df = n_rows - 1 - model.n_components_
    if n_columns >= n_rows and df > 2:
        theta_3 = (theta_3 - 3 * theta_1 * theta_2 / df + 2 * theta_1**3 / df**2) * df**4
        theta_3 /= (df - 1) * (df - 2) * (df + 2) * (df + 4)
        theta_2 = (theta_2 - theta_1**2 / df) * df**2 / ((df - 1) * (df + 2))
    # Equal eigenvalues in a wide table leave an unbiased theta_2 of zero, give or take the rounding
    equal = theta_2 < 1e-9 * theta_1**2  # pragma: no mutate - any size between rounding and 1 / n_columns does
    # For any eigenvalues theta_1 theta_3 is at least theta_2 squared; the unbiased sums can miss that.
    return 1 - 2 / 3 * (1.0 if equal else max(theta_1 * theta_3 / theta_2**2, 1.0))


def _upper_outliers(values: np.ndarray, alpha: float) -> np.ndarray:
    """Return the positions of the large outliers among normal *values*, by the generalized ESD test (Rosner, 1983).

    :func:`~process_improve.univariate.metrics.detect_outliers_esd` looks on both sides of the mean. This one
    looks above it only, for up to a fifth of the values, and is wrong about clean data at a rate of *alpha*.
    """
    order = np.argsort(values)[::-1]
    n_outliers = 0
    if values.size < 3:  # no degrees of freedom to judge the largest by
        return order[:0]
    for n_out in range(max(1, values.size // 5)):
        left = values[order[n_out:]]
        n_left = left.size
        spread = left.std(ddof=1)
        if spread == 0:
            break
        t_s = t_dist.isf(alpha / n_left, n_left - 2)
        critical = t_s * (n_left - 1) / np.sqrt((n_left - 2 + t_s**2) * n_left)
        largest = (left[0] - left.mean()) / spread
        if largest > critical:  # pragma: no mutate - a tie is a matter of rounding
            n_outliers = n_out + 1  # the larger ones before it, which can hide each other, are outliers too
    return order[:n_outliers]


def detect_outliers(
    model: BaseEstimator, conf_level: float = 0.95, *, judged_rows: JudgedRows | None = None
) -> list[dict]:
    """Detect outliers among the rows the model was fitted to, from their SPE and Hotelling's T².

    ``conf_level`` is the level of the whole answer: when no row is an outlier, the list is empty
    about that fraction of the time, whatever the number of rows. A limit at 95%, by contrast, has
    about 5% of the rows of clean data above it. That holds for noise close to normal: with noise of
    heavier tails the largest of many rows is far out, and is listed (of 300 clean rows with noise of
    Student's t on 5 degrees of freedom, one is in half of all data sets). It is also listed more often
    with many missing cells (11% to 14% of data sets, at 95%, with 30% of the cells missing), and where
    a model of wide data leaves out a component that the data have (12%, with 30 rows of 100 to 300
    columns). Each statistic takes half of ``1 - conf_level``, and only its large values count:

    - **Hotelling's T²**: a row is an outlier when its T² is above the limit for fitted rows at the
      level ``1 - (1 - conf_level) / (2 N)``, which allows for the ``N`` rows judged. In a weighted
      fit it is the limit for new rows.
    - **SPE**: the generalized ESD test (Rosner, 1983) on the large side, for up to a fifth of the
      rows. It sets the largest rows aside one at a time, so an outlier does not hide behind the
      spread it causes itself. The test is for normal values, so it reads the squared SPE to the
      power that makes it close to normal (Jackson and Mudholkar, 1979). Where the model leaves out a
      strong direction of the data, the SPE of good rows varies much, and the test finds few outliers.

    Parameters
    ----------
    conf_level : float, default 0.95
        Confidence level in [0.8, 0.999]: of the answer as a whole, and of the two limits reported
        with each outlier.
    judged_rows : {"fitted", "new"} or None, optional
        Which rows the T² limit in the result judges (see :func:`hotellings_t2_limit`). The rows
        here are those the model was fitted to, so ``"fitted"`` gives their limit. It does not
        change which rows are outliers. ``None``, the default, gives the ``"new"`` limit until 3.0
        and the ``"fitted"`` one from 3.0, with a :class:`FutureWarning`.

    Returns
    -------
    outliers : list of dict
        Sorted from most severe to least. Each dict contains:

        - ``observation`` - index label of the observation
        - ``outlier_types`` - list of ``"spe"`` and/or ``"hotellings_t2"``
        - ``spe`` - SPE value for this observation
        - ``hotellings_t2`` - T² value for this observation
        - ``spe_limit`` - SPE limit for one row at the given confidence level
        - ``hotellings_t2_limit`` - T² limit for one row at the given confidence level
        - ``severity`` - max(spe/spe_limit, t2/t2_limit), rounded to 4
          decimals. A ratio whose denominator is 0 (perfect-fit SPE limit)
          or non-finite (T2 limit when A == N) is treated as 0 and does
          not contribute to the ranking.
        - ``hotellings_t2_limit_note`` - only when ``judged_rows`` is
          ``None`` and the limit changes in 3.0: the text of the warning.

    References
    ----------
    Jackson, J. E. and Mudholkar, G. S., "Control procedures for residuals associated with principal
    component analysis", Technometrics, 21(3), 341-349, 1979.

    Rosner, B., "Percentage points for a generalized ESD many-outlier procedure", Technometrics,
    25(2), 165-172, 1983.

    Examples
    --------
    >>> pca = PCA(n_components=3).fit(X_scaled)
    >>> outliers = pca.detect_outliers(conf_level=0.95, judged_rows="fitted")
    >>> for o in outliers:
    ...     print(f"{o['observation']}: {o['outlier_types']} (severity={o['severity']})")
    """
    check_is_fitted(model, "spe_")  # pragma: no mutate - None checks the same fitted state
    if not (0.8 <= conf_level <= 0.999):
        raise ValueError(f"conf_level must be between 0.8 and 0.999, got {conf_level}.")

    n_rows = model.n_samples_
    # Full-model SPE and cumulative T² (last column)
    spe_values = model.spe_.iloc[:, -1]
    t2_values = model.hotellings_t2_.iloc[:, -1]
    spe, t2 = spe_values.to_numpy(), t2_values.to_numpy()

    spe_lim = model.spe_limit(conf_level=conf_level)
    t2_lim = model.hotellings_t2_limit(conf_level=conf_level, judged_rows=judged_rows)
    # What the warning said, for a caller that reads the records rather than the warnings.
    note = judged_rows_note(conf_level, model.n_components_, n_rows, judged_rows)

    alpha = (1 - conf_level) / 2  # half for each statistic
    # A row of a weighted fit counts for less than a whole one in the center and the spread, or for nothing, so its T²
    # can be as large as a new row's.
    kind: JudgedRows = "fitted" if getattr(model, "_row_weights", None) is None else "new"
    list_limit = model.hotellings_t2_limit(1 - alpha / n_rows, judged_rows=kind)
    # With A + 1 rows every T² is its largest possible value, and so is the limit: a tie, to rounding error
    list_limit *= 1 + 1e-9
    t2_flagged = np.flatnonzero(t2 > list_limit)  # pragma: no mutate - past that margin nothing ties
    spe_flagged = np.array([], dtype=int)
    # With every component there is, SPE is rounding error and says nothing about a row
    judged = np.flatnonzero(np.isfinite(spe) & ~is_negligible(spe, model.scores_))
    if judged.size:
        squared = spe[judged] ** 2
        squared = squared / squared.mean()  # pragma: no mutate - for the rounding in boxcox: any unit gives one list
        spe_flagged = judged[_upper_outliers(boxcox(squared, _spe_exponent(model)), alpha)]

    results = []
    for i in np.union1d(spe_flagged, t2_flagged):
        # A degenerate limit carries no information about how severe an
        # observation is, so it must not contribute to the ranking. A
        # perfect fit gives spe_lim == 0, which used to raise
        # ZeroDivisionError outright, and a limit at machine-epsilon scale
        # produced impressive-looking severities that were ratios of
        # floating-point noise. The ratio itself is scale-invariant (value
        # and limit share units), so the guard is only against a limit of
        # zero. Deliberately NOT an absolute epsilon, which would make
        # severity depend on the units of the data. The T2 limit is
        # positive, and infinite when A == N, where its ratio is 0 by itself.
        severity = max(spe[i] / spe_lim if spe_lim > 0.0 else 0.0, t2[i] / t2_lim)
        results.append(
            {
                "observation": spe_values.index[i],
                "outlier_types": [
                    name for name, flagged in (("spe", spe_flagged), ("hotellings_t2", t2_flagged)) if i in flagged
                ],
                "spe": float(spe[i]),
                "hotellings_t2": float(t2[i]),
                "spe_limit": spe_lim,
                "hotellings_t2_limit": t2_lim,
                "severity": round(float(severity), 4),
            }
            | ({} if note is None else {"hotellings_t2_limit_note": note})
        )

    results.sort(key=lambda d: d["severity"], reverse=True)
    return results


def score_limit(model: BaseEstimator, conf_level: float = 0.95, *, judged_rows: JudgedRows | None = None) -> np.ndarray:
    """Return two-sided confidence limits for each score component.

    The scores of component ``a`` have mean zero, and their standard deviation ``s_a`` is
    *estimated* from the same ``N`` rows, so the limit is a multiple of ``s_a`` that depends on
    ``N`` and on the rows it judges, as the Hotelling's T² limit does. A score outside
    ``[-limit, +limit]`` is unusual at that confidence level.

    - ``judged_rows="fitted"``: ``(t_a / s_a) ** 2`` of a row the model was fitted to follows
      ``((N - 1)^2 / N) * Beta(1/2, (N - 2)/2)``.
    - ``judged_rows="new"``: that of a new row follows ``((N + 1) / N) * F(1, N - 1)``.
    - ``None``, the default: ``t_{(1 + conf_level) / 2, N - 1} * s_a``, the Student-t quantile, which
      is neither. It is close to the limit for new rows, and too wide for the fitted rows of a small
      data set: at ``N = 10`` it is 2.26 times ``s_a``, where the 95% limits are 1.80 (fitted) and
      2.37 (new), and 0.5% of the fitted rows lie beyond it. The three meet as ``N`` grows.

    Parameters
    ----------
    model : BaseEstimator
        A fitted PCA or PLS model exposing a ``scores_`` attribute.
    conf_level : float, optional
        Fractional confidence level in (0, 1); by default 0.95.
    judged_rows : {"fitted", "new"} or None, optional
        Which rows the limit judges: ``"fitted"``, the rows the model was fitted to (the values
        in ``scores_``), or ``"new"``, rows it was not fitted to. The limit is then the square root of
        :func:`hotellings_t2_limit` for one component, times ``s_a``. ``None`` as described above.
        For an adaptive model ``s_a`` is taken from the rows recorded in ``scores_``, so
        ``"fitted"`` judges those rows, though they were new to the model.

    Returns
    -------
    np.ndarray
        Array of length ``n_components`` with the positive score limit for
        each component.

    Raises
    ------
    ValueError
        If ``conf_level`` is outside (0, 1), or ``judged_rows`` is not one of its values.

    References
    ----------
    Tracy, N. D., Young, J. C. and Mason, R. L., "Multivariate control charts for individual
    observations", Journal of Quality Technology, 24(2), 88-95, 1992.
    """
    _check_probability("conf_level", conf_level)
    check_is_fitted(model, "scores_")  # pragma: no mutate - None checks the same fitted state

    scores = np.asarray(model.scores_, dtype=float)  # pragma: no mutate - the scores are already float
    weights = getattr(model, "_row_weights", None)  # a weighted fit's, over the rows it used (#1149)
    std_per_component = scores.std(axis=0, ddof=1) if weights is None else np.sqrt(weighted_variance(scores, weights))
    n_rows = fitted_rows(model, scores.shape[0])
    if judged_rows is None:
        critical_value = t_dist.ppf(1 - (1 - conf_level) / 2, n_rows - 1)
    else:
        critical_value = np.sqrt(
            hotellings_t2_limit(conf_level, n_components=1, n_rows=n_rows, judged_rows=judged_rows)
        )
    return critical_value * std_per_component


def ellipse_coordinates(  # noqa: PLR0913 - judged_rows, the rows the ellipse judges, joins its public signature (#978)
    score_horiz: int,
    score_vert: int,
    conf_level: float = 0.95,
    n_points: int = 100,
    n_components: int = 0,
    scaling_factor_for_scores: pd.Series | None = None,
    n_rows: float = 0,
    *,
    judged_rows: JudgedRows | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Get the (score_horiz, score_vert) coordinate pairs that form the T2 ellipse when
        plotting the score `score_horiz` on the horizontal axis and `score_vert` on the
        vertical axis.

        Scores are referred to by number, starting at 1 and ending with `model.A`


    Parameters
    ----------
    score_horiz : int
        1-based index of the score to plot on the horizontal axis. Must satisfy
        ``1 <= score_horiz <= n_components``.
    score_vert : int
        1-based index of the score to plot on the vertical axis. Must satisfy
        ``1 <= score_vert <= n_components``.
    conf_level : float
        The `conf_level` confidence value: e.g. 0.95 is for the 95% confidence limit.
    n_points : int, optional
        Number of points to use in the ellipse; by default 100.
    n_components : int
        Number of components `A` in the fitted model. Used to bound
        `score_horiz`/`score_vert` to a valid component index. The Hotelling's
        T^2 limit for the ellipse itself is computed with 2 degrees of freedom
        regardless of `A`, since the ellipse is the joint confidence region for
        the two plotted scores (see Background below).
    scaling_factor_for_scores : pd.Series or None
        Per-component standard deviations of the scores (``model.scaling_factor_for_scores_``).
        Required, although the signature defaults to ``None``; omitting it raises
        :class:`TypeError`.
        Used to scale the ellipse axes.
    n_rows : int or float
        Number of rows `N` in the data used to fit the model. Required to compute the
        Hotelling's T^2 limit for 2 components; must be strictly positive. For a weighted
        fit it is the effective number of rows, which need not be whole (#1149).
    judged_rows : {"fitted", "new"} or None, optional
        Which rows the ellipse judges, as in :func:`hotellings_t2_limit`: ``"fitted"`` for the
        scores of the rows the model was fitted to, the points of a score plot, or ``"new"`` for
        rows it was not fitted to. ``None``, the default, draws the ``"new"`` ellipse until 3.0
        and the ``"fitted"`` one from 3.0, and warns with a :class:`FutureWarning` until then.

    Returns
    -------
    tuple of 2 elements; the first for the x-axis; the second for the y-axis.
        Returns `n_points` equispaced points that can be used to plot an ellipse.

    Background
    ----------

    Equation of ellipse in *canonical* form (http://en.wikipedia.org/wiki/Ellipse)

        (t_horiz/s_h)^2 + (t_vert/s_v)^2  =  hotellings_t2_limit_alpha
        s_horiz = stddev(T_horiz)
        s_vert  = stddev(T_vert)
        hotellings_t2_limit_alpha = T2 confidence limit at a given alpha value

    Equation of ellipse, *parametric* form (http://en.wikipedia.org/wiki/Ellipse):

        t_horiz = sqrt(hotellings_t2_limit_alpha)*s_h*cos(t)
        t_vert  = sqrt(hotellings_t2_limit_alpha)*s_v*sin(t)

        where t ranges between 0 and 2*pi.
    """
    if not 1 <= score_horiz <= n_components:
        raise ValueError(f"score_horiz must lie in [1, {n_components}]; got {score_horiz}.")
    if not 1 <= score_vert <= n_components:
        raise ValueError(f"score_vert must lie in [1, {n_components}]; got {score_vert}.")
    _check_probability("conf_level", conf_level)
    if n_rows <= 0:  # pragma: no mutate - hotellings_t2_limit refuses n_rows below 2 too
        raise ValueError(f"n_rows must be positive; got {n_rows}.")
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2 to draw an ellipse; got {n_points}.")
    if scaling_factor_for_scores is None:
        raise TypeError(
            "scaling_factor_for_scores is required: pass the per-component score standard deviations "
            f"(model.scaling_factor_for_scores_); got {scaling_factor_for_scores}."
        )
    s_h = scaling_factor_for_scores.iloc[score_horiz - 1]
    s_v = scaling_factor_for_scores.iloc[score_vert - 1]
    # The ellipse is the joint confidence region for the TWO plotted scores,
    # so the T2 limit is computed for 2 components: for new rows
    # 2 (N^2 - 1) / (N (N - 2)) * F(alpha; 2, N - 2), the convention used in
    # Wold's texts, and for fitted rows ((N - 1)^2 / N) * Beta(1, (N - 3) / 2).
    # Using the full model's A here (the previous behavior)
    # draws a strictly larger ellipse (~42% too wide per axis at A=5, N=50;
    # ~2x the area), silently hiding genuine outliers.
    # ``n_components`` is still used above to bound the score indices.
    t2_limit_specific = np.sqrt(hotellings_t2_limit(conf_level, n_components=2, n_rows=n_rows, judged_rows=judged_rows))
    dt = 2 * np.pi / (n_points - 1)
    steps = np.linspace(0, n_points - 1, n_points)
    x = np.cos(steps * dt) * t2_limit_specific * s_h
    y = np.sin(steps * dt) * t2_limit_specific * s_v
    return x, y
