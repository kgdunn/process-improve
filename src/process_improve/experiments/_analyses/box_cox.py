# (c) Kevin Dunn, 2010-2026. MIT License.
"""Box-Cox transformation diagnostic (ENG-02).

The power ``lambda`` is chosen as Box and Cox (1964) and Montgomery (*Design and
Analysis of Experiments*, section 15.1.1) choose it: by maximizing the profile
likelihood of the fitted model, which is the same as minimizing the residual sum of
squares of the geometric-mean scaled response ``(y**lambda - 1) / (lambda * gm**(lambda - 1))``.
Choosing ``lambda`` to make the response's own distribution look normal, ignoring the
factors, is a different question: in a design with large effects the marginal
response is multimodal, and that ``lambda`` says nothing about the model's errors.

The interval for ``lambda`` is the set of powers whose residual sum of squares S(lambda)
stays below a critical value, and three conventions set that value:

- ``"likelihood"``: S_min exp(chi2_1 / n), the likelihood ratio's
  2 (L(lambda_hat) - L(lambda)) <= chi2(1), with n runs;
- ``"t"``: S_min (1 + t^2 / nu), with t on the model's nu residual degrees of freedom: the
  allowance for few degrees of freedom that Box, Hunter and Hunter (1978, section 7.8) and
  Montgomery (Equation 15.2) read their limits off with. It gives the wider interval;
- ``"chi2_residual"``: S_min exp(chi2_1 / nu), the likelihood ratio's rule with the nu residual
  degrees of freedom in place of the n runs, as Box and Draper (2007, Eq. 8.4.5) write it:
  ln S(lambda) - ln S(lambda_hat) <= chi2(1) / nu.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

#: The range of powers searched for the maximum-likelihood ``lambda``.
_LAMBDA_RANGE = (-3.0, 3.0)
#: Grid step for the profile; the maximum is then refined between grid points.
_LAMBDA_STEP = 0.001

#: Conventional powers, and the name of the transform each one gives.
_NAMED_POWERS = {0.5: "square root", 0.0: "log transform", -1.0: "inverse"}

#: The conventions for the interval of ``lambda``, as the module's text sets them out.
INTERVALS = ("likelihood", "t", "chi2_residual")


def _scaled_power(y: np.ndarray, lmbda: float, log_gm: float) -> np.ndarray:
    """Geometric-mean scaled Box-Cox transform, whose residual SS is comparable across ``lambda``."""
    log_y = np.log(y)
    if lmbda == 0.0:
        return np.exp(log_gm) * log_y
    return np.expm1(lmbda * log_y) / lmbda * np.exp((1.0 - lmbda) * log_gm)


@dataclass(frozen=True)
class _Profile:
    """SSE(lambda) of the scaled power over the searched range: its least value, where it is, and the grid's values."""

    lmbda: float
    s_min: float
    n_runs: int
    residual_df: int
    sse: Callable[[float], float]
    grid: np.ndarray
    values: np.ndarray


def _profile(y: np.ndarray, exog: np.ndarray) -> _Profile:
    """Return the profile of SSE(lambda) for the model ``exog``, its minimum refined between the grid's points."""
    y = np.asarray(y, dtype=float)
    exog = np.asarray(exog, dtype=float)
    log_gm = float(np.mean(np.log(y)))
    # An orthonormal basis of the model's column space (rank-deficient models too).
    u, singular, _ = np.linalg.svd(exog, full_matrices=False)
    basis = u[:, singular > singular.max(initial=0.0) * max(exog.shape) * np.finfo(float).eps]

    def sse(lmbda: float) -> float:
        z = _scaled_power(y, lmbda, log_gm)
        resid = z - basis @ (basis.T @ z)
        return max(float(resid @ resid), 1e-300)

    grid = np.round(np.arange(_LAMBDA_RANGE[0], _LAMBDA_RANGE[1] + _LAMBDA_STEP / 2, _LAMBDA_STEP), 6)
    values = np.array([sse(float(g)) for g in grid])
    best = int(np.argmin(values))
    lo = float(grid[max(best - 1, 0)])
    hi = float(grid[min(best + 1, len(grid) - 1)])
    refined = optimize.minimize_scalar(sse, bounds=(lo, hi), method="bounded")
    lmbda = float(refined.x) if refined.success and sse(float(refined.x)) <= values[best] else float(grid[best])
    return _Profile(lmbda, sse(lmbda), len(y), len(y) - basis.shape[1], sse, grid, values)


def check_alpha(alpha: float) -> None:
    """Raise ``ValueError`` unless ``alpha`` is a number strictly between 0 and 1."""
    if not (isinstance(alpha, numbers.Real) and not isinstance(alpha, bool) and 0 < alpha < 1):
        raise ValueError(f"alpha must be between 0 and 1; got {alpha!r}.")


def _critical_sse(
    s_min: float, n_runs: int, residual_df: int, alpha: float, interval: str, parameters: int = 1
) -> float:
    """Return the residual sum of squares that bounds the ``1 - alpha`` region, by the convention ``interval``.

    ``parameters`` is the number of powers chosen together: 1 for ``lambda``, 2 for the shifted family's
    ``(lambda, shift)``. The chi-square has that many degrees of freedom, and the ``"t"`` convention's
    ``t^2 / nu`` becomes ``parameters * F / nu``, F on ``parameters`` and ``nu`` degrees of freedom, which
    is the same for one power.
    """
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS}; got {interval!r}.")
    chi2 = float(stats.chi2.ppf(1 - alpha, df=parameters))
    if interval == "likelihood":
        return s_min * float(np.exp(chi2 / n_runs))
    nu = residual_df
    if nu < 1:
        raise ValueError(f"The {interval!r} interval needs residual degrees of freedom; the model leaves none.")
    if interval == "chi2_residual":
        return s_min * float(np.exp(chi2 / nu))
    return s_min * (1 + parameters * float(stats.f.ppf(1 - alpha, parameters, nu)) / nu)


def _limits(profile: _Profile, critical: float) -> tuple[float, float]:
    """Return the ends of ``{lambda : SSE(lambda) <= critical}``, each solved for between the grid points around it.

    An end the searched range cuts off stays at the range's end.
    """
    inside = np.flatnonzero(profile.values <= critical)
    if not inside.size:
        return profile.lmbda, profile.lmbda
    grid, first, last = profile.grid, int(inside[0]), int(inside[-1])

    def crossing(left: int) -> float:
        """Solve SSE(lambda) = critical between the grid's points ``left`` and ``left + 1``."""
        return float(optimize.brentq(lambda p: profile.sse(p) - critical, grid[left], grid[left + 1], xtol=1e-12))

    low = float(grid[0]) if first == 0 else crossing(first - 1)
    high = float(grid[-1]) if last == len(grid) - 1 else crossing(last)
    return min(low, profile.lmbda), max(high, profile.lmbda)


def box_cox_profile(
    y: np.ndarray, exog: np.ndarray, alpha: float = 0.05, interval: str = "likelihood"
) -> tuple[float, tuple[float, float]]:
    """Maximum-likelihood Box-Cox ``lambda`` for the model ``exog``, with its interval by the convention named.

    Parameters
    ----------
    y : numpy.ndarray
        The response, all values positive.
    exog : numpy.ndarray
        The model matrix the response is regressed on.
    alpha : float
        One minus the confidence level of the interval.
    interval : {"likelihood", "t", "chi2_residual"}
        The convention that sets the interval's critical sum of squares (see the module's text).

    Returns
    -------
    tuple[float, tuple[float, float]]
        ``lambda`` and its ``1 - alpha`` interval, the powers whose SSE(lambda) is at most the critical value,
        each end solved for, and clipped to the searched range of -3 to 3.

    Raises
    ------
    ValueError
        If ``alpha`` is not between 0 and 1, ``interval`` is not one of :data:`INTERVALS`, or ``interval`` is
        ``"t"`` or ``"chi2_residual"`` for a model that leaves no residual degrees of freedom.
    """
    check_alpha(alpha)
    profile = _profile(y, exog)
    critical = _critical_sse(profile.s_min, profile.n_runs, profile.residual_df, alpha, interval)
    return profile.lmbda, _limits(profile, critical)


#: Grid step in ``lambda`` for the shifted family's surface, whose least point is then refined.
_SURFACE_STEP = 0.01


def _surface(y: np.ndarray, basis: np.ndarray, lambdas: np.ndarray, shift: float) -> np.ndarray:
    """Return S(lambda, shift) at each of ``lambdas``: the residual SS of the scaled power of ``y + shift``.

    The scale is the geometric mean of ``y + shift``, so the transform's Jacobian is 1 at every
    ``(lambda, shift)`` and the sums of squares compare across both, as the likelihood does.
    """
    log_v = np.log(y + shift)[:, None]
    log_gm = float(np.mean(log_v))
    power = lambdas[None, :]
    nonzero = np.where(power == 0.0, 1.0, power)
    scaled = np.where(
        power == 0.0, np.exp(log_gm) * log_v, np.expm1(power * log_v) / nonzero * np.exp((1.0 - power) * log_gm)
    )
    resid = scaled - basis @ (basis.T @ scaled)
    return np.maximum(np.einsum("ij,ij->j", resid, resid), 1e-300)


def box_cox_shifted_profile(
    y: np.ndarray, exog: np.ndarray, shifts: Sequence[float], alpha: float = 0.05
) -> dict[str, Any]:
    """Choose the power and the shift of the shifted Box-Cox family together, with their joint region.

    The family is Box and Draper's (2007, Eq. 8.4.7), ``((y + shift)**lambda - 1) / lambda``. Each pair is
    judged by S(lambda, shift), the residual sum of squares of the model ``exog`` fitted to the scaled
    power, over ``lambda`` from -3 to 3 in steps of 0.01 and the ``shifts`` given; the least pair is then
    refined between the grid's points around it. A region holds the pairs whose S is at most a
    critical value, set by each convention as for one power (see the module's text), with a chi-square
    on 2 degrees of freedom, or F on 2 and nu for ``"t"``: the contours Box and Draper draw in their
    Figure 8.10. For two powers the ``"t"`` and ``"chi2_residual"`` bounds are the same number, as
    ``1 + 2 F / nu = alpha**(-2 / nu) = exp(chi2_2 / nu)``.

    Parameters
    ----------
    y : numpy.ndarray
        The response; every value plus every shift must be positive.
    exog : numpy.ndarray
        The model matrix the response is regressed on.
    shifts : Sequence[float]
        The shifts to search, at least two, in increasing order.
    alpha : float
        One minus the confidence level of the regions.

    Returns
    -------
    dict[str, Any]
        ``lambda`` and ``shift``, the least pair; ``sse``, its S, on ``residual_df`` degrees of freedom;
        ``confidence_level``; ``regions``, keyed by convention, each with its ``critical_sse`` and
        ``unshifted_inside``, whether some power with no shift is in the region (None when a response is
        0 or less, so no shift is not possible), or None for a convention on the residual degrees of
        freedom when the model leaves none; and ``lambdas``, ``shifts`` and ``sse_grid``, S at each shift
        (a row) and power (a column), to draw the regions' contours. A least pair at an end of ``shifts``
        says the range searched is too narrow.

    Raises
    ------
    ValueError
        If ``alpha`` is not between 0 and 1, ``shifts`` holds fewer than two values, is not
        increasing, or leaves a response plus a shift at 0 or less.
    """
    check_alpha(alpha)
    y = np.asarray(y, dtype=float)
    grid = np.asarray(shifts, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError(f"shifts must be two or more finite values in increasing order; got {list(shifts)!r}.")
    if y.min() + grid[0] <= 0:
        raise ValueError(
            f"Every response plus every shift must be positive: the least response is {y.min():g}, "
            f"so the shifts must be above {-y.min():g}; the first is {grid[0]:g}."
        )
    exog = np.asarray(exog, dtype=float)
    u, singular, _ = np.linalg.svd(exog, full_matrices=False)
    basis = u[:, singular > singular.max(initial=0.0) * max(exog.shape) * np.finfo(float).eps]
    lambdas = np.round(np.arange(_LAMBDA_RANGE[0], _LAMBDA_RANGE[1] + _SURFACE_STEP / 2, _SURFACE_STEP), 6)
    values = np.array([_surface(y, basis, lambdas, float(shift)) for shift in grid])
    row, column = (int(i) for i in np.unravel_index(int(np.argmin(values)), values.shape))

    def sse(pair: np.ndarray) -> float:
        return float(_surface(y, basis, pair[:1], float(pair[1]))[0])

    bounds = [
        (lambdas[max(column - 1, 0)], lambdas[min(column + 1, len(lambdas) - 1)]),
        (grid[max(row - 1, 0)], grid[min(row + 1, len(grid) - 1)]),
    ]
    start = np.array([lambdas[column], grid[row]])
    refined = optimize.minimize(sse, start, method="L-BFGS-B", bounds=bounds)
    best = refined.x if refined.success and sse(refined.x) <= values[row, column] else start
    s_min = sse(best)
    residual_df = len(y) - basis.shape[1]
    unshifted = None if y.min() <= 0 else _profile(y, exog).s_min
    regions: dict[str, Any] = {}
    for name in INTERVALS:
        try:
            critical = _critical_sse(s_min, len(y), residual_df, alpha, name, parameters=2)
        except ValueError:  # a convention on the residual df, for a model that leaves none
            regions[name] = None
            continue
        inside = None if unshifted is None else bool(unshifted <= critical)
        regions[name] = {"critical_sse": critical, "unshifted_inside": inside}
    return {
        "lambda": float(best[0]),
        "shift": float(best[1]),
        "sse": s_min,
        "residual_df": residual_df,
        "confidence_level": 1.0 - alpha,
        "regions": regions,
        "lambdas": [float(v) for v in lambdas],
        "shifts": [float(v) for v in grid],
        "sse_grid": values.tolist(),
    }


def box_cox_transform(y: np.ndarray, lmbda: float) -> np.ndarray:
    """Box-Cox transform ``(y**lambda - 1) / lambda`` (``log(y)`` at ``lambda = 0``), as scipy defines it."""
    y = np.asarray(y, dtype=float)
    if lmbda == 0.0:
        return np.log(y)
    return np.expm1(lmbda * np.log(y)) / lmbda


def _recommendation(lmbda: float, ci: tuple[float, float]) -> str:
    """Name the conventional transform the interval supports, preferring none at all."""
    low, high = ci
    if low <= 1.0 <= high:
        return "no transform (lambda = 1 is inside the confidence interval)"
    inside = [power for power in _NAMED_POWERS if low <= power <= high]
    if inside:
        return _NAMED_POWERS[min(inside, key=lambda power: abs(power - lmbda))]
    return f"power transform (lambda={lmbda:.3f})"


def _run_box_cox(
    design_df: pd.DataFrame,
    response_col: str,
    exog: np.ndarray | None = None,
    alpha: float = 0.05,
    shifts: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Box-Cox diagnostic: the model-based ``lambda``, its confidence interval and a recommendation.

    Parameters
    ----------
    design_df : pandas.DataFrame
        Data holding the (untransformed) response.
    response_col : str
        Name of the response column.
    exog : numpy.ndarray or None
        The fitted model's matrix. ``None`` uses an intercept alone, which reduces to
        choosing ``lambda`` from the response's own distribution.
    alpha : float
        One minus the confidence level of the interval for ``lambda``.
    shifts : Sequence[float] or None
        Shifts to search with the power, for the shifted family (:func:`box_cox_shifted_profile`).
        None (the default) chooses the power alone.

    Returns
    -------
    dict[str, Any]
        ``{"box_cox": {...}}`` with ``lambda``; ``lambda_ci``, the likelihood ratio's interval;
        ``confidence_level``; ``sse``, the least residual sum of squares of the scaled power, on
        ``residual_df`` degrees of freedom; ``intervals``, each convention's ``lambda_ci`` and its
        ``critical_sse``, keyed by name (``"t"`` and ``"chi2_residual"`` are None when the model
        leaves no residual degrees of freedom); ``transformed_values`` and ``recommendation``; and,
        with ``shifts``, ``shifted``, the power and the shift chosen together. Or an ``error``, beside
        ``shifted`` when a response is 0 or less and the shifts make every one positive.
    """
    y = np.asarray(design_df[response_col], dtype=float)
    model_matrix = np.ones((len(y), 1)) if exog is None else np.asarray(exog, dtype=float)
    shifted = {} if shifts is None else {"shifted": box_cox_shifted_profile(y, model_matrix, shifts, alpha)}

    if np.any(y <= 0):
        return {"box_cox": {"error": "Box-Cox requires all positive response values.", **shifted}}

    profile = _profile(y, model_matrix)
    intervals: dict[str, Any] = {}
    for name in INTERVALS:
        try:
            critical = _critical_sse(profile.s_min, profile.n_runs, profile.residual_df, alpha, name)
        except ValueError:  # a convention on the residual df, for a model that leaves none
            intervals[name] = None
            continue
        intervals[name] = {"lambda_ci": list(_limits(profile, critical)), "critical_sse": critical}
    ci = intervals["likelihood"]["lambda_ci"]

    return {
        "box_cox": {
            "lambda": profile.lmbda,
            "lambda_ci": ci,
            "confidence_level": 1.0 - alpha,
            "sse": profile.s_min,
            "residual_df": profile.residual_df,
            "intervals": intervals,
            "transformed_values": [float(v) for v in box_cox_transform(y, profile.lmbda)],
            "recommendation": _recommendation(profile.lmbda, (ci[0], ci[1])),
            **shifted,
        }
    }
