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

The likelihood is -n/2 ln S(lambda), and S is the squared length of nu numbers, the residuals in the
nu dimensions the model leaves. With nu = 0 it is zero at every power. With nu = 1 it is the square of
one number, which passes through zero at some power as a rule: the likelihood has no maximum there, and
the power says only where that number vanishes. A curve in two dimensions or more passes beside the
origin, so S has a least value above zero. Choosing one power therefore needs nu >= 2, and choosing a
power and a shift, a surface of two parameters, nu >= 3. In runs simulated from a log-linear model, the
``"t"`` interval of 95% holds the true power in 95% of cases at nu = 2 and in 51% at nu = 1, where
half of the likelihood ratio's intervals have no width (#1969).
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._shared import fits_exactly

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


#: What to do when the runs cannot choose a power.
_REMEDY = "Fit a smaller model or add runs, or name the transform, such as transform='log' or ('box_cox', lambda)."


def _no_choice(residual_df: int, parameters: int, *, exact: bool) -> str | None:
    """Say why the runs cannot choose this many ``parameters`` of the transform, or return None when they can.

    See the module's text for the least residual degrees of freedom, one more than the parameters.
    """
    if residual_df <= parameters:
        chosen = "a power" if parameters == 1 else "a power and a shift"
        return (
            f"The model leaves {residual_df} residual degree{'' if residual_df == 1 else 's'} of freedom, and choosing "
            f"{chosen} by the likelihood needs {parameters + 1} or more: with fewer, some choice takes the residuals "
            f"to zero whatever the responses are. {_REMEDY}"
        )
    if exact:
        return (
            "The model fits every run exactly on the transformed scale, so no residual is left to choose "
            f"a power by. {_REMEDY}"
        )
    return None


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
    exact: bool

    @property
    def withheld(self) -> str | None:
        """Why the runs cannot choose a power, as the analysis, the transform and the plot say; None when they can."""
        return _no_choice(self.residual_df, 1, exact=self.exact)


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
    scaled = _scaled_power(y, lmbda, log_gm)
    exact = fits_exactly(scaled - basis @ (basis.T @ scaled), scaled)
    return _Profile(lmbda, sse(lmbda), len(y), len(y) - basis.shape[1], sse, grid, values, exact)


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
    ``t^2 / nu`` becomes ``parameters * F / nu``, F on ``parameters`` and ``nu`` degrees of freedom.
    """
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS}; got {interval!r}.")
    chi2 = float(stats.chi2.ppf(1 - alpha, df=parameters))
    if interval == "likelihood":
        return s_min * float(np.exp(chi2 / n_runs))
    nu = residual_df
    if interval == "chi2_residual":
        return s_min * float(np.exp(chi2 / nu))
    if parameters == 1:  # t^2 is F on 1 and nu, which the books print as t
        return s_min * (1 + float(stats.t.ppf(1 - alpha / 2, nu)) ** 2 / nu)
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
        If ``alpha`` is not between 0 and 1, ``interval`` is not one of :data:`INTERVALS`, or the runs cannot
        choose a power: the model leaves fewer than two residual degrees of freedom, or fits every run exactly.
    """
    check_alpha(alpha)
    profile = _profile(y, exog)
    if profile.withheld:
        raise ValueError(profile.withheld)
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


def _check_shifts(y: np.ndarray, shifts: Sequence[float]) -> np.ndarray:
    """Return ``shifts`` as an array, or raise ``ValueError`` for shifts the search cannot use on ``y``."""
    grid = np.asarray(shifts, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError(f"shifts must be two or more finite values in increasing order; got {shifts!r}.")
    if y.min() + grid[0] <= 0:
        raise ValueError(
            f"Every response plus every shift must be positive: the least response is {y.min():g}, "
            f"so the shifts must be above {-y.min():g}; the first is {grid[0]:g}."
        )
    # Past about a million times the response's range, y + shift keeps too few digits of the differences
    # between the runs, and S is rounding.
    limit = 1e6 * float(np.ptp(y)) - float(y.max())
    if np.ptp(y) > 0 and grid[-1] > limit:
        raise ValueError(
            f"The shifts must be at most {limit:g}, a million times the response's range: y + shift then "
            f"keeps the differences between the runs. The last is {grid[-1]:g}."
        )
    return grid


def _least_power(y: np.ndarray, basis: np.ndarray, lambdas: np.ndarray, shift: float) -> tuple[float, float]:
    """Return the power of least S at ``shift``, refined between the grid's powers around it, and that S."""
    values = _surface(y, basis, lambdas, shift)
    column = int(np.argmin(values))
    refined = optimize.minimize_scalar(
        lambda power: float(_surface(y, basis, np.array([power]), shift)[0]),
        bounds=(float(lambdas[max(column - 1, 0)]), float(lambdas[min(column + 1, len(lambdas) - 1)])),
        method="bounded",
    )
    if refined.fun < values[column]:
        return float(refined.x), float(refined.fun)
    return float(lambdas[column]), float(values[column])


def _least_shift(
    y: np.ndarray, basis: np.ndarray, lambdas: np.ndarray, grid: np.ndarray, profile: np.ndarray
) -> tuple[float, str | None]:
    """Return the shift whose least S over ``lambda`` is least, and the end of ``grid`` it is at, if it is at one.

    ``profile`` is the least S over ``lambda`` at each shift of ``grid``. Each of its local minima, an end
    included, is refined between its neighbouring shifts. A minimum inside the range wins over an end, even
    a lower one: S falls to 0 as the shift nears minus the least response, so a least value at the lower
    end is that limit and not a fit.
    """
    span = float(grid[-1] - grid[0])
    lower = np.r_[np.inf, profile[:-1]]
    upper = np.r_[profile[1:], np.inf]
    found = []
    for row in (int(i) for i in np.flatnonzero((profile <= lower) & (profile <= upper))):
        low, high = float(grid[max(row - 1, 0)]), float(grid[min(row + 1, len(grid) - 1)])
        refined = optimize.minimize_scalar(
            lambda shift: _least_power(y, basis, lambdas, shift)[1],
            bounds=(low, high),
            method="bounded",
            options={"xatol": 1e-9 * span},
        )
        better = refined.fun < profile[row]
        shift, value = (float(refined.x), float(refined.fun)) if better else (float(grid[row]), float(profile[row]))
        end = "lower" if shift - grid[0] <= 1e-6 * span else "upper" if grid[-1] - shift <= 1e-6 * span else None
        found.append((end is not None, value, shift, end))
    _, _, shift, end = min(found, key=lambda candidate: candidate[:2])
    return shift, end


def box_cox_shifted_profile(
    y: np.ndarray, exog: np.ndarray, shifts: Sequence[float], alpha: float = 0.05
) -> dict[str, Any]:
    """Choose the power and the shift of the shifted Box-Cox family together, with their joint region.

    The family is Box and Draper's (2007, Eq. 8.4.7), ``((y + shift)**lambda - 1) / lambda``. Each pair is
    judged by S(lambda, shift), the residual sum of squares of the model ``exog`` fitted to the scaled
    power, so that ``-n/2 log S`` is the log-likelihood. S is computed over ``lambda`` from -3 to 3 in
    steps of 0.01 and the ``shifts`` given; the least S over ``lambda`` is then minimised over the shift
    around each of its least values on the grid, with ``lambda`` free in -3 to 3.

    The likelihood has no maximum as the shift nears minus the least response, where S falls to 0, so
    the pair chosen is the least minimum inside the range of ``shifts``, which is the one Box and Draper
    read off their contours. With none inside, the pair is at an end, ``at_end`` names it, and there are
    no regions: widen the range at an upper end, or move the lower end up.

    A region holds the pairs whose S is at most a critical value, set by each convention as for one
    power (see the module's text), with a chi-square on 2 degrees of freedom, or F on 2 and nu for
    ``"t"``: the contours of Box and Draper's Figure 8.10. For two parameters the ``"t"`` and
    ``"chi2_residual"`` bounds are the same number, as ``1 + 2 F / nu = alpha**(-2 / nu) =
    exp(chi2_2 / nu)``. ``unshifted_inside`` reads the region as the figure does: whether some power with
    no shift is in it. That is a test of no shift on 2 degrees of freedom, so it keeps a shift of 0 more
    often than the likelihood-ratio test of the shift alone, on 1.

    Parameters
    ----------
    y : numpy.ndarray
        The response; every value plus every shift must be positive.
    exog : numpy.ndarray
        The model matrix the response is regressed on.
    shifts : Sequence[float]
        The shifts to search, at least two, in increasing order, and at most a million times the
        response's range.
    alpha : float
        One minus the confidence level of the regions.

    Returns
    -------
    dict[str, Any]
        ``lambda`` and ``shift``, the pair chosen; ``sse``, its S, on ``residual_df`` degrees of freedom;
        ``at_end``, ``"lower"`` or ``"upper"`` when the pair is at that end of ``shifts``, or None;
        ``confidence_level``; ``regions``, keyed by convention, each with its ``critical_sse`` and
        ``unshifted_inside`` (None when a response is 0 or less, so no shift is not possible), and None as a
        whole with ``at_end``; and ``lambdas``, ``shifts`` and ``sse_grid``, S at each shift (a row) and power
        (a column), to draw the regions' contours. When the runs cannot choose a pair, as the model leaves
        fewer than three residual degrees of freedom or fits every run exactly, ``lambda``, ``shift``,
        ``sse``, ``at_end`` and ``regions`` are None and a ``note`` says why.

    Raises
    ------
    ValueError
        If ``alpha`` is not between 0 and 1, ``shifts`` holds fewer than two values, is not increasing,
        leaves a response plus a shift at 0 or less or is past a million times the response's range, or
        S is not finite on the grid.
    """
    check_alpha(alpha)
    y = np.asarray(y, dtype=float)
    grid = _check_shifts(y, shifts)
    exog = np.asarray(exog, dtype=float)
    u, singular, _ = np.linalg.svd(exog, full_matrices=False)
    basis = u[:, singular > singular.max(initial=0.0) * max(exog.shape) * np.finfo(float).eps]
    lambdas = np.round(np.arange(_LAMBDA_RANGE[0], _LAMBDA_RANGE[1] + _SURFACE_STEP / 2, _SURFACE_STEP), 6)
    with np.errstate(over="ignore", invalid="ignore"):  # an overflow is refused just below
        values = np.array([_surface(y, basis, lambdas, float(shift)) for shift in grid])
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"S overflows at the shift {grid[~np.isfinite(values).all(axis=1)][0]:g}: start the shifts further "
            f"above {-y.min():g}."
        )
    shift, at_end = _least_shift(y, basis, lambdas, grid, values.min(axis=1))
    power, s_min = _least_power(y, basis, lambdas, shift)
    residual_df = len(y) - basis.shape[1]
    scaled = _scaled_power(y + shift, power, float(np.mean(np.log(y + shift))))
    reason = _no_choice(residual_df, 2, exact=fits_exactly(scaled - basis @ (basis.T @ scaled), scaled))
    unshifted = None if y.min() <= 0 else _least_power(y, basis, lambdas, 0.0)[1]
    drawn = {
        "lambdas": [float(v) for v in lambdas],
        "shifts": [float(v) for v in grid],
        "sse_grid": values.tolist(),
    }
    if reason:
        withheld = dict.fromkeys(("lambda", "shift", "sse", "at_end", "regions"))
        return {**withheld, "residual_df": residual_df, "confidence_level": 1.0 - alpha, "note": reason, **drawn}
    regions: dict[str, Any] = {}
    for name in INTERVALS:
        critical = _critical_sse(s_min, len(y), residual_df, alpha, name, parameters=2)
        inside = None if unshifted is None else bool(unshifted <= critical)
        regions[name] = {"critical_sse": critical, "unshifted_inside": inside}
    return {
        "lambda": power,
        "shift": shift,
        "sse": s_min,
        "residual_df": residual_df,
        "at_end": at_end,
        "confidence_level": 1.0 - alpha,
        "regions": None if at_end else regions,
        **drawn,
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
        ``critical_sse``, keyed by name; ``transformed_values`` and ``recommendation``; and,
        with ``shifts``, ``shifted``, the power and the shift chosen together. When the runs cannot
        choose a power, as the model leaves fewer than two residual degrees of freedom or fits every
        run exactly, each of these but the level and ``residual_df`` is None (``intervals`` one None
        for each convention), and a ``note`` says why. Or an ``error``, beside ``shifted`` when a
        response is 0 or less and the shifts make every one positive.
    """
    y = np.asarray(design_df[response_col], dtype=float)
    model_matrix = np.ones((len(y), 1)) if exog is None else np.asarray(exog, dtype=float)
    shifted = {} if shifts is None else {"shifted": box_cox_shifted_profile(y, model_matrix, shifts, alpha)}

    if np.any(y <= 0):
        return {"box_cox": {"error": "Box-Cox requires all positive response values.", **shifted}}

    profile = _profile(y, model_matrix)
    if profile.withheld:
        withheld = dict.fromkeys(("lambda", "lambda_ci", "sse", "transformed_values", "recommendation"))
        kept = {"confidence_level": 1.0 - alpha, "residual_df": profile.residual_df}
        return {
            "box_cox": {**withheld, **kept, "intervals": dict.fromkeys(INTERVALS), "note": profile.withheld, **shifted}
        }
    intervals: dict[str, Any] = {}
    for name in INTERVALS:
        critical = _critical_sse(profile.s_min, profile.n_runs, profile.residual_df, alpha, name)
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
