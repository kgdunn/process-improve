r"""Fit the results of an accelerated life test: the model a life test plan is made for.

:func:`analyze_life_test` fits the model of :mod:`~process_improve.experiments.designs_life_test` by
maximum likelihood. The natural logarithm of a unit's life is :math:`\mu(s) + \sigma \varepsilon`,
with :math:`\varepsilon` smallest-extreme-value for a Weibull life and standard normal for a lognormal
life, and

.. math::

    \mu(s) = \ln(\text{life at use}) - \sum_j b_j \, (g_j(s_j) - g_j(use_j))

A unit that fails at time :math:`t` contributes :math:`\ln \phi(z) - \ln \sigma - \ln t` to the
log-likelihood, with :math:`z = (\ln t - \mu) / \sigma`; one still running when its test stopped
contributes :math:`\ln S(z)` at its own censoring time. Each unit may stop at its own time.

The standard errors are from the observed information, the negative second derivatives of the
log-likelihood at the estimates. The intervals of the life at use, of ``sigma`` and of a quantile
of life are taken on the logarithm and carried back, so they stay positive.

The likelihood-ratio interval of a quantity holds each value at which the log-likelihood, maximised
over the other coefficients with the quantity held there, is within :math:`\chi^2_{1}(c) / 2` of its
maximum, for the confidence level :math:`c` (Meeker and Escobar 1998, section 8.3). With few
failures it is more accurate than the large-sample interval, and it need not be symmetric.

References
----------
Meeker, W. Q. and Escobar, L. A. (1998), Statistical Methods for Reliability Data, Wiley.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq, minimize
from scipy.special import log_ndtr, ndtri

from process_improve.experiments.designs_life_test import LIFE_DISTRIBUTIONS, _stresses, _transformed
from process_improve.experiments.designs_nonlinear import _is_number

#: The second derivative of the log-density of the standardised log life, and the first two of its log-survival.
_Derivatives = tuple[Callable[[np.ndarray], np.ndarray], ...]


def _normal_hazard(z: np.ndarray) -> np.ndarray:
    """Return phi(z) / (1 - Phi(z)), in logarithms so that it holds far in the upper tail."""
    return np.exp(-0.5 * z * z - 0.5 * math.log(2.0 * math.pi) - log_ndtr(-z))


_DERIVATIVES: dict[str, _Derivatives] = {
    "weibull": (lambda z: -np.exp(z), lambda z: -np.exp(z), lambda z: -np.exp(z)),
    "lognormal": (
        lambda z: -np.ones_like(z),
        lambda z: -_normal_hazard(z),
        lambda z: -_normal_hazard(z) * (_normal_hazard(z) - z),
    ),
}

#: The largest gradient, relative to the information, at which the fit counts as converged.
_CONVERGED = 1e-6


def analyze_life_test(
    data: pd.DataFrame,
    stresses: Mapping[str, Mapping[str, Any]],
    time: str = "time",
    failed: str = "failed",
    distribution: str = "weibull",
    quantile: float = 0.1,
    conflevel: float = 0.95,
) -> dict[str, Any]:
    """Fit the life-stress model to the units of an accelerated life test, failed and still running.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per unit: a column per stress, by its name, the ``time`` and ``failed``.
    stresses : mapping
        Each stress by name, as a mapping with ``"relationship"`` and ``"use"``, as for
        :func:`~process_improve.experiments.evaluate_life_test_plan`.
    time : str, default "time"
        The column with the time a unit failed, or the time its test stopped while it still ran.
    failed : str, default "failed"
        The column marking a unit that failed: 1 or True, and 0 or False for one still running.
    distribution : {"weibull", "lognormal"}, default "weibull"
        The distribution of life at one setting.
    quantile : float, default 0.1
        The fraction of the units that have failed by the life to estimate at the use conditions:
        0.1 is the life that 90% of the units reach.
    conflevel : float, default 0.95
        The confidence level of the intervals.

    Returns
    -------
    dict[str, Any]
        ``coefficients``, a DataFrame with a row for ``life_at_use``, each stress and ``sigma``, as
        :func:`~process_improve.experiments.accelerated_life_test_plan` names its planning values,
        and the columns ``estimate``, ``std_error``, ``ci_low`` and ``ci_high`` (the large-sample
        interval) and ``likelihood_ci_low`` and ``likelihood_ci_high`` (the likelihood-ratio
        interval); ``quantile_at_use``, the ``quantile`` of life at the use conditions with its
        ``estimate``, ``ci_low``, ``ci_high``, ``precision_factor`` (the interval runs from the
        estimate divided by it to the estimate times it), ``likelihood_ci_low`` and
        ``likelihood_ci_high``; ``covariance``, of the logarithm of the life at use, each stress's coefficient and
        ``sigma``, the order of the planning module's information; ``planning_values``, the
        estimates as a dict that the next plan takes; ``log_likelihood``; ``n_units``; and
        ``n_failures``.

    Raises
    ------
    ValueError
        If an argument is not one of those above, a column is missing, a time is not positive, a
        value of ``failed`` is not 0 or 1, the stresses take too few settings, fewer units failed than
        the model has coefficients, or the data do not determine every coefficient.

    See Also
    --------
    accelerated_life_test_plan : The plan of a test; ``planning_values`` from a pilot test plan the next.

    Examples
    --------
    Twelve units at two temperatures, a Weibull life; the test stopped at 1000 hours.

    >>> import pandas as pd
    >>> from process_improve.experiments import analyze_life_test
    >>> data = pd.DataFrame({
    ...     "temperature": [100] * 6 + [130] * 6,
    ...     "time": [310, 520, 690, 800, 1000, 1000, 95, 150, 210, 260, 330, 450],
    ...     "failed": [1, 1, 1, 1, 0, 0] + [1] * 6,
    ... })
    >>> fit = analyze_life_test(data, {"temperature": {"relationship": "arrhenius", "use": 50}})
    >>> fit["coefficients"]["estimate"].round(2).to_dict()
    {'life_at_use': 10836.9, 'temperature': 0.51, 'sigma': 0.44}

    With ten failures the likelihood-ratio interval of the coefficient is not symmetric: it reaches
    further above the estimate than the large-sample one does.

    >>> ends = ["ci_low", "ci_high", "likelihood_ci_low", "likelihood_ci_high"]
    >>> fit["coefficients"].loc["temperature", ends].round(2).tolist()
    [0.27, 0.76, 0.27, 0.83]
    """
    if not _is_number(conflevel) or not 0.0 < conflevel < 1.0:
        raise ValueError(f"conflevel must be a number between 0 and 1. Got {conflevel!r}.")
    if not isinstance(distribution, str) or distribution not in LIFE_DISTRIBUTIONS:
        raise ValueError(
            f"distribution must be one of {', '.join(map(repr, LIFE_DISTRIBUTIONS))}. Got {distribution!r}."
        )
    if not _is_number(quantile) or not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be a number between 0 and 1. Got {quantile!r}.")
    names, _, use = _stresses(stresses, ("use",))
    x, log_time, is_failure = _units(data, stresses, names, use[:, 0], (time, failed))
    n_coefficients = x.shape[1] + 1
    if is_failure.sum() < n_coefficients:
        raise ValueError(
            f"{int(is_failure.sum())} units failed: the model has {n_coefficients} coefficients, and needs as many "
            "failures at least."
        )
    theta = _maximised(x, log_time, is_failure, distribution)
    log_likelihood, _, hessian = _log_likelihood(theta, x, log_time, is_failure, distribution)
    # Scaled to a unit diagonal, so that the check does not depend on the units a stress is measured in.
    scale = np.sqrt(np.clip(np.diag(-hessian), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = -hessian / np.outer(scale, scale)
    if not np.isfinite(scaled).all() or np.linalg.eigvalsh(scaled).min() <= _UNDETERMINED:
        raise ValueError("The data do not determine every coefficient: too few units failed at some settings.")
    covariance = np.linalg.inv(scaled) / np.outer(scale, scale)
    # An interval past a float's range overflows, and an infinite life times an interval end that underflows
    # to 0 is NaN; _finite refuses both just below.
    with np.errstate(over="ignore", invalid="ignore"):
        summary = _summary(theta, covariance, names, (distribution, quantile, conflevel))
    if not _finite(summary):
        raise ValueError(
            "The use conditions are too far from the stresses tested for these data: the life at use, or its "
            "interval, is beyond the largest number a float holds. Test at stresses further apart, or nearer use."
        )
    _with_likelihood_intervals(summary, theta, (x, log_time, is_failure), (distribution, quantile, conflevel))
    return summary | {
        "log_likelihood": float(log_likelihood),
        "n_units": len(log_time),
        "n_failures": int(is_failure.sum()),
    }


#: The smallest eigenvalue of the information, scaled to a unit diagonal, at which the data determine the coefficients.
_UNDETERMINED = 1e-10


def _finite(summary: dict[str, Any]) -> bool:
    """Say whether every estimate and limit of a summary is a finite number."""
    numbers = [summary["coefficients"].to_numpy(dtype=float), list(summary["quantile_at_use"].values())]
    return all(np.isfinite(values).all() for values in numbers)


def _numbers(values: pd.Series) -> np.ndarray:
    """Return a column as floats, NaN where a value is not a number."""
    try:
        return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    except OverflowError:  # pandas raises, even when told to coerce, on an integer too large for a float
        return np.full(len(values), np.nan)


def _units(
    data: pd.DataFrame,
    stresses: Mapping[str, Mapping[str, Any]],
    names: list[str],
    use: np.ndarray,
    columns: tuple[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each unit's row of the model, the logarithm of its time and whether it failed, checked."""
    time, failed = columns
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a DataFrame with one row per unit.")
    wanted = [*names, time, failed]
    if len(set(wanted)) < len(wanted):
        raise ValueError(f"time ({time!r}), failed ({failed!r}) and each stress need a column of their own.")
    missing = [column for column in wanted if column not in data.columns]
    if missing:
        raise ValueError(f"data has no column {', '.join(map(repr, missing))}.")
    twice = [column for column in wanted if (data.columns == column).sum() > 1]
    if twice:
        raise ValueError(f"data has more than one column named {twice[0]!r}.")
    if data[time].dtype.kind in "mM":
        raise ValueError(f"Every value of {time!r} must be a positive number, not a date or a duration.")
    times = _numbers(data[time])
    if not (np.isfinite(times) & (times > 0)).all():
        raise ValueError(f"Every value of {time!r} must be a positive number.")
    is_failure = _numbers(data[failed])
    if not np.isin(is_failure, (0.0, 1.0)).all():
        raise ValueError(f"Every value of {failed!r} must be 0 or 1, or a boolean.")
    transformed = [_transformed(name, stresses[name]["relationship"], _numbers(data[name])) for name in names]
    x = np.column_stack([np.ones(len(times)), *[-(g - at) for g, at in zip(transformed, use, strict=True)]])
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError(
            "The stresses take too few settings to estimate a coefficient for each: one stress needs two levels, "
            "and two stresses need settings that do not lie on a line."
        )
    return x, np.log(times), is_failure == 1.0


def _log_likelihood(
    theta: np.ndarray, x: np.ndarray, log_time: np.ndarray, is_failure: np.ndarray, distribution: str
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return the log-likelihood with its gradient and second derivatives, in the coefficients and ``sigma``."""
    beta, sigma = theta[:-1], theta[-1]
    z = (log_time - x @ beta) / sigma
    standard, (density_2, survival_1, survival_2) = LIFE_DISTRIBUTIONS[distribution], _DERIVATIVES[distribution]
    f, c = is_failure, ~is_failure
    value = (
        standard.log_density(z[f]).sum()
        - f.sum() * math.log(sigma)
        - log_time[f].sum()
        + standard.log_survival(z[c]).sum()
    )
    first, second = np.empty_like(z), np.empty_like(z)  # the log-likelihood's derivatives in z
    first[f], second[f] = standard.score(z[f]), density_2(z[f])
    first[c], second[c] = survival_1(z[c]), survival_2(z[c])
    gradient = np.r_[-(x.T @ first), -(first @ z) - f.sum()] / sigma
    hessian = np.empty((len(theta), len(theta)))
    hessian[:-1, :-1] = (x.T * second) @ x
    hessian[:-1, -1] = hessian[-1, :-1] = x.T @ (second * z + first)
    hessian[-1, -1] = second @ z**2 + 2.0 * first @ z + f.sum()
    return float(value), gradient, hessian / sigma**2


def _maximised(x: np.ndarray, log_time: np.ndarray, is_failure: np.ndarray, distribution: str) -> np.ndarray:
    """Return the maximum-likelihood coefficients and ``sigma``, found in the logarithm of ``sigma``."""

    def negative(phi: np.ndarray) -> tuple[float, np.ndarray]:
        theta = np.r_[phi[:-1], math.exp(phi[-1])]
        value, gradient, _ = _log_likelihood(theta, x, log_time, is_failure, distribution)
        return -value, -np.r_[gradient[:-1], theta[-1] * gradient[-1]]

    def curvature(phi: np.ndarray) -> np.ndarray:
        theta = np.r_[phi[:-1], math.exp(phi[-1])]
        _, gradient, hessian = _log_likelihood(theta, x, log_time, is_failure, distribution)
        scale = np.r_[np.ones(len(phi) - 1), theta[-1]]
        hessian = hessian * np.outer(scale, scale)
        hessian[-1, -1] += theta[-1] * gradient[-1]
        return -hessian

    # The least-squares line through every unit's log time, a start that the censored units pull low.
    beta, *_ = np.linalg.lstsq(x, log_time, rcond=None)
    spread = float(np.std(log_time - x @ beta))
    start = np.r_[beta, math.log(max(spread, 0.1))]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):  # a fit that runs away is refused below
        try:
            result = minimize(negative, start, jac=True, hess=curvature, method="trust-exact", options={"gtol": 1e-10})
            theta = np.r_[result.x[:-1], math.exp(result.x[-1])]
            _, gradient, hessian = _log_likelihood(theta, x, log_time, is_failure, distribution)
            step = np.linalg.lstsq(-hessian, gradient, rcond=None)[0]
            converged = bool(np.isfinite(theta).all() and abs(step @ gradient) <= _CONVERGED)
        except (ValueError, np.linalg.LinAlgError):
            converged = False
    if not converged:
        raise ValueError(
            "The fit did not converge: the likelihood has no maximum in reach, as when the units at each setting all "
            "failed at one time."
        )
    return theta


def _summary(
    theta: np.ndarray, covariance: np.ndarray, names: list[str], settings: tuple[str, float, float]
) -> dict[str, Any]:
    """Return the estimates on the scales the plans use, their intervals, and the quantile of life at use."""
    distribution, quantile, conflevel = settings
    z = float(ndtri(0.5 + conflevel / 2.0))
    error = np.sqrt(np.diag(covariance))
    log_life, coefficients, sigma = theta[0], theta[1:-1], theta[-1]
    life = float(np.exp(log_life))
    table = pd.DataFrame(
        {
            "estimate": [life, *coefficients, sigma],
            "std_error": [life * error[0], *error[1:-1], error[-1]],
            "ci_low": [life * np.exp(-z * error[0]), *(coefficients - z * error[1:-1]), sigma],
            "ci_high": [life * np.exp(z * error[0]), *(coefficients + z * error[1:-1]), sigma],
        },
        index=pd.Index(["life_at_use", *names, "sigma"], name="coefficient"),
    )
    spread = float(np.exp(z * error[-1] / sigma))  # sigma's interval, on its logarithm
    table.loc["sigma", ["ci_low", "ci_high"]] = [sigma / spread, sigma * spread]
    contrast = np.zeros(len(theta))
    contrast[0], contrast[-1] = 1.0, LIFE_DISTRIBUTIONS[distribution].quantile(quantile)
    log_quantile, factor = contrast @ theta, float(np.exp(z * math.sqrt(contrast @ covariance @ contrast)))
    at_use = float(np.exp(log_quantile))
    labels = ["log_life_at_use", *names, "sigma"]
    return {
        "coefficients": table,
        "quantile_at_use": {
            "quantile": float(quantile),
            "estimate": at_use,
            "ci_low": at_use / factor,
            "ci_high": at_use * factor,
            "precision_factor": factor,
        },
        "covariance": pd.DataFrame(covariance, index=labels, columns=labels),
        "planning_values": {"life_at_use": life, "sigma": float(sigma)}
        | {name: float(b) for name, b in zip(names, coefficients, strict=True)},
    }


#: How many times the search for an end of a likelihood-ratio interval doubles its step before it calls the end open.
_DOUBLINGS = 12


def _with_likelihood_intervals(
    summary: dict[str, Any],
    theta: np.ndarray,
    units: tuple[np.ndarray, np.ndarray, np.ndarray],
    settings: tuple[str, float, float],
) -> None:
    """Add the likelihood-ratio interval of each coefficient and of the quantile at use to ``summary``.

    Each quantity is a coordinate of the coefficients with ``sigma`` on its logarithm, or, for the
    quantile, the logarithm of the life at use moved to the quantile, ``log life + sigma * z_p``.
    Its interval holds the values at which the profile log-likelihood is within half the chi-square
    quantile of its maximum. Each end is bracketed by a step of two large-sample standard errors,
    doubled until the profile falls below that, and then found by Brent's method. An end the
    likelihood never falls below is infinite (zero on a scale of logarithms).
    """
    distribution, quantile, conflevel = settings
    x, log_time, is_failure = units
    z_p = LIFE_DISTRIBUTIONS[distribution].quantile(quantile)
    phi = np.r_[theta[:-1], math.log(theta[-1])]
    peak, _, _ = _log_likelihood(theta, x, log_time, is_failure, distribution)
    drop = float(stats.chi2.ppf(conflevel, 1)) / 2.0
    covariance = summary["covariance"].to_numpy()
    jacobian = np.diag(np.r_[np.ones(len(phi) - 1), 1.0 / theta[-1]])  # from the coefficients and sigma to phi
    phi_covariance = jacobian @ covariance @ jacobian
    names = list(summary["coefficients"].index)
    summary["coefficients"][["likelihood_ci_low", "likelihood_ci_high"]] = np.nan
    with np.errstate(over="ignore"):  # an end past e**709 on a scale of logarithms is infinite
        for index, name in enumerate(names):
            low, high = _likelihood_ends(index, 0.0, phi, phi_covariance, (peak - drop, units, distribution))
            on_log = name in ("life_at_use", "sigma")
            summary["coefficients"].loc[name, ["likelihood_ci_low", "likelihood_ci_high"]] = (
                np.exp([low, high]) if on_log else [low, high]
            )
        low, high = np.exp(_likelihood_ends(0, z_p, phi, phi_covariance, (peak - drop, units, distribution)))
    summary["quantile_at_use"] |= {"likelihood_ci_low": float(low), "likelihood_ci_high": float(high)}


def _likelihood_ends(
    index: int,
    z_p: float,
    phi: np.ndarray,
    covariance: np.ndarray,
    problem: tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray], str],
) -> tuple[float, float]:
    """Return the ends of the likelihood-ratio interval of ``phi[index] + z_p * sigma`` (z_p is 0 but for the quantile).

    ``problem`` holds the log-likelihood the ends fall to, the units and the distribution.
    """
    floor, (x, log_time, is_failure), distribution = problem
    others = np.arange(len(phi)) != index
    contrast = np.zeros(len(phi))
    contrast[index] = 1.0
    contrast[-1] += z_p * math.exp(phi[-1])  # sigma = exp(phi[-1]) moves the quantity by z_p * sigma per unit
    variance = float(contrast @ covariance @ contrast)
    estimate = phi[index] + z_p * math.exp(phi[-1])
    # Each fit starts where the large-sample estimates move the others with the quantity, which makes the profile a
    # function of the value alone, and works in standard errors about there, so a stress's units do not matter.
    slope = (covariance @ contrast)[others] / variance
    error = np.sqrt(np.diag(covariance))[others]

    def profile(value: float) -> float:
        """Return the log-likelihood maximised over the others with the quantity held at ``value``."""

        def negative(standard: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            full = np.insert(phi[others] + slope * (value - estimate) + error * standard, index, value)
            # A trial step can reach a log sigma far outside the interval; clamped there, sigma stays a positive
            # float, the likelihood comes back non-finite or far below the floor, and trust-exact refuses the step.
            sigma = math.exp(min(max(full[-1], -700.0), 700.0))
            full[index] -= z_p * sigma
            theta = np.r_[full[:-1], sigma]
            log_likelihood, gradient, hessian = _log_likelihood(theta, x, log_time, is_failure, distribution)
            scale = np.r_[np.ones(len(phi) - 1), sigma]  # from theta to phi
            gradient, hessian = gradient * scale, hessian * np.outer(scale, scale)
            hessian[-1, -1] += gradient[-1]
            moved = np.eye(len(phi))[:, others]  # d phi / d the others
            moved[index, -1] -= z_p * sigma  # the coordinate held moves with sigma, to keep the quantity
            free = moved.T @ hessian @ moved
            free[-1, -1] -= z_p * sigma * gradient[index]
            return -log_likelihood, -error * (moved.T @ gradient), -free * np.outer(error, error)

        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            found = minimize(
                lambda s: negative(s)[:2],
                np.zeros(len(error)),
                jac=True,
                hess=lambda s: negative(s)[2],
                method="trust-exact",
                options={"gtol": 1e-9},
            )
        return -float(found.fun)

    def gap(value: float) -> float:
        """Return the profile less the floor: positive inside the interval, and a value out of reach far below it."""
        return max(profile(value) - floor, -1e300)

    half_width = 2.0 * math.sqrt(variance)
    ends = []
    for sign in (-1.0, 1.0):
        inside, step = 0.0, half_width  # the estimate is inside: the profile is at its maximum there
        for _ in range(_DOUBLINGS):
            if gap(estimate + sign * step) < 0:
                ends.append(brentq(gap, estimate + sign * inside, estimate + sign * step, xtol=1e-10 * half_width))
                break
            inside, step = step, 2 * step
        else:
            ends.append(sign * math.inf)
    return ends[0], ends[1]
