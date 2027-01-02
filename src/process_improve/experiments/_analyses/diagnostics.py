# (c) Kevin Dunn. MIT License.
"""Residual diagnostics: normality, independence, homoscedasticity (ENG-02)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.stats.stattools import durbin_watson

from process_improve._linalg import is_negligible
from process_improve.univariate.classical import autocorrelation

from ._shared import fits_exactly

logger = logging.getLogger(__name__)

#: The run-order check when it is not run: no order known, or no residual to check.
_NOT_IN_RUN_ORDER: dict[str, Any] = {
    "known": False,
    "lag1_autocorrelation": None,
    "std_error": None,
    "p_value": None,
    "durbin_watson": None,
    "serially_dependent": None,
    "positions": None,
}


def run_order_positions(run_order: pd.Series | Sequence[object], n_runs: int) -> np.ndarray | None:
    """Return each run's position in run order, or None unless ``run_order`` gives ``n_runs`` distinct numbers.

    Missing, non-numeric, infinite or repeated values, or a different number of them, do not give
    the order the runs were made in.
    """
    order = pd.to_numeric(pd.Series(run_order), errors="coerce").to_numpy(float)
    if len(order) != n_runs or not np.isfinite(order).all() or len(np.unique(order)) < len(order):
        return None
    return order


def _known_order(run_order: pd.Series | Sequence[object] | None, n_runs: int) -> dict[str, Any]:
    """Return ``known`` and ``positions`` of the run-order check: whether ``run_order`` is usable, and its numbers."""
    order = None if run_order is None else run_order_positions(run_order, n_runs)
    return {"known": order is not None, "positions": None if order is None else order.tolist()}


def _in_run_order(
    residuals: np.ndarray, run_order: pd.Series | Sequence[float] | None, exog: np.ndarray
) -> tuple[dict[str, Any], str | None]:
    """Return the residuals' lag-1 autocorrelation and Durbin-Watson statistic in run order, and a note.

    The run order is known when ``run_order`` gives each residual a distinct number; the
    residuals are sorted on it. Otherwise the check is not run. Without a ``run_order`` there
    is no note: ``known`` says so, and a note on every such fit would say nothing new. A
    ``run_order`` that cannot be used (missing, non-numeric or repeated values) gets a note,
    as the caller meant to give one.

    Parameters
    ----------
    residuals : numpy.ndarray
        The residuals, in the rows' order.
    run_order : pandas.Series, Sequence[float] or None
        Each residual's position in the run order, or ``None`` when it is not known.
    exog : numpy.ndarray
        The model matrix, in the rows' order.

    Returns
    -------
    tuple[dict[str, Any], str or None]
        The ``run_order`` entry of the diagnostics, and the note to report, if any.
    """
    if run_order is None:
        return dict(_NOT_IN_RUN_ORDER), None
    order = run_order_positions(run_order, len(residuals))
    if order is None:
        return dict(_NOT_IN_RUN_ORDER), (
            "The RunOrder column has missing, non-numeric, infinite or repeated values, so it does not give the "
            "order the runs were made in: durbin_watson is worked in the rows' order, and the residuals are not "
            "checked for serial dependence in run order."
        )
    made = np.argsort(order, kind="stable")
    in_order = residuals[made]
    if np.ptp(in_order) == 0:  # residuals without spread have no autocorrelation (0/0)
        return {**_NOT_IN_RUN_ORDER, "known": True, "positions": order.tolist()}, None
    found = autocorrelation(in_order.tolist(), lags=1)
    r1, std_error = found["autocorrelation"][0], found["std_error"]
    # Box, Hunter and Hunter (1978) randomize the run order because successive runs of a process are
    # often serially correlated (r1 = -0.29 in their record of 210 yields, p. 63), and randomizing is
    # what lets the runs be analyzed as if they were independent. For independent errors r1 has a
    # standard error of about 1/sqrt(N) (p. 587), so |r1| > 2/sqrt(N) is about the 5% level.
    dependent = abs(r1) > 2 * std_error
    check = {
        "known": True,
        "lag1_autocorrelation": r1,
        "std_error": std_error,
        "p_value": _p_value_on_these_runs(exog[made], abs(r1), _lag_one, in_order=True),
        "durbin_watson": float(durbin_watson(in_order)),
        "serially_dependent": bool(dependent),
        "positions": order.tolist(),
    }
    note = (
        f"In run order the residuals have a lag-1 autocorrelation of {r1:.2f}, more than twice its standard error "
        f"1/sqrt({len(in_order)}) = {std_error:.2f}: successive runs look serially dependent, as from a drift or a "
        "shift in the process, and the tests, which take the runs as independent, may mislead. Plot the residuals "
        "against run order; if the runs were not made in a randomized order, a drift can also bias the effects."
    )
    return check, note if dependent else None


def _as_json(label: object) -> object:
    """Return ``label`` as JSON writes it: a number or text as it is, anything else (a ``Timestamp``, NaN) as text."""
    if isinstance(label, np.generic):  # a numpy number in an index of objects is still a number
        label = label.item()
    if label is None or isinstance(label, str | int) or (isinstance(label, float) and np.isfinite(label)):
        return label
    return str(label)


def _run_labels(index: pd.Index) -> tuple[list[Any], str | None]:
    """Return each run's row label in the data, and a note when a label names more than one run.

    The data's own labels, not positions among the fitted runs, so that a run left out (a missing
    response) does not shift the runs after it. A label that JSON cannot write (a ``Timestamp`` of
    a ``DatetimeIndex``, a tuple of a ``MultiIndex``, NaN) is given as its text, so that the results
    pass to a tool and can be stored.
    """
    labels = [_as_json(label) for label in index.tolist()]
    if len(set(labels)) == len(labels):
        return labels, None
    return labels, (
        "The data's index repeats a row label, so a run label in run_labels can name more than one run: give the "
        "data one label per run, for example with data.reset_index(drop=True)."
    )


#: The most responses of pure noise a statistic of the residuals is compared with: a p-value of 0.05 is then
#: known to 0.002. Many runs take fewer, down to a tenth of this, to draw about ten million numbers at most.
_NULL_DRAWS = 10_000
#: The draws stop early once this many statistics are as large as the response's: the p-value is then known to
#: a twentieth of itself, and is well above any level a test is made at unless most of the draws were needed.
_NULL_AS_LARGE = 400


def _orthonormal(columns: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis of the space ``columns`` span, each scaled to unit length for the rank."""
    lengths = np.linalg.norm(columns, axis=0)
    u, sizes, _ = np.linalg.svd(columns / np.where(lengths > 0, lengths, 1.0), full_matrices=False)
    return u[:, sizes > sizes.max(initial=0.0) * max(columns.shape) * np.finfo(float).eps]


def _koenker(residuals: np.ndarray, basis: np.ndarray) -> np.ndarray | None:
    """Return Koenker's Breusch-Pagan statistic of each row of residuals, or None where it has nothing to vary with."""
    squared = residuals**2
    centered = squared - squared.mean(axis=1, keepdims=True)
    total = np.sum(centered**2, axis=1)
    if is_negligible(np.sqrt(total / np.sum(squared**2, axis=1)), 1.0).any():
        return None  # one residual degree of freedom in a two-level design: the residuals are all of one size
    return residuals.shape[1] * np.sum((centered @ basis) ** 2, axis=1) / total


def _shapiro_weights(n: int) -> np.ndarray:
    """Return the weights of the ordered values in Shapiro and Wilk's W, by Royston's approximation, as in scipy.

    Royston, P. (1995), Algorithm AS R94, Applied Statistics, 44(4), 547-551.
    """
    if n == 3:
        return np.array([-np.sqrt(0.5), 0.0, np.sqrt(0.5)])
    scores = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    total = float(scores @ scores)
    u = 1 / np.sqrt(n)
    last = scores[-1] / np.sqrt(total) + np.polyval([-2.706056, 4.434685, -2.071190, -0.147981, 0.221157, 0.0], u)
    ends = [last]
    if n > 5:
        ends.append(
            scores[-2] / np.sqrt(total) + np.polyval([-3.582633, 5.682633, -1.752461, -0.293762, 0.042981, 0.0], u)
        )
    outer = len(ends)
    left = total - 2 * float(np.sum(scores[-outer:] ** 2))
    weights = scores * np.sqrt((1 - 2 * float(np.sum(np.square(ends)))) / left)
    weights[-outer:] = ends[::-1]
    weights[:outer] = -np.array(ends)
    return weights


def _lag_one(residuals: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Return the size of the lag-1 autocorrelation of each row of residuals, which are in run order."""
    centered = residuals - residuals.mean(axis=1, keepdims=True)
    return np.abs(np.sum(centered[:, 1:] * centered[:, :-1], axis=1)) / np.sum(centered**2, axis=1)


def _not_normal(residuals: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Return ``1 - W`` of Shapiro and Wilk for each row of residuals: the larger, the further from normal."""
    centered = np.sort(residuals, axis=1)
    centered -= centered.mean(axis=1, keepdims=True)
    return 1 - (centered @ _shapiro_weights(residuals.shape[1])) ** 2 / np.sum(centered**2, axis=1)


def _p_value_on_these_runs(
    exog: np.ndarray,
    statistic: float,
    statistic_of: Callable[[np.ndarray, np.ndarray], np.ndarray | None],
    *,
    in_order: bool = False,
) -> float | None:
    """Return the fraction of responses of pure noise on these runs with a statistic as large, or None if none can vary.

    ``statistic_of`` takes the residuals of several responses, one to a row, and an orthonormal basis of the
    model's columns. It may not depend on the coefficients or on the size of the error, so its
    distribution for normal errors of constant variance depends on the design alone. The draws are
    seeded by the size of the design, and its rows are put in one order first, so the same runs
    have the same p-value in any order. With ``in_order`` the statistic is one of the order of the rows, which stays.

    shortcut: the order of the rows follows that of the model's terms, so the same model with its terms
    written in another order gives another estimate, within the error of the draws (0.03 at a p-value of 0.5,
    0.005 at 0.05). Ordering the terms by name would make the p-value depend on the names of the factors, and
    by their values on the units; draw more, or find an order that depends on neither, if two decimals must agree.

    The draws take 1 to 6 ms for 16 runs, 4 to 30 ms for 100 and 0.04 to 0.34 s for 1000, the most where
    the p-value is small.
    """
    n = len(exog)
    basis = _orthonormal(exog if in_order else exog[np.lexsort(exog.T)])
    # Fixed draw: the reference distribution of the p-value.
    rng = np.random.default_rng([n, basis.shape[1]])
    most = int(np.clip(10_000_000 // n, _NULL_DRAWS // 10, _NULL_DRAWS))
    batch = min(1000, max(1_000_000 // n, 1))
    draws = as_large = 0
    while draws < most and (draws < 1000 or as_large < _NULL_AS_LARGE):
        noise = rng.standard_normal((min(batch, most - draws), n))
        found = statistic_of(noise - noise @ basis @ basis.T, basis)
        if found is None or (draws == 0 and is_negligible(np.ptp(found), n)):
            return None
        draws += len(found)
        as_large += int(np.sum(found >= statistic * (1 - 1e-9)))
    # The response itself is counted among the noise, so that no p-value is zero.
    return (1 + as_large) / (1 + draws)


def _breusch_pagan(ols_result: RegressionResultsWrapper) -> tuple[dict[str, float | None], str | None]:
    """Return the Breusch-Pagan test of constant variance, and a note when this design cannot give one.

    The statistic is Koenker's studentized one, the runs times the R² of the squared residuals on the
    model matrix. It is a chi-squared variable only for many runs. In a design run in duplicate the
    squared residuals come in like pairs, and chi-squared then rejects a constant variance far too
    often: in a third of cases at the 5% level for the interactions of a duplicated 2³ (#1969). The
    p-value is therefore the fraction of responses of pure noise on these runs with a statistic as large.
    """
    untested: dict[str, float | None] = {"statistic": None, "p_value": None}
    # The test can legitimately fail to compute (singular exog, too few residuals); record None but log so
    # the failure is not silent, and do not swallow unexpected error types.
    try:
        from statsmodels.stats.diagnostic import het_breuschpagan  # noqa: PLC0415

        statistic = float(het_breuschpagan(ols_result.resid.values, ols_result.model.exog)[0])
        p_value = _p_value_on_these_runs(np.asarray(ols_result.model.exog, dtype=float), statistic, _koenker)
    except (ImportError, ValueError, ZeroDivisionError, np.linalg.LinAlgError) as exc:
        logger.warning("Breusch-Pagan test could not be computed: %s", exc)
        return untested, None
    if p_value is None:
        return untested, (
            "The Breusch-Pagan test of constant variance cannot be made with this model on these runs: its statistic "
            "has the same value whatever the responses are, as the squared residuals are all equal or are fitted "
            "exactly by the model, for example with every setting run twice and a term for every setting."
        )
    if not np.isfinite(statistic):  # residuals of exactly zero have no spread to test
        return untested, None
    return {"statistic": statistic, "p_value": p_value}, None


def _run_residual_diagnostics(
    ols_result: RegressionResultsWrapper, run_order: pd.Series | Sequence[float] | None = None
) -> dict[str, Any]:
    """Residual diagnostics: normality, independence, homoscedasticity.

    Each run's residual is also given studentized: ``studentized_residuals`` divides it
    by its own standard error, ``s * sqrt(1 - h)`` with ``h`` its leverage (internally
    studentized), and
    ``externally_studentized_residuals`` takes ``s`` from the fit without that run
    (R's ``rstudent``), which is t-distributed on one
    degree of freedom fewer than the residual's.

    ``durbin_watson`` is worked on the residuals in the rows' order, which is the run
    order only when the rows were entered in the order the runs were made. The entry
    ``run_order`` checks independence in the order the argument of that name gives (a
    design's ``RunOrder`` column): ``known`` is whether that order was given, one distinct
    number per residual; ``lag1_autocorrelation`` is the residuals' lag-1 autocorrelation
    in run order, ``std_error`` its standard error for independent errors, 1/sqrt(N), and ``p_value``
    the fraction of responses of pure noise, on the same runs, with one as large in size;
    ``durbin_watson`` is the Durbin-Watson statistic in run order; and
    ``serially_dependent`` is whether the lag-1 autocorrelation is more than twice its
    standard error, when a ``note`` also says so; ``positions`` is each residual's number in
    that order, for a plot against run order. Without a usable run order the six are
    ``None``; a ``note`` says so only when a run order was given and could not be used.

    The lists of one entry per run (``residuals``, ``leverage``, ``cooks_distance`` and the
    rest) are in the order of ``run_labels``, each run's row label in the data (the index of
    the data frame; through the tool, its position in ``design_matrix`` from 0). A run left
    out for a missing value has no entry, and the others keep their labels. A label that JSON
    cannot write is given as its text, and a ``note`` says when the index repeats a label
    (see :func:`_run_labels`).

    A run that the model fits whatever its response, such as the one run at a level of a factor, has a
    leverage of 1 and a residual of rounding error. Its ``cooks_distance`` and its two studentized
    residuals are not numbers (NaN): they would divide one rounding error by another. A ``note`` names the run.

    ``shapiro_wilk`` tests whether the residuals are normal. Its ``p_value`` is the published one, for
    independent values, which the residuals of a small design are not: with the interactions of a 2³ and
    three center runs, it is below 0.05 in 8 of 10 responses of normal noise. ``p_value_by_simulation`` is
    the fraction of responses of normal noise, on the same runs, whose statistic is as far from normal; it
    is ``None`` where the statistic cannot vary, as with one residual degree of freedom.

    ``breusch_pagan`` tests whether the variance changes with the model's terms. Its ``p_value`` is the
    fraction of responses of pure noise, on the same runs, whose statistic is as large (see
    :func:`_breusch_pagan`), and is ``None``, with a ``note``, where the statistic cannot vary.

    A saturated model (no residual degrees of freedom) fits every run exactly, so its
    residuals are rounding noise: the tests are then not run, their entries are
    ``None``, and a ``note`` says why. So it is with a model that fits every run exactly with
    degrees of freedom to spare, as one does whose response is the same in every run. ``run_order``
    still gives ``known`` and ``positions``.

    Parameters
    ----------
    ols_result : RegressionResultsWrapper
        The least-squares fit.
    run_order : pandas.Series, Sequence[float] or None
        Each residual's position in the order the runs were made, in the order of the
        residuals; ``None`` when it is not known.

    Returns
    -------
    dict[str, Any]
        ``{"residual_diagnostics": {...}}``.
    """
    residuals = ols_result.resid.values
    fitted = ols_result.fittedvalues.values
    labels, labels_note = _run_labels(ols_result.resid.index)
    saturated = ols_result.df_resid <= 0
    if saturated or fits_exactly(residuals, ols_result.model.endog):
        return {
            "residual_diagnostics": {
                "shapiro_wilk": {"statistic": None, "p_value": None, "p_value_by_simulation": None},
                "durbin_watson": None,
                "run_order": {**dict.fromkeys(_NOT_IN_RUN_ORDER), **_known_order(run_order, len(residuals))},
                "breusch_pagan": {"statistic": None, "p_value": None},
                "cooks_distance": [None] * len(residuals),
                "studentized_residuals": [None] * len(residuals),
                "externally_studentized_residuals": [None] * len(residuals),
                "leverage": [float(h) for h in ols_result.get_influence().hat_matrix_diag],
                "residuals": [float(r) for r in residuals],
                "fitted_values": [float(f) for f in fitted],
                "run_labels": labels,
                "note": " ".join(
                    filter(
                        None,
                        [
                            (
                                "Saturated model - no residual degrees of freedom, so the residuals are rounding "
                                "noise and the residual tests are not run. Fit fewer terms, or use "
                                "analysis_type='lenth_method'."
                                if saturated
                                else "The model fits every run exactly, so the residuals are rounding noise and the "
                                "residual tests are not run."
                            ),
                            labels_note,
                        ],
                    )
                ),
            }
        }

    # Shapiro-Wilk normality test
    n = len(residuals)
    if n >= 3:
        sw_stat, sw_p = stats.shapiro(residuals)
        sw_simulated = _p_value_on_these_runs(
            np.asarray(ols_result.model.exog, dtype=float), float(1 - sw_stat), _not_normal
        )
    else:
        sw_stat, sw_p, sw_simulated = None, None, None

    # Durbin-Watson (independence), in the rows' order; the run order is checked below.
    dw = float(durbin_watson(residuals))
    in_run_order, order_note = _in_run_order(residuals, run_order, np.asarray(ols_result.model.exog, dtype=float))

    # Breusch-Pagan (homoscedasticity)
    breusch_pagan, bp_note = _breusch_pagan(ols_result)

    # Cook's distance, per term the runs can estimate: statsmodels divides by the number of columns of the model
    # matrix, which counts an aliased term again.
    influence = ols_result.get_influence()
    cooks_d = influence.cooks_distance[0] * (ols_result.model.exog.shape[1] / ols_result.model.rank)

    # Leverage
    leverage = influence.hat_matrix_diag
    # A run the model fits whatever its response has a leverage of 1, and a residual of rounding error. Cook's
    # distance and the studentized residuals divide that error by 1 - leverage, which is rounding error too: the
    # quotient was NaN where the leverage came out as exactly 1.0, and a number such as 2,194 where it came out one
    # rounding error below. Below the shared tolerance, the square root of the machine's precision, it holds no digit.
    fitted_whatever_its_response = is_negligible(1.0 - leverage, 1.0)
    cooks_d, internal, external = (
        np.where(fitted_whatever_its_response, np.nan, values)
        for values in (cooks_d, influence.resid_studentized_internal, influence.resid_studentized_external)
    )

    leverage_note = None
    if fitted_whatever_its_response.any():
        alone = [label for label, exact in zip(labels, fitted_whatever_its_response, strict=True) if exact]
        leverage_note = (
            f"The model fits the runs labelled {alone[:10]} exactly whatever their response, as a run that alone "
            "estimates a term is fitted: their leverage is 1, so they have no studentized residual and no Cook's "
            "distance, and nothing here says whether their response is unusual. Repeat such a run to check it."
        )
    note = " ".join(filter(None, [order_note, bp_note, leverage_note, labels_note]))

    # ``is not None``, not truthiness: a p-value that underflows to exactly
    # 0.0 is the MOST significant possible result, and the previous truthiness
    # test rendered it as "not available".
    return {
        "residual_diagnostics": {
            "shapiro_wilk": {
                "statistic": float(sw_stat) if sw_stat is not None else None,
                "p_value": float(sw_p) if sw_p is not None else None,
                "p_value_by_simulation": sw_simulated,
            },
            "durbin_watson": dw,
            "run_order": in_run_order,
            "breusch_pagan": breusch_pagan,
            "cooks_distance": [float(c) for c in cooks_d],
            "studentized_residuals": [float(r) for r in internal],
            "externally_studentized_residuals": [float(r) for r in external],
            "leverage": [float(h) for h in leverage],
            "residuals": [float(r) for r in residuals],
            "fitted_values": [float(f) for f in fitted],
            "run_labels": labels,
            **({"note": note} if note else {}),
        }
    }
