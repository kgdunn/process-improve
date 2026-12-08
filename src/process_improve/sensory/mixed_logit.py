# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Part-worths that differ from respondent to respondent: the mixed logit model.

:func:`~process_improve.sensory.choice.choice_analysis` fits one set of part-worths to every
respondent. When tastes differ, the pooled part-worths are smaller than the average respondent's:
seen through one set of part-worths, each respondent's answers look noisier than they are.

The mixed logit model gives respondent :math:`n` part-worths of their own,
:math:`\beta_n = b + s \odot z_n` with :math:`z_n` standard normal: each part-worth has a mean
:math:`b_k` over the population and a spread :math:`s_k`, its standard deviation. The likelihood of
the answers :math:`y_n` of one respondent is the average over :math:`\beta_n` of the product of their
conditional logit probabilities, which has no closed form. It is simulated with :math:`R`
quasi-random draws for each respondent, and the simulated log-likelihood

.. math::

    \sum_n \log \frac{1}{R} \sum_r \prod_t P_{nt}(b + s \odot z_{nr})

is maximized (Train 2009, chapters 6 and 10).

A respondent's own part-worths are then estimated from their answers: the draws
:math:`b + s \odot z_{nr}`, each weighted by the likelihood of :math:`y_n` at that draw, are a
sample of the distribution of :math:`\beta_n` given :math:`y_n` (Revelt and Train 2000; Train
2009, chapter 11). Its mean is the estimate, and its central ``conflevel`` the interval. Taken
over the respondents, such intervals hold their part-worths as often as they say when the means
and spreads are known. The fit's estimates of them stand in for the true values, and their own
uncertainty is left out, so with few respondents the intervals hold the part-worths somewhat less
often than they say.

References
----------
Revelt, D. and Train, K. (2000), Customer-specific taste parameters and mixed logit: households'
choice of electricity supplier, working paper E00-274, Department of Economics, University of
California, Berkeley.

Train, K. (2009), *Discrete Choice Methods with Simulation*, 2nd edition, Cambridge University
Press.
"""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats
from scipy.special import logsumexp

from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.sensory._conditional_logit import NoFiniteEstimateError, fit_conditional_logit
from process_improve.sensory.choice import _contrasts, _model, _rows
from process_improve.sensory.maxdiff import _check_columns
from process_improve.univariate.metrics import _check_probability

if TYPE_CHECKING:
    from process_improve.sensory.choice import _Attributes, _Model

#: The fewest draws per respondent taken.
_MIN_DRAWS = 10
#: The spreads start here, in units of each attribute's largest difference within a task.
_START_SPREAD = 0.5
#: A fit whose largest gradient, per respondent, is above this is reported as not converged.
_GRADIENT_TOLERANCE = 1e-4
#: The step of the forward differences of the gradient that give the information, in scaled units.
_STEP = 1e-4
#: A mean or spread beyond this, in scaled units, is a likelihood still rising, not a maximum.
_LARGEST_ESTIMATE = 50.0
#: When the median respondent's weighted draws are worth fewer than this many equal draws, it is reported.
_FEW_EFFECTIVE_DRAWS = 20


def choice_mixed_logit(
    data: pd.DataFrame,
    attributes: _Attributes,
    choice: str = "choice",
    task: Sequence[str] = ("respondent", "set"),
    *,
    n_draws: int = 500,
    conflevel: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    r"""Fit the mixed logit model to a choice experiment, and estimate each respondent's part-worths.

    Every part-worth that :func:`~process_improve.sensory.choice.choice_analysis` estimates has here a
    mean over the respondents and a spread, its standard deviation; the part-worths of one
    respondent are independent normal (see the module notes). The fit maximizes the simulated
    likelihood, starting from the conditional logit fit.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per profile shown to a respondent, with a column per attribute, as for
        :func:`~process_improve.sensory.choice.choice_analysis`.
    attributes : sequence of Factor or dict
        The attributes, as for :func:`~process_improve.sensory.choice.choice_design`.
    choice : str, default "choice"
        The column marking the profile picked: 1 or True on that row, 0 or False on the others.
    task : sequence of str, default ("respondent", "set")
        The columns that together name one showing of a set to one respondent: the first names
        the respondent, and the others the set.
    n_draws : int, default 500
        The quasi-random draws per respondent (scrambled Halton) that simulate the likelihood.
    conflevel : float, default 0.95
        The confidence level of the intervals of the means, and the central fraction of each
        respondent's distribution that their interval holds.
    random_state : int, numpy.random.Generator or None
        Seeds the scrambling of the draws; the same seed gives the same fit.

    Returns
    -------
    dict[str, Any]
        - ``part_worths``: by attribute and level, as ``choice_analysis`` gives them: the
          population's mean ``part_worth``, its ``std_error``, ``ci_low`` and ``ci_high``, and the
          ``spread`` of the respondents' part-worths about it.
        - ``coefficients``: by the part-worths the model estimates: the ``mean``, its
          ``std_error``, the ``spread`` and its ``spread_std_error``. Where ``choice_analysis``
          gives a Series of estimates, this is a DataFrame, as each part-worth has a mean and a
          spread.
        - ``covariance``: of the means, by coefficient. With ``coefficients["mean"]`` it is a prior
          that :func:`~process_improve.sensory.choice.choice_design` takes.
        - ``respondents``: by respondent, attribute and level: the respondent's ``part_worth``,
          the mean of its distribution given their answers, with ``ci_low`` and ``ci_high``.
        - ``effective_draws``: by respondent, the number of equally weighted draws their weighted
          draws are worth. A respondent whose answers say much has few: their estimate and
          interval then rest on few draws, and a larger ``n_draws`` makes them steadier.
        - ``log_likelihood``, the simulated one at the fit; ``log_likelihood_pooled``, that of the
          conditional logit fit; ``n_respondents``, ``n_tasks`` and ``n_draws``.

    Raises
    ------
    TypeError
        If ``n_draws`` is not a whole number, ``task`` is not a sequence of column names, or
        ``random_state`` is not an integer, a generator or None.
    ValueError
        If a column is missing, a level is not one of its attribute's, a task does not have two or
        more profiles with one picked, ``task`` does not name a respondent and a set, the
        respondents' column is named ``attribute`` or ``level``, every respondent answers one task,
        there are no more respondents than the model has means and spreads, or ``n_draws`` is
        below 10.
    numpy.linalg.LinAlgError
        If the answers do not determine every part-worth, or the simulated likelihood is not
        curved like a maximum at the fit, so its information cannot be inverted.
    NoFiniteEstimateError
        If the pooled part-worths have no finite estimate, as for ``choice_analysis``.
    NotConvergedError
        If the pooled fit, the starting point, does not settle.

    Warns
    -----
    RuntimeWarning
        When the fit stops before the gradient is near zero, runs to estimates so large that the
        answers do not pin them down, or half the respondents' estimates rest on fewer than 20
        effective draws (raise ``n_draws``).

    Notes
    -----
    The sign of a spread is not determined by the likelihood; it is reported as positive. When the
    respondents do not differ, a spread's estimate is near 0, where its standard error is not a
    good guide.

    The coefficients of a categorical attribute are the part-worths of its levels but the last
    (effects coding, as for ``choice_analysis``), and each has a normal spread of its own,
    independent of the others. The last level's part-worth is minus the sum of the others, so its
    spread follows from theirs; listing the levels in another order gives another model, with
    another log-likelihood.

    The intervals of the means use the normal distribution, as for any maximum likelihood fit;
    those of ``choice_analysis`` use Student's t on the respondents.

    Examples
    --------
    A hundred respondents choose between two brands eight times. Each has a part-worth of the first
    brand of their own, drawn from a normal distribution of mean 0.5 and standard deviation 1. The
    pooled fit finds a part-worth smaller than the mean; the mixed logit model finds the mean and
    the spread.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from process_improve.sensory import choice_analysis, choice_mixed_logit
    >>> rng = np.random.default_rng(0)
    >>> worth = rng.normal(0.5, 1.0, 100)
    >>> picked = rng.random((100, 8)) < 1 / (1 + np.exp(-2 * worth[:, None]))
    >>> data = pd.DataFrame({
    ...     "respondent": np.repeat(np.arange(100), 16),
    ...     "set": np.tile(np.repeat(np.arange(8), 2), 100),
    ...     "brand": ["ours", "theirs"] * 800,
    ...     "choice": np.stack([picked, ~picked], axis=2).ravel().astype(int),
    ... })
    >>> brand = [{"name": "brand", "type": "categorical", "levels": ["ours", "theirs"]}]
    >>> round(float(choice_analysis(data, brand)["coefficients"].iloc[0]), 1)
    0.3
    >>> found = choice_mixed_logit(data, brand, n_draws=200, random_state=2)
    >>> found["coefficients"][["mean", "spread"]].round(1).iloc[0].tolist()
    [0.5, 1.0]
    """
    _check_probability("conflevel", conflevel)
    if isinstance(n_draws, bool) or not isinstance(n_draws, numbers.Integral):
        raise TypeError(f"n_draws must be a whole number, not {n_draws!r}.")
    if n_draws < _MIN_DRAWS:
        raise ValueError(f"n_draws must be at least {_MIN_DRAWS}; got {n_draws}.")
    if isinstance(task, str) or not isinstance(task, Sequence):
        raise TypeError(f"task must be a sequence of column names, the respondent's first; got {task!r}.")
    if len(task) < 2:
        raise ValueError(f"task must name the respondent's column, then the set's; got {task!r}.")
    model = _model(attributes)
    if task[0] in _contrasts(model)[1].names:
        raise ValueError(f"The respondents' column may not be named {task[0]!r}, a name the results' index uses.")
    x, groups, _ = _rows(data, model, task)
    picked = _picked(data, choice, groups, task)
    owners, labels = _owners(data, task[0], groups)
    if np.bincount(owners).max() < 2:
        raise ValueError(
            "Every respondent answers one task, so the answers cannot tell how far the respondents' part-worths "
            "differ: the mixed logit model needs two or more tasks from a respondent."
        )
    n_parameters = len(model.parameters)
    if len(labels) <= 2 * n_parameters:
        raise ValueError(
            f"The model has {2 * n_parameters} means and spreads, and needs more respondents than that; "
            f"the data have {len(labels)}."
        )
    order = np.argsort(owners, kind="stable")  # each respondent's tasks together
    groups = [groups[t] for t in order]
    rows = np.concatenate(groups)
    starts = np.r_[0, np.cumsum([len(g) for g in groups])[:-1]]
    try:
        pooled = fit_conditional_logit(x[rows], starts, picked[rows])
    except NoFiniteEstimateError as error:
        raise NoFiniteEstimateError(
            "The part-worths have no finite estimate: some weighting of the attributes puts the profile picked "
            "first in every task (a level picked every time it was shown does this)."
        ) from error
    fit = _Fit(x[rows], starts, picked[rows], owners[order], n_draws, check_random_state(random_state))
    theta = fit.maximize(np.asarray(pooled["coefficients"]))
    return _results(fit, theta, model, labels, conflevel) | {
        "log_likelihood_pooled": float(pooled["log_likelihood"]),
        "n_tasks": len(groups),
    }


def _picked(data: pd.DataFrame, choice: str, groups: list[np.ndarray], task: Sequence[str]) -> np.ndarray:
    """Return True on each row picked, refusing a task without two or more profiles and one pick."""
    _check_columns(data, [choice])
    picked = pd.to_numeric(data[choice], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isin(picked, (0.0, 1.0))):
        raise ValueError(f"Each value of {choice!r} must be 0 or 1 (or False or True).")
    wrong = [rows for rows in groups if len(rows) < 2 or picked[rows].sum() != 1]
    if wrong:
        raise ValueError(
            f"{len(wrong)} of the {len(groups)} tasks do not show two or more profiles with one picked; the first "
            f"is {data.iloc[wrong[0][0]][list(task)].to_dict()}."
        )
    return picked == 1


def _owners(data: pd.DataFrame, respondent: str, groups: list[np.ndarray]) -> tuple[np.ndarray, pd.Index]:
    """Return the respondent of each task, as a number, and the respondents' labels."""
    codes, labels = pd.factorize(data[respondent], sort=True)
    return np.array([codes[rows[0]] for rows in groups]), pd.Index(labels, name=respondent)


class _Fit:
    """The simulated log-likelihood of the mixed logit model, its gradient, and its maximum.

    The columns are taken as differences from each task's first row and put on one scale, as the
    conditional logit fit does; ``theta`` holds the means, then the spreads, on that scale.
    """

    def __init__(
        self,
        x: np.ndarray,
        starts: np.ndarray,
        picked: np.ndarray,
        owners: np.ndarray,
        n_draws: int,
        rng: np.random.Generator,
    ) -> None:
        sizes = np.diff(np.append(starts, len(x)))
        x = x - np.repeat(x[starts], sizes, axis=0)
        self.scale = np.abs(x).max(axis=0)
        self.scale[self.scale == 0] = 1.0
        self.x, self.starts, self.sizes = x / self.scale, starts, sizes
        self.chosen = self.x[picked]  # one row per task
        self.owner_of_row = np.repeat(owners, sizes)
        self.task_starts = np.r_[0, np.flatnonzero(np.diff(owners)) + 1]  # where each respondent's tasks start
        n_respondents, n_parameters = len(self.task_starts), x.shape[1]
        halton = stats.qmc.Halton(d=n_parameters, scramble=True, rng=rng)
        uniform = halton.random(n_respondents * n_draws).clip(1e-12, 1 - 1e-12)
        self.draws = stats.norm.ppf(uniform).reshape(n_respondents, n_draws, n_parameters)

    def betas(self, theta: np.ndarray) -> np.ndarray:
        """Return every respondent's part-worths at every draw, on the scaled columns."""
        n_parameters = self.x.shape[1]
        return theta[:n_parameters] + theta[n_parameters:] * self.draws

    def evaluate(self, theta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Return the log-likelihood, each respondent's scores, the draws' log-likelihoods, and the betas.

        The work is laid out draw by row, so that each sum over a task runs along memory.
        """
        betas = self.betas(theta)
        by_draw = betas.transpose(1, 0, 2)  # draw, respondent, part-worth
        n_parameters = self.x.shape[1]
        utility = sum(self.x[:, k] * by_draw[:, self.owner_of_row, k] for k in range(n_parameters))
        highest = np.maximum.reduceat(utility, self.starts, axis=1)
        weight = np.exp(utility - np.repeat(highest, self.sizes, axis=1))
        total = np.add.reduceat(weight, self.starts, axis=1)
        probability = weight / np.repeat(total, self.sizes, axis=1)
        owner_of_task = self.owner_of_row[self.starts]
        chosen = sum(self.chosen[:, k] * by_draw[:, owner_of_task, k] for k in range(n_parameters))
        draw_log_likelihood = np.add.reduceat(chosen - highest - np.log(total), self.task_starts, axis=1).T
        n_draws = draw_log_likelihood.shape[1]
        log_likelihood = float(np.sum(logsumexp(draw_log_likelihood, axis=1) - np.log(n_draws)))
        posterior = np.exp(draw_log_likelihood - logsumexp(draw_log_likelihood, axis=1, keepdims=True))
        # the gradient of a respondent's log-likelihood at a draw: the rows picked less the rows expected
        per_draw = np.stack(
            [
                np.add.reduceat(
                    self.chosen[:, k] - np.add.reduceat(probability * self.x[:, k], self.starts, axis=1),
                    self.task_starts,
                    axis=1,
                ).T
                for k in range(n_parameters)
            ],
            axis=2,
        )
        scores = np.hstack(
            [
                np.einsum("nr,nrk->nk", posterior, per_draw),
                np.einsum("nr,nrk->nk", posterior, per_draw * self.draws),
            ]
        )
        return log_likelihood, scores, draw_log_likelihood, betas

    def maximize(self, start: np.ndarray) -> np.ndarray:
        """Return the means and spreads that maximize the simulated log-likelihood, on the scaled columns."""
        n_respondents = len(self.task_starts)

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            log_likelihood, scores, _, _ = self.evaluate(theta)
            return -log_likelihood / n_respondents, -scores.sum(axis=0) / n_respondents

        theta0 = np.concatenate([start * self.scale, np.full(len(start), _START_SPREAD)])
        found = optimize.minimize(objective, theta0, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 1000})
        if np.abs(found.jac).max() > _GRADIENT_TOLERANCE:
            warnings.warn(
                f"The mixed logit fit stopped with a gradient of {np.abs(found.jac).max():.2g} per respondent: "
                f"{found.message} Its estimates may not be the maximum.",
                category=RuntimeWarning,
                stacklevel=user_stacklevel(),
            )
        if np.abs(found.x).max() > _LARGEST_ESTIMATE:
            largest = np.abs(found.x / np.tile(self.scale, 2)).max()  # in the attributes' units
            warnings.warn(
                f"The mixed logit fit ran to a mean or spread of {largest:.3g}: the simulated likelihood still "
                "rises there, and the answers do not pin down the part-worths. More tasks per respondent help.",
                category=RuntimeWarning,
                stacklevel=user_stacklevel(),
            )
        return np.asarray(found.x)

    def covariance(self, theta: np.ndarray) -> np.ndarray:
        """Return the covariance of the means and spreads: the inverse of the information, by forward differences."""
        at = self.evaluate(theta)[1].sum(axis=0)
        forward = [self.evaluate(theta + step)[1].sum(axis=0) for step in _STEP * np.eye(len(theta))]
        hessian = (np.array(forward) - at) / _STEP
        try:  # Cholesky refuses an information that is not positive definite, which inv would turn into NaN errors
            factor = linalg.cho_factor(-(hessian + hessian.T) / 2)
        except linalg.LinAlgError as error:
            raise np.linalg.LinAlgError(
                "The simulated likelihood is not curved like a maximum at the fit, so the estimates have no "
                "standard errors: the answers do not determine every mean and spread. More tasks per respondent help."
            ) from error
        return linalg.cho_solve(factor, np.eye(len(theta)))


def _results(fit: _Fit, theta: np.ndarray, model: _Model, labels: pd.Index, conflevel: float) -> dict[str, Any]:
    """Return the population's part-worths, every respondent's, and the fit's summary, in the attributes' units."""
    n_parameters = len(model.parameters)
    log_likelihood, _, draw_log_likelihood, betas = fit.evaluate(theta)
    unscale = np.tile(1.0 / fit.scale, 2)
    covariance = fit.covariance(theta) * np.outer(unscale, unscale)
    mean, spread = theta[:n_parameters] / fit.scale, np.abs(theta[n_parameters:]) / fit.scale
    errors = np.sqrt(np.diag(covariance))
    quantile = float(stats.norm.ppf(0.5 + conflevel / 2))
    contrasts, index = _contrasts(model)
    level_mean = contrasts @ mean
    level_error = np.sqrt(np.einsum("ik,kl,il->i", contrasts, covariance[:n_parameters, :n_parameters], contrasts))
    posterior = np.exp(draw_log_likelihood - logsumexp(draw_log_likelihood, axis=1, keepdims=True))
    own = (betas / fit.scale) @ contrasts.T  # respondent by draw by level
    low, high = _weighted_quantiles(own, posterior, (0.5 - conflevel / 2, 0.5 + conflevel / 2))
    effective = 1.0 / np.sum(posterior**2, axis=1)
    if np.median(effective) < _FEW_EFFECTIVE_DRAWS:
        warnings.warn(
            f"Half the respondents' part-worths rest on fewer than {_FEW_EFFECTIVE_DRAWS} effective draws "
            f"(the median is {np.median(effective):.1f}); raise n_draws.",
            category=RuntimeWarning,
            stacklevel=user_stacklevel(),
        )
    by_respondent = pd.MultiIndex.from_tuples(
        [(label, *level) for label in labels for level in index], names=[labels.name, *index.names]
    )
    return {
        "part_worths": pd.DataFrame(
            {
                "part_worth": level_mean,
                "std_error": level_error,
                "ci_low": level_mean - quantile * level_error,
                "ci_high": level_mean + quantile * level_error,
                "spread": np.sqrt((contrasts**2) @ spread**2),
            },
            index=index,
        ),
        "coefficients": pd.DataFrame(
            {
                "mean": mean,
                "std_error": errors[:n_parameters],
                "spread": spread,
                "spread_std_error": errors[n_parameters:],
            },
            index=pd.Index(model.parameters, name="coefficient"),
        ),
        "covariance": pd.DataFrame(
            covariance[:n_parameters, :n_parameters], index=model.parameters, columns=model.parameters
        ),
        "respondents": pd.DataFrame(
            {
                "part_worth": np.einsum("nr,nrl->nl", posterior, own).ravel(),
                "ci_low": low.ravel(),
                "ci_high": high.ravel(),
            },
            index=by_respondent,
        ),
        "effective_draws": pd.Series(effective, index=labels, name="effective_draws"),
        "log_likelihood": log_likelihood,
        "n_respondents": len(labels),
        "n_draws": fit.draws.shape[1],
    }


def _weighted_quantiles(
    values: np.ndarray, weights: np.ndarray, probabilities: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return two quantiles of each respondent's weighted draws of each level (respondent by level)."""
    order = np.argsort(values, axis=1)
    ordered = np.take_along_axis(values, order, axis=1)
    cumulative = np.cumsum(
        np.take_along_axis(np.broadcast_to(weights[:, :, None], values.shape), order, axis=1), axis=1
    )
    found = []
    for probability in probabilities:
        at = np.argmax(cumulative >= probability * cumulative[:, -1:, :], axis=1)
        found.append(np.take_along_axis(ordered, at[:, None, :], axis=1)[:, 0, :])
    return found[0], found[1]
