# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Part-worths that differ from respondent to respondent: the mixed logit model.

:func:`~process_improve.sensory.choice.choice_analysis` fits one set of part-worths to every
respondent. When tastes differ, the pooled part-worths are smaller than the average respondent's:
seen through one set of part-worths, each respondent's answers look noisier than they are.

The mixed logit model gives respondent :math:`n` part-worths of their own,
:math:`\beta_n = b + L z_n` with :math:`z_n` standard normal: each part-worth has a mean
:math:`b_k` over the population, and :math:`L L^T` is the covariance of the part-worths over the
respondents. Without ``correlated``, :math:`L` is diagonal and its diagonal holds the spreads
:math:`s_k`, the part-worths' standard deviations; with it, :math:`L` is lower-triangular, the
Cholesky factor of any covariance (Train 2009, section 6.2). The likelihood of
the answers :math:`y_n` of one respondent is the average over :math:`\beta_n` of the product of their
conditional logit probabilities, which has no closed form. It is simulated with :math:`R`
quasi-random draws for each respondent, and the simulated log-likelihood

.. math::

    \sum_n \log \frac{1}{R} \sum_r \prod_t P_{nt}(b + L z_{nr})

is maximized (Train 2009, chapters 6 and 10).

A respondent's own part-worths are then estimated from their answers: the draws
:math:`b + L z_{nr}`, each weighted by the likelihood of :math:`y_n` at that draw, are a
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

import copy
import numbers
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats
from scipy.special import logsumexp

from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.sensory.choice import _alternatives, _contrasts, _fitted, _model, _picked, _rows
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
#: A mean or spread beyond this, times its column's typical size, is a likelihood still rising, not a maximum.
_LARGEST_ESTIMATE = 50.0
#: When the median respondent's weighted draws are worth fewer than this many equal draws, it is reported.
_FEW_EFFECTIVE_DRAWS = 20
#: The fresh sets of draws over which the simulated log-likelihood's standard error is taken.
_FRESH_DRAWS = 10


def choice_mixed_logit(  # noqa: PLR0913
    data: pd.DataFrame,
    attributes: _Attributes,
    choice: str = "choice",
    task: Sequence[str] = ("respondent", "set"),
    *,
    n_draws: int = 500,
    conflevel: float = 0.95,
    random_state: int | np.random.Generator | None = None,
    interactions: Sequence[Sequence[str]] = (),
    opt_out: bool = False,
    correlated: bool = False,
) -> dict[str, Any]:
    r"""Fit the mixed logit model to a choice experiment, and estimate each respondent's part-worths.

    Every part-worth that :func:`~process_improve.sensory.choice.choice_analysis` estimates has here a
    mean over the respondents and a spread, its standard deviation; the part-worths of one
    respondent are normal, independent of each other or, with ``correlated``, correlated (see the
    module notes). The fit maximizes the simulated likelihood, starting from the conditional logit fit.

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
    interactions : sequence of pairs of str, optional
        The pairs of attributes that interact, as for ``choice_analysis``; each part-worth of an
        interaction has its own mean and spread.
    opt_out : bool, default False
        Each task also offered "none of these", as for ``choice_analysis``: a task with no profile
        picked is a pick of none, whose part-worth has a mean and a spread too.
    correlated : bool, default False
        Fit a full covariance of the part-worths over the respondents, not only their spreads. With
        :math:`K` part-worths it has :math:`K (K + 1) / 2` terms, against :math:`K` spreads.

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
        - ``spread_covariance``: the covariance of the respondents' part-worths about their means,
          by coefficient. Its diagonal is the spreads squared; without ``correlated`` it is diagonal.
        - ``respondents``: by respondent, attribute and level: the respondent's ``part_worth``,
          the mean of its distribution given their answers, with ``ci_low`` and ``ci_high``.
        - ``effective_draws``: by respondent, the number of equally weighted draws their weighted
          draws are worth. A respondent whose answers say much has few: their estimate and
          interval then rest on few draws, and a larger ``n_draws`` makes them steadier.
        - ``log_likelihood``, the simulated one at the fit, and ``log_likelihood_std_error``, how far
          it is uncertain because it is simulated: its standard deviation over ten fresh sets of
          ``n_draws`` draws at the fitted means and spreads. ``log_likelihood_pooled``, that of the
          conditional logit fit, which is not simulated.
        - ``n_respondents``, ``n_tasks`` and ``n_draws``.

    Raises
    ------
    TypeError
        If ``n_draws`` is not a whole number, ``task`` is not a sequence of column names,
        ``random_state`` is not an integer, a generator or None, ``interactions`` is not a list of
        pairs, or ``opt_out`` or ``correlated`` is not True or False.
    ValueError
        If a column is missing, a level is not one of its attribute's, a task does not have two or
        more profiles with one picked (one or more with at most one picked, with ``opt_out``),
        the interactions cannot be used, ``task`` does not name a respondent and a set, the
        respondents' column is named ``attribute`` or ``level``, every respondent answers one task,
        there are no more respondents than the model has means and spreads (and correlations), or
        ``n_draws`` is below 10.
    numpy.linalg.LinAlgError
        If the answers do not determine every part-worth, as when a level is never shown (the
        message names the attribute, and the level), or the simulated likelihood is not curved like
        a maximum at the fit, so its information cannot be inverted.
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
    Another ``random_state`` gives other draws, and so another log-likelihood and slightly other
    estimates. Two fits whose log-likelihoods differ by less than a few
    ``log_likelihood_std_error``, such as this model with and without ``correlated``, are not told
    apart by them, nor by an information criterion made from them: raise ``n_draws`` until the
    standard error is small beside the difference. The standard errors of the means and spreads take
    the draws as given, and leave this uncertainty out (Train 2009, chapter 10).

    The sign of a spread is not determined by the likelihood; it is reported as positive. When the
    respondents do not differ, a spread's estimate is near 0, where its standard error is not a
    good guide.

    The coefficients of a categorical attribute are the part-worths of its levels but the last
    (effects coding, as for ``choice_analysis``). The last level's part-worth is minus the sum of
    the others, so its spread follows from theirs. With independent spreads, listing the levels in
    another order therefore gives another model, with another log-likelihood. With ``correlated``
    it gives the same model, and the same fit but for the simulation's noise: any covariance of the
    part-worths in one order is a covariance in another.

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
    _check_task(task)
    if not isinstance(correlated, (bool, np.bool_)):
        raise TypeError(f"correlated must be True or False, not {correlated!r}.")
    answers = _answers(data, attributes, choice, task, interactions, opt_out)
    n_parameters = len(answers.model.parameters)
    n_spreads = n_parameters * (n_parameters + 1) // 2 if correlated else n_parameters
    if len(answers.labels) <= n_parameters + n_spreads:
        kind = "means, spreads and correlations" if correlated else "means and spreads"
        raise ValueError(
            f"The model has {n_parameters + n_spreads} {kind}, and needs more respondents than that; "
            f"the data have {len(answers.labels)}."
        )
    pooled = _pooled(answers)
    rng = check_random_state(random_state)
    fit = _Fit(answers.x, answers.starts, answers.picked, answers.owners, n_draws, rng, correlated=correlated)
    theta = fit.maximize(np.asarray(pooled["coefficients"]))
    return _results(fit, theta, answers.model, answers.labels, conflevel) | {
        "log_likelihood_std_error": fit.simulation_error(theta, copy.deepcopy(rng)),  # the caller's stays put
        "log_likelihood_pooled": float(pooled["log_likelihood"]),
        "n_tasks": answers.n_tasks,
    }


class _Answers(NamedTuple):
    """A choice experiment's answers, laid out by respondent."""

    model: _Model
    labels: pd.Index  # the respondents
    x: np.ndarray  # the rows shown, each respondent's tasks together
    starts: np.ndarray  # where each task's rows start
    picked: np.ndarray  # True on the row picked in each task
    owners: np.ndarray  # each task's respondent, as a number, rising
    n_tasks: int


def _check_task(task: Sequence[str]) -> None:
    """Refuse a ``task`` that does not name a respondent's column and a set's."""
    if isinstance(task, str) or not isinstance(task, Sequence):
        raise TypeError(f"task must be a sequence of column names, the respondent's first; got {task!r}.")
    if len(task) < 2:
        raise ValueError(f"task must name the respondent's column, then the set's; got {task!r}.")


def _answers(
    data: pd.DataFrame,
    attributes: _Attributes,
    choice: str,
    task: Sequence[str],
    interactions: Sequence[Sequence[str]],
    opt_out: bool,
    reserved: tuple[str, ...] = (),
) -> _Answers:
    """Check and lay out the answers of a model whose part-worths differ between respondents.

    ``task`` has passed :func:`_check_task`. ``reserved`` names the results' index levels besides
    the attribute and level, which the respondents' column may not take.
    """
    model = _model(attributes, interactions, opt_out)
    if task[0] in [*_contrasts(model)[1].names, *reserved]:
        raise ValueError(f"The respondents' column may not be named {task[0]!r}, a name the results' index uses.")
    x, groups, _ = _rows(data, model, task)
    picked = _picked(data, choice, groups, task, model.opt_out)
    codes, labels = pd.factorize(data[task[0]], sort=True)
    owners = np.array([codes[rows[0]] for rows in groups])
    if np.bincount(owners).max() < 2:
        raise ValueError(
            "Every respondent answers one task, so the answers cannot tell how far the respondents' part-worths "
            "differ: the model needs two or more tasks from a respondent."
        )
    order = np.argsort(owners, kind="stable")  # each respondent's tasks together
    alternatives, chosen = _alternatives(x, [groups[t] for t in order], picked, model)
    x_shown, picked_shown = np.vstack(alternatives), np.concatenate(chosen)
    starts = np.r_[0, np.cumsum([len(rows) for rows in alternatives])[:-1]]
    return _Answers(model, pd.Index(labels, name=task[0]), x_shown, starts, picked_shown, owners[order], len(groups))


def _pooled(answers: _Answers) -> dict[str, Any]:
    """Return the conditional logit fit to every task, from which the model of the respondents starts."""
    return _fitted(answers.model, answers.x, answers.starts, answers.picked)


def _on_one_scale(x: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the rows less each task's first row, divided by each column's largest difference.

    Also return those largest differences, the tasks' sizes, and the typical size of each scaled
    column, the root mean square of its differences. An estimate times its column's typical size
    is the utility of a typical difference, which judges whether the estimate has run off: one
    far-off value, such as a price entered in cents, sets the largest difference but moves the
    typical one much less.
    """
    sizes = np.diff(np.append(starts, len(x)))
    x = x - np.repeat(x[starts], sizes, axis=0)
    scale = np.abs(x).max(axis=0)
    scale[scale == 0] = 1.0
    x = x / scale
    typical = np.sqrt(np.mean(x**2, axis=0))
    return x, scale, sizes, np.where(typical > 0, typical, 1.0)


def _inverse_information(scores: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, message: str) -> np.ndarray:
    """Return the covariance of ``theta``: the inverse of the information, by forward differences of the scores.

    ``scores`` gives the gradient of the log-likelihood at ``theta``; ``message`` is the
    ``LinAlgError``'s when the likelihood is not curved like a maximum there.
    """
    at = scores(theta)
    forward = [scores(theta + step) for step in _STEP * np.eye(len(theta))]
    hessian = (np.array(forward) - at) / _STEP
    try:  # Cholesky refuses an information that is not positive definite, which inv would turn into NaN errors
        factor = linalg.cho_factor(-(hessian + hessian.T) / 2)
    except linalg.LinAlgError as error:
        raise np.linalg.LinAlgError(message) from error
    return linalg.cho_solve(factor, np.eye(len(theta)))


class _Fit:
    """The simulated log-likelihood of the mixed logit model, its gradient, and its maximum.

    The columns are taken as differences from each task's first row and put on one scale by
    :func:`_on_one_scale`; ``theta`` holds the means, then the spreads, on that scale. The
    spreads are the entries of a lower-triangular factor ``L`` of the part-worths' covariance, row by
    row: its diagonal alone without ``correlated``, the whole triangle with it.
    """

    def __init__(
        self,
        x: np.ndarray,
        starts: np.ndarray,
        picked: np.ndarray,
        owners: np.ndarray,
        n_draws: int,
        rng: np.random.Generator,
        *,
        correlated: bool = False,
    ) -> None:
        self.x, self.scale, self.sizes, typical = _on_one_scale(x, starts)
        self.starts = starts
        self.chosen = self.x[picked]  # one row per task
        self.owner_of_row = np.repeat(owners, self.sizes)
        self.task_starts = np.r_[0, np.flatnonzero(np.diff(owners)) + 1]  # where each respondent's tasks start
        n_respondents, n_parameters = len(self.task_starts), x.shape[1]
        self.lower = np.tril_indices(n_parameters) if correlated else np.diag_indices(n_parameters)
        #: turns theta into the attributes' units: a mean by its column's scale, an entry of L by its row's
        self.unscale = 1.0 / np.concatenate([self.scale, self.scale[self.lower[0]]])
        self.typical = np.concatenate([typical, typical[self.lower[0]]])  # of each entry of theta
        self.draws = self.normal_draws((n_respondents, n_draws, n_parameters), rng)

    @staticmethod
    def normal_draws(shape: tuple[int, int, int], rng: np.random.Generator) -> np.ndarray:
        """Return standard normal quasi-random draws (scrambled Halton), respondent by draw by part-worth."""
        n_respondents, n_draws, n_parameters = shape
        halton = stats.qmc.Halton(d=n_parameters, scramble=True, rng=rng)
        uniform = halton.random(n_respondents * n_draws).clip(1e-12, 1 - 1e-12)
        return stats.norm.ppf(uniform).reshape(shape)

    def factor(self, theta: np.ndarray) -> np.ndarray:
        """Return the lower-triangular factor L that ``theta`` holds after the means."""
        n_parameters = self.x.shape[1]
        factor = np.zeros((n_parameters, n_parameters))
        factor[self.lower] = theta[n_parameters:]
        return factor

    def betas(self, theta: np.ndarray, draws: np.ndarray) -> np.ndarray:
        """Return every respondent's part-worths at every draw, ``b + L z``, on the scaled columns."""
        return theta[: self.x.shape[1]] + draws @ self.factor(theta).T

    def simulation_error(self, theta: np.ndarray, rng: np.random.Generator) -> float:
        """Return the standard deviation of the log-likelihood at ``theta`` over fresh sets of draws.

        The spread of one set's draws would overstate it, about one and a half to two times: they are quasi-random,
        and fill the space more evenly than independent draws do.
        """
        found = [
            self.likelihood(self.betas(theta, self.normal_draws(self.draws.shape, rng)))[0] for _ in range(_FRESH_DRAWS)
        ]
        return float(np.std(found, ddof=1))

    def evaluate(self, theta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Return the log-likelihood, each respondent's scores, the draws' log-likelihoods, and the betas."""
        betas = self.betas(theta, self.draws)
        log_likelihood, draw_log_likelihood, probability = self.likelihood(betas)
        n_parameters = self.x.shape[1]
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
        weighted = posterior[:, :, None] * per_draw
        # the derivative of beta_k by L_kj is z_j, so L_kj's score is the posterior mean of gradient_k z_j
        by_factor = np.matmul(weighted.transpose(0, 2, 1), self.draws)[:, self.lower[0], self.lower[1]]
        scores = np.hstack([weighted.sum(axis=1), by_factor])
        return log_likelihood, scores, draw_log_likelihood, betas

    def likelihood(self, betas: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return the log-likelihood, the draws' log-likelihoods, and the probability of each row at each draw.

        The work is laid out draw by row, so that each sum over a task runs along memory.
        """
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
        return log_likelihood, draw_log_likelihood, probability

    def maximize(self, start: np.ndarray) -> np.ndarray:
        """Return the means and spreads that maximize the simulated log-likelihood, on the scaled columns."""
        n_respondents = len(self.task_starts)

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            log_likelihood, scores, _, _ = self.evaluate(theta)
            return -log_likelihood / n_respondents, -scores.sum(axis=0) / n_respondents

        spreads = np.where(self.lower[0] == self.lower[1], _START_SPREAD, 0.0)  # independent, to start
        theta0 = np.concatenate([start * self.scale, spreads])
        found = optimize.minimize(objective, theta0, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 1000})
        if np.abs(found.jac).max() > _GRADIENT_TOLERANCE:
            warnings.warn(
                f"The mixed logit fit stopped with a gradient of {np.abs(found.jac).max():.2g} per respondent: "
                f"{found.message} Its estimates may not be the maximum.",
                category=RuntimeWarning,
                stacklevel=user_stacklevel(),
            )
        size = np.abs(found.x) * self.typical
        if size.max() > _LARGEST_ESTIMATE:
            largest = abs(found.x * self.unscale)[np.argmax(size)]  # that estimate, in the attributes' units
            warnings.warn(
                f"The mixed logit fit ran to a mean or spread of {largest:.3g}: the simulated likelihood still "
                "rises there, and the answers do not pin down the part-worths. More tasks per respondent help.",
                category=RuntimeWarning,
                stacklevel=user_stacklevel(),
            )
        return np.asarray(found.x)

    def covariance(self, theta: np.ndarray) -> np.ndarray:
        """Return the covariance of the means and spreads: the inverse of the information, by forward differences."""
        return _inverse_information(
            lambda at: self.evaluate(at)[1].sum(axis=0),
            theta,
            "The simulated likelihood is not curved like a maximum at the fit, so the estimates have no "
            "standard errors: the answers do not determine every mean and spread. More tasks per respondent help.",
        )


def _results(fit: _Fit, theta: np.ndarray, model: _Model, labels: pd.Index, conflevel: float) -> dict[str, Any]:
    """Return the population's part-worths, every respondent's, and the fit's summary, in the attributes' units."""
    n_parameters = len(model.parameters)
    log_likelihood, _, draw_log_likelihood, betas = fit.evaluate(theta)
    covariance = fit.covariance(theta) * np.outer(fit.unscale, fit.unscale)
    mean, factor = theta[:n_parameters] / fit.scale, fit.factor(theta * fit.unscale)
    tastes = factor @ factor.T  # the covariance of the respondents' part-worths
    spread = np.sqrt(np.diag(tastes))
    # the delta method: spread_k = sqrt(sum_j L_kj^2) moves by L_kj / spread_k with L_kj
    row = fit.lower[0]
    jacobian = np.zeros((n_parameters, len(row)))
    jacobian[row, np.arange(len(row))] = np.divide(
        factor[fit.lower], spread[row], out=np.zeros(len(row)), where=spread[row] > 0
    )
    spread_error = np.sqrt(np.einsum("ke,ef,kf->k", jacobian, covariance[n_parameters:, n_parameters:], jacobian))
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
                "spread": np.sqrt(np.einsum("ik,kl,il->i", contrasts, tastes, contrasts)),
            },
            index=index,
        ),
        "coefficients": pd.DataFrame(
            {
                "mean": mean,
                "std_error": errors[:n_parameters],
                "spread": spread,
                "spread_std_error": spread_error,
            },
            index=pd.Index(model.parameters, name="coefficient"),
        ),
        "covariance": pd.DataFrame(
            covariance[:n_parameters, :n_parameters], index=model.parameters, columns=model.parameters
        ),
        "spread_covariance": pd.DataFrame(tastes, index=model.parameters, columns=model.parameters),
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
