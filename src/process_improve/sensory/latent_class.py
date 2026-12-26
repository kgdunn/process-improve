# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Segments of respondents, each with part-worths of its own: the latent class logit model.

:func:`~process_improve.sensory.mixed_logit.choice_mixed_logit` spreads the respondents' part-worths
normally about a mean. The latent class model supposes instead a few segments: respondent :math:`n`
belongs to class :math:`c`, which holds a fraction :math:`\pi_c` of the respondents, and picks as the
conditional logit model with that class's part-worths :math:`\beta_c` says. Which class a respondent
belongs to is not observed, so the likelihood of their answers :math:`y_n` is

.. math::

    \sum_c \pi_c \prod_t P_{nt}(\beta_c)

(Kamakura and Russell 1989; Greene and Hensher 2003). It is the mixed logit model with a mixing
distribution that has :math:`C` points (Train 2009, section 6.2). Its logarithm, summed over the
respondents, is maximized from several random starts, as it can have more than one maximum.

By Bayes' rule, respondent :math:`n` belongs to class :math:`c` with probability

.. math::

    h_{nc} = \frac{\pi_c \prod_t P_{nt}(\beta_c)}{\sum_d \pi_d \prod_t P_{nt}(\beta_d)},

given their answers, and :math:`\sum_c h_{nc} \beta_c` estimates their own part-worths (Train 2009,
section 11.2).

The number of classes is the analyst's choice. The likelihood rises with every class added, so the
fits are compared by the Bayesian information criterion, :math:`-2 \log L + q \log N` for
:math:`q` estimates and :math:`N` respondents, the smallest being the best (Greene and Hensher 2003).

References
----------
Greene, W. H. and Hensher, D. A. (2003), A latent class model for discrete choice analysis: contrasts
with mixed logit, *Transportation Research Part B* 37, 681-698.

Kamakura, W. A. and Russell, G. J. (1989), A probabilistic choice model for market segmentation and
elasticity structure, *Journal of Marketing Research* 26, 379-390.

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
from scipy import optimize, stats
from scipy.special import logsumexp

from process_improve._linalg import relative_tolerance
from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.sensory.choice import _contrasts
from process_improve.sensory.mixed_logit import _answers, _check_task, _inverse_information, _on_one_scale, _pooled
from process_improve.univariate.metrics import _check_probability

if TYPE_CHECKING:
    from process_improve.sensory.choice import _Attributes, _Model

#: The fewest classes: one class is the pooled fit.
_FEWEST_CLASSES = 2
#: The random starts of the fit; ``starts_at_best`` says how many reach the largest likelihood.
_STARTS = 10
#: A start's part-worths are the pooled ones plus a normal draw of this standard deviation, in scaled units.
_START_SPREAD = 1.0
#: A fit whose largest gradient, per respondent, is above this is reported as not converged.
_GRADIENT_TOLERANCE = 1e-4
#: A part-worth, or a standard error, beyond this times its column's typical size is one the answers do not pin down.
_LARGEST_ESTIMATE = 50.0
#: Two starts reach the same maximum when their log-likelihoods differ by less than this fraction of the largest.
_SAME_MAXIMUM = 1e-7


def choice_latent_class(
    data: pd.DataFrame,
    attributes: _Attributes,
    n_classes: int,
    choice: str = "choice",
    task: Sequence[str] = ("respondent", "set"),
    *,
    conflevel: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    r"""Fit the latent class logit model to a choice experiment: segments, and the part-worths of each.

    Each respondent belongs to one of ``n_classes`` classes, not observed, and picks as the
    conditional logit model of :func:`~process_improve.sensory.choice.choice_analysis` with their
    class's part-worths says (see the module notes). The fit maximizes the likelihood from several
    random starts about the pooled fit.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per profile shown to a respondent, with a column per attribute, as for
        :func:`~process_improve.sensory.choice.choice_analysis`.
    attributes : sequence of Factor or dict
        The attributes, as for :func:`~process_improve.sensory.choice.choice_design`.
    n_classes : int
        The number of classes, 2 or more; one class is the pooled fit of ``choice_analysis``.
    choice : str, default "choice"
        The column marking the profile picked: 1 or True on that row, 0 or False on the others.
    task : sequence of str, default ("respondent", "set")
        The columns that together name one showing of a set to one respondent: the first names
        the respondent, and the others the set.
    conflevel : float, default 0.95
        The confidence level of the intervals of the part-worths.
    random_state : int, numpy.random.Generator or None
        Seeds the random starts; the same seed gives the same fit.

    Returns
    -------
    dict[str, Any]
        - ``classes``: by class, numbered from 1 in order of size, the ``fraction`` of the
          respondents it holds and its ``std_error``.
        - ``part_worths``: by class, attribute and level, as ``choice_analysis`` gives them: the
          ``part_worth``, its ``std_error``, ``ci_low`` and ``ci_high``.
        - ``coefficients``: by class and the part-worths the model estimates, the ``estimate`` and
          its ``std_error``.
        - ``membership``: by respondent, the probability of each class given their answers; each
          row adds up to 1.
        - ``respondents``: by respondent, attribute and level, the respondent's ``part_worth``: each
          class's part-worth weighted by the probability that the respondent belongs to it.
        - ``log_likelihood``; ``log_likelihood_pooled``, that of the conditional logit fit;
          ``aic`` and ``bic``, the Akaike and Bayesian information criteria, to compare fits with
          other numbers of classes (``bic`` counts the respondents); ``starts_at_best``, how many
          of the ten random starts reach the largest likelihood: the more, the less likely that a
          larger one was missed; ``n_classes``, ``n_respondents`` and ``n_tasks``.

    Raises
    ------
    TypeError
        If ``n_classes`` is not a whole number, ``task`` is not a sequence of column names, or
        ``random_state`` is not an integer, a generator or None.
    ValueError
        If ``n_classes`` is below 2, a column is missing, a level is not one of its attribute's, a
        task does not have two or more profiles with one picked, ``task`` does not name a
        respondent and a set, the respondents' column is named ``class``, ``attribute`` or
        ``level``, every respondent answers one task, or there are no more respondents than the
        model has part-worths and fractions.
    numpy.linalg.LinAlgError
        If the answers do not determine every part-worth of the pooled fit, as when a level is
        never shown or an attribute never differs within a task. The message names the attribute,
        and the level.
    NoFiniteEstimateError
        If the pooled part-worths have no finite estimate, as for ``choice_analysis``.
    NotConvergedError
        If the pooled fit, about which the starts are drawn, does not settle.

    Warns
    -----
    RuntimeWarning
        When the best start stops before the gradient is near zero, so its estimates may not be the
        maximum. When only one start reaches the largest likelihood (``starts_at_best`` is 1), so
        another ``random_state`` may find a larger one, with other classes. When the answers do not
        pin down a class's part-worths: a part-worth or its standard error is very large, or the
        likelihood is not curved like a maximum at the fit and the standard errors are NaN. A class
        whose respondents always pick one level, a class of very few respondents, or two classes
        alike do this; the warning names the classes and says that fewer classes help. The
        log-likelihood and the information criteria are still given.

    Notes
    -----
    A class's fraction is :math:`\exp(\alpha_c) / \sum_d \exp(\alpha_d)` with the last class's
    :math:`\alpha` at 0; its standard error comes from those of the :math:`\alpha` by the delta method.
    The classes are numbered by size after the fit, so their order does not depend on the start.

    The intervals of the part-worths use the normal distribution, as for any maximum likelihood fit;
    those of ``choice_analysis`` use Student's t on the respondents.

    Examples
    --------
    Sixty respondents choose between two brands eight times. Forty of them prefer the first brand,
    with a part-worth of 1.5, and twenty the second, with -1.5. The pooled fit finds a small
    preference for the first brand; two classes find both segments.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from process_improve.sensory import choice_analysis, choice_latent_class
    >>> rng = np.random.default_rng(0)
    >>> worth = np.repeat([1.5, -1.5], [40, 20])
    >>> picked = rng.random((60, 8)) < 1 / (1 + np.exp(-2 * worth[:, None]))
    >>> data = pd.DataFrame({
    ...     "respondent": np.repeat(np.arange(60), 16),
    ...     "set": np.tile(np.repeat(np.arange(8), 2), 60),
    ...     "brand": ["ours", "theirs"] * 480,
    ...     "choice": np.stack([picked, ~picked], axis=2).ravel().astype(int),
    ... })
    >>> brand = [{"name": "brand", "type": "categorical", "levels": ["ours", "theirs"]}]
    >>> round(float(choice_analysis(data, brand)["coefficients"].iloc[0]), 1)
    0.3
    >>> found = choice_latent_class(data, brand, 2, random_state=0)
    >>> found["classes"]["fraction"].round(2).tolist()
    [0.67, 0.33]
    >>> found["coefficients"]["estimate"].round(1).tolist()
    [1.3, -1.7]
    """
    _check_probability("conflevel", conflevel)
    if isinstance(n_classes, bool) or not isinstance(n_classes, numbers.Integral):
        raise TypeError(f"n_classes must be a whole number, not {n_classes!r}.")
    if n_classes < _FEWEST_CLASSES:
        raise ValueError(f"n_classes must be 2 or more (one class is choice_analysis's fit); got {n_classes}.")
    _check_task(task)
    answers = _answers(data, attributes, choice, task, (), opt_out=False, reserved=("class",))
    n_estimates = n_classes * len(answers.model.parameters) + n_classes - 1
    if len(answers.labels) <= n_estimates:
        raise ValueError(
            f"The model has {n_estimates} part-worths and fractions, and needs more respondents than that; "
            f"the data have {len(answers.labels)}."
        )
    pooled = _pooled(answers)
    fit = _Fit(answers.x, answers.starts, answers.picked, answers.owners, int(n_classes))
    theta, at_best = fit.maximize(np.asarray(pooled["coefficients"]), check_random_state(random_state))
    log_likelihood = fit.evaluate(theta)[0]
    return _results(fit, theta, answers.model, answers.labels, conflevel) | {
        "log_likelihood": log_likelihood,
        "log_likelihood_pooled": float(pooled["log_likelihood"]),
        "aic": -2 * log_likelihood + 2 * n_estimates,
        "bic": -2 * log_likelihood + n_estimates * float(np.log(len(answers.labels))),
        "starts_at_best": at_best,
        "n_classes": int(n_classes),
        "n_respondents": len(answers.labels),
        "n_tasks": answers.n_tasks,
    }


class _Fit:
    r"""The log-likelihood of the latent class model, its gradient, and its maximum.

    The columns are taken as differences from each task's first row and put on one scale by
    :func:`~process_improve.sensory.mixed_logit._on_one_scale`. ``theta`` holds each class's
    part-worths on that scale, class by class, then the :math:`\alpha` of every class but the last,
    whose :math:`\alpha` is 0.
    """

    def __init__(self, x: np.ndarray, starts: np.ndarray, picked: np.ndarray, owners: np.ndarray, n_classes: int):
        self.x, self.scale, self.sizes, self.typical = _on_one_scale(x, starts)
        self.starts = starts
        self.chosen = self.x[picked]  # one row per task
        self.task_starts = np.r_[0, np.flatnonzero(np.diff(owners)) + 1]  # where each respondent's tasks start
        self.n_classes = n_classes

    def unpack(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return each class's part-worths (class by part-worth) and the logarithm of its fraction."""
        n_parameters = self.x.shape[1]
        alpha = np.append(theta[self.n_classes * n_parameters :], 0.0)
        return theta[: self.n_classes * n_parameters].reshape(self.n_classes, n_parameters), alpha - logsumexp(alpha)

    def pack(self, betas: np.ndarray, log_fractions: np.ndarray) -> np.ndarray:
        """Return the ``theta`` of part-worths and fractions, the inverse of :meth:`unpack`."""
        return np.concatenate([betas.ravel(), log_fractions[:-1] - log_fractions[-1]])

    def evaluate(self, theta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return the log-likelihood, each respondent's scores, and each respondent's probability of each class."""
        betas, log_fractions = self.unpack(theta)
        utility = self.x @ betas.T  # row, class
        highest = np.maximum.reduceat(utility, self.starts, axis=0)
        weight = np.exp(utility - np.repeat(highest, self.sizes, axis=0))
        total = np.add.reduceat(weight, self.starts, axis=0)
        probability = weight / np.repeat(total, self.sizes, axis=0)
        joint = np.add.reduceat(self.chosen @ betas.T - highest - np.log(total), self.task_starts, axis=0)
        joint += log_fractions  # respondent, class: the log of the fraction times the likelihood of the answers
        each = logsumexp(joint, axis=1)
        membership = np.exp(joint - each[:, None])
        # the gradient of a respondent's log-likelihood in a class: the rows picked less the rows expected
        expected = np.add.reduceat(probability[:, :, None] * self.x[:, None, :], self.starts, axis=0)
        gradient = np.add.reduceat(self.chosen[:, None, :] - expected, self.task_starts, axis=0)
        scores = np.hstack(
            [
                (membership[:, :, None] * gradient).reshape(len(each), -1),
                membership[:, :-1] - np.exp(log_fractions[:-1]),
            ]
        )
        return float(each.sum()), scores, membership

    def maximize(self, pooled: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        """Return the best ``theta`` of the starts, its classes in order of size, and how many starts reach it."""
        n_respondents, n_parameters = len(self.task_starts), self.x.shape[1]

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            log_likelihood, scores, _ = self.evaluate(theta)
            return -log_likelihood / n_respondents, -scores.sum(axis=0) / n_respondents

        found = []
        for _ in range(_STARTS):
            betas = pooled * self.scale + rng.normal(0.0, _START_SPREAD, (self.n_classes, n_parameters))
            theta0 = np.concatenate([betas.ravel(), np.zeros(self.n_classes - 1)])
            found.append(
                optimize.minimize(objective, theta0, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 2000})
            )
        best = min(found, key=lambda result: result.fun)
        same = relative_tolerance(best.fun, rtol=_SAME_MAXIMUM)
        at_best = sum(abs(result.fun - best.fun) <= same for result in found)
        if at_best == 1:
            warnings.warn(
                f"Only one of the {_STARTS} random starts reached the largest log-likelihood, so another start may "
                "reach a larger one, with other classes. Fit again with other values of random_state and keep the "
                "fit with the largest log_likelihood, or fit fewer classes.",
                category=RuntimeWarning,
                stacklevel=user_stacklevel(),
            )
        if np.abs(best.jac).max() > _GRADIENT_TOLERANCE:
            warnings.warn(
                f"The latent class fit stopped with a gradient of {np.abs(best.jac).max():.2g} per respondent: "
                f"{best.message} Its estimates may not be the maximum.",
                category=RuntimeWarning,
                stacklevel=user_stacklevel(),
            )
        betas, log_fractions = self.unpack(best.x)
        order = np.argsort(-log_fractions, kind="stable")  # the largest class first, whichever start found it
        return self.pack(betas[order], log_fractions[order]), at_best


def _warn_undetermined(betas: np.ndarray, errors: np.ndarray) -> None:
    """Warn of the classes whose part-worths the answers do not pin down, from their typical sizes and errors.

    A class whose respondents always pick one level has a likelihood that rises without end as its
    part-worths grow, so the fit stops at large part-worths with larger standard errors; a class of
    very few respondents, or two classes alike, leave the likelihood flat in some direction. Each
    shows as a part-worth, or a standard error, beyond ``_LARGEST_ESTIMATE``, or as an information
    that cannot be inverted (NaN errors).
    """
    loose = np.flatnonzero(((np.abs(betas) > _LARGEST_ESTIMATE) | (errors > _LARGEST_ESTIMATE)).any(axis=1))
    singular = np.isnan(errors).all()
    if not (loose.size or singular):
        return
    # a singular information does not say which class it comes from, unless a class's part-worths ran off
    which = "class " + ", ".join(str(c + 1) for c in loose) if loose.size else "the classes"
    errors_are = " The standard errors are NaN." if singular else ""
    warnings.warn(
        f"The answers do not pin down the part-worths of {which}: a class whose respondents always pick one "
        "level, a class of very few respondents, or two classes alike do this. Fewer classes help; the "
        f"log-likelihood and the information criteria still compare numbers of classes.{errors_are}",
        category=RuntimeWarning,
        stacklevel=user_stacklevel(),
    )


def _results(fit: _Fit, theta: np.ndarray, model: _Model, labels: pd.Index, conflevel: float) -> dict[str, Any]:
    """Return the classes, their part-worths, and every respondent's, in the attributes' units."""
    n_classes, n_parameters = fit.n_classes, len(model.parameters)
    unscale = np.concatenate([np.tile(1.0 / fit.scale, n_classes), np.ones(n_classes - 1)])
    try:
        covariance = _inverse_information(lambda at: fit.evaluate(at)[1].sum(axis=0), theta, "")
    except np.linalg.LinAlgError:  # the fit is still worth its log-likelihood, to compare numbers of classes
        covariance = np.full((len(theta), len(theta)), np.nan)
    betas, log_fractions = fit.unpack(theta)
    scaled_errors = np.sqrt(np.diag(covariance))[: n_classes * n_parameters].reshape(betas.shape)
    _warn_undetermined(betas * fit.typical, scaled_errors * fit.typical)
    covariance *= np.outer(unscale, unscale)
    betas = betas / fit.scale
    fractions = np.exp(log_fractions)
    # the delta method: fraction c moves by fraction_c (1[c = d] - fraction_d) with alpha_d, for d before the last
    jacobian = (np.diag(fractions) - np.outer(fractions, fractions))[:, :-1]
    fraction_error = np.sqrt(
        np.einsum(
            "cd,de,ce->c", jacobian, covariance[n_classes * n_parameters :][:, n_classes * n_parameters :], jacobian
        )
    )
    errors = np.sqrt(np.diag(covariance))[: n_classes * n_parameters].reshape(n_classes, n_parameters)
    quantile = float(stats.norm.ppf(0.5 + conflevel / 2))
    contrasts, index = _contrasts(model)
    classes = pd.RangeIndex(1, n_classes + 1, name="class")
    level = betas @ contrasts.T  # class, level
    level_error = np.sqrt(
        [
            np.einsum("ik,kl,il->i", contrasts, covariance[block, block], contrasts)
            for block in (slice(c * n_parameters, (c + 1) * n_parameters) for c in range(n_classes))
        ]
    )
    by_class = pd.MultiIndex.from_tuples([(c, *each) for c in classes for each in index], names=["class", *index.names])
    membership = fit.evaluate(theta)[2]
    by_respondent = pd.MultiIndex.from_tuples(
        [(label, *each) for label in labels for each in index], names=[labels.name, *index.names]
    )
    return {
        "classes": pd.DataFrame({"fraction": fractions, "std_error": fraction_error}, index=classes),
        "part_worths": pd.DataFrame(
            {
                "part_worth": level.ravel(),
                "std_error": level_error.ravel(),
                "ci_low": (level - quantile * level_error).ravel(),
                "ci_high": (level + quantile * level_error).ravel(),
            },
            index=by_class,
        ),
        "coefficients": pd.DataFrame(
            {"estimate": betas.ravel(), "std_error": errors.ravel()},
            index=pd.MultiIndex.from_product([classes, model.parameters], names=["class", "coefficient"]),
        ),
        "membership": pd.DataFrame(membership, index=labels, columns=classes),
        "respondents": pd.DataFrame({"part_worth": (membership @ level).ravel()}, index=by_respondent),
    }
