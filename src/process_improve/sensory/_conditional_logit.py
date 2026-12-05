# (c) Kevin Dunn, 2010-2026. MIT License.
r"""The conditional (multinomial) logit model, fitted by maximum likelihood.

A respondent picks one of the alternatives shown in a task. Alternative :math:`a` has a row
:math:`x_a` of attributes, and is picked with probability

.. math::

    p_a = \frac{\exp(x_a^\top \beta)}{\sum_{c \in \text{task}} \exp(x_c^\top \beta)}

(McFadden, 1974). The log-likelihood is concave, so Newton's method with a step that is halved
until the likelihood rises finds its maximum, when it has one.

It has none when some direction :math:`d` orders every task: the row picked has the highest
:math:`x^\top d` of its task, and in some task strictly so. The likelihood then rises for ever
along :math:`d`. With no such direction it falls along every one, and has one maximum (Albert and
Anderson, 1984, for the logistic model; the argument is the same here). A linear program finds
such a direction or shows that there is none, so the fit refuses those data before it starts.

References
----------
Albert, A. and Anderson, J. A. (1984), On the existence of maximum likelihood estimates in logistic
regression models, *Biometrika* 71, 1-10.

McFadden, D. (1974), Conditional logit analysis of qualitative choice behavior, in *Frontiers in
Econometrics* (ed. P. Zarembka), Academic Press, 105-142.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

#: Newton steps before the fit is given up. A fit takes fewer than 10.
MAX_STEPS = 50
#: A full Newton step that would raise the log-likelihood by less than this (half the step's decrement) is the last.
TOLERANCE = 1e-10
#: The shortest fraction of a Newton step tried.
MIN_FRACTION = 1e-6
#: A direction orders every task when its rows' margins sum to more than this, each coefficient within -1 and 1.
MARGIN = 1e-8


class NoFiniteEstimateError(ValueError):
    """The likelihood has no finite maximum: some direction orders every task."""


class NotConvergedError(RuntimeError):
    """Newton's method ran out of steps."""


def _probabilities(x: np.ndarray, starts: np.ndarray, beta: np.ndarray) -> tuple[np.ndarray, float]:
    """Return each alternative's probability of being picked, and the sum over tasks of the log of the denominators."""
    utility = x @ beta
    sizes = np.diff(np.append(starts, len(utility)))
    highest = np.repeat(np.maximum.reduceat(utility, starts), sizes)  # taken off, so exp cannot overflow
    weight = np.exp(utility - highest)
    total = np.add.reduceat(weight, starts)
    return weight / np.repeat(total, sizes), float(np.sum(np.log(total)) + highest[starts].sum())


def is_determined(differences: np.ndarray) -> bool:
    """Return whether differences between the rows of each task determine every coefficient.

    They do when they span every direction: the information matrix is then of full rank, at any
    coefficients. The rank is exact where the matrix's condition number is not: a column that is
    the same on every row of each task leaves a column of exact zeros here.
    """
    scale = np.abs(differences).max(axis=0, initial=0.0)
    return bool(scale.all()) and int(np.linalg.matrix_rank(differences / scale)) == differences.shape[1]


def _margins(x: np.ndarray, starts: np.ndarray, picked: np.ndarray) -> np.ndarray:
    """Return the row picked less each other row of its task, as directions, each different one once."""
    sizes = np.diff(np.append(starts, len(x)))
    margins = np.repeat(x[picked], sizes, axis=0)[~picked] - x[~picked]
    size = np.abs(margins).max(axis=1)
    # only a margin's direction matters, and on one scale the linear program drops no small entry
    return np.unique(margins[size > 0] / size[size > 0, None], axis=0)


def _is_ordered(margins: np.ndarray) -> bool:
    """Return whether some direction gives the row picked the highest value of every task, in one strictly."""
    best = linprog(-margins.sum(axis=0), A_ub=-margins, b_ub=np.zeros(len(margins)), bounds=(-1, 1))
    return -best.fun > MARGIN


def fit_conditional_logit(
    x: np.ndarray, starts: np.ndarray, picked: np.ndarray, clusters: np.ndarray | None = None
) -> dict[str, np.ndarray | float]:
    """Fit the conditional logit model.

    Parameters
    ----------
    x : numpy.ndarray
        One row per alternative shown, the alternatives of a task together.
    starts : numpy.ndarray
        The row at which each task starts, rising.
    picked : numpy.ndarray
        True on the row picked, one per task.
    clusters : numpy.ndarray, optional
        A label per task. Tasks with one label (one respondent's) may then be alike: the covariance
        is the sandwich estimate, the scores summed within each cluster, times G / (G - 1) for G
        clusters. Its rank is at most G - 1, so the caller gives more clusters than coefficients.

    Returns
    -------
    dict
        ``coefficients``; their ``covariance``, the inverse of the information unless ``clusters``
        is given; and the ``log_likelihood``.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the data do not determine every coefficient: the information matrix is singular.
    NoFiniteEstimateError
        If the likelihood has no finite maximum.
    NotConvergedError
        If Newton's method runs out of steps.
    """
    # only differences within a task matter: taken from its first row, a large common level costs no digits
    x = x - np.repeat(x[starts], np.diff(np.append(starts, len(x))), axis=0)
    scale = np.abs(x).max(axis=0)  # the columns on one scale: a price in thousands must not hide the others
    scale[scale == 0] = 1.0
    x = x / scale
    chosen = x[picked].sum(axis=0)

    def state(at: np.ndarray) -> tuple[np.ndarray, float]:
        p, log_denominators = _probabilities(x, starts, at)
        return p, float(chosen @ at) - log_denominators

    def curvature(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        weighted = x * p[:, None]
        means = np.add.reduceat(weighted, starts, axis=0)  # each task's expected row
        return weighted.T @ x - means.T @ means, chosen - weighted.sum(axis=0)

    margins = _margins(x, starts, picked)
    if not is_determined(margins):
        raise np.linalg.LinAlgError("The information matrix is singular: the data do not determine every coefficient.")
    if _is_ordered(margins):
        raise NoFiniteEstimateError("The likelihood has no finite maximum: some coefficient grows without limit.")
    beta = np.zeros(x.shape[1])
    p, log_likelihood = state(beta)
    for _ in range(MAX_STEPS):
        information, gradient = curvature(p)
        step = np.linalg.solve(information, gradient)
        if gradient @ step / 2 < TOLERANCE:  # so near the maximum that the full step lands on it
            p, log_likelihood = state(beta + step)
            beta = beta + step
            break
        fraction = 1.0  # a concave likelihood rises along the Newton direction for a short enough step
        trial_p, trial = state(beta + step)
        while trial < log_likelihood and fraction > MIN_FRACTION:
            fraction /= 2
            trial_p, trial = state(beta + fraction * step)
        beta, p, log_likelihood = beta + fraction * step, trial_p, trial
    else:
        raise NotConvergedError(f"The fit did not settle in {MAX_STEPS} Newton steps.")
    covariance = np.linalg.inv(curvature(p)[0])
    if clusters is not None:
        scores = np.add.reduceat(x * (picked - p)[:, None], starts, axis=0)  # each task's score
        labels, index = np.unique(clusters, return_inverse=True)
        summed = np.zeros((len(labels), x.shape[1]))
        np.add.at(summed, index, scores)
        covariance = covariance @ (summed.T @ summed) @ covariance * len(labels) / (len(labels) - 1)
    return {
        "coefficients": beta / scale,
        "covariance": covariance / np.outer(scale, scale),
        "log_likelihood": log_likelihood,
    }
