# (c) Kevin Dunn, 2010-2026. MIT License. Based on own private work over the years.
"""Robust building blocks for the resistant multivariate estimators (#191).

Partial Robust M-regression needs two primitives the package did not already
have: a multivariate location estimate that a handful of bad rows cannot drag
away, and a weight function that lets an observation's influence decay with its
distance instead of being switched off at a threshold.

Both are deliberately small and free of estimator state, so they can be reused
by any other resistant method added later.
"""

from __future__ import annotations

import numpy as np


def fair_weights(distances: np.ndarray, cutoff: float) -> np.ndarray:
    r"""Fair weight function, :math:`w(z) = (1 + |z| / c)^{-2}`.

    The weight falls off smoothly and never reaches zero, which is what makes
    the reweighting loop in Partial Robust M-regression converge: a hard cutoff
    (Huber's, or trimming) lets an observation cross the boundary and flip its
    weight between iterations, so the loop can cycle instead of settling.

    Parameters
    ----------
    distances : np.ndarray
        Standardized distances or residuals, of any shape. Signs are ignored.
    cutoff : float
        Tuning constant :math:`c`, strictly positive. An observation at
        :math:`|z| = c` gets weight 0.25. Serneels et al. recommend 4.

    Returns
    -------
    np.ndarray
        Weights in :math:`(0, 1]`, the same shape as ``distances``.

    Raises
    ------
    ValueError
        If ``cutoff`` is not strictly positive, or ``distances`` is not finite.

    Examples
    --------
    >>> fair_weights(np.array([0.0, 4.0]), cutoff=4.0)
    array([1.  , 0.25])
    """
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError(f"cutoff must be a positive finite number; got {cutoff!r}.")
    distances = np.asarray(distances, dtype=float)
    if not np.all(np.isfinite(distances)):
        raise ValueError("distances must be finite (no NaN / inf).")
    with np.errstate(over="ignore"):  # beyond about 1e154 the square is inf and the weight 0, which it is to rounding
        return 1.0 / (1.0 + np.abs(distances) / cutoff) ** 2


def row_norms(values: np.ndarray) -> np.ndarray:
    """Return the Euclidean length of each row of a 2-D array, finite where the row's squares overflow.

    A square overflows beyond about 1e154, so the length of a row that far out was ``inf`` (#1114).
    Each row is divided first by the power of two just above its largest absolute value, which
    is exact, and the length multiplied back: a row whose squares neither overflow nor underflow
    has the same length, bit for bit.

    Parameters
    ----------
    values : np.ndarray
        Finite data of shape (n_samples, n_features).

    Returns
    -------
    np.ndarray
        The length of each row, of shape (n_samples,). A length beyond the largest float is inf, with
        numpy's overflow warning, as ``numpy.linalg.norm`` gives it.
    """
    _, exponent = np.frexp(np.max(np.abs(values), axis=1, initial=0.0))
    # ldexp scales by the power of two without forming it: at 2**1023 and above that power is 2**1024, which
    # overflowed to inf and gave the row a length of inf * 0, NaN (#1149).
    return np.ldexp(np.linalg.norm(np.ldexp(values, -exponent[:, np.newaxis]), axis=1), exponent)


def l1_median(X: np.ndarray, *, tol: float = 1e-8, max_iter: int = 200) -> np.ndarray:
    """Spatial (L1) median: the point minimizing the sum of Euclidean distances to the rows.

    This is the multivariate location estimate Partial Robust M-regression
    measures leverage against. Unlike the coordinate-wise median it is
    equivariant under rotation, which matters here because the scores it is
    applied to have no privileged axes; and unlike the mean it has a breakdown
    point of 0.5, so half the rows may be arbitrarily bad before it moves.

    Solved by the modified Weiszfeld iteration of Vardi and Zhang (2000). Plain
    Weiszfeld divides by the distance to each row and so fails the moment an
    iterate lands exactly on a data point; the modification bounds the step by
    how much weight sits at that point, which both fixes the division and keeps
    the iteration descending.

    Parameters
    ----------
    X : np.ndarray
        Data of shape (n_samples, n_features).
    tol : float, optional
        Convergence tolerance on the step length, default 1e-8, as a fraction of the
        rows' median distance from the coordinate-wise median, so the estimate does not
        depend on the units of ``X``. Also the radius, as the same fraction, within
        which a row counts as sitting on the current estimate.
    max_iter : int, optional
        Maximum iterations, default 200.

    Returns
    -------
    np.ndarray
        The L1 median, of shape (n_features,).

    Raises
    ------
    ValueError
        If ``X`` is not 2-D, is empty, or is not finite.

    References
    ----------
    Y. Vardi and C.-H. Zhang, "The multivariate L1-median and associated data
    depth", PNAS, 97 (2000), 1423-1426.

    Examples
    --------
    >>> l1_median(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    array([0.5, 0.5])
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional (n_samples, n_features); got {X.ndim} dimension(s).")
    if X.shape[0] == 0:
        raise ValueError("X must have at least one row.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must be finite (no NaN / inf).")

    # The coordinate-wise median is already robust, so the iteration starts
    # inside the bulk of the data rather than having to walk in from the mean.
    estimate = np.median(X, axis=0)
    # 0 only where more than half the rows sit on that point, which is then the L1 median.
    radius = tol * float(np.median(row_norms(X - estimate)))

    for _ in range(max_iter):
        offsets = X - estimate
        # A row far enough out that its squares overflow still pulls the estimate, as every row does, by a unit
        # vector towards it: an infinite distance left it no pull at all (#1114).
        distances = row_norms(offsets)
        on_estimate = distances <= radius
        if on_estimate.all():
            # Every row coincides with the estimate: it is already the median.
            break

        away = ~on_estimate
        inverse = 1.0 / distances[away]
        # The Weiszfeld step: an inverse-distance weighted mean of the rows.
        weiszfeld = (X[away] * inverse[:, None]).sum(axis=0) / inverse.sum()

        n_on_estimate = int(on_estimate.sum())
        if n_on_estimate == 0:
            candidate = weiszfeld
        else:
            # Vardi-Zhang: rows sitting on the estimate exert a pull of their own
            # that the Weiszfeld step cannot see. Damping the step by how much
            # weight sits there keeps the iteration from overshooting past them.
            pull = float(np.linalg.norm((offsets[away] * inverse[:, None]).sum(axis=0)))
            if pull <= tol:
                break
            damping = min(1.0, n_on_estimate / pull)
            candidate = (1.0 - damping) * weiszfeld + damping * estimate

        step = float(np.linalg.norm(candidate - estimate))
        estimate = candidate
        if step <= radius:
            break

    return estimate
