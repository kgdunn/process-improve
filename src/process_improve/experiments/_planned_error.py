# (c) Kevin Dunn. MIT License.
"""The degrees of freedom each test will have in a design whose runs share random effects, before it is run.

The analysis of a split-plot design tests a whole-plot factor against the differences between whole plots and a
subplot factor against those inside them, each on its own degrees of freedom. They are Satterthwaite's, at the
variances it estimates (:mod:`process_improve.experiments._analyses.split_plot`). Here they are worked out at the
variance ratios a design is planned for. In a balanced design they are those of the analysis of variance, and the power
is that of its F tests. The REML analysis often puts the whole-plot variance at zero when there are few whole plots, and
then finds an effect less often: with 4 whole plots in 15 of 100 experiments where the F test finds it in 19, and with 6
or more about as often.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from process_improve._linalg import safe_inverse

#: Below this, a quantity that is of order 1 by its scale is rounding error: a stratum with no degrees of freedom left.
_ROUNDING = 1e-8


def combined_df(nus: np.ndarray) -> float:
    """Return the denominator df of an F test from those of its independent directions (Fai and Cornelius, 1996)."""
    if len(nus) == 1 or np.allclose(nus, nus[0], rtol=1e-8):
        return float(np.mean(nus))
    if np.any(nus <= 2):
        return 2.0
    expected = float(np.sum(nus / (nus - 2.0)))
    return 2.0 * expected / (expected - len(nus))


class SharedRuns:
    """The random effects that the runs of a design share, and what every model of the design needs of them.

    Parameters
    ----------
    n_runs : int
        The number of runs.
    groups : dict of str to (np.ndarray, float)
        Each random effect's group of every run, and its variance over the run variance. An effect of ratio zero is
        left out: the runs are then independent.
    """

    def __init__(self, n_runs: int, groups: dict[str, tuple[np.ndarray, float]]) -> None:
        shared = [(pd.factorize(labels)[0], ratio) for labels, ratio in groups.values() if ratio > 0]
        # The run variance first: its groups are the runs themselves
        members = [np.eye(n_runs), *(np.eye(int(codes.max()) + 1)[codes] for codes, _ in shared)]
        covariance = members[0] + sum(ratio * z @ z.T for z, (_, ratio) in zip(members[1:], shared, strict=True))
        weight = safe_inverse(covariance, what="the covariance of the runs")
        self._weighted = [z.T @ weight for z in members]
        self._across = [[left @ z for z in members] for left in self._weighted]
        # tr(V_i V^-1 V_j V^-1) for each two variances: twice their expected information with no model taken out
        total = np.array([[np.sum(block**2) for block in row] for row in self._across])
        self.scale = np.sqrt(np.diag(total))
        self.total = total / np.outer(self.scale, self.scale)

    def taken_out(self, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Return what fitting these columns takes out of the information, their covariance, and the estimates' weights.

        With ``O = V^-1 X C X' V^-1``, the information ``tr(V_i P V_j P)`` of ``P = V^-1 - O`` is the total plus
        ``tr(V_i O V_j O) - 2 tr(V_i V^-1 V_j O)``, which needs no product of two matrices of the size of the runs.
        """
        reached = [weighted @ columns for weighted in self._weighted]
        covariance = safe_inverse(columns.T @ reached[0], what="X'V^-1 X")
        slopes = [each @ covariance for each in reached]
        squares = [each.T @ slope for each, slope in zip(reached, slopes, strict=True)]
        lost = np.array(
            [
                [
                    np.sum(squares[i] * squares[j].T) - 2 * np.sum(slopes[i] * (self._across[i][j] @ reached[j]))
                    for j in range(len(reached))
                ]
                for i in range(len(reached))
            ]
        )
        return lost / np.outer(self.scale, self.scale), covariance, slopes


class PlannedError:
    """The error of each test of a model on runs that share random effects.

    Parameters
    ----------
    runs : SharedRuns
        The random effects.
    matrix : np.ndarray of shape (n, p)
        The model matrix, of full column rank.
    own : np.ndarray of shape (n, b) or None
        Columns that a second copy of the design would have for itself, in any coding: the blocks' and the intercept.
    """

    def __init__(self, runs: SharedRuns, matrix: np.ndarray, own: np.ndarray | None = None) -> None:
        self._runs, (self._n_runs, self._n_columns), self._n_own = runs, matrix.shape, 0
        lost, self._covariance, self._slopes = runs.taken_out(matrix)
        of_each = np.zeros_like(lost)
        if own is not None:
            basis, sizes, _ = np.linalg.svd(own, full_matrices=False)
            basis = basis[:, sizes > _ROUNDING * sizes.max()]
            of_each, self._n_own = runs.taken_out(basis)[0], basis.shape[1]
        # Twice the expected REML information of the variances, for m copies: m times the first, plus the second
        self._per_copy, self._shared = runs.total + of_each, lost - of_each

    def df(self, contrasts: np.ndarray, copies: np.ndarray | None = None) -> np.ndarray:
        """Return the degrees of freedom of the error that tests ``contrasts @ beta = 0``, for each number of copies.

        0 where the model leaves none, as for a whole-plot factor when its settings use up the whole plots.
        """
        copies = np.ones(1) if copies is None else np.asarray(copies, dtype=float)
        sizes, axes = np.linalg.eigh(copies[:, None, None] * self._per_copy + self._shared)
        seen = sizes > _ROUNDING  # a combination of the variances that some part of the error shows
        variances, vectors = np.linalg.eigh(contrasts @ self._covariance @ contrasts.T)
        found = []
        for variance, direction in zip(variances, vectors.T @ contrasts, strict=True):
            # How each variance moves that of the estimate, along the axes of the information
            gradient = np.array([np.sum((slope @ direction) ** 2) for slope in self._slopes]) / self._runs.scale
            along = np.einsum("mji,j->mi", axes, gradient)
            unseen = np.where(seen, 0.0, np.abs(along)).max(axis=1) > _ROUNDING * np.abs(gradient).max()
            spread = np.sum(np.where(seen, along, 0.0) ** 2 / np.where(seen, sizes, 1.0), axis=1)
            found.append(np.where(unseen, 0.0, variance**2 / np.where(unseen, 1.0, spread)))
        residual = copies * self._n_runs - self._n_columns - (copies - 1) * self._n_own
        nus = np.where(residual > 0, np.array(found), 0.0).T
        return np.array([combined_df(each) if each.min() > 0 else 0.0 for each in nus])
