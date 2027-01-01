# (c) Kevin Dunn. MIT License.
"""The degrees of freedom each test will have in a design whose runs share random effects, before it is run.

The analysis of a split-plot design tests a whole-plot factor against the differences between whole plots and a
subplot factor against those inside them, each on its own degrees of freedom. Its tests are Satterthwaite's, at the
variances it estimates (:mod:`process_improve.experiments._analyses.split_plot`). Here they are worked out at the
variance ratios a design is planned for, so that the power of a planned test is the power of the test that is made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from process_improve.experiments._analyses.split_plot import combined_df

#: Below this fraction of its own size, a quantity is rounding error: a stratum with no degrees of freedom left.
_ROUNDING = 1e-8


class PlannedError:
    """The error of each test of a model on runs that share random effects.

    Parameters
    ----------
    matrix : np.ndarray of shape (n, p)
        The model matrix, of full column rank.
    groups : dict of str to (np.ndarray, float)
        Each random effect's group of every run, and its variance over the run variance. An effect of ratio zero is
        left out: the runs are then independent.
    own : np.ndarray of shape (n, b) or None
        Columns of the model that a second copy of the design would have for itself, the blocks' and the intercept.
    """

    def __init__(
        self, matrix: np.ndarray, groups: dict[str, tuple[np.ndarray, float]], own: np.ndarray | None = None
    ) -> None:
        shared = [(pd.factorize(labels)[0], ratio) for labels, ratio in groups.values() if ratio > 0]
        # The run variance first: its groups are the runs themselves
        members = [np.eye(len(matrix)), *(np.eye(int(codes.max()) + 1)[codes] for codes, _ in shared)]
        weight = np.linalg.inv(
            members[0] + sum(ratio * z @ z.T for z, (_, ratio) in zip(members[1:], shared, strict=True))
        )

        def taken_out(columns: np.ndarray) -> np.ndarray:
            weighted = weight @ columns
            return weighted @ np.linalg.solve(columns.T @ weighted, weighted.T)

        alone = weight if own is None else weight - taken_out(own)
        rest = alone - (weight - taken_out(matrix))  # what the columns that every copy shares take out

        def products(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            """Return the trace of ``V_i left V_j right`` for each pair of the random effects' covariances."""
            pairs = [[np.sum((zi.T @ left @ zj) * (zi.T @ right @ zj)) for zj in members] for zi in members]
            return np.array(pairs)

        # Twice the expected REML information of the variances, for m copies: m, less the shared columns' part
        self._scale = np.sqrt(np.diag(products(weight, weight)))
        size = np.outer(self._scale, self._scale)
        self._per_copy, self._shared = (
            products(alone, alone) / size,
            (products(rest, rest) - 2 * products(alone, rest)) / size,
        )
        self._covariance = np.linalg.inv(matrix.T @ weight @ matrix)
        slopes = weight @ matrix @ self._covariance
        self._members = [z.T @ slopes for z in members]  # its square is how a variance moves that of an estimate

    def df(self, contrasts: np.ndarray, copies: np.ndarray | None = None) -> np.ndarray:
        """Return the degrees of freedom of the error that tests ``contrasts @ beta = 0``, for each number of copies.

        0 where the model leaves none, as for a whole-plot factor when its settings use up the whole plots.
        """
        copies = np.ones(1) if copies is None else np.asarray(copies, dtype=float)
        information = copies[:, None, None] * self._per_copy + self._shared
        inverse = np.linalg.pinv(information, rcond=_ROUNDING, hermitian=True)
        variances, vectors = np.linalg.eigh(contrasts @ self._covariance @ contrasts.T)
        found = []
        for variance, direction in zip(variances, vectors.T @ contrasts, strict=True):
            gradient = np.array([np.sum((member @ direction) ** 2) for member in self._members]) / self._scale
            solved = inverse @ gradient
            # A variance that no part of the error shows leaves the test with nothing to be made against
            missed = np.abs(np.einsum("mij,mj->mi", information, solved) - gradient).max(axis=1)
            found.append(np.where(missed > _ROUNDING * np.abs(gradient).max(), 0.0, variance**2 / (solved @ gradient)))
        return np.array([combined_df(each) if each.min() > 0 else 0.0 for each in np.array(found).T])
