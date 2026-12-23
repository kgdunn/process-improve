"""How many components a multivariate model keeps, and whether a component is real.

A rule that chooses a number of components, or that calls a component or a term real, holds at the
rate it states on a table of pure noise, and still finds the components that are there. The error it
judges by is the error of a cell that was observed (#1978).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, LeaveOneOut

from process_improve.multivariate.methods import MBPLS, PLS


def _two_responses(rows: int = 40, *, missing: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Six X columns and two responses of one latent variable, the second missing in the first ``missing`` rows."""
    rng = np.random.default_rng(3)
    latent = rng.standard_normal((rows, 1))
    X = pd.DataFrame(latent @ rng.standard_normal((1, 6)) + rng.standard_normal((rows, 6)))
    Y = pd.DataFrame(latent + rng.standard_normal((rows, 2)), columns=["y1", "y2"])
    Y.iloc[:missing, 1] = np.nan
    return X, Y


class TestTheErrorIsOverTheObservedCells:
    """RMSECV divided PRESS by every held-out Y cell, so a missing one made the error look smaller."""

    def test_pls_agrees_with_its_own_held_out_predictions(self) -> None:
        """Each response's RMSECV, and the total, are the root mean square over the cells observed.

        Half of the second response is missing: its RMSECV was sqrt(1/2) of the value here.
        """
        X, Y = _two_responses()
        out = PLS.select_n_components(X, Y, cv=KFold(5, shuffle=True, random_state=0), max_components=2)
        squared = (Y - out.cv_predictions) ** 2  # NaN where Y is
        expected = [*np.sqrt(squared.mean()), np.sqrt(np.nanmean(squared))]
        np.testing.assert_allclose(out.rmsecv.loc[out.n_components], expected, rtol=1e-12)

    def test_mbpls_agrees_with_its_own_held_out_predictions(self) -> None:
        """The same for the multiblock model, and for the error of each fold."""
        X, Y = _two_responses()
        folds = KFold(5, shuffle=True, random_state=0)
        blocks = {"a": X.iloc[:, :3], "b": X.iloc[:, 3:]}
        out = MBPLS.select_n_components(blocks, Y, cv=folds, max_components=2)
        squared = ((Y - out.cv_predictions) ** 2).to_numpy()
        assert out.rmsecv[out.n_components] == pytest.approx(np.sqrt(np.nanmean(squared)), rel=1e-12)
        by_fold = [np.sqrt(np.nanmean(squared[test])) for _, test in folds.split(X)]
        np.testing.assert_allclose(out.per_fold_rmsecv.loc[out.n_components], by_fold, rtol=1e-12)

    @pytest.mark.parametrize("model", [PLS, MBPLS])
    def test_a_fold_with_no_observed_response_is_not_a_perfect_fold(self, model: type) -> None:
        """One row held out at a time, with the only response missing in 8 of 24 rows.

        Such a fold had an error of 0, which lowered the mean and moved the standard error that the
        "1se" rule adds. It now has none, so both are those of the 16 folds that judged a row.
        """
        X, Y = _two_responses(24, missing=8)
        data = X if model is PLS else {"a": X.iloc[:, :3], "b": X.iloc[:, 3:]}
        out = model.select_n_components(data, Y[["y2"]], cv=LeaveOneOut(), max_components=2)
        per_fold = out.per_fold_rmsecv.to_numpy()
        assert np.isnan(per_fold[:, :8]).all()
        judged = per_fold[:, 8:]
        np.testing.assert_allclose(out.se_rmsecv, judged.std(axis=1, ddof=1) / 4, rtol=1e-12)
        total = out.rmsecv["total"] if model is PLS else out.rmsecv
        np.testing.assert_allclose(total, np.sqrt(np.mean(judged**2, axis=1)), rtol=1e-12)

    def test_the_votes_of_the_repeats_pass_over_such_a_fold(self) -> None:
        """Twelve folds of two rows, over 24 rows with 14 responses missing: some fold judges nothing."""
        X, Y = _two_responses(24, missing=14)
        out = PLS.select_n_components(X, Y[["y2"]], cv=12, n_repeats=4, max_components=2, random_state=0)
        assert out.per_fold_rmsecv.isna().any().any()
        assert out.selection_distribution.sum() == pytest.approx(1.0)
        by_hand = np.array([out.per_fold_rmsecv.iloc[:, 12 * r : 12 * (r + 1)].mean(axis=1) for r in range(4)])
        least = PLS.select_n_components(
            X, Y[["y2"]], cv=12, n_repeats=4, max_components=2, random_state=0, selection_rule="min"
        ).selection_distribution
        assert least[1] == np.mean(by_hand[:, 0] < by_hand[:, 1])

    def test_the_criteria_table_passes_over_such_a_fold(self) -> None:
        """``compare_cv_criteria`` with one row held out at a time: its 1-SE rule reads the folds that judged a row."""
        X, Y = _two_responses(24, missing=8)
        settings = {"cv": LeaveOneOut(), "max_components": 2}
        table = PLS.compare_cv_criteria(X, Y[["y2"]], random_state=0, n_cv_permutations=0, **settings)
        selected = PLS.select_n_components(X, Y[["y2"]], **settings)
        assert table.recommendations.loc["q2_1se", "n_components"] == selected.n_components
