"""How many components a multivariate model keeps, and whether a component is real.

A rule that chooses a number of components, or that calls a component or a term real, holds at the
rate it states on a table of pure noise, and still finds the components that are there. The error it
judges by is the error of a cell that was observed (#1978).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as t_dist
from sklearn.model_selection import KFold, LeaveOneOut

from process_improve.multivariate.methods import (
    ASCA,
    MBPLS,
    PCA,
    PLS,
    SpecificationWarning,
    randomization_test_mbpls,
)
from tests._rates import assert_rate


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

    @pytest.mark.parametrize("seed", [20, 35])
    def test_the_criteria_table_passes_over_such_a_fold(self, seed: int) -> None:
        """``compare_cv_criteria`` with one row held out at a time: its 1-SE rule reads the 16 folds that judged a row.

        By hand: each row's error in a model of the other 23. With an error of 0 in the other 8 folds the
        standard error was larger, and the rule stopped at one component on these two tables.
        """
        rng = np.random.default_rng(seed)
        latent = rng.standard_normal((24, 2))
        X = pd.DataFrame(latent @ rng.standard_normal((2, 6)) + rng.standard_normal((24, 6)))
        Y = pd.DataFrame({"y": latent.sum(axis=1) + 0.5 * rng.standard_normal(24)})
        Y.iloc[:8] = np.nan
        result = PLS.compare_cv_criteria(
            X, Y, cv=LeaveOneOut(), max_components=3, random_state=0, n_permutations=9, n_cv_permutations=0
        )
        errors = np.empty((3, 16))
        for a in range(3):
            for row in range(8, 24):
                model = PLS(n_components=a + 1).fit(X.drop(row), Y.drop(row))
                errors[a, row - 8] = abs(model.predict(X.iloc[[row]]).iloc[0, 0] - Y.iloc[row, 0])
        rmse = np.sqrt((errors**2).mean(axis=1))
        best = int(np.argmin(rmse))
        threshold = rmse[best] + errors[best].std(ddof=1) / 4
        expected = int(np.flatnonzero(rmse <= threshold)[0]) + 1
        assert result.recommendations.loc["q2_1se", "n_components"] == expected


def _table(rng: np.random.Generator, shape: tuple[int, int], real: int = 0, strength: float = 1.5) -> np.ndarray:
    """Return independent normal columns, plus ``real`` orthogonal components of standard deviation ``strength``."""
    rows, columns = shape
    axes = np.linalg.qr(rng.standard_normal((columns, max(real, 1))))[0][:, :real]
    return rng.standard_normal(shape) + strength * rng.standard_normal((rows, real)) @ axes.T


class TestParallelAnalysisComparesLikeWithLike:
    """The null of scaled data was the covariance of unscaled draws, whose eigenvalues spread wider (#1978)."""

    def test_the_threshold_of_two_columns_has_a_closed_form(self) -> None:
        """Two columns' correlation matrix has eigenvalues 1 + |r| and 1 - |r|, and r is a t statistic.

        For 10 rows of independent normal values |r| has a 95% point of 0.632, the tabulated critical
        correlation at 8 degrees of freedom, so the first threshold is 1.632. It was 2.34.
        """
        X = np.random.default_rng(0).standard_normal((10, 2))
        t = t_dist.ppf(0.975, 8)
        critical_r = t / np.sqrt(8 + t**2)
        assert critical_r == pytest.approx(0.632, abs=5e-4)
        result = PCA.parallel_analysis(X, n_simulations=4000, random_state=0)
        assert result.null_threshold[0] == pytest.approx(1 + critical_r, abs=0.03)
        # The second eigenvalue is 1 - |r|, whose 95% point is where |r| is small.
        small = t_dist.ppf(0.525, 8)
        assert result.null_threshold[1] == pytest.approx(1 - small / np.sqrt(8 + small**2), abs=0.01)

    def test_a_constant_column_adds_nothing_to_the_null(self) -> None:
        """X's scaled eigenvalues add up to its number of varying columns, and so do each null draw's."""
        X = np.column_stack([np.random.default_rng(1).standard_normal((12, 3)), np.full(12, 5.0)])
        result = PCA.parallel_analysis(X, n_simulations=1, random_state=0)
        assert result.observed_eigenvalues.sum() == pytest.approx(3.0, rel=1e-12)
        assert result.null_threshold.sum() == pytest.approx(3.0, rel=1e-12)

    @pytest.mark.slow
    @pytest.mark.parametrize("shape", [(15, 4), (30, 6)])
    def test_noise_keeps_a_component_at_the_stated_rate(self, shape: tuple[int, int]) -> None:
        """At a 95% quantile, one table of noise in twenty keeps a component; it was fewer than one in a hundred.

        The null of this surrogate is the same for every table of one shape, so it is drawn once.
        """
        null = PCA.parallel_analysis(np.eye(*shape), n_simulations=4000, random_state=0).null_threshold

        def keeps_one(rng: np.random.Generator) -> bool:
            result = PCA.parallel_analysis(_table(rng, shape), n_simulations=1, random_state=0)
            return bool(result.observed_eigenvalues[0] > null[0])

        assert_rate(keeps_one, 0.05)

    @pytest.mark.slow
    @pytest.mark.parametrize("real", [2, 3])
    def test_the_real_components_are_found(self, real: int) -> None:
        """Two or three real components among ten columns and 40 rows: the count is right four times in five."""
        rng = np.random.default_rng(real)
        counts = [
            PCA.parallel_analysis(_table(rng, (40, 10), real, 3.0), n_simulations=99, random_state=k).n_components
            for k in range(100)
        ]
        assert np.mean(np.equal(counts, real)) >= 0.8


class TestCrossValidationThatSupportsNoComponent:
    """On noise the lowest PRESS was that of every component there is, which is no prediction at all (#1978)."""

    @pytest.mark.parametrize("selection_rule", ["min", "1se", "q2_increment"])
    def test_a_table_of_noise_gets_the_smallest_model_and_a_warning(self, selection_rule: str) -> None:
        """All 6 components had a Q2 of 0 by construction, above the negative Q2 of every smaller count."""
        X = _table(np.random.default_rng(0), (30, 6))
        with pytest.warns(SpecificationWarning, match="Cross-validation supports no component"):
            result = PCA.select_n_components(X, selection_rule=selection_rule, random_state=0)
        assert result.n_components == 1
        assert abs(result.q2[6]) < 1e-12
        assert (result.q2[:5] < 0).all()

    @pytest.mark.parametrize("rule", ["1se", "min"])
    @pytest.mark.parametrize("model", [PLS, MBPLS])
    def test_pls_and_mbpls_say_it_of_a_response_of_noise(self, model: type, rule: str) -> None:
        """They returned a count on noise without a word. Beside a response that X does predict, nothing is said."""
        rng = np.random.default_rng(2)
        X = pd.DataFrame(rng.standard_normal((30, 6)))
        noise = pd.DataFrame({"n": rng.standard_normal(30)})
        data = X if model is PLS else {"a": X.iloc[:, :3], "b": X.iloc[:, 3:]}
        settings = {"cv": 5, "n_repeats": 1, "random_state": 0, "selection_rule": rule, "max_components": 4}
        with pytest.warns(SpecificationWarning, match="supports no component.*real but weak can fail this too"):
            result = model.select_n_components(data, noise, **settings)
        assert result.n_components == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error", SpecificationWarning)
            model.select_n_components(data, noise.assign(y=X[0] + 0.3 * rng.standard_normal(30)), **settings)

    def test_a_block_with_no_variation_has_no_q2_to_judge(self) -> None:
        """Every column constant: Q2 is undefined, and the warning about it would say something untrue."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", SpecificationWarning)
            result = PCA.select_n_components(np.ones((8, 3)), random_state=0)
        assert result.q2.isna().all()
        assert result.n_components == 1

    @pytest.mark.slow
    def test_the_choice_on_noise_and_on_real_components(self) -> None:
        """Forty tables each: noise is called noise, and two real components are found and not warned of."""
        warned, found = 0, 0
        rng = np.random.default_rng(1)
        for _ in range(40):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                noise = PCA.select_n_components(_table(rng, (30, 6)), random_state=0)
            warned += noise.n_components == 1 and any("supports no component" in str(w.message) for w in caught)
            with warnings.catch_warnings():
                warnings.simplefilter("error", SpecificationWarning)
                found += PCA.select_n_components(_table(rng, (60, 10), 2, 3.0), random_state=0).n_components == 2
        assert warned >= 38
        assert found >= 36


class TestAscaTestsHoldTheirLevel:
    """A term with no effect was called real in 20% of the tables, at a stated 5% (#1978).

    A 2 x 3 design with two runs per combination, four responses, and 19 random
    rotations unless said otherwise: p is 0.05, the smallest there is, when the observed sum of squares is above
    all 19. The other two terms are real
    and large where ``other_terms`` is not 0.
    """

    DESIGN = pd.DataFrame({"A": np.repeat(["lo", "hi"], 6), "B": np.tile(np.repeat(["1", "2", "3"], 2), 2)})

    def _response(self, rng: np.random.Generator, term: str, other_terms: float, size: float = 0.0) -> pd.DataFrame:
        """Return noise plus ``size`` times ``term``'s effect in two responses and ``other_terms`` times the others'."""
        a, b = np.repeat([-1.0, 1.0], 6), np.tile(np.repeat([-1.0, 0.0, 1.0], 2), 2)
        X = rng.standard_normal((12, 4))
        for name, effect in {"A": a, "B": b, "A:B": a * b}.items():
            X += other_terms * effect[:, np.newaxis] if name != term else size * np.outer(effect, [1, 1, 0, 0])
        return pd.DataFrame(X)

    @pytest.mark.slow
    def test_every_term_of_noise_is_rejected_at_its_level(self) -> None:
        """At 5% and at 1%, for each of the three terms of 1,500 tables of noise."""
        rng = np.random.default_rng(0)
        pvalues = pd.DataFrame(
            [
                ASCA()
                .fit(self._response(rng, "A", 0.0), self.DESIGN)
                .permutation_test(n_permutations=99, random_state=rng)
                for _ in range(1500)
            ]
        )
        for term in ("A", "B", "A:B"):
            for level in (0.05, 0.01):
                rejected = iter(pvalues[term] <= level)
                assert_rate(lambda _, rejected=rejected: next(rejected), level, draws=1500)

    @pytest.mark.slow
    @pytest.mark.parametrize("term", ["A", "A:B"])
    def test_large_other_terms_leave_the_level_as_it_is(self, term: str) -> None:
        """The two terms beside the one tested are 5 noise standard deviations each."""

        def rejects(rng: np.random.Generator) -> bool:
            model = ASCA().fit(self._response(rng, term, 5.0), self.DESIGN)
            return bool(model.permutation_test(n_permutations=19, random_state=rng)[term] <= 0.05)

        assert_rate(rejects, 0.05, draws=600)

    @pytest.mark.slow
    def test_vasca_rejects_noise_at_its_level(self) -> None:
        """The raw p-value of the variable with the largest effect, chosen from four."""

        def rejects(rng: np.random.Generator) -> bool:
            model = ASCA().fit(self._response(rng, "B", 0.0), self.DESIGN)
            table = model.vasca("B", n_permutations=19, random_state=rng).table
            return bool(table.loc[1, "p_value"] <= 0.05)

        assert_rate(rejects, 0.05, draws=600)

    @pytest.mark.slow
    @pytest.mark.parametrize("term", ["A", "B", "A:B"])
    def test_a_real_effect_is_still_found(self, term: str) -> None:
        """An effect of 1.5 noise standard deviations in two of four responses, beside two large terms."""
        rng = np.random.default_rng(4)
        found = [
            ASCA()
            .fit(self._response(rng, term, 5.0, 1.5), self.DESIGN)
            .permutation_test(n_permutations=99, random_state=rng)[term]
            <= 0.05
            for _ in range(200)
        ]
        assert np.mean(found) >= 0.92


class TestTheMultiblockRandomizationTestIsSequential:
    """Component 2 was compared with the second component of a permuted Y, a weaker one (#1978).

    Two blocks, of 4 and 6 columns, 40 rows, one response, and 19 permutations: a component is
    flagged at 5% when its association is above all 19.
    """

    def _risks(self, rng: np.random.Generator, strength: float, second: float = 0.0) -> np.ndarray:
        """Return both components' risks; Y is on one latent variable, or on two where ``second`` is not 0."""
        latent, signs = rng.standard_normal((40, 2)), np.tile([1.0, -1.0], 5)
        X = pd.DataFrame(
            strength * latent[:, [0]] + second * np.outer(latent[:, 1], signs) + rng.standard_normal((40, 10))
        )
        y = pd.DataFrame(latent[:, [0]] + (second > 0) * latent[:, [1]] + 0.5 * rng.standard_normal((40, 1)))
        blocks = {"a": X.iloc[:, :4], "b": X.iloc[:, 4:]}
        model = MBPLS(n_components=2).fit(blocks, y)
        return randomization_test_mbpls(model, blocks, y, n_permutations=19, random_state=rng)["risk_pct"].to_numpy()

    @pytest.mark.slow
    def test_a_clear_first_component_leaves_the_second_at_the_stated_rate(self) -> None:
        """A guard on the caution of the sequence, which the test before it passed too: 5%, and not fewer."""
        assert_rate(lambda rng: bool(self._risks(rng, 4.0)[1] <= 5), 0.05, draws=600)

    @pytest.mark.slow
    @pytest.mark.parametrize("model", [MBPLS, PLS])
    def test_a_later_component_of_wide_blocks_is_not_judged_on_its_own(self, model: type) -> None:
        """12 rows of 40 columns, two of whose latent variables Y depends on, in a model of 3 components.

        On its own the third component, of noise, was flagged in 24% of the tables by the multiblock
        test and in 35% by the covariance test of PLS. In sequence it is so in 1% to 2%.
        """
        rng = np.random.default_rng(31)
        flagged = []
        for _ in range(150):
            latent = rng.standard_normal((12, 2))
            axes = np.linalg.qr(rng.standard_normal((40, 2)))[0] * np.sqrt(40)
            X = pd.DataFrame(2 * latent @ axes.T + rng.standard_normal((12, 40)))
            y = pd.DataFrame(latent.sum(axis=1) + 0.5 * rng.standard_normal(12))
            if model is MBPLS:
                blocks = {"a": X.iloc[:, :20], "b": X.iloc[:, 20:]}
                fitted = MBPLS(n_components=3).fit(blocks, y)
                p = randomization_test_mbpls(fitted, blocks, y, n_permutations=19, random_state=rng)["risk_pct"] / 100
            else:
                settings = {"max_components": 3, "cv": 3, "n_permutations": 19, "n_cv_permutations": 0}
                p = PLS.compare_cv_criteria(X, y, random_state=rng, **settings).table["cov_perm_p"]
            assert p.is_monotonic_increasing
            flagged.append(p[3] <= 0.05)
        assert np.mean(flagged) <= 0.06

    @pytest.mark.slow
    def test_a_weak_first_component_does_not_make_the_second_look_real(self) -> None:
        """With a first component weaker than the noise in X, 33% of the second ones were flagged."""
        rng = np.random.default_rng(1)
        risks = np.array([self._risks(rng, 0.4) for _ in range(200)])
        assert np.mean(risks[:, 0] <= 5) >= 0.8  # the first component is real
        assert np.mean(risks[:, 1] <= 5) <= 0.05

    @pytest.mark.slow
    def test_a_real_second_component_is_found(self) -> None:
        """Y depends on a second latent variable, which half of the noise's size carries into X."""
        rng = np.random.default_rng(2)
        assert np.mean([self._risks(rng, 2.0, 0.5)[1] <= 5 for _ in range(100)]) >= 0.8


class TestTheCriteriaDoNotDependOnUnits:
    """Two of the six recommendations, and the selectors, read errors pooled in the responses' own units (#1978)."""

    def _tables(self, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return 40 rows of 8 columns on three latent directions, and two responses of them."""
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.standard_normal((40, 3)) @ rng.standard_normal((3, 8)) + rng.standard_normal((40, 8)))
        return X, pd.DataFrame(X.to_numpy() @ rng.standard_normal((8, 2)) + 2 * rng.standard_normal((40, 2)))

    @pytest.mark.parametrize("seed", range(6))
    def test_a_response_in_other_units_changes_no_recommendation(self, seed: int) -> None:
        """Each of two responses times 1000: the table, its standard error and all recommendations stay."""
        X, Y = self._tables(seed)
        settings = {"max_components": 6, "random_state": 0, "n_permutations": 199, "n_cv_permutations": 0}
        as_recorded = PLS.compare_cv_criteria(X, Y, **settings)
        for response in (0, 1):
            in_other_units = Y.copy()
            in_other_units[response] *= 1000.0
            result = PLS.compare_cv_criteria(X, in_other_units, **settings)
            pd.testing.assert_series_equal(
                result.recommendations["n_components"], as_recorded.recommendations["n_components"]
            )
            columns = ["q2y", "q2y_se", "vdv_p"]
            pd.testing.assert_frame_equal(result.table[columns], as_recorded.table[columns], rtol=1e-5)

    @pytest.mark.slow
    @pytest.mark.parametrize(
        ("model", "rule"),
        [
            *((PLS, rule) for rule in ("1se", "min", "q2_increment", "randomization")),
            *((MBPLS, rule) for rule in ("1se", "min", "q2_increment")),
        ],
    )
    def test_no_selector_follows_the_units_of_one_response(self, model: type, rule: str) -> None:
        """Eight tables, either of two responses times 1000: the same count, and the same error it is read from.

        Pooled in the units recorded, ``PLS`` changed its count in 17 of 24 such tables and ``MBPLS`` in 21.
        """
        settings = {"max_components": 4, "cv": 5, "n_repeats": 1, "random_state": 0, "selection_rule": rule}
        for seed in range(8):
            X, Y = self._tables(seed)
            data = X if model is PLS else {"a": X.iloc[:, :4], "b": X.iloc[:, 4:]}
            as_recorded = model.select_n_components(data, Y, **settings)
            for factors in ([1000.0, 1.0], [1.0, 1000.0]):
                result = model.select_n_components(data, Y * factors, **settings)
                assert result.n_components == as_recorded.n_components
                np.testing.assert_allclose(result.rmsecv_scaled, as_recorded.rmsecv_scaled, rtol=1e-5)
                np.testing.assert_allclose(result.se_rmsecv_scaled, as_recorded.se_rmsecv_scaled, rtol=1e-5)

    @pytest.mark.slow
    def test_the_selector_and_the_criteria_table_agree(self) -> None:
        """Forty tables with two responses, by the same rule and folds: the same count (it differed in 15)."""
        for seed in range(40):
            X, Y = self._tables(seed)
            settings = {"max_components": 5, "random_state": 0, "cv": 5}
            table = PLS.compare_cv_criteria(X, Y, n_permutations=9, n_cv_permutations=0, **settings)
            selected = PLS.select_n_components(X, Y, n_repeats=1, **settings)
            assert table.recommendations.loc["q2_1se", "n_components"] == selected.n_components

    def test_a_model_that_does_not_scale_y_pools_it_as_given(self) -> None:
        """With no scaling anywhere the caller has weighed the responses, and the choice keeps those weights."""
        X, Y = self._tables(0)
        X, Y = X - X.mean(), (Y - Y.mean()) * [100.0, 1.0]
        with pytest.warns(SpecificationWarning, match="scale_inside_folds=False"):
            result = PLS.select_n_components(X, Y, max_components=4, scale_inside_folds=False, scale=False, cv=KFold(5))
        np.testing.assert_allclose(result.rmsecv_scaled, result.rmsecv["total"], rtol=1e-12)
        np.testing.assert_allclose(result.se_rmsecv_scaled, result.se_rmsecv, rtol=1e-12)

    def test_the_standard_error_is_that_of_the_q2_reported(self) -> None:
        """``q2y`` is 1 less the sum over the folds of each fold's part, and ``q2y_se`` the error of that sum."""
        X, Y = _two_responses(missing=0)
        Y["y2"] *= 50.0
        folds = KFold(5, shuffle=True, random_state=0)
        settings = {"cv": folds, "max_components": 2}
        table = PLS.compare_cv_criteria(X, Y, n_cv_permutations=0, random_state=0, **settings).table
        selected = PLS.select_n_components(X, Y, **settings)
        lost = (Y - selected.cv_predictions) ** 2 / ((Y - Y.mean()) ** 2).sum() / 2
        parts = np.array([lost.iloc[test].to_numpy().sum() for _, test in folds.split(X)])
        row = table.loc[selected.n_components]
        assert row["q2y"] == pytest.approx(1 - parts.sum(), rel=1e-6)
        assert row["q2y_se"] == pytest.approx(5 * parts.std(ddof=1) / np.sqrt(5), rel=1e-6)
