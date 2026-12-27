"""Confidence limits in ``multivariate/_limits.py``, each checked against an independent derivation.

The expected values here do not reuse the module's own formulas: the F quantile comes from the
Beta distribution, the SPE limit from the moment-matched Gamma distribution, and one value from a
printed F table. Mutation testing (``[tool.mutmut]`` in ``pyproject.toml``) found the boundaries
and defaults pinned below untested.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.multivariate._limits import (
    ellipse_coordinates,
    hotellings_t2_limit,
    spe_as_new_rows,
    spe_calculation,
    spe_limit,
    spe_limit_for,
)
from process_improve.multivariate.methods import MBPCA, MBPLS, PCA, PLS, AdaptivePCA, MCUVScaler
from tests._rates import assert_rate


def f_quantile(q: float, dfn: int, dfd: int) -> float:
    """F quantile through the Beta distribution: X ~ Beta(dfn/2, dfd/2) gives dfd X / (dfn (1 - X)) ~ F."""
    x = stats.beta.ppf(q, dfn / 2, dfd / 2)
    return dfd * x / (dfn * (1 - x))


def t2_limit_by_hand(q: float, n_components: int, n_rows: int) -> float:
    """Return A (N - 1)(N + 1) / (N (N - A)) F(q; A, N - A), the T2 limit for a new observation."""
    a, n = n_components, n_rows
    return a * (n - 1) * (n + 1) / (n * (n - a)) * f_quantile(q, a, n - a)


# --------------------------------------------------------------------------- Hotelling's T2 limit
@pytest.mark.parametrize(("conf_level", "n_components", "n_rows"), [(0.95, 1, 10), (0.95, 3, 40), (0.99, 5, 200)])
def test_the_t2_limit_matches_the_f_quantile_derived_from_the_beta_distribution(conf_level, n_components, n_rows):
    """The T2 limit agrees with a T2 limit built from a Beta quantile, not scipy's F."""
    expected = t2_limit_by_hand(conf_level, n_components, n_rows)
    assert hotellings_t2_limit(conf_level, n_components, n_rows) == pytest.approx(expected, rel=1e-10)


def test_the_t2_limit_matches_a_printed_f_table():
    """A = 2, N = 20 at 95%: F(2, 18) = 3.5546 from a table, so the limit is 2 * 19 * 21 / (20 * 18) * 3.5546."""
    assert hotellings_t2_limit(0.95, 2, 20) == pytest.approx(2 * 19 * 21 / (20 * 18) * 3.5546, rel=1e-4)


def test_the_t2_limit_defaults_to_95_percent():
    """Leaving out ``conf_level`` gives the 95% limit."""
    assert hotellings_t2_limit(n_components=3, n_rows=30) == hotellings_t2_limit(0.95, 3, 30)


def test_with_no_components_the_t2_limit_is_zero_not_nan():
    """With A = 0 every T2 value is 0, and so is the limit; scipy's F with 0 degrees of freedom gave NaN."""
    assert hotellings_t2_limit(0.95, 0, 10) == 0.0
    assert hotellings_t2_limit(0.95, 0, 1) == 0.0  # a single row is a valid, if tiny, model
    assert hotellings_t2_limit(n_rows=10) == 0.0  # n_components defaults to 0


def test_as_many_components_as_rows_gives_an_infinite_limit():
    """A == N leaves no denominator degrees of freedom: nothing can exceed the limit."""
    assert hotellings_t2_limit(0.95, 1, 1) == float("inf")
    assert hotellings_t2_limit(0.95, 7, 7) == float("inf")


@pytest.mark.parametrize("conf_level", [0.0, 1.0, -0.1, 1.5])
def test_the_t2_limit_refuses_a_confidence_level_outside_the_open_interval(conf_level):
    """``conf_level`` must lie strictly between 0 and 1."""
    with pytest.raises(ValueError, match=r"conf_level must lie in \(0, 1\)"):
        hotellings_t2_limit(conf_level, 2, 20)


def test_the_t2_limit_refuses_bad_counts():
    """No rows, negative components, and more components than rows are each refused by name."""
    with pytest.raises(ValueError, match="n_rows must be positive; got 0"):
        hotellings_t2_limit(0.95, 2)  # n_rows is required in practice
    with pytest.raises(ValueError, match="n_components must be non-negative; got -1"):
        hotellings_t2_limit(0.95, -1, 10)
    with pytest.raises(ValueError, match=r"n_components \(11\) cannot exceed n_rows \(10\); a model cannot have more"):
        hotellings_t2_limit(0.95, 11, 10)


# --------------------------------------------------------------------------- SPE limit
def moment_matched_limit(spe: np.ndarray, conf_level: float) -> float:
    """Square root of the quantile of the Gamma distribution with the mean and variance of SPE squared."""
    squares = spe**2
    mean, variance = squares.mean(), squares.var(ddof=1)
    return float(np.sqrt(stats.gamma.ppf(conf_level, a=mean**2 / variance, scale=variance / mean)))


@pytest.mark.parametrize("conf_level", [0.9, 0.95, 0.99])
def test_the_spe_limit_is_the_moment_matched_gamma_quantile(conf_level):
    """The scaled chi-square g * chi2(h) with matched moments is Gamma(m^2 / v, v / m) for SPE squared."""
    spe = np.sqrt(np.random.default_rng(7).chisquare(4, size=60))
    assert spe_calculation(spe, conf_level) == pytest.approx(moment_matched_limit(spe, conf_level), rel=1e-10)


def test_the_spe_limit_skips_a_row_without_an_spe_in_any_container() -> None:
    """A NaN, the SPE of a row with nothing observed, made an array's limit NaN, and not a Series's (#1986)."""
    spe = [1.0, 2.0, np.nan, 1.5, 1.2]
    expected = moment_matched_limit(np.array([1.0, 2.0, 1.5, 1.2]), 0.95)
    assert expected == pytest.approx(2.1690, abs=1e-4)
    for values in (np.array(spe), pd.Series(spe), spe):
        assert spe_calculation(values, 0.95) == pytest.approx(expected, rel=1e-12)
        weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        assert spe_calculation(values, 0.95, weights=weights) == pytest.approx(expected, rel=1e-12)


def test_one_spe_or_none_has_no_limit_and_two_have_one() -> None:
    """One value has no variance: the limit is NaN, said without numpy's warnings of an empty or a single slice."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        none = pd.Series([], dtype=float)
        for values in (pd.Series([2.0]), np.array([2.0]), np.array([2.0, np.nan]), np.array([]), none):
            assert np.isnan(spe_calculation(values, 0.95))
        two = spe_calculation(np.array([1.0, 2.0, np.nan]), 0.95)
    assert two == pytest.approx(moment_matched_limit(np.array([1.0, 2.0]), 0.95), rel=1e-12)
    assert two == pytest.approx(2.5852, abs=1e-4)


def test_the_spe_limit_defaults_to_95_percent():
    """Leaving out ``conf_level`` gives the 95% limit, for the calculation and for a fitted model."""
    spe = np.sqrt(np.random.default_rng(3).chisquare(3, size=40))
    assert spe_calculation(spe) == spe_calculation(spe, 0.95)
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(30, 5)) @ rng.normal(size=(5, 5)), columns=list("abcde"))
    model = PCA(n_components=2).fit(MCUVScaler().fit_transform(X))
    assert spe_limit(model) == spe_limit(model, 0.95)
    assert spe_limit(model) == pytest.approx(moment_matched_limit(model.spe_.iloc[:, 1].to_numpy(), 0.95), rel=1e-10)


def test_spe_values_with_no_spread_give_their_own_level_as_the_limit():
    """Equal SPE values have no spread to bound; all zero means a perfect fit."""
    assert spe_calculation(np.full(10, 2.0)) == pytest.approx(2.0)
    assert spe_calculation(np.zeros(10)) == 0.0


def test_a_weighted_spe_limit_gives_a_row_with_no_spe_no_weight():
    """A row with nothing observed has no SPE: the weighted limit is the one of the other rows (#1149).

    SPE values held as objects, as a frame of mixed columns holds them, are read as numbers.
    """
    rng = np.random.default_rng(5)
    spe, weights = np.sqrt(rng.chisquare(4, size=20)), rng.uniform(0.2, 1.0, size=20)
    without_the_row = spe_calculation(spe[1:], 0.9, weights=weights[1:])
    spe[0] = np.nan
    assert spe_calculation(spe, 0.9, weights=weights) == pytest.approx(without_the_row, rel=1e-12)
    assert spe_calculation(pd.Series(spe, dtype=object), 0.9, weights=weights) == pytest.approx(without_the_row)


@pytest.mark.parametrize("conf_level", [0.0, 1.0])
def test_the_spe_limit_refuses_a_confidence_level_outside_the_open_interval(conf_level):
    """``conf_level`` must lie strictly between 0 and 1."""
    with pytest.raises(ValueError, match=r"conf_level must lie in \(0, 1\)"):
        spe_calculation(np.array([1.0, 2.0, 3.0]), conf_level)


# --------------------------------------------------------------------------- SPE limit for new rows (#1971)
def two_factor_rows(rng: np.random.Generator, n_rows: int, n_columns: int, loadings: np.ndarray) -> np.ndarray:
    """Rows of two factors and noise of standard deviation 1."""
    return rng.normal(size=(n_rows, 2)) * [3.0, 2.0] @ loadings + rng.normal(size=(n_rows, n_columns))


def spe_by_svd(train: np.ndarray, rows: np.ndarray, n_components: int) -> np.ndarray:
    """Return the SPE of ``rows`` against the PCA of ``train``, centered on ``train``, with numpy alone."""
    centre = train.mean(axis=0)
    loadings = np.linalg.svd(train - centre, full_matrices=False)[2][:n_components].T
    centered = rows - centre
    return np.linalg.norm(centered - centered @ loadings @ loadings.T, axis=1)


def test_the_new_row_spe_limit_is_the_limit_of_the_rows_left_out_one_at_a_time():
    """The limit for new rows is within 2% of the one fitted to each row's SPE against a PCA of the others."""
    rng = np.random.default_rng(0)
    X = two_factor_rows(rng, 30, 8, rng.normal(size=(2, 8)))
    left_out = np.array([spe_by_svd(np.delete(X, i, axis=0), X[[i]], 2)[0] for i in range(30)])
    model = PCA(n_components=2).fit(pd.DataFrame(X - X.mean(axis=0)))
    assert model.spe_limit(0.9, judged_rows="new") == pytest.approx(moment_matched_limit(left_out, 0.9), rel=0.02)
    fitted = moment_matched_limit(spe_by_svd(X, X, 2), 0.9)
    assert model.spe_limit(0.9, judged_rows="fitted") == model.spe_limit(0.9) == pytest.approx(fitted, rel=1e-10)
    assert moment_matched_limit(left_out, 0.9) > 1.08 * fitted  # the two are told apart


@pytest.mark.slow
@pytest.mark.parametrize("estimator", [PCA, PLS])
@pytest.mark.parametrize("judged_rows", ["fitted", "new"])
def test_each_spe_limit_keeps_its_level_on_the_rows_it_judges(estimator, judged_rows):
    """One fitted row in twenty lies beyond the default 95% limit, and one new row in twenty beyond the other.

    60 rows of 20 centered variables; one row judged per fit. The default limit flags a new row 10% of the time.
    """
    loadings = np.random.default_rng(1).normal(size=(2, 20))

    def beyond(rng: np.random.Generator) -> bool:
        X, new = np.split(two_factor_rows(rng, 61, 20, loadings), [60])
        centre = X.mean(axis=0)
        X, new = pd.DataFrame(X - centre), pd.DataFrame(new - centre)
        if estimator is PCA:
            model = PCA(n_components=2).fit(X)
        else:
            y = X.to_numpy() @ loadings.T @ [[1.0], [0.5]] + rng.normal(size=(60, 1))
            model = PLS(n_components=2, scale=False).fit(X, pd.DataFrame(y - y.mean()))
        spe = model.spe_.iloc[0, -1] if judged_rows == "fitted" else np.ravel(model.diagnose(new).spe)[0]
        return spe > model.spe_limit(judged_rows=judged_rows)

    assert_rate(beyond, 0.05)


@pytest.mark.slow
def test_the_default_spe_limit_is_too_tight_for_new_rows():
    """The rate the docstring of spe_limit states: 30 autoscaled rows of 20 variables, 3 components, 95%."""
    rng = np.random.default_rng(2)
    beyond = {"fitted": [], "new": []}
    for _ in range(150):
        loadings = rng.normal(size=(3, 20))
        rows = pd.DataFrame(rng.normal(size=(130, 3)) * [3, 2, 1.5] @ loadings + rng.normal(size=(130, 20)))
        scaler = MCUVScaler().fit(rows.iloc[:30])
        model = PCA(n_components=3).fit(scaler.transform(rows.iloc[:30]))
        spe = np.ravel(model.diagnose(scaler.transform(rows.iloc[30:])).spe)
        for judged_rows, rates in beyond.items():
            rates.append(np.mean(spe > model.spe_limit(judged_rows=judged_rows)))
    assert np.mean(beyond["fitted"]) == pytest.approx(0.20, abs=0.03)
    assert np.mean(beyond["new"]) == pytest.approx(0.07, abs=0.015)


def test_the_new_row_spe_of_a_weighted_fit_is_that_of_the_rows_it_used():
    """Weights of 0 and 1 give the limit of the rows of weight 1; the scale of the weights does not matter."""
    rng = np.random.default_rng(3)
    spe, t2 = np.sqrt(rng.chisquare(4, size=20)), rng.uniform(0, 5, size=20)
    # By hand: the leverage 1/N + T2/(N - 1) of the 15 rows used
    by_hand = moment_matched_limit(spe[5:] / (1 - 1 / 15 - t2[5:] / 14), 0.95)
    assert spe_limit_for("new", spe[5:], t2[5:], 0.95) == pytest.approx(by_hand, rel=1e-10)
    weights = np.r_[np.zeros(5), np.ones(15)]
    assert spe_limit_for("new", spe, t2, 0.95, weights) == pytest.approx(by_hand, rel=1e-10)
    assert spe_limit_for("new", spe, t2, 0.95, 7 * weights) == pytest.approx(by_hand, rel=1e-10)
    # Rows with nothing observed have no SPE, and leave the limit as it is without them
    spe[:5] = np.nan
    assert spe_limit_for("new", spe, t2, 0.95) == pytest.approx(by_hand, rel=1e-10)
    assert spe_limit_for("new", spe, t2, 0.95, np.full(20, 0.3)) == pytest.approx(by_hand, rel=1e-10)


def test_the_new_row_spe_limit_without_residuals_to_judge_by():
    """With A + 1 rows every fitted row lies on the model, so no limit is known: inf, as the T2 limit at A = N.

    A row alone on a component has a leverage of 1 and a residual of 0, and is left out of the limit.
    """
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(4, 6)))
    model = PCA(n_components=3).fit(X - X.mean())
    assert model.spe_limit(judged_rows="new") == float("inf")
    spe, t2 = np.sqrt(rng.chisquare(4, size=12)), rng.uniform(0, 3, size=12)
    spe[0], t2[0] = 0.0, 11**2 / 12  # the largest T2 a fitted row can have
    expected = moment_matched_limit(spe[1:] / (1 - 1 / 12 - t2[1:] / 11), 0.95)
    assert spe_limit_for("new", spe, t2, 0.95) == pytest.approx(expected, rel=1e-10)
    # One row with a residual gives no spread to fit a limit to; two do
    assert spe_limit_for("new", spe[:2], [0.5, 0.0], 0.95) == float("inf")
    assert np.isfinite(spe_limit_for("new", spe[1:3], [0.0, 0.0], 0.95))


@pytest.mark.parametrize("judged_rows", ["both", None])
def test_the_spe_limit_refuses_rows_it_does_not_know(judged_rows):
    """``judged_rows`` is "fitted" or "new"; the confidence level is checked for both."""
    model = PCA(n_components=1).fit(pd.DataFrame(np.random.default_rng(5).normal(size=(10, 3))))
    with pytest.raises(ValueError, match=f'^judged_rows must be "fitted" or "new"; got {judged_rows!r}\\.$'):
        model.spe_limit(judged_rows=judged_rows)
    for kind in ("fitted", "new"):
        with pytest.raises(ValueError, match=r"conf_level must lie in \(0, 1\)"):
            model.spe_limit(1.0, judged_rows=kind)


@pytest.mark.parametrize("estimator", [MBPCA, MBPLS])
def test_the_block_spe_limits_take_the_rows_they_judge(estimator):
    """A block's and the merged block's limit for new rows, by hand from the super T2."""
    rng = np.random.default_rng(6)
    rows = pd.DataFrame(two_factor_rows(rng, 25, 9, rng.normal(size=(2, 9))), columns=list("abcdefghi"))
    blocks = {"one": rows[list("abcd")], "two": rows[list("efghi")]}
    y = pd.DataFrame({"y": rows.sum(axis=1)})
    # Three components, so that the last is not the second too
    model = estimator(n_components=3).fit(*((blocks,) if estimator is MBPCA else (blocks, y)))
    kept = 1 - 1 / 25 - model.super_hotellings_t2_.iloc[:, -1].to_numpy() / 24
    spe = {name: model.block_spe_[name].iloc[:, -1].to_numpy() for name in blocks}
    for name in blocks:
        assert model.block_spe_limit(name) == pytest.approx(moment_matched_limit(spe[name], 0.95), rel=1e-10)
        new = model.block_spe_limit(name, 0.9, judged_rows="new")
        assert new == pytest.approx(moment_matched_limit(spe[name] / kept, 0.9), rel=1e-10)
    merged = np.hypot(spe["one"], spe["two"])
    assert model.super_spe_limit() == pytest.approx(moment_matched_limit(merged, 0.95), rel=1e-10)
    new = model.super_spe_limit(0.9, judged_rows="new")
    assert new == pytest.approx(moment_matched_limit(merged / kept, 0.9), rel=1e-10)


def test_the_spe_limit_of_an_adaptive_model_is_for_new_rows_already():
    """Each SPE an adaptive model records was judged before the model learned from the row."""
    rng = np.random.default_rng(8)
    rows = two_factor_rows(rng, 60, 6, rng.normal(size=(2, 6)))
    model = AdaptivePCA(n_components=2).fit(rows[:40]).partial_fit(rows[40:])
    by_hand = moment_matched_limit(model.spe_.iloc[:, -1].to_numpy(), 0.95)
    assert model.spe_limit(judged_rows="new") == model.spe_limit() == pytest.approx(by_hand, rel=1e-10)


# --------------------------------------------------------------------------- score limit (#1971)
def test_the_score_limit_for_each_kind_of_row():
    """At N = 10 the 95% limit is 1.798 s for a fitted row, 2.373 s for a new one, and 2.262 s (Student's t) by default.

    By hand: the square roots of (81 / 10) Beta(1/2, 4) and (11 / 10) F(1, 9). A weighted fit counts the rows it used.
    """
    X = pd.DataFrame(np.random.default_rng(9).normal(size=(10, 4)))
    model = PCA(n_components=2).fit(X - X.mean())
    s = model.scores_.std(ddof=1).to_numpy()
    fitted = np.sqrt(81 / 10 * stats.beta.ppf(0.95, 0.5, 4))
    new = np.sqrt(11 / 10 * f_quantile(0.95, 1, 9))
    assert (fitted, new) == pytest.approx((1.798, 2.373), abs=1e-3)
    np.testing.assert_allclose(model.score_limit(judged_rows="fitted"), fitted * s, rtol=1e-10)
    np.testing.assert_allclose(model.score_limit(judged_rows="new"), new * s, rtol=1e-10)
    np.testing.assert_allclose(model.score_limit(), stats.t.ppf(0.975, 9) * s, rtol=1e-12)
    np.testing.assert_allclose(
        model.score_limit(0.8, judged_rows="fitted"), np.sqrt(8.1 * stats.beta.ppf(0.8, 0.5, 4)) * s, rtol=1e-10
    )

    y = pd.DataFrame(X.to_numpy() @ [1.0, 0.5, 0.0, -1.0])
    used = PLS(n_components=2).fit(X.iloc[:8], y.iloc[:8])
    weighted = PLS(n_components=2).fit(X, y, sample_weight=np.r_[np.ones(8), 0, 0])
    for kind in ("fitted", "new"):
        np.testing.assert_allclose(
            weighted.score_limit(judged_rows=kind), used.score_limit(judged_rows=kind), rtol=1e-6
        )


@pytest.mark.slow
def test_a_recorded_row_of_an_adaptive_model_is_a_fitted_row_to_its_score_limit():
    """The recorded rows set the spread the limit is a multiple of, so the limit for fitted rows judges them.

    With 10 rows recorded about 6% to 7% lie beyond it, over 5% as their mean is not 0 exactly, and about 1%
    beyond the limit for new rows, though the rows were new to the model.
    """
    rng = np.random.default_rng(0)
    loadings = np.random.default_rng(1).normal(size=(2, 6))
    beyond = {"fitted": [], "new": []}
    for _ in range(300):
        rows = two_factor_rows(rng, 110, 6, loadings)
        model = AdaptivePCA(n_components=2).fit(rows[:100]).partial_fit(rows[100:])
        for judged_rows, rates in beyond.items():
            limit = model.score_limit(judged_rows=judged_rows)
            rates.append(np.mean(np.abs(model.scores_.to_numpy()) > limit))
    assert np.mean(beyond["fitted"]) == pytest.approx(0.05, abs=0.025)
    assert np.mean(beyond["new"]) < 0.02


def test_the_score_limit_refuses_rows_it_does_not_know():
    """``judged_rows`` is "fitted", "new" or None."""
    model = PCA(n_components=1).fit(pd.DataFrame(np.random.default_rng(5).normal(size=(10, 3))))
    with pytest.raises(ValueError, match='judged_rows must be "fitted", "new" or None; got \'both\''):
        model.score_limit(judged_rows="both")


@pytest.mark.slow
def test_one_fitted_row_in_twenty_lies_beyond_the_score_limit_for_fitted_rows():
    """12 centered rows of 6 variables; the default, Student's t, flags about 1% of them."""
    loadings = np.random.default_rng(1).normal(size=(2, 6))

    def beyond(rng: np.random.Generator) -> bool:
        X = two_factor_rows(rng, 12, 6, loadings)
        model = PCA(n_components=2).fit(pd.DataFrame(X - X.mean(axis=0)))
        return abs(model.scores_.iloc[0, 0]) > model.score_limit(judged_rows="fitted")[0]

    assert_rate(beyond, 0.05)


@pytest.mark.slow
def test_one_new_row_in_twenty_lies_beyond_the_score_limit_for_new_rows():
    """30 centered rows of 6 variables, and one new row judged per fit."""
    loadings = np.random.default_rng(1).normal(size=(2, 6))

    def beyond(rng: np.random.Generator) -> bool:
        X, new = np.split(two_factor_rows(rng, 31, 6, loadings), [30])
        model = PCA(n_components=2).fit(pd.DataFrame(X - X.mean(axis=0)))
        return (
            abs(model.transform(pd.DataFrame(new - X.mean(axis=0))).iloc[0, 0])
            > model.score_limit(judged_rows="new")[0]
        )

    assert_rate(beyond, 0.05)


# --------------------------------------------------------------------------- T2 ellipse
SCALES = pd.Series([3.0, 2.0, 0.5])


def test_the_ellipse_has_the_two_score_t2_radius_on_each_axis():
    """At angle 0 and pi / 2 the ellipse touches sqrt(T2(2, N)) times each score's standard deviation."""
    x, y = ellipse_coordinates(1, 2, 0.95, n_points=5, n_components=3, scaling_factor_for_scores=SCALES, n_rows=25)
    radius = np.sqrt(t2_limit_by_hand(0.95, 2, 25))
    assert x[0] == pytest.approx(radius * 3.0)
    assert y[1] == pytest.approx(radius * 2.0)  # 5 points: angles 0, pi/2, pi, 3pi/2, 2pi
    assert np.allclose((x / 3.0) ** 2 + (y / 2.0) ** 2, radius**2)


def test_the_ellipse_accepts_the_last_component_on_either_axis():
    """Score indices run from 1 to A inclusive."""
    x, y = ellipse_coordinates(3, 1, 0.95, n_points=3, n_components=3, scaling_factor_for_scores=SCALES, n_rows=25)
    radius = np.sqrt(t2_limit_by_hand(0.95, 2, 25))
    assert x[0] == pytest.approx(radius * 0.5)  # the third score's scale
    assert y[0] == pytest.approx(0.0)


def test_two_points_is_the_smallest_ellipse_drawn():
    """Two points are allowed: the start and the end, which coincide."""
    x, y = ellipse_coordinates(1, 2, 0.95, n_points=2, n_components=2, scaling_factor_for_scores=SCALES, n_rows=25)
    assert len(x) == len(y) == 2
    assert x[0] == pytest.approx(x[1])
    with pytest.raises(ValueError, match="n_points must be >= 2 to draw an ellipse; got 1"):
        ellipse_coordinates(1, 2, 0.95, n_points=1, n_components=2, scaling_factor_for_scores=SCALES, n_rows=25)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"score_horiz": 0}, r"score_horiz must lie in \[1, 3\]; got 0"),
        ({"score_horiz": 4}, r"score_horiz must lie in \[1, 3\]; got 4"),
        ({"score_vert": 0}, r"score_vert must lie in \[1, 3\]; got 0"),
        ({"score_vert": 4}, r"score_vert must lie in \[1, 3\]; got 4"),
        ({"conf_level": 0.0}, r"conf_level must lie in \(0, 1\); got 0.0"),
        ({"conf_level": 1.0}, r"conf_level must lie in \(0, 1\); got 1.0"),
        ({"n_rows": 0}, "n_rows must be positive; got 0"),
    ],
)
def test_the_ellipse_refuses_each_bad_argument_by_name(kwargs, message):
    """Each argument outside its range is refused with a message that names it."""
    arguments = {"score_horiz": 1, "score_vert": 2, "conf_level": 0.95, "n_components": 3, "n_rows": 25}
    with pytest.raises(ValueError, match=message):
        ellipse_coordinates(**{**arguments, **kwargs}, scaling_factor_for_scores=SCALES)


def test_the_ellipse_needs_the_component_count_and_the_row_count():
    """``n_components`` and ``n_rows`` default to 0, so leaving either out is refused by name."""
    with pytest.raises(ValueError, match=r"score_horiz must lie in \[1, 0\]"):
        ellipse_coordinates(1, 1, scaling_factor_for_scores=SCALES, n_rows=25)
    with pytest.raises(ValueError, match="n_rows must be positive; got 0"):
        ellipse_coordinates(1, 2, n_components=2, scaling_factor_for_scores=SCALES)


def test_the_new_row_spe_reads_values_held_as_objects():
    """A column of a frame that also holds text has object values, and None where a row has no SPE or T2."""
    spe, t2 = pd.Series([2.0, None, 3.0, 1.0], dtype=object), pd.Series([1.5, 0.5, None, 0.0], dtype=object)
    # By hand: the leverage of the first row is 1/4 + 1.5/3, and that of the last 1/4
    expected = [2.0 / 0.25, np.nan, np.nan, 1.0 / 0.75]
    np.testing.assert_allclose(spe_as_new_rows(spe, t2), expected, rtol=1e-12)
    # The limits leave out the row with no SPE
    t2 = pd.Series([0.5, None, 0.0, 0.0], dtype=object)
    known = np.array([2.0, 3.0, 1.0])
    assert spe_limit_for("fitted", spe, t2, 0.95) == pytest.approx(moment_matched_limit(known, 0.95), rel=1e-10)
    by_hand = moment_matched_limit(known / (1 - 1 / 3 - np.array([0.5, 0.0, 0.0]) / 2), 0.95)
    assert spe_limit_for("new", spe, t2, 0.95) == pytest.approx(by_hand, rel=1e-10)
    # A T2 that is not a number is refused, whichever rows are judged
    for judged_rows in ("fitted", "new"):
        with pytest.raises(ValueError, match="could not convert string to float: 'low'"):
            spe_limit_for(judged_rows, spe, ["low", 0.5, 0.0, 0.0], 0.95)
