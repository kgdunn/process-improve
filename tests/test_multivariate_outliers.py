"""``detect_outliers`` of PCA and PLS: with no outlier, its list is empty as often as its level says (#1971).

Before, every row above either 95% limit was listed, and a two-sided test for normal values ran on SPE and T²,
which are not normal: about 10% of the rows of clean data came back as outliers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.multivariate._limits import _spe_exponent, _upper_outliers
from process_improve.multivariate.methods import PCA, PLS, MCUVScaler
from process_improve.univariate.metrics import detect_outliers_esd
from tests._rates import assert_rate

#: The 54 values of the generalized ESD example in the NIST/SEMATECH e-Handbook, section 1.3.5.17.3.
_ROSNER = (
    "-0.25 0.68 0.94 1.15 1.20 1.26 1.26 1.34 1.38 1.43 1.49 1.49 1.55 1.56 1.58 1.65 1.69 1.70 1.76 1.77 1.81 "
    "1.91 1.94 1.96 1.99 2.06 2.09 2.10 2.14 2.15 2.23 2.24 2.26 2.35 2.37 2.40 2.47 2.54 2.62 2.64 2.90 2.92 "
    "2.92 2.93 3.21 3.26 3.30 3.59 3.68 4.30 4.64 5.34 5.42 6.01"
)


def _clean_table(rng: np.random.Generator, n_rows: int, n_columns: int) -> pd.DataFrame:
    """Return rows of two latent variables plus noise, none of them an outlier."""
    latent = rng.normal(size=(n_rows, 2)) @ rng.normal(size=(2, n_columns))
    return pd.DataFrame(latent + 0.7 * rng.normal(size=(n_rows, n_columns)))


def _fit(kind: str, x: pd.DataFrame, rng: np.random.Generator) -> PCA | PLS:
    """Return a two-component model of the autoscaled table; a PLS predicts a noisy copy of its first column."""
    if kind == "PCA":
        return PCA(n_components=2).fit(MCUVScaler().fit_transform(x))
    return PLS(n_components=2).fit(x, pd.DataFrame({"y": x[0] + rng.normal(size=len(x))}))


def _listed(model: PCA | PLS, conf_level: float = 0.95) -> set:
    return {outlier["observation"] for outlier in model.detect_outliers(conf_level, judged_rows="fitted")}


# --------------------------------------------------------------------------- the level
@pytest.mark.slow
@pytest.mark.parametrize("kind", ["PCA", "PLS"])
@pytest.mark.parametrize("n_rows", [20, 60])
def test_clean_data_have_an_empty_list_as_often_as_the_level_says(kind: str, n_rows: int) -> None:
    """One data set in twenty has any row listed at 95%, whatever the number of rows; it was nearly every one."""

    def any_row_listed(rng: np.random.Generator) -> bool:
        return bool(_listed(_fit(kind, _clean_table(rng, n_rows, 8), rng)))

    assert_rate(any_row_listed, 0.05, draws=600)


@pytest.mark.parametrize(("kind", "at_least"), [("PCA", 0.8), ("PLS", 0.6)])
def test_three_outliers_are_found_though_they_raise_the_limit_over_each_other(kind: str, at_least: float) -> None:
    """One limit for every row at the level of the whole list misses them: they set the spread it is worked out from."""
    rng = np.random.default_rng(8)
    listed, above_one_limit, others = [], [], []
    for _ in range(40):
        x = _clean_table(rng, 60, 10)
        x.iloc[:3] += rng.choice([-1, 1], size=(3, 10)) * rng.uniform(1.5, 3, size=(3, 10))
        model = _fit(kind, x, rng)
        found = _listed(model)
        listed.append(len(found & {0, 1, 2}) / 3)
        others.append(len(found - {0, 1, 2}))
        above_one_limit.append((model.spe_.iloc[:3, -1] > model.spe_limit(1 - 0.05 / (2 * 60))).mean())
    assert np.mean(listed) > at_least
    assert np.mean(above_one_limit) < 0.3
    assert np.mean(others) < 0.2  # of the 57 good rows


def test_a_row_at_the_center_is_no_outlier() -> None:
    """The documented example of ``fit_pca``: its middle row is the mean of the columns, and was listed by its T²."""
    model = PCA(n_components=1).fit(MCUVScaler().fit_transform(pd.DataFrame([[1.0, 2, 3], [4, 5, 6], [7, 8, 9]])))
    assert model.hotellings_t2_.iloc[1, -1] == pytest.approx(0, abs=1e-12)
    assert _listed(model) == set()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_rows", "n_columns", "weighted"),
    [
        (40, 200, False),  # the eigenvalues of a wide sample are more unequal than those of the covariance
        (40, 8, True),  # a row of little weight can have a larger T² than a whole one
    ],
)
def test_wide_and_weighted_fits_hold_the_level_too(n_rows: int, n_columns: int, *, weighted: bool) -> None:
    """At most about one clean data set in twenty: it was 9% of the wide ones and 12% to 20% of the weighted ones."""

    def any_row_listed(rng: np.random.Generator) -> bool:
        x = _clean_table(rng, n_rows, n_columns)
        weights = np.arange(n_rows) >= n_rows // 4 if weighted else np.ones(n_rows)
        y = pd.DataFrame({"y": x[0] + rng.normal(size=n_rows)})
        return bool(_listed(PLS(n_components=2).fit(x, y, sample_weight=weights.astype(float))))

    rng = np.random.default_rng(5)
    listed = sum(any_row_listed(rng) for _ in range(300))
    assert stats.binomtest(listed, 300, 0.06, alternative="greater").pvalue > 1e-3


def test_one_row_more_than_components_lists_none() -> None:
    """Every T² is then its largest possible value, and the limit as well: rounding error decided which was larger."""
    rng = np.random.default_rng(1)
    for _ in range(40):
        model = PCA(n_components=5).fit(MCUVScaler().fit_transform(_clean_table(rng, 6, 10)))
        assert np.ptp(model.hotellings_t2_.iloc[:, -1]) < 1e-9
        assert _listed(model) == set()


# --------------------------------------------------------------------------- the two rules by hand
def test_t2_is_judged_at_a_level_shared_by_the_rows_and_by_the_two_statistics() -> None:
    """A row is listed when its T² exceeds the beta quantile at ``1 - 0.05 / (2 N)``, and not just below it."""
    rng = np.random.default_rng(3)
    n = 40
    limit = (n - 1) ** 2 / n * stats.beta.ppf(1 - 0.05 / (2 * n), 1 / 2, (n - 2) / 2)
    noise = 1e-3 * rng.normal(size=(n, 2))

    def table(size: float) -> pd.DataFrame:
        along = rng_along.copy()
        along[5] = size
        x = np.outer(along, [1.0, 1.0]) + noise
        return pd.DataFrame(x - x.mean(axis=0))

    rng_along = rng.normal(size=n)
    found = {}
    for size in np.linspace(2.5, 6, 60):
        model = PCA(n_components=1).fit(table(size))
        found[float(model.hotellings_t2_.iloc[5, -1])] = 5 in _listed(model)
    below, above = [t2 for t2 in found if t2 < limit], [t2 for t2 in found if t2 > limit]
    assert below
    assert above
    assert not any(found[t2] for t2 in below)
    assert all(found[t2] for t2 in above)


def test_the_one_sided_test_is_the_two_sided_one_at_twice_the_level() -> None:
    """Rosner's data, as printed in the NIST handbook: three outliers, all large, at 5% on both sides."""
    values = np.array([float(value) for value in _ROSNER.split()])
    two_sided, _ = detect_outliers_esd(values, max_outliers_detected=10, alpha=0.05)
    assert sorted(values[two_sided]) == [5.34, 5.42, 6.01]
    assert sorted(_upper_outliers(values, 0.025)) == sorted(two_sided)
    assert _upper_outliers(-values, 0.025).size == 0  # the same values below the mean are no large ones


@pytest.mark.parametrize("values", [[1.0], [1.0, 2.0], [3.0, 3.0, 3.0, 3.0]])
def test_values_that_leave_no_spread_to_judge_by_have_no_outlier(values: list[float]) -> None:
    """One or two values, or equal ones."""
    assert _upper_outliers(np.array(values), 0.025).size == 0


def test_the_exponent_is_that_of_jackson_and_mudholkar() -> None:
    """``1 - 2 theta_1 theta_3 / (3 theta_2^2)`` of the residuals' eigenvalues, 1/3 when they are equal."""
    x = _clean_table(np.random.default_rng(2), 30, 6)
    model = _fit("PCA", x, np.random.default_rng(0))
    scaled = MCUVScaler().fit_transform(x)
    left = np.linalg.eigvalsh(scaled.T @ scaled)[:4]  # all but the two largest: what two components leave
    by_hand = 1 - 2 * left.sum() * (left**3).sum() / (3 * (left**2).sum() ** 2)
    assert _spe_exponent(model) == pytest.approx(by_hand, rel=1e-9)
    assert by_hand < 1 / 3
    model._x_residuals = np.vstack([np.eye(6), np.zeros((24, 6))])
    assert _spe_exponent(model) == pytest.approx(1 / 3, rel=1e-12)
    del model._x_residuals  # as in a model pickled before they were kept
    assert _spe_exponent(model) == 1 / 3


def _unbiased_sums(residuals: np.ndarray, df: int) -> tuple[float, float, float]:
    """Return the unbiased traces of a covariance, of its square and of its cube, from normal rows on ``df``."""
    s = [float(np.trace(np.linalg.matrix_power(residuals @ residuals.T / df, power))) for power in (1, 2, 3)]
    squares = df**2 / ((df - 1) * (df + 2)) * (s[1] - s[0] ** 2 / df)
    cubes = df**4 / ((df - 1) * (df - 2) * (df + 2) * (df + 4)) * (s[2] - 3 * s[0] * s[1] / df + 2 * s[0] ** 3 / df**2)
    return s[0], squares, cubes


def test_a_wide_table_takes_the_unbiased_sums_of_the_eigenvalues() -> None:
    """The sums of the sample's own squares and cubes are far too large when there are more columns than rows."""
    rng = np.random.default_rng(4)
    spread = np.r_[3.0, 2.0, np.ones(58)]
    draws = np.mean([_unbiased_sums(rng.normal(size=(20, 60)) * spread, 20) for _ in range(2000)], axis=0)
    np.testing.assert_allclose(draws, [(spread**power).sum() for power in (2, 4, 6)], rtol=0.03)

    for columns, wide in ((29, False), (30, True), (90, True)):
        model = PCA(n_components=2).fit(
            MCUVScaler().fit_transform(_clean_table(rng, 30, columns) + _slope(rng, columns))
        )
        left = np.linalg.svd(model._x_residuals, compute_uv=False) ** 2
        sums = _unbiased_sums(model._x_residuals, 30 - 1 - 2) if wide else [(left**p).sum() for p in (1, 2, 3)]
        assert sums[0] * sums[2] > sums[1] ** 2
        assert _spe_exponent(model) == pytest.approx(1 - 2 * sums[0] * sums[2] / (3 * sums[1] ** 2), rel=1e-9)


def _slope(rng: np.random.Generator, n_columns: int) -> np.ndarray:
    """Return a third latent variable for 30 rows, so that two components leave one strong direction."""
    return np.outer(rng.normal(size=30), 2 * rng.normal(size=n_columns))


# --------------------------------------------------------------------------- what the list does not depend on
@pytest.mark.parametrize("units", [1e-9, 1e6])
def test_the_list_does_not_change_with_the_units(units: float) -> None:
    """The same rows and severities in any units, without scaling the columns."""
    rng = np.random.default_rng(8)
    x = _clean_table(rng, 50, 10)
    x.iloc[4] += 3.0 * rng.choice([-1, 1], size=10)
    x -= x.mean()
    plain, rescaled = (PCA(n_components=2).fit(table).detect_outliers(judged_rows="fitted") for table in (x, units * x))
    assert plain
    keys = ("observation", "outlier_types", "severity")
    assert [[o[key] for key in keys] for o in rescaled] == [[o[key] for key in keys] for o in plain]


# --------------------------------------------------------------------------- statistics that carry no information
@pytest.mark.parametrize("kind", ["PCA", "PLS"])
def test_a_model_that_leaves_no_residual_lists_no_row_by_its_spe(kind: str) -> None:
    """With every component the SPE is rounding error, and a row far out is listed by its T² alone."""
    rng = np.random.default_rng(6)
    x = pd.DataFrame(rng.normal(size=(40, 3)))
    x.iloc[9] = [9.0, -9.0, 9.0]
    y = pd.DataFrame({"y": x.sum(axis=1) + rng.normal(size=40)})
    scaled = MCUVScaler().fit_transform(x)
    model = PCA(n_components=3).fit(scaled) if kind == "PCA" else PLS(n_components=3).fit(x, y)
    assert model.spe_.iloc[:, -1].max() < 1e-12
    (outlier,) = model.detect_outliers(judged_rows="fitted")
    assert (outlier["observation"], outlier["outlier_types"]) == (9, ["hotellings_t2"])
    assert np.isfinite(outlier["severity"])


def test_an_spe_limit_of_zero_and_an_infinite_t2_limit_add_nothing_to_a_severity() -> None:
    """A perfect fit has an SPE limit of 0, and as many components as rows an infinite T² limit."""
    column = np.random.default_rng(31).normal(size=20)
    column[3] = 12.0
    # NIPALS normalizes a one-entry loading to exactly 1, so every residual is exactly 0.
    perfect = PCA(n_components=1, algorithm="nipals").fit(pd.DataFrame({"a": column - column.mean()}))
    assert perfect.spe_limit(0.95) == 0.0
    (outlier,) = perfect.detect_outliers(judged_rows="fitted")
    ratio = perfect.hotellings_t2_.iloc[3, -1] / perfect.hotellings_t2_limit(0.95, judged_rows="fitted")
    assert outlier["severity"] == round(ratio, 4)

    wide = pd.DataFrame(np.random.default_rng(4).standard_normal((4, 6)))
    full = PCA(n_components=4).fit(wide - wide.mean())
    assert full.hotellings_t2_limit(0.95, judged_rows="new") == np.inf
    assert full.detect_outliers(judged_rows="new") == []


def test_a_row_with_nothing_observed_is_not_judged() -> None:
    """Its SPE and T² are missing, and the other rows are judged without it."""
    rng = np.random.default_rng(8)
    x = _clean_table(rng, 50, 10)
    x.iloc[4] += 3.0 * rng.choice([-1, 1], size=10)
    x.iloc[20] = np.nan
    x = MCUVScaler().fit_transform(x)
    assert _listed(PCA(n_components=2, algorithm="nipals").fit(x)) == {4}
