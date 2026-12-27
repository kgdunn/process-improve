"""Classical tests and percentage points, checked against the tables and worked examples of the textbooks."""

from __future__ import annotations

import doctest
import itertools
import math
import tracemalloc
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import special, stats

from process_improve.univariate import (
    autocorrelation,
    bartlett_test,
    chi2_value,
    classical,
    dunnett_value,
    f_value,
    fmax_cdf,
    fmax_value,
    kruskal_wallis_test,
    least_favorable_means,
    one_way_power,
    one_way_sample_size,
    proportion_interval,
    randomization_interval,
    randomization_test,
    rank_sum_test,
    rate_interval,
    studentized_range_value,
    ttest_one_sample,
    variance_interval,
    z_value,
    z_value_cdf,
    ztest,
)
from tests._rates import assert_rate

# Box, Hunter and Hunter's plant trial (Table 3.1): methods A and B, ten runs each.
A = [89.7, 81.4, 84.5, 84.8, 87.3, 79.7, 85.1, 81.7, 83.7, 84.5]
B = [84.7, 86.1, 83.2, 91.9, 86.3, 79.3, 82.6, 89.1, 83.7, 88.5]


@pytest.mark.parametrize(
    ("found", "table"),
    [
        (lambda: f_value(0.95, 3, 16), 3.24),  # Montgomery, Appendix Table IV
        (lambda: f_value(0.99, 3, 16), 5.29),
        (lambda: chi2_value(0.95, 3), 7.81),  # Appendix Table III
        (lambda: chi2_value(0.975, 12), 23.34),
        (lambda: z_value(0.975), 1.96),
        (lambda: studentized_range_value(0.95, 4, 16), 4.05),  # Appendix Table VII
        (lambda: dunnett_value(0.95, 3, 16), 2.59),  # Appendix Table VIII, two-sided
        (lambda: dunnett_value(0.95, 3, 16, alternative="greater"), 2.23),  # one-sided
    ],
)
def test_percentage_points_match_the_printed_tables(found, table):
    assert found() == pytest.approx(table, abs=0.005)


def test_dunnett_with_one_comparison_is_student_s_t():
    assert dunnett_value(0.95, 1, 12) == pytest.approx(stats.t.ppf(0.975, 12), abs=1e-6)
    assert dunnett_value(0.95, 1, np.inf, alternative="greater") == pytest.approx(stats.norm.ppf(0.95), abs=1e-6)


def test_dunnett_agrees_with_the_multivariate_t_distribution():
    """Three comparisons with a control, correlated by one half: the levels by SciPy's multivariate t."""
    shape = np.full((3, 3), 0.5) + 0.5 * np.eye(3)
    joint = stats.multivariate_t(shape=shape, df=16, seed=1)
    upper = dunnett_value(0.95, 3, 16, alternative="greater")
    both = dunnett_value(0.95, 3, 16)
    assert joint.cdf(np.full(3, upper), maxpts=500_000) == pytest.approx(0.95, abs=5e-4)
    assert joint.cdf(np.full(3, both), lower_limit=np.full(3, -both), maxpts=500_000) == pytest.approx(0.95, abs=5e-4)


def test_dunnett_for_treatments_of_unequal_runs_takes_each_one_s_correlation():
    """Box, Hunter and Hunter's diets, 6, 6 and 8 animals against a control of 4: c_i = n_i / (n_i + 4).

    Comparisons i and j correlate by the root of c_i c_j; the value holds the multivariate t of those
    correlations at 95%, and equal parts give the value of one correlation.
    """
    fractions = [6 / 10, 6 / 10, 8 / 12]
    d = dunnett_value(0.95, 3, 20, correlation=fractions)
    root = np.sqrt(fractions)
    shape = np.outer(root, root)
    np.fill_diagonal(shape, 1.0)
    joint = stats.multivariate_t(shape=shape, df=20, seed=1)
    assert joint.cdf(np.full(3, d), lower_limit=np.full(3, -d), maxpts=500_000) == pytest.approx(0.95, abs=5e-4)
    assert dunnett_value(0.95, 3, 16, correlation=[0.5] * 3) == pytest.approx(dunnett_value(0.95, 3, 16), abs=1e-9)


@pytest.mark.parametrize(
    ("p", "df", "alternative"),
    [
        (0.99, 1, "two-sided"),  # 63.66: beyond the 50 the search stopped at
        (0.9999, 2, "two-sided"),
        (0.9999, 1, "two-sided"),  # 6366, where the quadrature passed over the narrow part that decides
        (0.99, 1, "greater"),
        (0.3, 10, "greater"),  # below 0, where the search did not look
        (0.0001, 1, "greater"),
        (1e-8, 10, "two-sided"),
    ],
)
def test_dunnett_with_one_comparison_is_student_s_t_however_far_out(p: float, df: float, alternative: str) -> None:
    expected = stats.t.ppf((1 + p) / 2 if alternative == "two-sided" else p, df)
    assert dunnett_value(p, 1, df, alternative=alternative) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(("p", "k", "df"), [(0.95, 3, 16), (0.99, 3, 1), (0.9999, 2, 2)])
def test_dunnett_on_few_degrees_of_freedom_has_the_probability_asked_for(p: float, k: int, df: int) -> None:
    """The probability by the trapezium rule on a grid of the common normal and of the log of the scale."""
    d = dunnett_value(p, k, df)
    log_s, z = np.linspace(-25, 6, 4000), np.linspace(-9, 9, 721)
    s = np.exp(log_s)
    limits = [stats.norm.cdf((sign * d * s[:, None] - math.sqrt(0.5) * z) / math.sqrt(0.5)) for sign in (1, -1)]
    given_s = np.trapezoid((limits[0] - limits[1]) ** k * stats.norm.pdf(z), z, axis=1)
    probability = np.trapezoid(given_s * stats.chi(df, scale=1 / math.sqrt(df)).pdf(s) * s, log_s)
    assert probability == pytest.approx(p, abs=1e-8)


def test_dunnett_refuses_what_it_cannot_compute():
    with pytest.raises(ValueError, match="alternative"):
        dunnett_value(0.95, 3, 16, alternative="less")
    with pytest.raises(ValueError, match="p must lie"):
        dunnett_value(1.5, 3, 16)
    with pytest.raises(ValueError, match="one for each of the 3 treatments"):
        dunnett_value(0.95, 3, 16, correlation=[0.5, 0.5])
    with pytest.raises(ValueError, match="too far out"):
        dunnett_value(1 - 1e-14, 1, 1)


def test_the_normal_distribution_function_inverts_z_value():
    """Box and Draper (2007), p. 113: F(eta - sigma), F(eta), F(eta + sigma) and F(eta - sigma / 2)."""
    assert [round(z_value_cdf(z), 4) for z in (-1, 0, 1, -0.5)] == [0.1587, 0.5, 0.8413, 0.3085]
    assert z_value_cdf(z_value(0.975)) == pytest.approx(0.975, abs=1e-12)


def _two_sided_f(c: float, df: float) -> float:
    """Return P(1/c < F < c) for F on (df, df): I(a, a) above 1/(1 + c) less below it, a = df / 2.

    Worked from the incomplete beta, as scipy 1.15's F distribution loses digits at a large df
    (5e-10 at 777,777.7), where its incomplete beta does not.
    """
    a, edge = df / 2, 1 / (1 + c)
    return float(special.betaincc(a, a, edge) - special.betainc(a, a, edge))


@pytest.mark.parametrize("df", [1, 2.5, 4, 10, 100, 1000, 1e4, 777777.7])
def test_fmax_of_two_variances_is_the_two_sided_f_test(df: float) -> None:
    """For k = 2, P(F_max < c) = P(1/c < F < c) on (df, df), from c near 1 to far in the tail."""
    for c in (1.0001, 1.5, 3, 10, 1e3, 1e6, 1e10):
        assert fmax_cdf(c, 2, df) == pytest.approx(_two_sided_f(c, df), abs=1e-12)
    assert fmax_value(0.95, 2, df) == pytest.approx(f_value(0.975, df, df), rel=1e-9)
    # far in the upper tail at a large df, where the density's log once lost its precision
    far = fmax_value(1 - 1e-9, 2, df)
    assert 2 * stats.f.sf(far, df, df) == pytest.approx(1e-9, abs=2e-12)


def test_fmax_at_one_degree_of_freedom_has_box_and_draper_s_closed_form() -> None:
    """Table 6A.1, k = 2: P(max y^2 / min y^2 < G^4) = (2/pi)(arctan G^2 - arctan G^-2) for standard normal y."""
    for g in (2**0.5, 2, 3, 4):
        assert fmax_cdf(g**4, 2, 1) == pytest.approx(2 / math.pi * (math.atan(g**2) - math.atan(g**-2)), abs=1e-12)
    assert round(100 * fmax_cdf(3**4, 2, 1), 2) == 85.91  # the table prints 85.7


@pytest.mark.parametrize(("k", "df"), [(3, 1), (5, 1), (4, 3), (6, 10)])
def test_fmax_of_several_variances_agrees_with_a_simulation(k: int, df: float) -> None:
    """The fraction of 200,000 simulated ratios below c, within four of its standard errors."""
    draws = np.random.default_rng(k * 100 + df).chisquare(df, (200_000, k))
    ratio = draws.max(axis=1) / draws.min(axis=1)
    for p in (0.25, 0.5, 0.9, 0.99):
        c = fmax_value(p, k, df)
        assert fmax_cdf(c, k, df) == pytest.approx(p, abs=1e-9)
        assert np.mean(ratio < c) == pytest.approx(p, abs=4 * math.sqrt(p * (1 - p) / 200_000))


def test_fmax_grows_with_the_number_of_variances_and_far_into_its_tail() -> None:
    points = [fmax_value(0.95, k, 10) for k in range(2, 8)]
    assert np.all(np.diff(points) > 0)
    assert fmax_cdf(1.0, 3, 10) == 0.0
    assert fmax_cdf(math.inf, 3, 10) == pytest.approx(1.0)
    assert fmax_value(1 - 1e-10, 30, 1) > 1e20


def test_fmax_of_many_variances_on_two_degrees_of_freedom_has_a_closed_form() -> None:
    """At df = 2, P(F_max < c) = k sum_j C(k-1, j)(-1)^j / (k + j(c - 1)), summed exactly in fractions."""
    for k, c in ((300, 1833012645158.7524), (40, 1e4), (3, 7.5)):
        exact = k * sum(Fraction(math.comb(k - 1, j) * (-1) ** j) / (k + j * (Fraction(c) - 1)) for j in range(k))
        assert fmax_cdf(c, k, 2) == pytest.approx(float(exact), abs=1e-13)


def test_fmax_takes_single_precision_inputs_at_double_precision() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fmax_cdf(np.float32(3.0), 2, np.float32(10)) == pytest.approx(1 - 2 * stats.f.sf(3.0, 10, 10), abs=1e-13)
        assert fmax_value(np.float32(0.95), 2, 10) == fmax_value(float(np.float32(0.95)), 2, 10)


def test_fmax_close_to_1_keeps_a_small_probability_and_warns_of_nothing() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = fmax_value(1e-12, 2, 1000)
        assert c > 1
        assert fmax_cdf(c, 2, 1000) == pytest.approx(1e-12, rel=1e-3)
        near, df = 1.0000000000004547, 326820.4
        assert fmax_cdf(near, 2, df) == pytest.approx(_two_sided_f(near, df), abs=1e-13)


def test_fmax_value_stops_when_the_distribution_does_not_reach_p(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(classical, "fmax_cdf", lambda *_: 0.5)
    with pytest.raises(ValueError, match="No point of F_max"):
        fmax_value(0.9, 2, 10)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: fmax_cdf(2.0, 1, 10), "at least 2"),
        (lambda: fmax_cdf(2.0, math.inf, 10), "whole number"),
        (lambda: fmax_cdf(2.0, 2.5, 10), "whole number"),
        (lambda: fmax_cdf(2.0, 3, 0.5), "at least 1"),
        (lambda: fmax_cdf(2.0, 3, math.inf), "at least 1"),
        (lambda: fmax_cdf(math.nan, 3, 4), "NaN"),
        (lambda: fmax_value(1.0, 3, 4), "p"),
        (lambda: fmax_value(1 - 1e-12, 3, 4), "placed reliably"),
    ],
)
def test_fmax_refuses_what_it_cannot_compute(call, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()


def test_a_mean_against_a_stated_value():
    """B's ten yields against 84.12: t = 1.23 on 9 degrees of freedom, a one-sided level of 0.125."""
    found = ttest_one_sample(B, mu=84.12)
    assert (found["t_value"], found["df"], found["p_value_greater"]) == pytest.approx((1.230, 9, 0.125), abs=5e-4)
    assert found["p_value"] == pytest.approx(2 * found["p_value_greater"])
    assert found["ci_low"] < found["mean"] < found["ci_high"]
    with pytest.raises(ValueError, match="at least two"):
        ttest_one_sample([1.0], 0.0)


def test_a_difference_of_means_with_sigma_known():
    """With sigma = 2.88 from past records: a standard error of 1.29, z = 1.01, Pr(z > 1.01) = 0.156."""
    found = ztest(A, B, sigma=2.88)
    assert (found["std_error"], found["z_value"], found["p_value_greater"]) == pytest.approx(
        (1.29, 1.01, 0.156), abs=0.005
    )
    alone = ztest(B, sigma=2.88, mu=84.12)
    assert alone["z_value"] == pytest.approx((np.mean(B) - 84.12) / (2.88 / np.sqrt(10)))
    with pytest.raises(ValueError, match="sigma"):
        ztest(A, sigma=0)


def test_wilcoxon_rank_sums_and_their_normal_approximation():
    """The plant trial: rank sums 95.5 and 114.5, z = 0.718 without the tie correction, a level of 0.236."""
    found = rank_sum_test(B, A, tie_correction=False)
    assert (found["rank_sum_x"], found["rank_sum_y"]) == (114.5, 95.5)
    assert (found["z_value"], found["p_value_greater"]) == pytest.approx((0.718, 0.236), abs=5e-4)
    assert rank_sum_test(B, A)["z_value"] > found["z_value"]  # ties shrink the variance a little


def test_the_exact_rank_sum_level_enumerates_every_split():
    found = rank_sum_test([1.0, 2.0], [3.0, 4.0, 5.0])
    assert found["exact_p_value_less"] == pytest.approx(1 / 10)  # the lowest two ranks: one split of ten
    assert found["u_statistic"] == 0


def test_a_randomization_test_counts_every_split():
    """Every split of six values into three and three: only the observed one has the largest difference."""
    found = randomization_test([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert (found["n_arrangements"], found["n_at_least"], found["exact"]) == (20, 1, True)
    assert found["p_value"] == pytest.approx(1 / 20)
    assert found["p_value_two_sided"] == pytest.approx(2 / 20)


def test_a_paired_randomization_test_flips_the_signs_and_can_count_ties_as_half():
    differences = np.array([0.8, 0.6, 0.3, -0.1, 1.1, -0.2, 0.3, 0.5, 0.5, 0.3])  # BHH's boys' shoes
    found = randomization_test(differences)
    assert found["n_arrangements"] == 1024
    assert (found["n_greater"], found["n_equal"]) == (3, 4)
    assert found["p_value_mid"] == pytest.approx(5 / 1024)


def test_more_arrangements_than_allowed_are_sampled_reproducibly():
    x, y = np.arange(10.0), np.arange(10.0) + 3
    first = randomization_test(x, y, max_arrangements=500, random_state=1)
    again = randomization_test(x, y, max_arrangements=500, random_state=1)
    assert first["exact"] is False
    assert first["n_arrangements"] == 500
    assert first["n_at_least"] == again["n_at_least"]


def test_a_sampled_p_value_counts_the_observed_arrangement():
    """Two groups 3 standard deviations apart: none of 2000 drawn is as extreme, and the p-value was 0."""
    x = np.random.default_rng(1).normal(size=40)
    found = randomization_test(x, x[::-1] + 3, max_arrangements=2000, random_state=1)
    assert (found["exact"], found["n_arrangements"], found["n_at_least"]) == (False, 2000, 0)
    for name in ("p_value", "p_value_two_sided"):
        assert found[name] == pytest.approx(1 / 2001)
    assert found["p_value_mid"] == pytest.approx(0.5 / 2001)
    assert found["p_value_less"] == 1


def test_a_sampled_p_value_rejects_a_true_hypothesis_no_more_often_than_it_says():
    """With 20 arrangements drawn a p-value is 0.05 or less for 1 sample in 21; it was for 2 in 21."""

    def rejected(rng: np.random.Generator) -> bool:
        x, y = rng.normal(size=(2, 8))
        return randomization_test(x, y, max_arrangements=20, random_state=rng)["p_value"] <= 0.05

    assert_rate(rejected, 0.05, draws=4000, seed=8)


def test_autocorrelation_of_a_record():
    x = np.array(list(itertools.chain.from_iterable([[1.0, -1.0]] * 10)))  # alternating: r1 near -1
    found = autocorrelation(x, [1, 2])
    assert found["autocorrelation"] == pytest.approx([-0.95, 0.9])
    assert found["std_error"] == pytest.approx(1 / np.sqrt(20))
    with pytest.raises(ValueError, match="lag"):
        autocorrelation(x, 20)


def test_the_sampled_arrangements_are_those_of_one_table_of_them_all() -> None:
    """Drawn in blocks, the arrangements of a seed are the ones a single table of all of them holds."""
    rng = np.random.default_rng(11)
    x, y, differences = rng.normal(size=30), rng.normal(0.3, size=25), rng.normal(0.2, size=31)
    drawn = 60_000  # more than one block for each

    subsets = np.argsort(np.random.default_rng(5).random((drawn, 55)), axis=1)[:, :25]
    sums = np.concatenate([x, y])[subsets].sum(axis=1)
    apart = sums / 25 - (x.sum() + y.sum() - sums) / 30
    found = randomization_test(x, y, max_arrangements=drawn, random_state=5)
    assert (found["n_greater"], found["n_equal"]) == (np.sum(apart > y.mean() - x.mean()), 0)

    signs = np.random.default_rng(5).choice((1.0, -1.0), size=(drawn, 31))
    found = randomization_test(differences, max_arrangements=drawn, random_state=5)
    expected = np.sum((signs * np.abs(differences)).mean(axis=1) > differences.mean())
    assert (found["n_greater"], found["n_equal"]) == (expected, 0)


def test_every_arrangement_is_counted_once_across_the_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocks of 7 values: scipy counts the same splits, and the same patterns of signs, by its own enumeration."""
    monkeypatch.setattr(classical, "_BLOCK_VALUES", 7)
    x, y = np.array([2.1, 3.4, 1.9, 5.6]), np.array([4.4, 6.1, 5.2, 3.3, 7.0])
    for found, samples, kind in (
        (randomization_test(x, y), (y, x), "independent"),
        (randomization_test(y - 4.0), (y - 4.0,), "samples"),
    ):
        expected = stats.permutation_test(
            samples,
            lambda *groups, axis: groups[0].mean(axis=axis) - (groups[1].mean(axis=axis) if len(groups) > 1 else 0),
            permutation_type=kind,
            alternative="greater",
            vectorized=True,
            n_resamples=np.inf,
        )
        assert found["exact"] is True
        assert found["n_arrangements"] == len(expected.null_distribution)
        assert found["p_value"] == pytest.approx(expected.pvalue, abs=1e-12)


@pytest.mark.parametrize("call", [randomization_test, randomization_interval], ids=["test", "interval"])
def test_two_groups_of_fifty_take_little_memory(call, monkeypatch: pytest.MonkeyPatch) -> None:
    """One table of 200 000 splits of 100 values took 320 MB, and the 2 000 000 of the default 3.2 GB."""
    monkeypatch.setattr(classical, "MOST_ARRANGEMENTS", 200_000)
    limit = {"max_arrangements": 200_000} if call is randomization_test else {}
    x, y = np.random.default_rng(0).normal(size=(2, 50))
    tracemalloc.start()
    try:
        found = call(x, y, random_state=1, **limit)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert found["n_arrangements"] == 200_000
    assert peak < 60e6


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: ttest_one_sample([3, 3, 3]), "Every value of x is 3: with no spread"),
        (lambda: ttest_one_sample([0.1] * 3), "Every value of x is 0.1"),  # their mean rounds, and gave t = 1e16
        (lambda: ztest([]), "x is empty"),
        (lambda: ztest([1.0], []), "y is empty"),
        (lambda: rank_sum_test([1, 1], [1, 1]), "Every observation of x and y is tied"),
        (lambda: rank_sum_test([], [1, 2]), "x is empty"),
        (lambda: rank_sum_test([1, 2], []), "y is empty"),
        (lambda: bartlett_test([1, 1, 1], [1, 2, 3]), r"the same in group\(s\) \[1\]"),  # gave a p-value of 0
        (lambda: bartlett_test([1, 2, 3], [0.1] * 3, [2, 2]), r"the same in group\(s\) \[2, 3\]"),
        (lambda: autocorrelation([0.1] * 6), "Every value of x is 0.1"),  # gave 0.83
        (lambda: autocorrelation([]), "at least two observations"),
        (lambda: autocorrelation([1.0, 2.0, 4.0], 1.5), "whole number from 1 to 2"),
        (lambda: randomization_test([], []), "needs a value"),
        (lambda: randomization_test([1.0, 2.0], []), "needs a value"),
        (lambda: randomization_test([1.0, math.nan], [2.0, 3.0]), "finite number"),  # gave a p-value of 0
    ],
)
def test_data_with_no_answer_are_refused_by_name(call, message: str) -> None:
    """Each failed with a bare arithmetic error, or returned an infinite statistic or a p-value of 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=message):
            call()


def test_ranks_that_all_tie_have_a_z_value_of_zero_without_the_correction() -> None:
    """Without the correction for ties the variance is that of untied ranks, so z is 0 and nothing is refused."""
    assert rank_sum_test([1, 1], [1, 1], tie_correction=False)["z_value"] == 0


@pytest.mark.parametrize("lags", [np.int64(2), np.array([2]), np.array(2, dtype=np.uint8), (2,), 2, {2}, {2: 0}.keys()])
def test_a_lag_is_any_whole_number(lags: object) -> None:
    x = np.array([2.0, 5.0, 3.0, 8.0, 6.0])  # about their mean, 4.8: -2.8, 0.2, -1.8, 3.2, 1.2
    expected = (-2.8 * -1.8 + 0.2 * 3.2 + -1.8 * 1.2) / (2.8**2 + 0.2**2 + 1.8**2 + 3.2**2 + 1.2**2)
    assert autocorrelation(x, lags)["autocorrelation"] == pytest.approx([expected])


# Montgomery's plasma etching (Example 3.1): etch rate at four RF powers, five wafers each.
ETCH = [[575, 542, 530, 539, 570], [565, 593, 590, 579, 610], [600, 651, 610, 637, 629], [725, 700, 715, 685, 710]]


class TestBartlett:
    def test_montgomery_example_3_4(self) -> None:
        """Q = 0.21, c = 1.10, chi-square 0.43 on 3 df, P = 0.934 (scipy: 0.4335 and 0.9332)."""
        found = bartlett_test(*ETCH)
        assert (round(found["q"], 2), round(found["c"], 2)) == (0.21, 1.1)
        assert found["c"] == pytest.approx(1.1042, abs=1e-4)
        assert (found["statistic"], found["df"]) == (pytest.approx(0.4335, abs=1e-4), 3)
        assert found["p_value"] == pytest.approx(0.9332, abs=1e-4)
        assert found["pooled_variance"] == pytest.approx(333.7)

    def test_it_is_scipys_bartlett(self) -> None:
        rng = np.random.default_rng(3)
        groups = [rng.normal(scale=s, size=n) for s, n in ((1.0, 6), (2.0, 9), (1.5, 4))]
        found = bartlett_test(*groups)
        expected = stats.bartlett(*groups)
        assert (found["statistic"], found["p_value"]) == pytest.approx((expected.statistic, expected.pvalue))

    @pytest.mark.parametrize(
        ("groups", "message"),
        [(([1.0, 2.0],), "Two or more groups"), (([1.0, 2.0], [3.0]), "at least 2 observation")],
        ids=["one group", "a group of one"],
    )
    def test_refusals(self, groups: tuple, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            bartlett_test(*groups)


class TestKruskalWallis:
    def test_montgomery_section_3_11(self) -> None:
        """H = 16.91 and P = 7.38e-4: the ranks' treatment sum of squares, 591.30, over their variance, 34.97."""
        found = kruskal_wallis_test(*ETCH)
        assert (found["statistic"], found["df"]) == (pytest.approx(16.907, abs=1e-3), 3)
        assert found["p_value"] == pytest.approx(7.386e-4, rel=1e-3)
        assert sum(found["rank_sums"]) == 210

    def test_ties_are_allowed_for_as_scipy_does(self) -> None:
        groups = [[1.0, 2.0, 2.0, 3.0], [2.0, 3.0, 3.0, 4.0], [5.0, 5.0, 6.0, 1.0]]
        expected = stats.kruskal(*groups)
        found = kruskal_wallis_test(*groups)
        assert (found["statistic"], found["p_value"]) == pytest.approx((expected.statistic, expected.pvalue))

    def test_refusals(self) -> None:
        with pytest.raises(ValueError, match="Two or more groups"):
            kruskal_wallis_test([1.0, 2.0])
        with pytest.raises(ValueError, match="Every observation is tied"):
            kruskal_wallis_test([1.0, 1.0], [1.0])


class TestVarianceInterval:
    @pytest.mark.parametrize(
        ("sum_of_squares", "df", "low"),
        [(22.75, 12, 0.974861), (109.886, 15, 3.99755), (166.333, 15, 6.05104)],
        ids=["REML table, 12 df", "15 df", "15 df, second"],
    )
    def test_montgomerys_lower_limits(self, sum_of_squares: float, df: int, low: float) -> None:
        """The lower 95% limit is the sum of squares over the upper chi-square point: 23.3367 (12 df), 27.4884 (15)."""
        found = variance_interval(sum_of_squares / df, df)
        assert found["ci_low"] == pytest.approx(low, rel=1e-5)
        assert found["std_dev_ci_low"] == pytest.approx(math.sqrt(low), rel=1e-5)

    def test_fractional_degrees_of_freedom(self) -> None:
        found = variance_interval(2.0, 7.5, conflevel=0.90)
        assert found["ci_low"] == pytest.approx(7.5 * 2.0 / stats.chi2.ppf(0.95, 7.5))
        assert found["ci_high"] == pytest.approx(7.5 * 2.0 / stats.chi2.ppf(0.05, 7.5))

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [((-1.0, 5), "variance must be"), ((1.0, 0), "df must be positive"), ((1.0, 5, 1.0), "conflevel must")],
    )
    def test_refusals(self, arguments: tuple, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            variance_interval(*arguments)


class TestProportionInterval:
    """The exact interval of a proportion: each limit puts a tail area of half of alpha at the count seen."""

    @pytest.mark.parametrize(("count", "n"), [(4, 20), (1, 7), (37, 50), (250, 1000), (0, 12), (12, 12)])
    @pytest.mark.parametrize("conflevel", [0.5, 0.95, 0.999])
    def test_each_limit_puts_the_tail_area_at_the_count(self, count: int, n: int, conflevel: float) -> None:
        found = proportion_interval(count, n, conflevel)
        tail = (1 - conflevel) / 2
        if count > 0:
            assert stats.binom.sf(count - 1, n, found["ci_low"]) == pytest.approx(tail, rel=1e-9)
        if count < n:
            assert stats.binom.cdf(count, n, found["ci_high"]) == pytest.approx(tail, rel=1e-9)
        assert found["ci_low"] <= found["proportion"] == count / n <= found["ci_high"]

    def test_a_case_worked_by_hand(self) -> None:
        """One of two units: 1 - (1 - p)^2 = 0.025 at the lower limit, and 1 - p^2 = 0.025 at the upper."""
        found = proportion_interval(1, 2)
        assert found["ci_low"] == pytest.approx(1 - math.sqrt(0.975))
        assert found["ci_high"] == pytest.approx(math.sqrt(0.975))

    def test_it_is_scipys_exact_interval(self) -> None:
        theirs = stats.binomtest(37, 50).proportion_ci(0.9, method="exact")
        found = proportion_interval(37, 50, conflevel=0.9)
        assert (found["ci_low"], found["ci_high"]) == pytest.approx((theirs.low, theirs.high), rel=1e-12)

    def test_no_units_that_count_and_all_of_them(self) -> None:
        """The limit on the open side is the rule of three's exact form: 1 - (alpha / 2)^(1/n)."""
        none, every = proportion_interval(0, 30), proportion_interval(30, 30)
        assert (none["ci_low"], every["ci_high"]) == (0.0, 1.0)
        assert none["ci_high"] == pytest.approx(1 - 0.025 ** (1 / 30))
        assert every["ci_low"] == pytest.approx(1 - none["ci_high"])

    def test_units_that_count_and_those_that_do_not_mirror_each_other(self) -> None:
        one, other = proportion_interval(7, 40), proportion_interval(33, 40)
        assert (one["ci_low"], one["ci_high"]) == pytest.approx((1 - other["ci_high"], 1 - other["ci_low"]))

    @pytest.mark.parametrize("proportion", [0.02, 0.3, 0.5])
    def test_it_holds_the_proportion_at_least_as_often_as_the_confidence(self, proportion: float) -> None:
        """Every count of 60 units, weighted by its probability: the coverage is exact, not simulated."""
        counts = np.arange(61)
        limits = [proportion_interval(int(count), 60, conflevel=0.9) for count in counts]
        holds = np.array([found["ci_low"] <= proportion <= found["ci_high"] for found in limits])
        assert stats.binom.pmf(counts, 60, proportion)[holds].sum() >= 0.9

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ((21, 20), "count must be a whole number from 0 to 20"),
            ((-1, 20), "count must be"),
            ((2.5, 20), "count must be"),
            ((math.nan, 20), "count must be"),
            ((3, 0), "n must be a whole number of at least 1"),
            ((3, 20.5), "n must be"),
            ((3, math.inf), "n must be"),
            ((3, 20, 1.0), "conflevel must"),
        ],
    )
    def test_refusals(self, arguments: tuple, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            proportion_interval(*arguments)


class TestRateInterval:
    """The exact interval of a rate: each limit puts a tail area of half of alpha at the count seen."""

    @pytest.mark.parametrize(("count", "n"), [(11, 5.0), (1, 1.0), (3, 0.25), (400, 12.5), (0, 3.0)])
    @pytest.mark.parametrize("conflevel", [0.5, 0.95, 0.999])
    def test_each_limit_puts_the_tail_area_at_the_count(self, count: int, n: float, conflevel: float) -> None:
        found = rate_interval(count, n, conflevel)
        tail = (1 - conflevel) / 2
        if count > 0:
            assert stats.poisson.sf(count - 1, n * found["ci_low"]) == pytest.approx(tail, rel=1e-9)
        assert stats.poisson.cdf(count, n * found["ci_high"]) == pytest.approx(tail, rel=1e-9)
        assert found["ci_low"] <= found["rate"] == count / n <= found["ci_high"]

    def test_a_count_of_ten_from_the_chi_square_table(self) -> None:
        """Half of the table's points: 9.591 (the lower 2.5% point on 20 df) and 36.781 (the upper, on 22)."""
        found = rate_interval(10)
        assert found["ci_low"] == pytest.approx(9.591 / 2, abs=5e-4)
        assert found["ci_high"] == pytest.approx(36.781 / 2, abs=5e-4)

    def test_no_events(self) -> None:
        """The upper limit of no events is -log(alpha / 2) over the units: 3.69 for one unit at 95%."""
        found = rate_interval(0, n=4.0)
        assert found["ci_low"] == 0.0
        assert found["ci_high"] == pytest.approx(-math.log(0.025) / 4.0)

    def test_the_units_only_scale_the_limits(self) -> None:
        metres, kilometres = rate_interval(11, n=5000.0), rate_interval(11, n=5.0)
        assert metres["ci_low"] * 1000 == pytest.approx(kilometres["ci_low"])
        assert metres["ci_high"] * 1000 == pytest.approx(kilometres["ci_high"])

    @pytest.mark.parametrize("rate", [0.05, 1.3, 9.0])
    def test_it_holds_the_rate_at_least_as_often_as_the_confidence(self, rate: float) -> None:
        """Every count that has a probability to speak of in 4 units, weighted by it."""
        counts = np.arange(200)
        limits = [rate_interval(int(count), n=4.0, conflevel=0.9) for count in counts]
        holds = np.array([found["ci_low"] <= rate <= found["ci_high"] for found in limits])
        assert stats.poisson.pmf(counts, 4.0 * rate)[holds].sum() >= 0.9

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ((-1,), "count must be a whole number of at least 0"),
            ((1.5,), "count must be"),
            ((math.inf,), "count must be"),
            ((3, 0.0), "n must be a finite number above 0"),
            ((3, math.inf), "n must be"),
            ((3, math.nan), "n must be"),
            ((3, 1.0, 0.0), "conflevel must"),
        ],
    )
    def test_refusals(self, arguments: tuple, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            rate_interval(*arguments)


class TestOneWayPower:
    def test_montgomery_minitab_power_for_a_largest_difference(self) -> None:
        """Sigma 25, alpha 0.01, a difference of 75 among four powers: 0.804838 at five wafers, 0.915384 at six."""
        means = least_favorable_means(75, 4)
        assert one_way_power(5, 25, means, alpha=0.01)["power"] == pytest.approx(0.804838, abs=5e-7)
        assert one_way_power(6, 25, means, alpha=0.01)["power"] == pytest.approx(0.915384, abs=5e-7)

    def test_montgomery_operating_characteristic_example(self) -> None:
        """Means 575, 600, 650 and 675: phi = sqrt(2.5 n), 2.74 at n = 3; power 0.96 at 4 and above 0.99 at 5."""
        means = [575, 600, 650, 675]
        assert round(one_way_power(3, 25, means, alpha=0.01)["phi"], 2) == 2.74
        assert round(one_way_power(4, 25, means, alpha=0.01)["power"], 2) == 0.96
        assert one_way_power(5, 25, means, alpha=0.01)["power"] > 0.99

    def test_montgomery_portland_cement(self) -> None:
        """Two mortars, a difference of 0.5 and sigma 0.25: 0.929 at 7 each, 0.9602 at 8, so 8 of each (16 in all)."""
        means = least_favorable_means(0.5, 2)
        assert round(one_way_power(7, 0.25, means)["power"], 3) == 0.929
        found = one_way_sample_size(0.95, 0.25, means)
        assert (found["n"], found["n_total"], round(found["power"], 4)) == (8, 16, 0.9602)
        assert found["power_below"] == pytest.approx(0.9291, abs=1e-4)

    def test_montgomery_portland_cement_for_a_smaller_difference(self) -> None:
        """A difference of 0.25 at power 0.9 needs 23 of each: 0.8997 at 22, 0.9125 at 23."""
        found = one_way_sample_size(0.90, 0.25, least_favorable_means(0.25, 2))
        assert (found["n"], round(found["power"], 4), round(found["power_below"], 4)) == (23, 0.9125, 0.8997)

    def test_the_text_chooses_six_wafers(self) -> None:
        assert one_way_sample_size(0.90, 25, least_favorable_means(75, 4), alpha=0.01)["n"] == 6

    def test_least_favorable_means_have_the_least_spread(self) -> None:
        """Two groups D apart and the rest midway: the sum of squared departures is D^2/2."""
        means = np.array(least_favorable_means(10.0, 5))
        assert means.tolist() == [-5.0, 0.0, 0.0, 0.0, 5.0]
        assert float(np.sum((means - means.mean()) ** 2)) == 50.0

    @pytest.mark.parametrize(
        ("call", "message"),
        [
            (lambda: one_way_power(1, 1.0, [0.0, 1.0]), "n must be at least 2"),
            (lambda: one_way_power(3, 0.0, [0.0, 1.0]), "sigma must be positive"),
            (lambda: one_way_power(3, 1.0, [0.0, 1.0], alpha=1.5), "alpha must be"),
            (lambda: one_way_power(3, 1.0, [0.0]), "Two or more means"),
            (lambda: least_favorable_means(1.0, 1), "n_groups must be at least 2"),
            (lambda: one_way_sample_size(1.0, 1.0, [0.0, 1.0]), "power must be between"),
            (lambda: one_way_sample_size(0.99, 1.0, [0.0, 0.01], max_n=5), "No number of runs up to 5"),
        ],
    )
    def test_refusals(self, call, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            call()


def test_the_examples_in_the_docstrings_print_what_they_show() -> None:
    result = doctest.testmod(classical, report=False)
    assert result.attempted > 0
    assert result.failed == 0
