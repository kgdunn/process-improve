"""Planning a confidence interval (#1558): the assurance of a half-width, and the ratio of the limits of a variance."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import stats

from process_improve.univariate import mean_interval_precision, variance_interval, variance_interval_precision
from process_improve.univariate.sample_size import SAMPLES, VARIANCE_SAMPLES

#: How closely a closed form agrees with scipy. The oldest scipy that is allowed gives the quantile of t on
#: one degree of freedom to 2 parts in 10^11; the newest gives it to 16 digits.
AGREE = 1e-10


def _within(fraction: float, probability: float, n: int) -> bool:
    """Say whether a fraction of ``n`` studies is within 3.5 standard errors of ``probability``."""
    return abs(fraction - probability) <= 3.5 * math.sqrt(probability * (1 - probability) / n)


def _scipy_half_widths(samples: str, first: np.ndarray, second: np.ndarray, conflevel: float) -> np.ndarray:
    """Return the half-widths of scipy's own t-intervals, one for each row of observations."""
    if samples == "one":
        interval = stats.ttest_1samp(first, 0.0, axis=1).confidence_interval(conflevel)
    elif samples == "two":
        interval = stats.ttest_ind(first, second, axis=1).confidence_interval(conflevel)
    else:
        interval = stats.ttest_rel(first, second, axis=1).confidence_interval(conflevel)
    return (interval.high - interval.low) / 2


def _half_width_at(samples: str, n: int, sigma: float, conflevel: float) -> float:
    """Return scipy's half-width for observations whose standard deviation is ``sigma`` exactly.

    For pairs, it is the differences in the pairs that have it.
    """
    values = np.arange(n, dtype=float)
    scaled = sigma * (values - values.mean()) / values.std(ddof=1)
    first, second = (scaled, np.zeros(n)) if samples == "paired" else (scaled, scaled[::-1] + 5.0)
    return float(_scipy_half_widths(samples, first[None, :], second[None, :], conflevel)[0])


def _chi_square_by_sums(x: float, df: int) -> float:
    """Return the probability that a chi-square variable is at most ``x``, from a finite sum.

    For an even number of degrees of freedom it is the probability that a Poisson count of mean
    ``x / 2`` is at least half of them; for an odd number, an error function less a sum of the same kind.
    """
    half = x / 2
    if df % 2 == 0:
        return 1 - math.fsum(math.exp(j * math.log(half) - half - math.lgamma(j + 1)) for j in range(df // 2))
    terms, term = [], 1.0
    for j in range((df - 1) // 2):  # 1, x / 3, x^2 / (3 * 5), ...
        terms.append(term)
        term *= x / (2 * j + 3)
    return math.erf(math.sqrt(half)) - math.sqrt(2 * x / math.pi) * math.exp(-half) * math.fsum(terms)


def _assurance_by_sums(samples: str, n: int, half_width: float, sigma: float, conflevel: float) -> float:
    """Return the assurance by a route that shares nothing with the function: scipy's interval, then a finite sum."""
    df = (2 if samples == "two" else 1) * (n - 1)
    return _chi_square_by_sums(df * (half_width / _half_width_at(samples, n, sigma, conflevel)) ** 2, df)


class TestHalfWidthOfAMean:
    def test_the_exercise_of_the_book(self) -> None:
        """Process Improvement using Data, the exercise on biochemical oxygen demand in the univariate chapter.

        A standard deviation of 4 mg/L, and a 95% interval of 2 mg/L centred on the average: the normal
        formula of the solution gives 62 samples. With the standard deviation estimated, 62 samples give
        an interval that narrow less than half of the time.
        """
        kwargs = {"half_width": 1.0, "sigma": 4.0, "samples": "one"}
        assert mean_interval_precision(n=62, **kwargs)["n_if_sigma_known"] == 62
        assert mean_interval_precision(n=62, **kwargs)["assurance"] == pytest.approx(0.4555, abs=5e-5)
        assert mean_interval_precision(assurance=0.5, **kwargs)["n"] == 64
        assert mean_interval_precision(assurance=0.9, **kwargs)["n"] == 77

    @pytest.mark.parametrize("conflevel", [0.5, 0.9, 0.95, 0.999])
    @pytest.mark.parametrize("half_width", [0.02, 1.0, 9.0, 400.0])
    def test_two_observations_have_a_closed_form(self, half_width: float, conflevel: float) -> None:
        """With one degree of freedom the critical value is a tangent, and the probability an error function."""
        found = mean_interval_precision(n=2, half_width=half_width, sigma=3.0, samples="one", conflevel=conflevel)
        critical = math.tan(math.pi * conflevel / 2)
        assert found["critical_t"] == pytest.approx(critical, rel=AGREE)
        assert found["assurance"] == pytest.approx(math.erf(half_width / (3.0 * critical)), abs=AGREE)

    @pytest.mark.parametrize("samples", SAMPLES)
    @pytest.mark.parametrize("n", [2, 3, 8, 21, 150])
    def test_the_assurance_by_scipys_interval_and_a_finite_sum(self, samples: str, n: int) -> None:
        for half_width, conflevel in itertools.product((0.6, 1.0, 1.7), (0.8, 0.95, 0.99)):
            width = half_width * 5.0 * math.sqrt((2 if samples == "two" else 1) / n) * 2
            found = mean_interval_precision(n=n, half_width=width, sigma=5.0, samples=samples, conflevel=conflevel)
            assert found["half_width_at_sigma"] == pytest.approx(_half_width_at(samples, n, 5.0, conflevel), rel=1e-12)
            assert found["assurance"] == pytest.approx(_assurance_by_sums(samples, n, width, 5.0, conflevel), abs=1e-11)

    def test_values_of_one_sample(self) -> None:
        """A standard deviation of 2,500 and a half-width of 1,500, to be reached in 96 studies of 100."""
        kwargs = {"sigma": 2500.0, "samples": "one"}
        found = mean_interval_precision(assurance=0.96, half_width=1500.0, **kwargs)
        assert (found["n"], found["n_total"], found["df"], found["n_if_sigma_known"]) == (20, 20, 19, 11)
        assert found["assurance"] == pytest.approx(0.9619, abs=5e-5)
        assert found["assurance"] == pytest.approx(_assurance_by_sums("one", 20, 1500.0, 2500.0, 0.95), abs=1e-12)
        assert _assurance_by_sums("one", 19, 1500.0, 2500.0, 0.95) < 0.96
        widths = [
            2 * mean_interval_precision(n=n, assurance=0.96, **kwargs)["half_width"] for n in (10, 20, 30, 40, 50)
        ]
        assert [round(width) for width in widths] == [5003, 2991, 2289, 1912, 1669]

    def test_values_of_two_samples(self) -> None:
        """An interval of the difference no wider than half a standard deviation in all, in 96 studies of 100."""
        found = mean_interval_precision(assurance=0.96, half_width=0.25)
        assert (found["n"], found["n_total"], found["df"]) == (143, 286, 284)
        assert _assurance_by_sums("two", 142, 0.25, 1.0, 0.95) < 0.96 <= _assurance_by_sums("two", 143, 0.25, 1.0, 0.95)
        assurances = [
            mean_interval_precision(n=n, half_width=0.25)["assurance"] for n in (125, 130, 135, 140, 145, 150)
        ]
        assert [round(a, 4) for a in assurances] == [0.5427, 0.7129, 0.8467, 0.9316, 0.9749, 0.9925]
        assert 2 * mean_interval_precision(n=125, assurance=0.96)["half_width"] == pytest.approx(0.5373, abs=5e-5)

    @pytest.mark.parametrize("samples", SAMPLES)
    def test_it_is_the_smallest_that_reaches_the_assurance(self, samples: str) -> None:
        """No smaller sample has the assurance: every one of them is tried."""
        for half_width, assurance, conflevel in itertools.product(
            (0.3, 0.75, 2.0), (0.5, 0.8, 0.99), (0.8, 0.95, 0.999)
        ):
            kwargs = {"half_width": half_width, "samples": samples, "conflevel": conflevel}
            found = mean_interval_precision(assurance=assurance, **kwargs)
            assert found["assurance"] >= assurance
            assert all(mean_interval_precision(n=n, **kwargs)["assurance"] < assurance for n in range(2, found["n"]))

    @pytest.mark.parametrize("samples", SAMPLES)
    def test_every_larger_sample_reaches_the_assurance_too(self, samples: str) -> None:
        kwargs = {"half_width": 0.9, "samples": samples}
        found = mean_interval_precision(assurance=0.5, **kwargs)
        later = [mean_interval_precision(n=n, **kwargs)["assurance"] for n in range(found["n"], found["n"] + 60)]
        assert later[0] >= 0.5
        assert (np.diff(later) >= 0).all()
        assert later[-1] > 0.999

    @pytest.mark.parametrize("samples", ["one", "two"])
    @pytest.mark.parametrize(("conflevel", "ceiling"), [(0.01, 0.4), (0.95, 0.05), (0.9999, 0.0002)])
    def test_the_assurance_falls_only_where_it_is_low(self, samples: str, conflevel: float, ceiling: float) -> None:
        """A narrow interval is likelier from two observations than from five, but only where it is unlikely.

        This is what lets a sample size be solved for from an assurance of one half.
        """
        from_which_it_falls = []
        # In units of the half-width of two observations whose standard deviation comes out as it is.
        unit = mean_interval_precision(n=2, assurance=0.5, samples=samples, conflevel=conflevel)["half_width_at_sigma"]
        for half_width in unit * np.geomspace(1e-4, 10.0, 24):
            assurances = np.array(
                [
                    mean_interval_precision(n=n, half_width=half_width, samples=samples, conflevel=conflevel)[
                        "assurance"
                    ]
                    for n in range(2, 31)
                ]
            )
            from_which_it_falls.extend(assurances[:-1][np.diff(assurances) < 0])
        assert 0.1 * ceiling < max(from_which_it_falls) < ceiling

    def test_a_sample_size_is_not_solved_for_below_an_assurance_of_one_half(self) -> None:
        with pytest.raises(ValueError, match=r"assurance must be at least 0\.5 to solve for n; got 0\.49"):
            mean_interval_precision(assurance=0.49, half_width=1.0)
        assert mean_interval_precision(n=5, assurance=0.49)["solved_for"] == "half_width"

    @pytest.mark.parametrize("samples", SAMPLES)
    def test_the_three_solutions_agree(self, samples: str) -> None:
        kwargs = {"sigma": 0.8, "samples": samples, "conflevel": 0.9}
        by_n = mean_interval_precision(assurance=0.85, half_width=0.4, **kwargs)
        by_assurance = mean_interval_precision(n=by_n["n"], half_width=0.4, **kwargs)
        by_half_width = mean_interval_precision(n=by_n["n"], assurance=by_n["assurance"], **kwargs)
        assert (by_n["solved_for"], by_assurance["solved_for"], by_half_width["solved_for"]) == (
            "n",
            "assurance",
            "half_width",
        )
        assert by_assurance["assurance"] == by_n["assurance"]
        assert by_half_width["half_width"] == pytest.approx(0.4, rel=1e-12)
        for key in ("n", "n_total", "df", "critical_t", "half_width_at_sigma", "n_if_sigma_known"):
            assert by_n[key] == by_assurance[key] == pytest.approx(by_half_width[key], rel=1e-12)

    def test_pairs_are_one_sample_of_differences_and_two_samples_have_twice_the_variance(self) -> None:
        one = mean_interval_precision(n=12, assurance=0.8, samples="one")
        paired = mean_interval_precision(n=12, assurance=0.8, samples="paired")
        assert {**paired, "samples": "one"} == one
        two = mean_interval_precision(n=12, half_width=1.0)
        assert (two["df"], two["n_total"]) == (22, 24)
        assert two["half_width_at_sigma"] == pytest.approx(stats.t.ppf(0.975, 22) * math.sqrt(2 / 12), rel=1e-12)

    def test_more_assurance_and_more_confidence_take_more_observations(self) -> None:
        sizes = [mean_interval_precision(assurance=a, half_width=0.5)["n"] for a in (0.5, 0.8, 0.95, 0.999)]
        assert sizes == sorted(set(sizes))
        sizes = [mean_interval_precision(assurance=0.8, half_width=0.5, conflevel=c)["n"] for c in (0.8, 0.95, 0.999)]
        assert sizes == sorted(set(sizes))
        assert mean_interval_precision(assurance=0.8, half_width=0.5)["n_if_sigma_known"] < sizes[1]

    def test_the_curve_is_the_half_width_at_the_assurance_reached(self) -> None:
        found = mean_interval_precision(assurance=0.9, half_width=0.6, samples="one")
        curve = found["curve"]
        sizes = [point["n"] for point in curve]
        assert sizes == sorted(set(sizes))
        assert sizes[0] == 2
        assert sizes[-1] >= 2 * found["n"]
        assert (np.diff([point["half_width"] for point in curve]) < 0).all()
        at_n = next(point for point in curve if point["n"] == found["n"])
        assert at_n["half_width"] == pytest.approx(0.6, rel=1e-12)
        for point in curve[::7]:
            again = mean_interval_precision(n=point["n"], assurance=found["assurance"], samples="one")
            assert point["half_width"] == pytest.approx(again["half_width"], rel=1e-12)

    def test_a_large_sample_is_found_and_the_search_stops_at_the_most_observations(self) -> None:
        found = mean_interval_precision(assurance=0.9, half_width=0.001, samples="one")
        assert 3_841_459 < found["n_if_sigma_known"] + 2 < found["n"] < 3_850_000
        assert mean_interval_precision(n=found["n"] - 1, half_width=0.001, samples="one")["assurance"] < 0.9
        with pytest.raises(ValueError, match=r"No sample size up to 10,000,000 reaches an assurance of 0\.9"):
            mean_interval_precision(assurance=0.9, half_width=0.0005, samples="one")

    def test_numpy_numbers_are_taken(self) -> None:
        found = mean_interval_precision(n=np.int64(9), half_width=np.float64(1.0), samples="one")
        assert found == mean_interval_precision(n=9, half_width=1.0, samples="one")
        assert type(found["n"]) is int


@pytest.mark.parametrize("samples", SAMPLES)
def test_the_fraction_of_intervals_within_the_half_width_is_the_assurance(samples: str) -> None:
    """Scipy's own interval, of simulated studies of the size found: nine in ten are within the half-width.

    A study two thirds of the size is checked as well, at the assurance worked for it.
    """
    n_studies, sigma = 40_000, 3.0
    rng = np.random.default_rng([15586, SAMPLES.index(samples)])
    kwargs = {"half_width": 2.0, "sigma": sigma, "samples": samples, "conflevel": 0.9}
    found = mean_interval_precision(assurance=0.9, **kwargs)
    smaller = mean_interval_precision(n=2 * found["n"] // 3, **kwargs)
    assert 0.05 < smaller["assurance"] < 0.6
    for planned in (found, smaller):
        shape = (n_studies, planned["n"])
        first = rng.normal(20.0, sigma, shape)
        # Pairs share a part that is larger than their difference, whose standard deviation is ``sigma``.
        second = first + rng.normal(1.0, sigma, shape) if samples == "paired" else rng.normal(17.0, sigma, shape)
        half_widths = _scipy_half_widths(samples, first, second, 0.9)
        assert _within(float(np.mean(half_widths <= 2.0)), planned["assurance"], n_studies)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "Leave exactly one of n, assurance and half_width as None"),
        ({"n": 5}, "Leave exactly one of n, assurance and half_width as None"),
        ({"n": 5, "assurance": 0.9, "half_width": 1.0}, "Leave exactly one of n, assurance and half_width as None"),
        ({"n": 1, "half_width": 1.0}, "n must be a whole number of at least 2"),
        ({"n": 5.0, "half_width": 1.0}, "n must be a whole number of at least 2"),
        ({"n": 5, "assurance": 1.0}, "assurance"),
        ({"n": 5, "assurance": 0.0}, "assurance"),
        ({"n": 5, "half_width": 0.0}, "half_width must be positive"),
        ({"n": 5, "half_width": math.inf}, "half_width must be positive"),
        ({"n": 5, "half_width": math.nan}, "half_width must be positive"),
        ({"n": 5, "half_width": 1.0, "sigma": -1.0}, "sigma must be positive"),
        ({"n": 5, "half_width": 1.0, "samples": "three"}, "samples must be one of"),
        ({"n": 5, "half_width": 1.0, "conflevel": 1.0}, "conflevel"),
        ({"n": 5, "half_width": 1.0, "conflevel": 95}, "conflevel"),
    ],
)
def test_half_width_refusals(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        mean_interval_precision(**kwargs)


class TestLimitsOfAVariance:
    @pytest.mark.parametrize("conflevel", [0.8, 0.95, 0.999])
    @pytest.mark.parametrize("n", [2, 5, 20, 150, 4000])
    def test_one_sample_has_the_limits_of_the_interval_of_a_variance(self, n: int, conflevel: float) -> None:
        found = variance_interval_precision(n=n, samples="one", conflevel=conflevel)
        interval = variance_interval(3.7, n - 1, conflevel)
        assert found["lower_factor"] == pytest.approx(interval["ci_low"] / 3.7, rel=1e-12)
        assert found["upper_factor"] == pytest.approx(interval["ci_high"] / 3.7, rel=1e-12)
        assert found["limit_ratio"] == pytest.approx(interval["ci_high"] / interval["ci_low"], rel=1e-12)
        assert found["std_dev_limit_ratio"] == pytest.approx(
            interval["std_dev_ci_high"] / interval["std_dev_ci_low"], rel=1e-12
        )
        assert (found["n_total"], found["df"]) == (n, n - 1)

    def test_two_observations_have_a_closed_form(self) -> None:
        """One degree of freedom: a chi-square point is the square of a normal one. Two and two: F is a ratio."""
        one = variance_interval_precision(n=2, samples="one", conflevel=0.9)
        assert one["lower_factor"] == pytest.approx(1 / stats.norm.ppf(0.975) ** 2, rel=1e-12)
        assert one["upper_factor"] == pytest.approx(1 / stats.norm.ppf(0.525) ** 2, rel=1e-12)
        # With 2 and 2 degrees of freedom, F is below f with probability f / (1 + f).
        two = variance_interval_precision(n=3, conflevel=0.9)
        assert (two["lower_factor"], two["upper_factor"]) == pytest.approx((0.05 / 0.95, 0.95 / 0.05), rel=1e-12)
        assert two["limit_ratio"] == pytest.approx(361.0, rel=1e-12)
        assert (two["n_total"], two["df"]) == (6, 2)

    @pytest.mark.parametrize("samples", VARIANCE_SAMPLES)
    def test_it_is_the_smallest_that_brings_the_limits_within_the_ratio(self, samples: str) -> None:
        for limit_ratio, conflevel in itertools.product((1.5, 2.25, 9.0, 3000.0), (0.5, 0.95, 0.999)):
            kwargs = {"samples": samples, "conflevel": conflevel}
            found = variance_interval_precision(limit_ratio=limit_ratio, **kwargs)
            assert found["solved_for"] == "n"
            assert found["limit_ratio"] <= limit_ratio
            ratios = [variance_interval_precision(n=n, **kwargs)["limit_ratio"] for n in range(2, found["n"] + 1)]
            assert ratios[-1] == found["limit_ratio"]
            assert all(ratio > limit_ratio for ratio in ratios[:-1])
            assert (np.diff(ratios) < 0).all()

    def test_values(self) -> None:
        """Limits of a standard deviation within a factor of 1.5 of each other take 49 observations."""
        found = variance_interval_precision(limit_ratio=2.25, samples="one")
        assert (found["n"], found["df"]) == (49, 48)
        assert found["std_dev_limit_ratio"] == pytest.approx(1.4981, abs=5e-5)
        assert variance_interval_precision(n=48, samples="one")["limit_ratio"] > 2.25
        twenty = variance_interval_precision(n=20, samples="one")
        assert (twenty["lower_factor"], twenty["upper_factor"]) == pytest.approx((0.5783, 2.1333), abs=5e-5)

    def test_two_samples_take_more_than_one(self) -> None:
        assert (
            variance_interval_precision(limit_ratio=4.0)["n"]
            > variance_interval_precision(limit_ratio=4.0, samples="one")["n"]
        )

    @pytest.mark.parametrize("samples", VARIANCE_SAMPLES)
    def test_the_curve_is_the_ratio_at_each_sample_size(self, samples: str) -> None:
        found = variance_interval_precision(limit_ratio=3.0, samples=samples)
        curve = found["curve"]
        assert curve[0]["n"] == 2
        assert curve[-1]["n"] >= 2 * found["n"]
        assert (np.diff([point["limit_ratio"] for point in curve]) < 0).all()
        for point in curve[::9]:
            assert point["limit_ratio"] == pytest.approx(
                variance_interval_precision(n=point["n"], samples=samples)["limit_ratio"], rel=1e-12
            )
        assert next(point for point in curve if point["n"] == found["n"])["limit_ratio"] == found["limit_ratio"]

    def test_a_large_sample_is_found_and_the_search_stops_at_the_most_observations(self) -> None:
        found = variance_interval_precision(limit_ratio=1.01, samples="one")
        assert 300_000 < found["n"] < 320_000
        assert variance_interval_precision(n=found["n"] - 1, samples="one")["limit_ratio"] > 1.01
        with pytest.raises(ValueError, match=r"No sample size up to 10,000,000 reaches a ratio of limits of 1\.001"):
            variance_interval_precision(limit_ratio=1.001, samples="one")


@pytest.mark.parametrize("samples", VARIANCE_SAMPLES)
def test_the_limits_of_a_variance_miss_as_often_as_the_confidence_allows(samples: str) -> None:
    """The estimate times the two factors: the truth is below the limits, and above them, in 5% of studies each."""
    n_studies, n = 40_000, 9
    rng = np.random.default_rng([15587, VARIANCE_SAMPLES.index(samples)])
    found = variance_interval_precision(n=n, samples=samples, conflevel=0.9)
    estimate = rng.normal(0.0, 2.0, (n_studies, n)).var(axis=1, ddof=1)
    truth = 4.0
    if samples == "two":
        estimate = estimate / rng.normal(0.0, 5.0, (n_studies, n)).var(axis=1, ddof=1)
        truth = 4.0 / 25.0
    assert _within(float(np.mean(truth < estimate * found["lower_factor"])), 0.05, n_studies)
    assert _within(float(np.mean(truth > estimate * found["upper_factor"])), 0.05, n_studies)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "Leave exactly one of n and limit_ratio as None"),
        ({"n": 5, "limit_ratio": 2.0}, "Leave exactly one of n and limit_ratio as None"),
        ({"n": 1}, "n must be a whole number of at least 2"),
        ({"n": 2.5}, "n must be a whole number of at least 2"),
        ({"limit_ratio": 1.0}, "limit_ratio must be above 1"),
        ({"limit_ratio": math.inf}, "limit_ratio must be above 1"),
        ({"limit_ratio": math.nan}, "limit_ratio must be above 1"),
        ({"n": 5, "samples": "paired"}, "samples must be one of"),
        ({"n": 5, "conflevel": 0.0}, "conflevel"),
    ],
)
def test_limit_ratio_refusals(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        variance_interval_precision(**kwargs)
