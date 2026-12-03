"""Planning the exact interval of a proportion and of a rate (#1558): the assurance of a half-width."""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest
from scipy import stats

from process_improve.univariate import (
    proportion_interval,
    proportion_interval_precision,
    rate_interval,
    rate_interval_precision,
)
from process_improve.univariate.sample_size import (
    _TIE,
    MOST_OBSERVATIONS,
    _CountInterval,
    _ProportionInterval,
    _RateInterval,
)

#: How closely an assurance agrees with the sum of the probabilities of thousands of counts.
AGREE = 1e-10
#: The probability beyond each limit, from an interval of no confidence to one that is all but certain.
TAILS = (0.499, 0.45, 0.4, 0.25, 0.1, 0.05, 0.025, 0.005, 5e-4, 1e-6, 1e-10, 1e-15)


def _within(fraction: float, probability: float, n: int) -> bool:
    """Say whether a fraction of ``n`` studies is within 3.5 standard errors of ``probability``."""
    return abs(fraction - probability) <= 3.5 * math.sqrt(probability * (1 - probability) / n) + 1e-12


@functools.cache
def _proportion_limits(n: int, tail: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the limits of the exact interval of each count from 0 to ``n``, from scipy's beta distribution."""
    counts = np.arange(n + 1)
    lower = np.where(counts > 0, stats.beta.ppf(tail, np.maximum(counts, 1), n - counts + 1), 0.0)
    return lower, np.where(counts < n, stats.beta.isf(tail, counts + 1, np.maximum(n - counts, 1)), 1.0)


def _rate_limits(counts: np.ndarray, n: float, tail: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the limits of the exact interval of the rate, for each total of ``n`` units, from chi-square."""
    lower = np.where(counts > 0, stats.chi2.ppf(tail, 2 * np.maximum(counts, 1)) / 2, 0.0)
    return lower / n, stats.chi2.isf(tail, 2 * counts + 2) / 2 / n


def _proportion_assurance(n: int, proportion: float, half_width: float, conflevel: float = 0.95) -> float:
    """Return the probability of the counts of ``n`` units whose interval is within ``half_width``, every count."""
    lower, upper = _proportion_limits(n, (1 - conflevel) / 2)
    return float(stats.binom.pmf(np.arange(n + 1), n, proportion)[upper - lower <= 2 * half_width * (1 + _TIE)].sum())


def _rate_assurance(n: int, rate: float, half_width: float, conflevel: float = 0.95) -> float:
    """Return the probability of the totals of ``n`` units whose interval is within ``half_width``."""
    counts = np.arange(math.ceil(n * rate + 12 * math.sqrt(n * rate) + 40))
    lower, upper = _rate_limits(counts, n, (1 - conflevel) / 2)
    return float(stats.poisson.pmf(counts, n * rate)[upper - lower <= 2 * half_width * (1 + _TIE)].sum())


def _last_short(reached: np.ndarray, assurance: float) -> int:
    """Return the last of the sizes 1, 2, ... whose assurance, in ``reached``, is below ``assurance``; 0 if none."""
    short = np.flatnonzero(reached < assurance)
    return int(short[-1]) + 1 if short.size else 0


class TestProportion:
    @pytest.mark.parametrize("n", [1, 2, 7, 30, 61])
    @pytest.mark.parametrize("tail", [0.4, 0.025, 1e-6])
    def test_a_limit_is_where_the_tail_of_the_count_is_the_one_left_out(self, n: int, tail: float) -> None:
        counts = np.arange(n + 1.0)
        lower, upper = _proportion_limits(n, tail)
        assert np.allclose(stats.binom.sf(counts[1:] - 1, n, lower[1:]), tail, rtol=1e-9)
        assert np.allclose(stats.binom.cdf(counts[:-1], n, upper[:-1]), tail, rtol=1e-9)
        widths = _ProportionInterval(0.3, 1 - 2 * tail).widths(counts, float(n))
        assert np.allclose(widths, upper - lower, rtol=1e-10)

    def test_the_interval_is_scipys_exact_one(self) -> None:
        widths = _ProportionInterval(0.3, 0.9).widths(np.arange(24.0), 23.0)
        for count, width in enumerate(widths):
            interval = stats.binomtest(count, 23).proportion_ci(0.9, method="exact")
            assert width == pytest.approx(interval.high - interval.low, rel=1e-10)

    @pytest.mark.parametrize("tail", TAILS)
    def test_the_interval_widens_as_the_count_moves_to_half_of_the_units(self, tail: float) -> None:
        # The counts that are within a half-width are taken to be those up to a largest one: this grid holds that.
        interval = _ProportionInterval(0.5, 1 - 2 * tail)
        for n in range(1, 401):
            widths = interval.widths(np.arange(n + 1.0), float(n))
            assert np.all(np.diff(widths[: n // 2 + 1]) >= 0), (tail, n)
            assert np.allclose(widths, widths[::-1], rtol=1e-9, atol=1e-13)

    @pytest.mark.parametrize("conflevel", [0.002, 0.5, 0.95, 0.999999])
    def test_the_assurance_is_the_probability_of_the_counts_that_are_within(self, conflevel: float) -> None:
        rng = np.random.default_rng([15586, int(1000 * conflevel)])
        sizes = np.concatenate([np.arange(1, 25), rng.integers(25, 500, 12)])
        for n in sizes:
            proportion, half_width = rng.uniform(0.01, 0.99), rng.uniform(0.01, 0.45)
            found = proportion_interval_precision(
                n=int(n), half_width=half_width, proportion=proportion, conflevel=conflevel
            )
            assert found["assurance"] == pytest.approx(
                _proportion_assurance(int(n), proportion, half_width, conflevel), abs=AGREE
            )
            assert found["solved_for"] == "assurance"

    def test_one_unit(self) -> None:
        # Either count of one unit has an interval from 0 to 0.975, or from 0.025 to 1.
        assert proportion_interval_precision(n=1, half_width=0.49, proportion=0.3)["assurance"] == 1.0
        assert proportion_interval_precision(n=1, half_width=0.48, proportion=0.3)["assurance"] == 0.0
        assert proportion_interval_precision(n=1, assurance=0.5, proportion=0.3)["half_width"] == pytest.approx(0.4875)
        assert proportion_interval_precision(assurance=0.9, half_width=0.49, proportion=0.3)["n"] == 1

    @pytest.mark.parametrize(
        ("proportion", "half_width", "assurance", "conflevel"),
        [
            (0.10, 0.05, 0.90, 0.95),
            (0.50, 0.10, 0.50, 0.95),
            (0.02, 0.02, 0.80, 0.95),
            (0.30, 0.08, 0.20, 0.99),
            (0.93, 0.05, 0.95, 0.80),
            (0.45, 0.07, 0.999, 0.90),
        ],
    )
    def test_from_the_sample_size_found_every_one_has_the_assurance(
        self, proportion: float, half_width: float, assurance: float, conflevel: float
    ) -> None:
        found = proportion_interval_precision(
            assurance=assurance, half_width=half_width, proportion=proportion, conflevel=conflevel
        )
        n = found["n"]
        reached = np.array(
            [_proportion_assurance(size, proportion, half_width, conflevel) for size in range(1, 3 * n + 51)]
        )
        assert _last_short(reached, assurance) == n - 1
        assert found["assurance"] == pytest.approx(reached[n - 1], abs=AGREE)
        assert found["assurance"] >= assurance
        assert found["solved_for"] == "n"

    @pytest.mark.parametrize(
        ("proportion", "half_width", "at_half", "at_nine_in_ten"),
        [(0.10, 0.05, 159, 193), (0.10, 0.02, 912, 1007), (0.50, 0.05, 402, 402), (0.02, 0.01, 856, 1078)],
    )
    def test_values(self, proportion: float, half_width: float, at_half: int, at_nine_in_ten: int) -> None:
        for assurance, n in ((0.5, at_half), (0.9, at_nine_in_ten)):
            found = proportion_interval_precision(assurance=assurance, half_width=half_width, proportion=proportion)
            assert found["n"] == n
            assert _proportion_assurance(n, proportion, half_width) >= assurance
            assert _proportion_assurance(n - 1, proportion, half_width) < assurance

    def test_a_sample_size_that_has_the_assurance_can_be_followed_by_one_that_lacks_it(self) -> None:
        # 0.10 within 0.05, nine times in ten: 189 units have the assurance, and 192 do not.
        assert _proportion_assurance(189, 0.10, 0.05) >= 0.9
        assert _proportion_assurance(192, 0.10, 0.05) < 0.9
        assert proportion_interval_precision(assurance=0.9, half_width=0.05, proportion=0.10)["n"] == 193

    @pytest.mark.parametrize("conflevel", [0.5, 0.9, 0.95, 0.99])
    @pytest.mark.parametrize(("proportion", "half_width"), [(0.1, 0.02), (0.3, 0.03), (0.02, 0.005), (0.5, 0.04)])
    def test_the_sample_of_the_normal_formula_is_wider_more_often_than_not(
        self, conflevel: float, proportion: float, half_width: float
    ) -> None:
        normal = stats.norm.isf((1 - conflevel) / 2) ** 2 * proportion * (1 - proportion) / half_width**2
        found = proportion_interval_precision(
            assurance=0.5, half_width=half_width, proportion=proportion, conflevel=conflevel
        )
        assert found["n_normal_approximation"] == math.ceil(normal)
        at_formula = proportion_interval_precision(
            n=math.ceil(normal), half_width=half_width, proportion=proportion, conflevel=conflevel
        )
        assert at_formula["assurance"] < 0.5
        assert found["n"] > math.ceil(normal)

    def test_a_proportion_plans_as_the_one_it_leaves(self) -> None:
        low = proportion_interval_precision(assurance=0.9, half_width=0.04, proportion=0.2)
        high = proportion_interval_precision(assurance=0.9, half_width=0.04, proportion=0.8)
        assert (low["proportion"], high["proportion"]) == (0.2, 0.8)
        assert (low["n"], low["n_normal_approximation"]) == (high["n"], high["n_normal_approximation"])
        assert low["assurance"] == pytest.approx(high["assurance"], abs=1e-12)
        assert [point["n"] for point in low["curve"]] == [point["n"] for point in high["curve"]]
        widths = [[point["half_width"] for point in found["curve"]] for found in (low, high)]
        assert widths[0] == pytest.approx(widths[1], rel=1e-9)

    def test_at_a_half_the_assurance_rises_to_one_within_a_few_units(self) -> None:
        sizes = [
            proportion_interval_precision(assurance=assurance, half_width=0.03, proportion=0.5)["n"]
            for assurance in (0.05, 0.5, 0.999)
        ]
        assert sizes == sorted(sizes)
        assert sizes[-1] - sizes[0] <= 5
        found = proportion_interval_precision(n=sizes[-1], half_width=0.03, proportion=0.5)
        assert found["assurance"] == 1.0
        # The half-width that every count is within: that of half of the units, which 0.03 is just above.
        at_n = next(point for point in found["curve"] if point["n"] == sizes[-1])
        middle = _proportion_limits(sizes[-1], 0.025)
        assert at_n["half_width"] == pytest.approx(float(np.max(middle[1] - middle[0])) / 2, rel=1e-10)
        assert 0.0299 < at_n["half_width"] <= 0.03

    def test_a_large_sample_is_found_and_the_search_stops_at_the_most_observations(self) -> None:
        found = proportion_interval_precision(assurance=0.9, half_width=0.004, proportion=0.03)
        assert found["n"] == 7810
        assert found["n"] > found["n_normal_approximation"] == 6987
        with pytest.raises(ValueError, match=r"No sample size up to 10,000,000 was found .* a bound on the size"):
            proportion_interval_precision(assurance=0.9, half_width=1e-4, proportion=0.5)


class TestRate:
    @pytest.mark.parametrize("tail", [0.4, 0.025, 1e-6])
    def test_a_limit_is_where_the_tail_of_the_total_is_the_one_left_out(self, tail: float) -> None:
        counts = np.arange(300.0)
        lower, upper = _rate_limits(counts, 7.0, tail)
        assert np.allclose(stats.poisson.sf(counts[1:] - 1, 7 * lower[1:]), tail, rtol=1e-9)
        assert np.allclose(stats.poisson.cdf(counts, 7 * upper), tail, rtol=1e-9)
        assert np.allclose(_RateInterval(2.0, 1 - 2 * tail).widths(counts, 7.0), upper - lower, rtol=1e-10)

    @pytest.mark.parametrize("tail", TAILS)
    def test_the_interval_widens_with_the_total(self, tail: float) -> None:
        widths = _RateInterval(1.0, 1 - 2 * tail).widths(np.arange(15_000.0), 1.0)
        assert np.all(np.diff(widths) > 0)

    @pytest.mark.parametrize("conflevel", [0.002, 0.5, 0.95, 0.999999])
    def test_the_assurance_is_the_probability_of_the_totals_that_are_within(self, conflevel: float) -> None:
        rng = np.random.default_rng([15587, int(1000 * conflevel)])
        for n in np.concatenate([np.arange(1, 13), rng.integers(13, 400, 12)]):
            rate = float(np.exp(rng.uniform(np.log(0.01), np.log(20))))
            half_width = rate * rng.uniform(0.05, 2.0)
            found = rate_interval_precision(n=int(n), half_width=half_width, rate=rate, conflevel=conflevel)
            assert found["assurance"] == pytest.approx(_rate_assurance(int(n), rate, half_width, conflevel), abs=AGREE)

    @pytest.mark.parametrize(
        ("rate", "half_width", "assurance", "conflevel"),
        [
            (2.0, 0.25, 0.90, 0.95),
            (0.5, 0.10, 0.50, 0.95),
            (10.0, 1.0, 0.90, 0.95),
            (0.05, 0.04, 0.20, 0.99),
            (3.0, 2.5, 0.95, 0.80),
            (40.0, 30.0, 0.999, 0.90),
        ],
    )
    def test_from_the_sample_size_found_every_one_has_the_assurance(
        self, rate: float, half_width: float, assurance: float, conflevel: float
    ) -> None:
        found = rate_interval_precision(assurance=assurance, half_width=half_width, rate=rate, conflevel=conflevel)
        n = found["n"]
        reached = np.array([_rate_assurance(size, rate, half_width, conflevel) for size in range(1, 3 * n + 51)])
        assert _last_short(reached, assurance) == n - 1
        assert found["assurance"] == pytest.approx(reached[n - 1], abs=AGREE)
        assert found["assurance"] >= assurance

    @pytest.mark.parametrize(
        ("rate", "half_width", "at_half", "at_nine_in_ten"),
        [(2.0, 0.25, 128, 137), (0.5, 0.1, 203, 227), (10.0, 1.0, 40, 42), (0.05, 0.01, 2023, 2262)],
    )
    def test_values(self, rate: float, half_width: float, at_half: int, at_nine_in_ten: int) -> None:
        for assurance, n in ((0.5, at_half), (0.9, at_nine_in_ten)):
            assert rate_interval_precision(assurance=assurance, half_width=half_width, rate=rate)["n"] == n
            assert _rate_assurance(n, rate, half_width) >= assurance
            assert _rate_assurance(n - 1, rate, half_width) < assurance

    def test_the_sample_of_the_normal_formula_is_wider_more_often_than_not(self) -> None:
        found = rate_interval_precision(assurance=0.9, half_width=0.25, rate=2)
        assert found["n_normal_approximation"] == 123 == math.ceil(stats.norm.isf(0.025) ** 2 * 2 / 0.25**2)
        assert rate_interval_precision(n=123, half_width=0.25, rate=2)["assurance"] == pytest.approx(0.2965, abs=5e-5)

    def test_the_plan_depends_on_the_units_only_through_the_events_expected(self) -> None:
        metres = rate_interval_precision(assurance=0.9, half_width=0.25, rate=2)
        millimetres = rate_interval_precision(assurance=0.9, half_width=0.25e-3, rate=2e-3)
        assert 1000 * (metres["n"] - 1) < millimetres["n"] <= 1000 * metres["n"]
        same = rate_interval_precision(n=1000 * metres["n"], half_width=0.25e-3, rate=2e-3)
        assert same["assurance"] == pytest.approx(metres["assurance"], abs=AGREE)

    def test_many_units_of_few_events_are_found_and_the_search_has_its_limits(self) -> None:
        found = rate_interval_precision(assurance=0.9, half_width=1e-5, rate=1e-4)
        assert found["n"] == 4_186_056
        assert _rate_assurance(found["n"], 1e-4, 1e-5) >= 0.9 > _rate_assurance(found["n"] - 1, 1e-4, 1e-5)
        with pytest.raises(ValueError, match=r"No sample size up to 10,000,000 was found to keep an assurance of 0\.9"):
            rate_interval_precision(assurance=0.9, half_width=1e-7, rate=1e-6)
        with pytest.raises(ValueError, match=r"the search works with 2,000,000 events at most.* is 7,390,968"):
            rate_interval_precision(assurance=0.9, half_width=0.003, rate=3.0)


PLANNERS = [
    (proportion_interval_precision, {"proportion": 0.15}, 0.06),
    (proportion_interval_precision, {"proportion": 0.3, "conflevel": 0.8}, 0.07),
    (rate_interval_precision, {"rate": 3.0}, 0.9),
    (rate_interval_precision, {"rate": 0.2, "conflevel": 0.99}, 0.15),
]


@pytest.mark.parametrize(("planner", "at", "half_width"), PLANNERS)
def test_the_three_solutions_agree(planner, at: dict, half_width: float) -> None:
    found = planner(assurance=0.85, half_width=half_width, **at)
    again = planner(n=found["n"], half_width=half_width, **at)
    assert again["assurance"] == found["assurance"]
    narrowest = planner(n=found["n"], assurance=found["assurance"], **at)
    assert narrowest["half_width"] <= half_width
    assert narrowest["solved_for"] == "half_width"
    assert narrowest["assurance"] == found["assurance"]


@pytest.mark.parametrize(("planner", "at", "half_width"), PLANNERS)
def test_a_solved_half_width_is_the_smallest_that_has_the_assurance(planner, at: dict, half_width: float) -> None:
    for n in (1, 9, 60):
        for assurance in (0.03, 0.5, 0.9999):
            found = planner(n=n, assurance=assurance, **at)
            assert found["assurance"] >= assurance - 1e-12
            narrower = planner(n=n, half_width=found["half_width"] * (1 - 1e-6), **at)
            assert narrower["assurance"] < assurance


@pytest.mark.parametrize(("planner", "at", "half_width"), PLANNERS)
def test_the_curve_is_the_half_width_at_the_assurance_reached(planner, at: dict, half_width: float) -> None:
    found = planner(assurance=0.9, half_width=half_width, **at)
    sizes = [point["n"] for point in found["curve"]]
    assert sizes == sorted(set(sizes))
    assert sizes[0] == 1
    assert found["n"] in sizes
    for point in found["curve"][::7]:
        alone = planner(n=point["n"], assurance=found["assurance"], **at)
        assert point["half_width"] == alone["half_width"]
    at_n = next(point for point in found["curve"] if point["n"] == found["n"])
    assert at_n["half_width"] <= half_width
    assert found["curve"][0]["half_width"] > found["curve"][-1]["half_width"]


@pytest.mark.parametrize(("planner", "at", "half_width"), PLANNERS)
def test_more_assurance_and_more_confidence_take_more_units(planner, at: dict, half_width: float) -> None:
    sizes = [planner(assurance=assurance, half_width=half_width, **at)["n"] for assurance in (0.1, 0.5, 0.9, 0.99)]
    assert sizes == sorted(sizes)
    confident = {**at, "conflevel": 0.999}
    assert planner(assurance=0.9, half_width=half_width, **confident)["n"] > sizes[2]
    assert planner(assurance=0.9, half_width=half_width / 2, **at)["n"] > 3 * sizes[2]


@pytest.mark.parametrize(
    ("interval", "half_width", "assurance"),
    [
        (_ProportionInterval(0.1, 0.95), 0.05, 0.9),
        (_ProportionInterval(0.5, 0.95), 0.05, 0.9),
        (_ProportionInterval(0.4, 0.5), 0.2, 0.3),
        (_ProportionInterval(0.002, 0.999), 0.004, 0.99),
        (_RateInterval(2.0, 0.95), 0.25, 0.9),
        (_RateInterval(0.03, 0.8), 0.05, 0.2),
        (_RateInterval(50.0, 0.999), 3.0, 0.99),
    ],
)
def test_the_bound_is_past_the_sample_size_and_has_the_assurance(
    interval: _CountInterval, half_width: float, assurance: float
) -> None:
    bound, n = interval.kept_by(half_width, assurance), interval.smallest_n(half_width, assurance)
    assert n <= bound <= 12 * n + 60
    brute = _proportion_assurance if isinstance(interval, _ProportionInterval) else _rate_assurance
    for size in (bound, bound + 1, 2 * bound, 5 * bound + 3):
        assert brute(size, interval.value, half_width, interval.conflevel) >= assurance


@pytest.mark.parametrize("tail", [0.3, 0.025, 1e-5])
@pytest.mark.parametrize("n", [5, 40, 300, 2000])
def test_the_step_of_the_bound_a_count_low_enough_has_limits_within_the_half_width(tail: float, n: int) -> None:
    # With v the variance of a unit, at tau where v(tau) = n h^2 / (2 log(1 / tail)), a count up to (tau - h) n
    # has each limit of its interval within h of its fraction of the units.
    for half_width in (0.02, 0.05, 0.15):
        variance = n * half_width**2 / (-2 * math.log(tail))
        lower, upper = _proportion_limits(n, tail)
        fraction = np.arange(n + 1) / n
        tau = (1 - math.sqrt(1 - 4 * variance)) / 2 if variance < 0.25 else math.inf
        low = fraction <= tau - half_width
        assert np.all(upper[low] <= fraction[low] + half_width)
        assert np.all(lower[low] >= fraction[low] - half_width)
        counts = np.arange(4.0 * n)  # a rate, in n units: tau is the variance
        lower, upper = _rate_limits(counts, n, tail)
        low = counts / n <= variance - half_width
        assert np.all(upper[low] <= counts[low] / n + half_width)
        assert np.all(lower[low] >= counts[low] / n - half_width)


@pytest.mark.parametrize("proportion", [0.08, 0.5, 0.97])
def test_the_fraction_of_intervals_of_a_proportion_within_the_half_width_is_the_assurance(proportion: float) -> None:
    rng = np.random.default_rng([15588, int(100 * proportion)])
    found = proportion_interval_precision(assurance=0.8, half_width=0.06, proportion=proportion, conflevel=0.9)
    for n in (found["n"], found["n"] // 2, 2 * found["n"]):
        lower, upper = _proportion_limits(n, 0.05)
        counts = rng.binomial(n, proportion, 200_000)
        expected = proportion_interval_precision(n=n, half_width=0.06, proportion=proportion, conflevel=0.9)
        assert _within(float(np.mean((upper - lower)[counts] <= 0.12)), expected["assurance"], 200_000)


@pytest.mark.parametrize("rate", [0.04, 1.5, 30.0])
def test_the_fraction_of_intervals_of_a_rate_within_the_half_width_is_the_assurance(rate: float) -> None:
    rng = np.random.default_rng([15589, int(100 * rate)])
    half_width = 0.2 * rate
    found = rate_interval_precision(assurance=0.8, half_width=half_width, rate=rate, conflevel=0.9)
    for n in (found["n"], max(1, found["n"] // 2), 2 * found["n"]):
        counts = rng.poisson(n * rate, 200_000)
        lower, upper = _rate_limits(np.arange(counts.max() + 1), n, 0.05)
        expected = rate_interval_precision(n=n, half_width=half_width, rate=rate, conflevel=0.9)
        assert _within(float(np.mean((upper - lower)[counts] <= 2 * half_width)), expected["assurance"], 200_000)


def test_the_limits_miss_as_often_as_the_confidence_allows_at_most() -> None:
    # The interval that is planned is the exact one: it leaves the true value out no more often than it may.
    rng = np.random.default_rng(15590)
    lower, upper = _proportion_limits(193, 0.025)
    counts = rng.binomial(193, 0.1, 200_000)
    assert np.mean((lower[counts] > 0.1) | (upper[counts] < 0.1)) <= 0.05
    counts = rng.poisson(137 * 2.0, 200_000)
    lower, upper = _rate_limits(counts, 137, 0.025)
    assert np.mean((lower > 2.0) | (upper < 2.0)) <= 0.05


@pytest.mark.parametrize("conflevel", [0.5, 0.95, 0.999])
def test_the_interval_planned_is_the_one_computed_once_the_data_are_in(conflevel: float) -> None:
    """The widths the planners work with are those of ``proportion_interval`` and ``rate_interval``."""
    counts = np.arange(41.0)
    of_a_proportion = [proportion_interval(int(count), 40, conflevel) for count in counts]
    of_a_rate = [rate_interval(int(count), 7.5, conflevel) for count in counts]
    assert _ProportionInterval(0.2, conflevel).widths(counts, 40.0) == pytest.approx(
        [found["ci_high"] - found["ci_low"] for found in of_a_proportion], rel=1e-10
    )
    assert _RateInterval(1.5, conflevel).widths(counts, 7.5) == pytest.approx(
        [found["ci_high"] - found["ci_low"] for found in of_a_rate], rel=1e-10
    )


def test_numpy_numbers_are_taken() -> None:
    found = proportion_interval_precision(
        n=np.int64(50), half_width=np.float64(0.1), proportion=np.float64(0.2), conflevel=np.float64(0.9)
    )
    assert isinstance(found["n"], int)
    assert isinstance(found["assurance"], float)
    found = rate_interval_precision(assurance=np.float64(0.9), half_width=np.float64(0.5), rate=np.int64(2))
    assert isinstance(found["n"], int)
    assert isinstance(found["half_width"], float)
    assert set(found) == {
        "n",
        "assurance",
        "half_width",
        "solved_for",
        "n_normal_approximation",
        "rate",
        "conflevel",
        "curve",
    }


@pytest.mark.parametrize(
    ("planner", "kwargs", "message"),
    [
        (
            proportion_interval_precision,
            {"n": 10, "proportion": 0.1},
            "Leave exactly one of n, assurance and half_width",
        ),
        (proportion_interval_precision, {"proportion": 0.1}, "Leave exactly one of n, assurance and half_width"),
        (
            proportion_interval_precision,
            {"n": 10, "assurance": 0.9, "half_width": 0.1, "proportion": 0.1},
            "Leave exactly one of n, assurance and half_width",
        ),
        (proportion_interval_precision, {"n": 0, "half_width": 0.1, "proportion": 0.1}, "n must be a whole number"),
        (proportion_interval_precision, {"n": 9.5, "half_width": 0.1, "proportion": 0.1}, "n must be a whole number"),
        (proportion_interval_precision, {"n": 9, "half_width": 0.0, "proportion": 0.1}, "half_width must be positive"),
        (proportion_interval_precision, {"n": 9, "half_width": 0.5, "proportion": 0.1}, "half_width must be below 0.5"),
        (proportion_interval_precision, {"n": 9, "half_width": 5, "proportion": 0.1}, "half_width must be below 0.5"),
        (proportion_interval_precision, {"n": 9, "half_width": 0.1, "proportion": 0.0}, "proportion"),
        (proportion_interval_precision, {"n": 9, "half_width": 0.1, "proportion": 1.0}, "proportion"),
        (proportion_interval_precision, {"n": 9, "assurance": 1.0, "proportion": 0.1}, "assurance"),
        (proportion_interval_precision, {"n": 9, "assurance": 0.0, "proportion": 0.1}, "assurance"),
        (
            proportion_interval_precision,
            {"n": 9, "half_width": 0.1, "proportion": 0.1, "conflevel": 1.0},
            "conflevel",
        ),
        (rate_interval_precision, {"n": 10, "rate": 2}, "Leave exactly one of n, assurance and half_width"),
        (rate_interval_precision, {"n": 0, "half_width": 0.1, "rate": 2}, "n must be a whole number"),
        (rate_interval_precision, {"n": 9, "half_width": -1.0, "rate": 2}, "half_width must be positive"),
        (rate_interval_precision, {"n": 9, "half_width": math.inf, "rate": 2}, "half_width must be positive"),
        (rate_interval_precision, {"n": 9, "half_width": 0.1, "rate": 0.0}, "rate must be positive"),
        (rate_interval_precision, {"n": 9, "half_width": 0.1, "rate": math.nan}, "rate must be positive"),
        (rate_interval_precision, {"n": 9, "assurance": 1.5, "rate": 2}, "assurance"),
        (rate_interval_precision, {"n": 9, "half_width": 0.1, "rate": 2, "conflevel": 0.0}, "conflevel"),
    ],
)
def test_refusals(planner, kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        planner(**kwargs)


def test_what_is_planned_at_has_no_default() -> None:
    with pytest.raises(TypeError, match="proportion"):
        proportion_interval_precision(n=10, half_width=0.1)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="rate"):
        rate_interval_precision(n=10, half_width=0.1)  # type: ignore[call-arg]
    assert MOST_OBSERVATIONS == 10_000_000
