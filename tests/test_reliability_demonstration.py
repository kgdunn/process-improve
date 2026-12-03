"""Reliability demonstration tests (#1558): the NIST table, the binomial and Poisson sums, and the fraction passed."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import stats

from process_improve.univariate import mtbf_demonstration, reliability_demonstration

#: NIST e-Handbook, section 8.3.1.1, the test length guide table: the factor that multiplies the mean time
#: between failures, by the failures allowed (rows) and the confidence (columns), as the page prints it.
NIST_CONFIDENCES = (0.50, 0.60, 0.75, 0.80, 0.90, 0.95)
NIST_FACTORS = {
    0: ("0.693", "0.916", "1.39", "1.61", "2.30", "3.00"),
    1: ("1.68", "2.02", "2.69", "2.99", "3.89", "4.74"),
    2: ("2.67", "3.11", "3.92", "4.28", "5.32", "6.30"),
    3: ("3.67", "4.18", "5.11", "5.52", "6.68", "7.75"),
    4: ("4.67", "5.24", "6.27", "6.72", "7.99", "9.15"),
    5: ("5.67", "6.29", "7.42", "7.90", "9.28", "10.51"),
    6: ("6.67", "7.35", "8.56", "9.07", "10.53", "11.84"),
    7: ("7.67", "8.38", "9.68", "10.23", "11.77", "13.15"),
    8: ("8.67", "9.43", "10.80", "11.38", "13.00", "14.43"),
    9: ("9.67", "10.48", "11.91", "12.52", "14.21", "15.70"),
    10: ("10.67", "11.52", "13.02", "13.65", "15.40", "16.96"),
    15: ("15.67", "16.69", "18.48", "19.23", "21.29", "23.10"),
    20: ("20.68", "21.84", "23.88", "24.73", "27.05", "29.06"),
}
#: The cells that are not the page's own formula rounded to the digits printed: six are cut short (7.906
#: as 7.90), and four are one off in the last digit (9.275 as 9.28). The largest gap is 0.013.
NIST_CELLS_NOT_ROUNDED = {
    (5, 0.80), (5, 0.90), (6, 0.60), (6, 0.80), (7, 0.60),
    (8, 0.90), (9, 0.95), (10, 0.90), (15, 0.75), (20, 0.50),
}  # fmt: skip


#: The simulated tests of each plan.
N_TESTS = 40_000


def _within(fraction: float, probability: float, n: int) -> bool:
    """Say whether a fraction of ``n`` tests is within 3.5 standard errors of ``probability``."""
    return abs(fraction - probability) <= 3.5 * math.sqrt(probability * (1 - probability) / n)


def _binomial_at_most(failures: int, n: int, p: float) -> float:
    """Return the probability of at most ``failures`` among ``n`` units that each fail with probability ``p``."""
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(failures + 1))


def _poisson_at_most(failures: int, mean: float) -> float:
    return sum(math.exp(-mean) * mean**k / math.factorial(k) for k in range(failures + 1))


class TestMtbfSources:
    def test_nist_test_length_table(self) -> None:
        """All 78 factors: 68 are the formula rounded as printed, and the other ten are within 0.013 of it."""
        not_rounded = set()
        for failures, row in NIST_FACTORS.items():
            for conflevel, printed in zip(NIST_CONFIDENCES, row, strict=True):
                factor = mtbf_demonstration(conflevel=conflevel, mtbf=1.0, failures=failures)["factor"]
                assert factor == pytest.approx(float(printed), abs=0.0131)
                if f"{factor:.{len(printed.split('.')[1])}f}" != printed:
                    not_rounded.add((failures, conflevel))
        assert not_rounded == NIST_CELLS_NOT_ROUNDED

    @pytest.mark.parametrize(("failures", "hours"), [(4, 1598), (3, 1336), (0, 460)])
    def test_nist_two_hundred_hours_at_ninety_percent(self, failures: int, hours: int) -> None:
        """The page multiplies 200 hours by the factor it printed; the test time is within an hour of that."""
        found = mtbf_demonstration(conflevel=0.90, mtbf=200, failures=failures)
        assert found["solved_for"] == "test_time"
        assert found["test_time"] == pytest.approx(hours, abs=1.0)
        assert found["factor"] == pytest.approx(found["test_time"] / 200)

    def test_nist_four_hundred_hours_at_eighty_percent(self) -> None:
        """One failure allowed: 'about 1200 hours', and 1300 are to hand."""
        assert mtbf_demonstration(conflevel=0.80, mtbf=400, failures=1)["test_time"] == pytest.approx(1197.7, abs=0.05)
        assert mtbf_demonstration(test_time=1300, conflevel=0.80, failures=1)["mtbf"] > 400
        assert mtbf_demonstration(test_time=1300, conflevel=0.80, failures=2)["mtbf"] < 400


class TestMtbf:
    @pytest.mark.parametrize("failures", [0, 1, 4, 20])
    def test_the_confidence_is_the_poisson_probability_of_more_failures_than_allowed(self, failures: int) -> None:
        for test_time, mtbf in ((100.0, 250.0), (900.0, 100.0), (3_000.0, 150.0)):
            found = mtbf_demonstration(test_time=test_time, mtbf=mtbf, failures=failures)
            assert found["solved_for"] == "conflevel"
            assert found["conflevel"] == pytest.approx(1 - _poisson_at_most(failures, test_time / mtbf), abs=1e-12)

    def test_the_three_solutions_agree(self) -> None:
        timed = mtbf_demonstration(conflevel=0.95, mtbf=320.0, failures=2)
        shown = mtbf_demonstration(test_time=timed["test_time"], conflevel=0.95, failures=2)
        sure = mtbf_demonstration(test_time=timed["test_time"], mtbf=320.0, failures=2)
        assert shown["mtbf"] == pytest.approx(320.0)
        assert sure["conflevel"] == pytest.approx(0.95)
        for other in (shown, sure):
            for point, same in zip(timed["curve"], other["curve"], strict=True):
                assert point == pytest.approx(same)

    def test_more_failures_allowed_take_longer_and_more_confidence_takes_longer(self) -> None:
        by_failures = [mtbf_demonstration(conflevel=0.9, mtbf=1.0, failures=r)["test_time"] for r in range(8)]
        by_confidence = [mtbf_demonstration(conflevel=c, mtbf=1.0)["test_time"] for c in (0.5, 0.8, 0.9, 0.99)]
        assert by_failures == sorted(by_failures)
        assert by_confidence == sorted(by_confidence)
        assert by_confidence[2] == pytest.approx(math.log(10))  # no failures: the exponential's own quantile

    @pytest.mark.parametrize("failures", [0, 3])
    def test_the_curve_is_the_probability_of_passing_from_the_mean_shown(self, failures: int) -> None:
        found = mtbf_demonstration(conflevel=0.90, mtbf=200.0, failures=failures)
        means = [point["mtbf"] for point in found["curve"]]
        passing = [point["pass_probability"] for point in found["curve"]]
        assert len(means) == 40
        assert means == sorted(means)
        assert passing == sorted(passing)
        assert (means[0], passing[0]) == pytest.approx((200.0, 0.10))
        assert passing[-1] == pytest.approx(0.99)
        for mean, probability in zip(means, passing, strict=True):
            assert probability == pytest.approx(_poisson_at_most(failures, found["test_time"] / mean), abs=1e-12)

    def test_no_failures_allowed_asks_far_more_of_the_equipment(self) -> None:
        """To pass 99 times in 100: 229 times the mean shown with none allowed, under 4 times with ten."""
        ratios = [
            mtbf_demonstration(conflevel=0.90, mtbf=1.0, failures=failures)["curve"][-1]["mtbf"] for failures in (0, 10)
        ]
        assert ratios[0] == pytest.approx(math.log(0.10) / math.log(0.99), rel=1e-9)
        assert 3 < ratios[1] < 4


@pytest.mark.parametrize("failures", [0, 2, 6])
def test_the_fraction_of_mtbf_tests_passed_is_the_probability_of_passing(failures: int) -> None:
    """Equipment that fails at a constant rate, run for the time found, at the mean shown and at a better one."""
    found = mtbf_demonstration(conflevel=0.90, mtbf=200.0, failures=failures)
    rng = np.random.default_rng([15584, failures])

    def fraction_passed(true_mtbf: float) -> float:
        times_of_failure = np.cumsum(rng.exponential(true_mtbf, (N_TESTS, 60)), axis=1)
        assert (times_of_failure[:, -1] > found["test_time"]).all()  # no test runs out of failures
        return float(np.mean((times_of_failure <= found["test_time"]).sum(axis=1) <= failures))

    better = found["curve"][12]
    assert 0.3 < better["pass_probability"] < 0.9
    assert _within(fraction_passed(200.0), 0.10, N_TESTS)
    assert _within(fraction_passed(better["mtbf"]), better["pass_probability"], N_TESTS)


class TestUnitsWithNoFailures:
    def test_it_is_the_success_run_plan(self) -> None:
        """With none allowed to fail, ``n`` is the logarithm of the risk over that of the reliability, rounded up."""
        for reliability, conflevel in itertools.product(
            (0.80, 0.90, 0.95, 0.99, 0.999), (0.60, 0.80, 0.90, 0.95, 0.99)
        ):
            found = reliability_demonstration(conflevel=conflevel, reliability=reliability)
            assert found["n"] == math.ceil(math.log(1 - conflevel) / math.log(reliability))
            assert found["conflevel"] == pytest.approx(1 - reliability ** found["n"], abs=1e-12)
            assert found["conflevel"] >= conflevel > 1 - reliability ** (found["n"] - 1)
        counts = {
            (0.90, 0.90): 22,
            (0.95, 0.90): 45,
            (0.90, 0.95): 29,
            (0.95, 0.95): 59,
            (0.99, 0.90): 230,
            (0.99, 0.95): 299,
        }
        for (reliability, conflevel), n in counts.items():
            assert reliability_demonstration(conflevel=conflevel, reliability=reliability)["n"] == n

    def test_a_longer_test_of_weibull_lives_takes_fewer_units(self) -> None:
        for lives, shape in ((2.0, 1.0), (2.0, 2.0), (1.5, 3.0), (0.5, 2.0)):
            found = reliability_demonstration(conflevel=0.90, reliability=0.95, lives=lives, shape=shape)
            assert found["n"] == math.ceil(math.log(0.10) / (lives**shape * math.log(0.95)))
            assert found["survival_on_test"] == pytest.approx(0.95 ** (lives**shape))
        assert reliability_demonstration(conflevel=0.90, reliability=0.95, lives=2.0, shape=2.0)["n"] == 12
        assert reliability_demonstration(conflevel=0.90, reliability=0.95, lives=0.5, shape=2.0)["n"] == 180

    def test_the_shape_has_no_effect_on_a_test_of_one_life(self) -> None:
        plain = reliability_demonstration(conflevel=0.90, reliability=0.95, failures=1)
        shaped = reliability_demonstration(conflevel=0.90, reliability=0.95, failures=1, shape=3.5)
        assert {**shaped, "shape": 1.0} == plain

    def test_two_exponential_lives_show_the_square_root_of_what_one_shows(self) -> None:
        one = reliability_demonstration(n=30, conflevel=0.95)
        two = reliability_demonstration(n=30, conflevel=0.95, lives=2.0)
        assert two["reliability"] == pytest.approx(math.sqrt(one["reliability"]))
        assert two["survival_on_test"] == pytest.approx(one["reliability"])


class TestUnitsWithFailuresAllowed:
    @pytest.mark.parametrize("failures", [0, 1, 2, 5])
    def test_it_is_the_smallest_number_that_reaches_the_confidence(self, failures: int) -> None:
        """Every smaller number of units is tried, with the binomial probabilities summed term by term."""
        for reliability, conflevel in itertools.product((0.80, 0.95, 0.99), (0.60, 0.90, 0.99)):
            found = reliability_demonstration(conflevel=conflevel, reliability=reliability, failures=failures)
            reached = [1 - _binomial_at_most(failures, n, 1 - reliability) for n in range(failures + 1, found["n"] + 1)]
            assert found["conflevel"] == pytest.approx(reached[-1], abs=1e-12)
            assert reached[-1] >= conflevel
            assert all(confidence < conflevel for confidence in reached[:-1])
            assert found["solved_for"] == "n"

    def test_the_counts_with_one_two_and_three_failures(self) -> None:
        """For a reliability of 0.95: at a confidence of 0.90, and of 0.95."""
        assert [reliability_demonstration(conflevel=0.90, reliability=0.95, failures=r)["n"] for r in (1, 2, 3)] == [
            77,
            105,
            132,
        ]
        assert [reliability_demonstration(conflevel=0.95, reliability=0.95, failures=r)["n"] for r in (1, 2, 3)] == [
            93,
            124,
            153,
        ]

    @pytest.mark.parametrize("failures", [0, 1, 4])
    @pytest.mark.parametrize("n", [5, 22, 300])
    def test_the_reliability_shown_is_the_exact_lower_confidence_limit(self, n: int, failures: int) -> None:
        for conflevel in (0.50, 0.90, 0.99):
            found = reliability_demonstration(n=n, conflevel=conflevel, failures=failures)
            exact = stats.binomtest(n - failures, n, alternative="greater").proportion_ci(conflevel, method="exact")
            assert found["solved_for"] == "reliability"
            assert found["reliability"] == pytest.approx(exact.low, abs=1e-12)
            assert found["conflevel"] == pytest.approx(conflevel, abs=1e-12)

    def test_the_three_solutions_agree(self) -> None:
        kwargs = {"failures": 2, "lives": 1.5, "shape": 2.0}
        sized = reliability_demonstration(conflevel=0.90, reliability=0.97, **kwargs)
        sure = reliability_demonstration(n=sized["n"], reliability=0.97, **kwargs)
        shown = reliability_demonstration(n=sized["n"], conflevel=sized["conflevel"], **kwargs)
        assert {**sure, "solved_for": "n"} == sized
        assert shown["reliability"] == pytest.approx(0.97, abs=1e-12)
        assert reliability_demonstration(n=sized["n"], conflevel=0.90, **kwargs)["reliability"] >= 0.97

    @pytest.mark.parametrize("failures", [0, 3])
    def test_the_curve_is_the_probability_of_passing_from_the_reliability_shown(self, failures: int) -> None:
        found = reliability_demonstration(conflevel=0.90, reliability=0.95, failures=failures, lives=2.0, shape=1.5)
        reliabilities = [point["reliability"] for point in found["curve"]]
        passing = [point["pass_probability"] for point in found["curve"]]
        assert len(reliabilities) == 40
        assert reliabilities == sorted(reliabilities)
        assert passing == sorted(passing)
        assert reliabilities[0] == pytest.approx(0.95)
        assert passing[0] == pytest.approx(1 - found["conflevel"])
        assert passing[-1] == pytest.approx(0.99)
        for reliability, probability in zip(reliabilities, passing, strict=True):
            fails_on_test = 1 - reliability ** (2.0**1.5)
            assert probability == pytest.approx(_binomial_at_most(failures, found["n"], fails_on_test), abs=1e-10)

    def test_numpy_whole_numbers_are_counts(self) -> None:
        found = reliability_demonstration(n=np.int64(22), reliability=0.9, failures=np.int64(0))
        assert (found["n"], found["failures"]) == (22, 0)
        assert isinstance(found["n"], int)
        assert isinstance(found["failures"], int)


class TestLengthOfTheTest:
    """``lives=None``: how long each of the units at hand runs."""

    def test_with_no_failures_it_is_the_success_run_plan_solved_for_its_length(self) -> None:
        for n, shape in itertools.product((1, 10, 44, 45, 300), (0.7, 1.0, 2.0, 3.5)):
            found = reliability_demonstration(n=n, conflevel=0.90, reliability=0.95, lives=None, shape=shape)
            assert found["solved_for"] == "lives"
            assert found["lives"] == pytest.approx((math.log(0.10) / (n * math.log(0.95))) ** (1 / shape), rel=1e-12)
            assert found["conflevel"] == 0.90
            assert found["survival_on_test"] == pytest.approx(0.10 ** (1 / n), rel=1e-12)
        # Units of one life: 45 are the plan, so 45 run a little under a life each, and 44 a little over.
        by_units = {
            n: reliability_demonstration(n=n, conflevel=0.90, reliability=0.95, lives=None)["lives"] for n in (44, 45)
        }
        assert 0.99 < by_units[45] < 1 < by_units[44] < 1.03

    @pytest.mark.parametrize("failures", [0, 1, 4])
    @pytest.mark.parametrize("shape", [0.8, 1.0, 2.5])
    def test_it_is_the_shortest_test_that_reaches_the_confidence(self, failures: int, shape: float) -> None:
        found = reliability_demonstration(
            n=20, conflevel=0.90, reliability=0.95, failures=failures, lives=None, shape=shape
        )
        fails_on_test = 1 - 0.95 ** (found["lives"] ** shape)
        assert 1 - _binomial_at_most(failures, 20, fails_on_test) == pytest.approx(0.90, abs=1e-12)
        a_little_shorter = 1 - 0.95 ** ((0.999 * found["lives"]) ** shape)
        assert 1 - _binomial_at_most(failures, 20, a_little_shorter) < 0.90 - 1e-5

    def test_the_four_solutions_agree(self) -> None:
        given = {"failures": 2, "shape": 1.5}
        length = reliability_demonstration(n=20, conflevel=0.90, reliability=0.95, lives=None, **given)["lives"]
        assert reliability_demonstration(n=20, reliability=0.95, lives=length, **given)["conflevel"] == pytest.approx(
            0.90, abs=1e-12
        )
        assert reliability_demonstration(n=20, conflevel=0.90, lives=length, **given)["reliability"] == pytest.approx(
            0.95, abs=1e-12
        )
        # The twenty units reach 0.90 to the last digit or so, so the number of units is asked a hair to each side.
        for conflevel, n in ((0.90 - 1e-9, 20), (0.90 + 1e-9, 21)):
            assert reliability_demonstration(conflevel=conflevel, reliability=0.95, lives=length, **given)["n"] == n

    def test_more_units_run_for_less_and_more_failures_allowed_for_longer(self) -> None:
        def length(n: int, failures: int) -> float:
            found = reliability_demonstration(
                n=n, conflevel=0.90, reliability=0.95, failures=failures, lives=None, shape=2.0
            )
            return found["lives"]

        by_units = [length(n, 1) for n in (2, 5, 20, 100, 5000)]
        by_failures = [length(40, failures) for failures in range(6)]
        assert by_units == sorted(by_units, reverse=True)
        assert by_failures == sorted(by_failures)

    def test_a_great_many_units_run_for_a_very_short_time(self) -> None:
        """Two units in ten million fail on test: the length keeps its digits where one less that fraction has few."""
        found = reliability_demonstration(n=10**7, conflevel=0.90, reliability=0.95, lives=None)
        assert found["lives"] == pytest.approx(math.log(0.10) / (1e7 * math.log(0.95)), rel=1e-12)

    def test_the_curve_starts_at_the_reliability_shown(self) -> None:
        found = reliability_demonstration(n=10, conflevel=0.90, reliability=0.95, failures=1, lives=None, shape=2.0)
        first, last = found["curve"][0], found["curve"][-1]
        assert (first["reliability"], first["pass_probability"]) == pytest.approx((0.95, 0.10))
        assert last["pass_probability"] == pytest.approx(0.99)


def _fraction_passed(
    rng: np.random.Generator, reliability: float, n: int, failures: int, lives: float, shape: float
) -> float:
    """Return the fraction of 40,000 tests passed, with Weibull times to failure of that reliability at one life."""
    scale = (-math.log(reliability)) ** (-1 / shape)  # the unit of time is one life
    times_to_failure = scale * rng.weibull(shape, (N_TESTS, n))
    return float(np.mean((times_to_failure < lives).sum(axis=1) <= failures))


@pytest.mark.parametrize(("failures", "lives", "shape"), [(0, 1.0, 1.0), (2, 1.0, 1.0), (0, 2.0, 2.0), (3, 0.5, 0.8)])
def test_the_fraction_of_reliability_tests_passed_is_the_probability_of_passing(
    failures: int, lives: float, shape: float
) -> None:
    """Weibull times to failure of the units on test, at the reliability shown and at a better one."""
    found = reliability_demonstration(conflevel=0.90, reliability=0.92, failures=failures, lives=lives, shape=shape)
    rng = np.random.default_rng([15585, failures, round(10 * lives), round(10 * shape)])
    plan = (found["n"], failures, lives, shape)
    better = found["curve"][15]
    assert 0.3 < better["pass_probability"] < 0.95
    assert 0.90 <= found["conflevel"] < 0.92
    assert _within(_fraction_passed(rng, 0.92, *plan), 1 - found["conflevel"], N_TESTS)
    assert _within(_fraction_passed(rng, better["reliability"], *plan), better["pass_probability"], N_TESTS)


@pytest.mark.parametrize(("failures", "shape"), [(0, 1.0), (1, 2.0), (3, 0.8)])
def test_units_that_just_have_the_reliability_pass_a_test_of_the_solved_length_one_time_in_ten(
    failures: int, shape: float
) -> None:
    found = reliability_demonstration(
        n=15, conflevel=0.90, reliability=0.92, failures=failures, lives=None, shape=shape
    )
    rng = np.random.default_rng([15586, failures, round(10 * shape)])
    assert _within(_fraction_passed(rng, 0.92, 15, failures, found["lives"], shape), 0.10, N_TESTS)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "Leave exactly one of n, conflevel, reliability and lives as None"),
        ({"n": 5}, "Leave exactly one"),
        ({"n": 5, "conflevel": 0.9, "reliability": 0.9}, r"got n=5, conflevel=0\.9, reliability=0\.9, lives=1\.0"),
        ({"n": 5, "conflevel": 0.9, "lives": None}, r"got n=5, conflevel=0\.9, reliability=None, lives=None"),
        ({"lives": None}, "Leave exactly one"),
        ({"n": 0, "conflevel": 0.9}, r"n must be a whole number above failures \(0\); got 0"),
        ({"n": 2, "conflevel": 0.9, "failures": 2}, r"n must be a whole number above failures \(2\); got 2"),
        ({"n": 7.5, "conflevel": 0.9}, "n must be a whole number above failures"),
        ({"n": 5, "conflevel": 1.0}, r"conflevel must lie in \(0, 1\)"),
        ({"n": 5, "reliability": 0.0}, r"reliability must lie in \(0, 1\)"),
        ({"conflevel": 0.9, "reliability": 1.0}, r"reliability must lie in \(0, 1\)"),
        ({"n": 5, "conflevel": 0.9, "failures": -1}, "failures must be a whole number of at least 0; got -1"),
        ({"n": 5, "conflevel": 0.9, "failures": 0.5}, "failures must be a whole number of at least 0"),
        ({"n": 5, "conflevel": 0.9, "lives": 0.0}, "lives must be positive; got 0.0"),
        ({"n": 5, "conflevel": 0.9, "shape": float("inf")}, "shape must be positive"),
        ({"n": 5, "conflevel": 0.9, "shape": float("nan")}, "shape must be positive"),
        ({"conflevel": 0.99, "reliability": 0.9999999}, "No sample size up to 10,000,000 reaches a confidence of 0.99"),
    ],
)
def test_reliability_refusals(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        reliability_demonstration(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "Leave exactly one of test_time, conflevel and mtbf as None"),
        ({"mtbf": 200.0}, r"got test_time=None, conflevel=None, mtbf=200\.0"),
        ({"test_time": 1.0, "conflevel": 0.9, "mtbf": 1.0}, "Leave exactly one"),
        ({"test_time": 0.0, "mtbf": 1.0}, "test_time must be positive; got 0.0"),
        ({"test_time": float("inf"), "mtbf": 1.0}, "test_time must be positive"),
        ({"test_time": 1.0, "mtbf": -3.0}, "mtbf must be positive; got -3.0"),
        ({"test_time": 1.0, "conflevel": 0.0}, r"conflevel must lie in \(0, 1\)"),
        ({"test_time": 1.0, "mtbf": 1.0, "failures": -2}, "failures must be a whole number of at least 0; got -2"),
        ({"test_time": 1.0, "mtbf": 1.0, "failures": 1.5}, "failures must be a whole number of at least 0"),
    ],
)
def test_mtbf_refusals(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        mtbf_demonstration(**kwargs)
