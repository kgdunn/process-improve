"""Tests for region and design moments, integrated bias and lack-of-fit detectability (Box and Draper 2007, ch. 13)."""

import doctest
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from process_improve.experiments import Factor, design_bias, evaluate_design, generate_design
from process_improve.experiments.design_bias import (
    all_bias_levels,
    design_moments,
    integrated_bias,
    lack_of_fit_detectability,
    region_moments,
)
from process_improve.experiments.designs_response_surface import all_bias_distance

ROOT2 = 2**0.5
#: Box and Draper's Table 13.3: design A, the 2^2 factorial, and design B, the same turned through 45 degrees.
DESIGN_A = pd.DataFrame({"x1": [-1, 1, -1, 1], "x2": [-1, -1, 1, 1]})
DESIGN_B = pd.DataFrame({"x1": [-ROOT2, 0, 0, ROOT2], "x2": [0, -ROOT2, ROOT2, 0]})


class TestRegionMoments:
    def test_the_unit_sphere_in_three_factors(self) -> None:
        """1/(k + 2), 3/((k + 2)(k + 4)) and 1/((k + 2)(k + 4)) for k = 3 (Example 13.2)."""
        moments = region_moments(3, degree=2)
        assert moments.loc["x1", "x1"] == pytest.approx(1 / 5)
        assert moments.loc["I(x1 ** 2)", "I(x1 ** 2)"] == pytest.approx(3 / 35)
        assert moments.loc["I(x1 ** 2)", "I(x3 ** 2)"] == pytest.approx(1 / 35)
        assert moments.loc["Intercept", "x1:x2"] == 0.0
        assert moments.loc["x1:x2", "x1:x2"] == pytest.approx(1 / 35)

    def test_the_cube(self) -> None:
        """1/3, 1/5 and 1/9 (Appendix 7H)."""
        moments = region_moments(["A", "B"], degree=2, region="cuboidal")
        assert moments.loc["A", "A"] == pytest.approx(1 / 3)
        assert moments.loc["I(A ** 2)", "I(A ** 2)"] == pytest.approx(1 / 5)
        assert moments.loc["I(A ** 2)", "I(B ** 2)"] == pytest.approx(1 / 9)
        assert moments.loc["A", "B"] == 0.0

    def test_the_terms_in_box_and_drapers_order(self) -> None:
        assert region_moments(["A", "B"], degree=2).index.tolist() == [
            "Intercept",
            "A",
            "B",
            "I(A ** 2)",
            "I(B ** 2)",
            "A:B",
        ]
        assert region_moments(["A", "B"], degree=3).index[-4:].tolist() == [
            "I(A ** 3)",
            "I(B ** 3)",
            "I(A ** 2):B",
            "A:I(B ** 2)",
        ]

    def test_one_factor_has_one_region(self) -> None:
        np.testing.assert_allclose(region_moments(1, degree=3), region_moments(1, degree=3, region="cuboidal"))

    @pytest.mark.parametrize(
        ("row", "column", "powers"),
        [
            ("Intercept", "I(x1 ** 2)", (2, 0)),
            ("Intercept", "I(x1 ** 4)", (4, 0)),
            ("x1", "x1:I(x2 ** 2)", (2, 2)),
            ("I(x1 ** 2)", "I(x2 ** 4)", (2, 4)),
            ("I(x1 ** 4)", "I(x1 ** 2):I(x2 ** 2)", (6, 2)),
            ("x1", "I(x2 ** 2)", (1, 2)),
        ],
    )
    def test_the_disk_against_quadrature(self, row: str, column: str, powers: tuple[int, int]) -> None:
        def monomial(r: float, theta: float) -> float:
            return (r * np.cos(theta)) ** powers[0] * (r * np.sin(theta)) ** powers[1] * r

        exact = integrate.dblquad(monomial, 0, 2 * np.pi, 0, 1)[0] / np.pi
        assert region_moments(2, degree=4).loc[row, column] == pytest.approx(exact, rel=1e-8, abs=1e-12)


def test_design_moments() -> None:
    """The 2^3 at +/- 0.2^(1/2) has the unit sphere's second moments (Example 13.1)."""
    runs = pd.DataFrame(list(itertools.product([-(0.2**0.5), 0.2**0.5], repeat=3)), columns=["A", "B", "C"])
    moments = design_moments(runs.assign(Block=1, RunOrder=range(8)), degree=1)
    assert moments.index.tolist() == ["Intercept", "A", "B", "C"]
    np.testing.assert_allclose(moments.to_numpy(), np.diag([1.0, 0.2, 0.2, 0.2]), atol=1e-12)


class TestIntegratedBias:
    @pytest.mark.parametrize(("spread", "variance"), [(2 / 3, 2.125), (4 / 3, 1.28125)])
    def test_the_three_point_designs(self, spread: float, variance: float) -> None:
        """V = 2.125 and 1.28125, printed 2.12 and 1.28 (section 13.2)."""
        runs = pd.DataFrame({"x": [-spread, 0, spread]})
        assert integrated_bias(runs, region="cuboidal")["variance"] == pytest.approx(variance)

    def test_the_squared_bias_against_quadrature(self) -> None:
        """B = (N / sigma^2) times the average over [-1, 1] of (E y-hat - eta)^2, for eta = 1 + x + 2 x^2."""
        x = np.array([-0.8, 0.0, 0.5, 0.8])
        sigma = 0.5
        found = integrated_bias(pd.DataFrame({"x": x}), region="cuboidal", coefficients={"I(x ** 2)": 2.0}, sigma=sigma)
        line = np.polyfit(x, 1 + x + 2 * x**2, 1)
        error = integrate.quad(lambda u: (np.polyval(line, u) - (1 + u + 2 * u**2)) ** 2, -1, 1)[0] / 2
        assert found["squared_bias"] == pytest.approx(len(x) / sigma**2 * error, rel=1e-9)
        assert found["mean_squared_error"] == pytest.approx(found["variance"] + found["squared_bias"])

    def test_example_13_1_meets_the_all_bias_condition(self) -> None:
        runs = pd.DataFrame(list(itertools.product([-(0.2**0.5), 0.2**0.5], repeat=3)), columns=["A", "B", "C"])
        assert integrated_bias(runs)["all_bias"]
        assert not integrated_bias(runs * 2)["all_bias"]

    def test_example_13_1_as_printed(self) -> None:
        """Printed to six digits, the design misses the condition by about 1e-6, which the distance shows."""
        runs = pd.DataFrame(list(itertools.product([-0.447214, 0.447214], repeat=3)), columns=["A", "B", "C"])
        found = integrated_bias(runs)
        assert not found["all_bias"]
        assert 0 < found["all_bias_distance"] < 1e-5

    def test_the_all_bias_design_gives_the_least_squared_bias(self) -> None:
        """At the all-bias spread every omitted coefficient gives its smallest B."""

        def bias(scale: float) -> np.ndarray:
            runs = pd.DataFrame(list(itertools.product([-scale, scale], repeat=2)), columns=["A", "B"])
            return integrated_bias(runs)["bias_matrix"].to_numpy()

        best = bias(0.25**0.5)
        for scale in (0.3, 0.45, 0.55, 0.9):
            assert np.linalg.eigvalsh(bias(scale) - best).min() >= -1e-12

    @pytest.mark.parametrize(("n_center", "region"), [(0, "spherical"), (1, "spherical"), (2, "cuboidal")])
    def test_all_bias_distance_meets_the_condition(self, n_center: int, region: str) -> None:
        """The distances of Appendix 6B make a first-order design all-bias against a second-order truth."""
        a = all_bias_distance(2, 4, n_center, region=region)
        runs = pd.DataFrame([[-a, -a], [a, -a], [-a, a], [a, a]] + [[0, 0]] * n_center, columns=["A", "B"])
        assert integrated_bias(runs, region=region)["all_bias"]

    def test_exercise_13_1(self) -> None:
        a = ((1 - 0.2**0.5) / 2) ** 0.5
        b = (1 - a**2) ** 0.5
        assert a == pytest.approx(0.52573, abs=5e-6)
        assert b == pytest.approx(0.85065, abs=5e-6)
        runs = pd.DataFrame({"x": [-a, -b, 0, 0, b, a]})
        found = integrated_bias(runs, degree=1, true_degree=3, region="cuboidal")
        assert found["all_bias"]
        pd.testing.assert_frame_equal(found["alias_matrix"], found["region_alias_matrix"], atol=1e-12)


class TestLackOfFitDetectability:
    def test_design_a(self) -> None:
        """X_2.1 sees x1 x2 alone: E(MS_LOF) = sigma^2 + 4 beta_12^2 (Table 13.3)."""
        found = lack_of_fit_detectability(DESIGN_A, coefficients={"x1:x2": 1.5})
        assert found["residual_columns"].columns.tolist() == ["I(x1 ** 2)", "I(x2 ** 2)", "x1:x2"]
        np.testing.assert_allclose(found["residual_columns"].to_numpy(), [[0, 0, 1], [0, 0, -1], [0, 0, -1], [0, 0, 1]])
        np.testing.assert_allclose(found["noncentrality_matrix"].to_numpy(), np.diag([0, 0, 4.0]))
        assert found["lack_of_fit_df"] == 1
        assert found["expected_lack_of_fit_mean_square"] == pytest.approx(1 + 4 * 1.5**2)

    def test_design_b(self) -> None:
        """X_2.1 sees beta_22 - beta_11 alone: E(MS_LOF) = sigma^2 + 4 (beta_22 - beta_11)^2."""
        found = lack_of_fit_detectability(DESIGN_B, coefficients={"I(x1 ** 2)": 1.0, "I(x2 ** 2)": 3.0}, sigma=2.0)
        np.testing.assert_allclose(
            found["residual_columns"].to_numpy(), [[1, -1, 0], [-1, 1, 0], [-1, 1, 0], [1, -1, 0]], atol=1e-12
        )
        np.testing.assert_allclose(found["noncentrality_matrix"].to_numpy(), [[4, -4, 0], [-4, 4, 0], [0, 0, 0]])
        assert found["expected_lack_of_fit_mean_square"] == pytest.approx(4 + 4 * (3.0 - 1.0) ** 2)

    def test_no_lack_of_fit_test(self) -> None:
        found = lack_of_fit_detectability(
            pd.DataFrame({"x": [-1, 0, 1, 1]}), degree=2, true_degree=3, coefficients={"I(x ** 3)": 1.0}
        )
        assert found["lack_of_fit_df"] == 0
        assert found["expected_lack_of_fit_mean_square"] is None
        assert "expected_lack_of_fit_mean_square" not in lack_of_fit_detectability(DESIGN_A)


class TestAllBiasLevels:
    @pytest.mark.parametrize(
        ("n_runs", "degree", "true_degree"),
        [(2, 1, 2), (6, 1, 2), (4, 1, 3), (6, 1, 3), (7, 1, 3), (6, 2, 3), (8, 2, 4), (9, 1, 7), (10, 3, 5), (5, 0, 1)],
    )
    def test_the_levels_meet_the_all_bias_condition(self, n_runs: int, degree: int, true_degree: int) -> None:
        levels = all_bias_levels(n_runs, degree=degree, true_degree=true_degree)
        runs = pd.DataFrame({"x": levels})
        assert len(levels) == n_runs
        assert levels == sorted(levels)
        assert levels == pytest.approx([-level for level in reversed(levels)], abs=1e-12)
        assert integrated_bias(runs, degree=degree, true_degree=true_degree)["all_bias"]
        # the moments themselves, to order d1 + d2: 0 for an odd power, 1/(m + 1) for an even one
        for power in range(1, degree + true_degree + 1):
            expected = 0.0 if power % 2 else 1 / (power + 1)
            assert np.mean(np.asarray(levels) ** power) == pytest.approx(expected, abs=1e-10)

    def test_exercise_13_1(self) -> None:
        """Box and Draper's answer with c = 0: a = 0.5257 and b = 0.8507, a^2 = (1 - 0.2^1/2)/2."""
        levels = all_bias_levels(6, degree=1, true_degree=3)
        assert levels[2:4] == [0.0, 0.0]
        assert levels[4] == pytest.approx(((1 - 0.2**0.5) / 2) ** 0.5, rel=1e-12)
        assert levels[5] == pytest.approx(((1 + 0.2**0.5) / 2) ** 0.5, rel=1e-12)

    def test_it_agrees_with_the_first_order_two_level_design(self) -> None:
        """One factor, two runs at +/- a and the rest at the center: Section 6.2's a."""
        for n_runs in range(2, 9):
            distance = all_bias_distance(1, 2, n_runs - 2)
            assert all_bias_levels(n_runs)[-1] == pytest.approx(distance, rel=1e-12)

    def test_a_numpy_whole_number_of_runs(self) -> None:
        assert all_bias_levels(np.int64(6), 1, 3) == all_bias_levels(6, 1, 3)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"n_runs": 3, "true_degree": 3}, "of at least 4; got 3"),
            ({"n_runs": 0, "degree": 0, "true_degree": 1}, "of at least 1; got 0"),
            # two pairs: the squared distances' variance would be negative past 3.6 runs a pair
            ({"n_runs": 8, "true_degree": 3}, "No design of 8 runs.*at most 7 runs. Repeating"),
            ({"n_runs": 10**400, "true_degree": 3}, "at most 7 runs"),
            # within that bound, the roots decide: none for 8 runs and 4 pairs, though 9 and 10 runs have one
            ({"n_runs": 8, "true_degree": 7}, r"4 pairs .* not be real and positive\.$"),
            ({"n_runs": 6, "true_degree": None}, "true_degree must be a whole number"),
            ({"n_runs": 10, "true_degree": 9}, "No design of 10 runs, 5 pairs"),
            ({"n_runs": 10**6, "true_degree": 4000}, "No design"),
            ({"n_runs": 6.0, "true_degree": 3}, "whole number"),
            ({"n_runs": True}, "whole number"),
            ({"n_runs": 6, "degree": 2, "true_degree": 2}, "true_degree must be above"),
            ({"n_runs": 6, "degree": -1}, "whole number"),
        ],
    )
    def test_refusals(self, kwargs: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            all_bias_levels(**kwargs)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: region_moments(2, degree=2, region="ball"), "region must be one of"),
        (lambda: region_moments(0, degree=1), "at least one factor"),
        (lambda: region_moments(["A", "A"], degree=1), "distinct names"),
        (lambda: region_moments("AB", degree=1), "distinct names"),
        (lambda: region_moments([], degree=1), "distinct names"),
        (lambda: region_moments(True, degree=1), "distinct names"),
        (lambda: region_moments(2, degree=-1), "whole number"),
        (lambda: region_moments(2, degree=1.5), "whole number"),
        (lambda: region_moments(2, degree=True), "whole number"),
        (lambda: region_moments(12, degree=8), "too many"),
        (lambda: region_moments(1, degree=100_000), "too many"),
        (lambda: region_moments(np.bool_(True), degree=1), "distinct names"),
        (lambda: region_moments(None, degree=1), "distinct names"),
        (lambda: region_moments(["Intercept", "B"], degree=1), "terms of one name"),
        (lambda: region_moments(["A", "B", "A:B"], degree=2), "terms of one name"),
        (lambda: design_moments(DESIGN_A.assign(x1=[True, False, True, False]), 1), "True and False"),
        (lambda: design_moments(pd.DataFrame(DESIGN_A.to_numpy()), 1), "named by strings"),
        (lambda: integrated_bias(DESIGN_A, degree=2, true_degree=2), "true_degree must be above"),
        (lambda: integrated_bias(DESIGN_A, region="ball"), "region must be one of"),
        (lambda: integrated_bias(DESIGN_A, sigma=0), "sigma must be a positive number"),
        (lambda: integrated_bias(DESIGN_A, sigma=True), "sigma must be a positive number"),
        (lambda: integrated_bias(DESIGN_A, coefficients={"x1": 1.0}), "not an omitted term"),
        (lambda: integrated_bias(DESIGN_A, coefficients={"x1:x2": np.nan}), "finite numbers"),
        (lambda: integrated_bias(DESIGN_A, degree=2, true_degree=3), "cannot fit the polynomial of degree 2"),
        (lambda: lack_of_fit_detectability(DESIGN_A, sigma=-1), "sigma must be a positive number"),
        (lambda: design_moments(DESIGN_A, 1, factors=["x1", "x9"]), "no column 'x9'"),
        (lambda: design_moments(DESIGN_A[[]], 1), "no factors"),
        (lambda: design_moments(DESIGN_A.iloc[:0], 1), "finite numbers"),
        (lambda: design_moments(DESIGN_A.assign(x1=["a"] * 4), 1), "finite numbers"),
        (lambda: design_moments(DESIGN_A.assign(x1=[np.inf, 1, 1, 1]), 1), "finite numbers"),
    ],
)
def test_refusals(call, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()


def test_factors_as_one_string() -> None:
    with pytest.raises(TypeError, match="not the string"):
        design_moments(DESIGN_A, 1, factors="x1")


def test_a_high_degree_in_one_factor() -> None:
    """In one factor the sphere is the interval, so both regions give the same moments, with no overflow."""
    spherical = region_moments(1, degree=200).to_numpy()
    assert np.isfinite(spherical).all()
    assert np.allclose(spherical, region_moments(1, degree=200, region="cuboidal").to_numpy(), rtol=1e-12, atol=0)


def test_a_design_result() -> None:
    factors = [Factor(name="T", low=300, high=400), Factor(name="c", low=0.001, high=0.002)]
    made = generate_design(factors, design_type="ccd", n_center_points=1)
    coded = integrated_bias(pd.DataFrame(made.design)[["T", "c"]], degree=2, true_degree=3)
    assert integrated_bias(made, degree=2, true_degree=3)["variance"] == pytest.approx(coded["variance"])
    with pytest.warns(UserWarning, match="coded units"):
        integrated_bias(made.design_actual[["T", "c"]], degree=2, true_degree=3)


def test_the_lack_of_fit_df_agrees_with_evaluate_design() -> None:
    """A setting that differs from 0 by rounding is the same design point."""
    runs = pd.DataFrame({"A": [-1, 1, -1, 1, 0.1 + 0.2 - 0.3, 0.0], "B": [-1, -1, 1, 1, 0, 0]})
    expected = evaluate_design(runs, model="main_effects", metric="degrees_of_freedom")
    assert lack_of_fit_detectability(runs)["lack_of_fit_df"] == expected["degrees_of_freedom"]["lack_of_fit"] == 2


def test_small_settings_keep_their_residuals() -> None:
    """The rounding threshold is relative to each omitted term, so a design scaled down loses nothing."""
    found = lack_of_fit_detectability(DESIGN_A * 1e-6, coefficients={"x1:x2": 1.0})
    assert found["noncentrality_matrix"].loc["x1:x2", "x1:x2"] == pytest.approx(4e-24, rel=1e-9)


def test_the_examples_run() -> None:
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for test in finder.find(design_bias, globs=vars(design_bias)):
            runner.run(test)
    assert runner.failures == 0
    assert runner.tries > 0
