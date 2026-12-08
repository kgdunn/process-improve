"""Extra-sum-of-squares F tests between nested models (#789 B2), against Montgomery's printed tables."""

import doctest
import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.regression.linear_model import OLS

from process_improve.experiments import compare_models, compare_to_values, group_test, lm, model_comparison

SQRT2 = math.sqrt(2)


@pytest.fixture
def etch() -> pd.DataFrame:
    """Montgomery's plasma etch 2^3 (Table 6.4), the two replicates one after the other: 16 runs."""
    coded = [(-1, -1, -1), (1, -1, -1), (-1, 1, -1), (1, 1, -1), (-1, -1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, 1)]
    runs = pd.DataFrame(coded * 2, columns=["A", "B", "C"])
    runs["y"] = [550, 669, 633, 642, 1037, 749, 1075, 729, 604, 650, 601, 635, 1052, 868, 1063, 860]
    return runs


@pytest.fixture
def filtration() -> pd.DataFrame:
    """Montgomery's filtration 2^4 (Table 6.10) with its four center runs: 20 runs."""
    corners = [(a, b, c, d) for d in (-1, 1) for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)]
    runs = pd.DataFrame([*corners, *[(0, 0, 0, 0)] * 4], columns=["A", "B", "C", "D"])
    runs["y"] = [45, 71, 48, 65, 68, 60, 80, 65, 43, 100, 45, 104, 75, 86, 70, 96, 73, 75, 66, 69]
    return runs


@pytest.fixture
def paint() -> pd.DataFrame:
    """Montgomery's paint formulation (Table 11.20), percentages of three components that sum to 100."""
    rows = [
        (17.5, 32.5, 50.0, 29, 9.539),
        (10.0, 40.0, 50.0, 26, 27.33),
        (15.0, 25.0, 60.0, 17, 29.21),
        (25.0, 25.0, 50.0, 28, 30.46),
        (5.0, 25.0, 70.0, 35, 74.98),
        (5.0, 32.5, 62.5, 31, 31.5),
        (11.25, 32.5, 56.25, 21, 15.59),
        (5.0, 40.0, 55.0, 20, 19.2),
        (18.125, 28.75, 53.125, 29, 23.44),
        (8.125, 28.75, 63.125, 25, 32.49),
        (25.0, 25.0, 50.0, 19, 23.01),
        (15.0, 25.0, 60.0, 14, 41.46),
        (10.0, 40.0, 50.0, 30, 32.98),
        (5.0, 25.0, 70.0, 23, 70.95),
    ]
    return pd.DataFrame(rows, columns=["monomer", "crosslinker", "resin", "hardness", "solids"])


def _assert_printed(found: dict, printed: dict) -> None:
    """Compare each printed number with the test's, to the last digit printed."""
    for key, (value, digits) in printed.items():
        assert found[key] == pytest.approx(value, abs=0.51 * 10.0**-digits), key


class TestPrintedTables:
    def test_lack_of_fit_of_the_reduced_plasma_etch_model(self, etch: pd.DataFrame) -> None:
        """Table 6.7: the reduced model's lack of fit against pure error, the full model's residual."""
        found = compare_models(lm("y ~ A + C + A:C", etch), lm("y ~ A * B * C", etch))
        assert found["df"] == 4
        assert found["df_error"] == 8
        _assert_printed(
            found,
            {"ss": (2837.25, 2), "ms": (709.31, 2), "f": (0.31, 2), "p_value": (0.8604, 4), "ss_error": (18020.50, 2)},
        )

    def test_group_test_builds_the_reduced_model_by_leaving_the_terms_out(self, etch: pd.DataFrame) -> None:
        full = lm("y ~ A * B * C", etch)
        found = group_test(full, ["B", "A:B", "B:C", "A:B:C"])
        assert found["reduced"] == "y ~ A + C + A:C"
        assert found["terms"] == ["B", "A:B", "B:C", "A:B:C"]
        expected = compare_models(lm("y ~ A + C + A:C", etch), full)
        assert {key: found[key] for key in expected} == pytest.approx(expected)

    def test_filtration_model_and_lack_of_fit_beside_a_curvature_term(self, filtration: pd.DataFrame) -> None:
        """Table 6.22: the factorial terms together, and the reduced model's lack of fit, each on 3 df of pure error."""
        full = lm("y ~ A * B * C * D + I(A ** 2)", filtration)
        model = compare_models(lm("y ~ I(A ** 2)", filtration), full)
        assert (model["df"], model["df_error"]) == (15, 3)
        _assert_printed(model, {"ss": (5730.94, 2), "ms": (382.06, 2), "f": (23.51, 2), "p_value": (0.0121, 4)})
        dropped = ["B", "A:B", "B:C", "B:D", "C:D", "A:B:C", "A:B:D", "A:C:D", "B:C:D", "A:B:C:D"]
        lack_of_fit = group_test(full, dropped)
        assert lack_of_fit["df"] == 10
        _assert_printed(lack_of_fit, {"ss": (195.12, 2), "ms": (19.51, 2), "f": (1.20, 2), "p_value": (0.4942, 4)})

    @pytest.mark.parametrize(
        ("reduced", "full", "printed"),
        [
            ("1", "time + temp", {"ss": (10.04, 2), "ms": (5.02, 2), "f": (2.69, 2), "p_value": (0.1166, 4)}),
            ("time + temp", "time * temp", {"ss": (0.25, 2), "f": (0.12, 2), "p_value": (0.7350, 4)}),
            (
                "time * temp",
                "time * temp + I(time ** 2) + I(temp ** 2)",
                {"ss": (17.95, 2), "ms": (8.98, 2), "f": (126.88, 2)},
            ),
            (
                "time * temp + I(time ** 2) + I(temp ** 2)",
                "time * temp + I(time ** 2) + I(temp ** 2) + I(time ** 2 * temp) + I(time * temp ** 2)",
                {"ss": (2.042e-3, 6), "ms": (1.021e-3, 6), "f": (0.010, 3), "p_value": (0.9897, 4)},
            ),
        ],
        ids=["linear vs mean", "2FI vs linear", "quadratic vs 2FI", "cubic vs quadratic"],
    )
    def test_yield_ccd_sequential_model_sums_of_squares(self, reduced: str, full: str, printed: dict) -> None:
        """Table 11.7: Design-Expert tests each model against the one before it, on the residual of the larger."""
        runs = pd.DataFrame(
            {
                "time": [-1, -1, 1, 1, 0, 0, 0, 0, 0, SQRT2, -SQRT2, 0, 0],
                "temp": [-1, 1, -1, 1, 0, 0, 0, 0, 0, 0, 0, SQRT2, -SQRT2],
                "y": [76.5, 77.0, 78.0, 79.5, 79.9, 80.3, 80.0, 79.7, 79.8, 78.4, 75.6, 78.5, 77.0],
            }
        )
        found = compare_models(lm(f"y ~ {reduced}", runs), lm(f"y ~ {full}", runs))
        _assert_printed(found, printed)
        if "I(time ** 2)" in full and "I(time ** 2)" not in reduced:
            assert found["p_value"] < 0.0015  # Design-Expert prints 0.001, its floor

    def test_viscosity_extra_sum_of_squares_from_statsmodels_fits(self) -> None:
        """Example 10.6: SS_R(beta_2 | beta_0, beta_1) = 3316.3 and F = 12.39, fitted by the statsmodels formula API."""
        runs = pd.DataFrame(
            {
                "temperature": [80, 93, 100, 82, 90, 99, 81, 96, 94, 93, 97, 95, 100, 85, 86, 87],
                "feed": [8, 9, 10, 12, 11, 8, 8, 10, 12, 11, 13, 11, 8, 12, 9, 12],
                "viscosity": [
                    2256,
                    2340,
                    2426,
                    2293,
                    2330,
                    2368,
                    2250,
                    2409,
                    2364,
                    2379,
                    2440,
                    2364,
                    2404,
                    2317,
                    2309,
                    2328,
                ],
            }
        )
        reduced = smf.ols("viscosity ~ temperature", runs).fit()
        found = compare_models(reduced, smf.ols("viscosity ~ temperature + feed", runs).fit())
        assert found["df"] == 1
        assert found["ss"] == pytest.approx(3316.3, abs=0.1)
        assert found["f"] == pytest.approx(12.39, abs=0.005)

    @pytest.mark.parametrize(
        ("response", "printed"),
        [
            ("hardness", {"ss": (29.13, 2), "ms": (14.56, 2), "f": (0.62, 2), "p_value": (0.5630, 4)}),
            ("solids", {"ss": (2931.09, 2), "f": (43.95, 2)}),
        ],
    )
    def test_mixture_linear_blending_against_the_quadratic_residual(
        self, paint: pd.DataFrame, response: str, printed: dict
    ) -> None:
        """Tables 11.21 and 11.22: the linear blending tested against the residual of the quadratic model reported."""
        linear = f"{response} ~ 0 + monomer + crosslinker + resin"
        quadratic = f"{linear} + monomer:crosslinker + monomer:resin + crosslinker:resin"
        found = compare_models(lm(f"{response} ~ 1", paint), lm(linear, paint), error=lm(quadratic, paint))
        assert (found["df"], found["df_error"]) == (2, 8)
        _assert_printed(found, printed)

    def test_the_examples_in_the_docstrings_run(self) -> None:
        """No CI step runs doctests, so an example whose output drifted would go unnoticed."""
        result = doctest.testmod(model_comparison, report=False)
        assert (result.failed, result.attempted) == (0, 15)


class TestRefusals:
    def test_models_fitted_to_different_runs(self, etch: pd.DataFrame) -> None:
        """A missing value in a column only the full model reads drops that run from it alone."""
        gappy = etch.astype({"B": float})
        gappy.loc[3, "B"] = np.nan
        with pytest.raises(ValueError, match="same runs of the same response"):
            compare_models(lm("y ~ A + C", gappy), lm("y ~ A + B + C", gappy))

    def test_models_of_different_responses(self, etch: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="same runs of the same response"):
            compare_models(lm("y ~ A", etch), lm("np.log(y) ~ A + B", etch))

    def test_a_reduced_model_that_is_not_nested(self, etch: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="not combinations of the full model's"):
            compare_models(lm("y ~ A", etch), lm("y ~ B + C", etch))

    def test_models_in_the_wrong_order(self, etch: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="pass the smaller model first"):
            compare_models(lm("y ~ A * B", etch), lm("y ~ A", etch))

    def test_the_same_model_twice(self, etch: pd.DataFrame) -> None:
        """``A + B`` and ``B + A`` span the same columns, so there is nothing to test."""
        with pytest.raises(ValueError, match="nothing to test"):
            compare_models(lm("y ~ A + B", etch), lm("y ~ B + A", etch))

    def test_an_error_model_that_does_not_contain_the_full_model(self, etch: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="must contain the full model"):
            compare_models(lm("y ~ A", etch), lm("y ~ A + B", etch), error=lm("y ~ A + C", etch))

    def test_a_denominator_with_no_residual(self, etch: pd.DataFrame) -> None:
        """One replicate of the 2^3 and the full model saturated: there is no pure error to test against."""
        single = etch.iloc[:8]
        with pytest.raises(ValueError, match="no residual degrees of freedom"):
            compare_models(lm("y ~ A + C + A:C", single), lm("y ~ A * B * C", single))


class TestGroupTest:
    def test_a_term_named_in_any_order_or_alone(self, etch: pd.DataFrame) -> None:
        """``"C:A"`` names the model's ``A:C``, and one term may be given as a string."""
        full = lm("y ~ A * C", etch)
        assert group_test(full, "C:A")["reduced"] == "y ~ A + C"
        assert group_test(full, ["C:A"])["f"] == pytest.approx(group_test(full, "A:C")["f"])

    def test_the_intercept_and_squares_are_terms_too(self, filtration: pd.DataFrame) -> None:
        full = lm("y ~ A + I(A ** 2)", filtration)
        assert group_test(full, "I(A**2)")["reduced"] == "y ~ A"
        assert group_test(full, "Intercept")["reduced"] == "y ~ 0 + A + I(A ** 2)"

    def test_the_reduced_model_is_fitted_to_the_runs_the_model_used(self, etch: pd.DataFrame) -> None:
        """Leaving out the one column with a gap would otherwise bring its run back into the reduced model."""
        gappy = etch.astype({"B": float})
        gappy.loc[3, "B"] = np.nan
        found = group_test(lm("y ~ A + B + C", gappy), ["B"])
        complete = gappy.dropna()
        expected = compare_models(lm("y ~ A + C", complete), lm("y ~ A + B + C", complete))
        assert {key: found[key] for key in expected} == pytest.approx(expected)

    def test_a_fit_from_the_statsmodels_formula_api(self, etch: pd.DataFrame) -> None:
        found = group_test(smf.ols("y ~ A * B * C", etch).fit(), ["B", "A:B", "B:C", "A:B:C"])
        assert found["ss"] == pytest.approx(2837.25)

    def test_a_categorical_main_effect_beside_its_interaction_tests_nothing(self, etch: pd.DataFrame) -> None:
        """Without ``C(gap)`` the interaction's columns span it, as R's ``update(m, . ~ . - gap)`` finds."""
        named = etch.rename(columns={"A": "gap", "B": "flow", "C": "power"})  # a column C hides patsy's C()
        with pytest.raises(ValueError, match="nothing to test"):
            group_test(lm("y ~ C(gap) * C(flow)", named), ["C(gap)"])

    def test_no_terms(self, etch: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="at least one term"):
            group_test(lm("y ~ A * B", etch), [])

    def test_a_term_the_model_does_not_have(self, etch: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match=r"no term \['C'\]; its terms are \['Intercept', 'A', 'B', 'A:B'\]"):
            group_test(lm("y ~ A * B", etch), ["A:B", "C"])

    def test_several_terms_in_one_name(self, etch: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="is not one term"):
            group_test(lm("y ~ A * B", etch), ["A * B"])

    def test_a_fit_made_without_a_formula(self, etch: pd.DataFrame) -> None:
        exog = np.column_stack([np.ones(len(etch)), etch[["A", "B"]].to_numpy(dtype=float)])
        with pytest.raises(TypeError, match="fitted from a formula"):
            group_test(OLS(etch["y"], exog).fit(), ["A"])


# Box and Draper (2007): Exercise 3.1, memory devices, y = log10 Y at x = -2, ..., 2.
MEMORY = pd.DataFrame({"x": [-2, -1, 0, 1, 2], "y": np.log10([1.55, 2.36, 3.93, 7.11, 13.52])})


class TestCompareToValues:
    """Stated coefficients tested together, and their joint confidence region (#789 B12, B15)."""

    @pytest.mark.parametrize(
        ("formula", "values", "ss", "about", "f"),
        [
            ("y ~ 1", {"Intercept": 0.5}, 6.75, 12.75, 2.25),  # Table 3.4: theta = 0.5
            ("y ~ z2", {"Intercept": 0.5, "z2": 1.0}, 6.69, 8.19, 2.23),  # Table 3.5
        ],
    )
    def test_box_and_draper_s_three_observations(
        self, formula: str, values: dict[str, float], ss: float, about: float, f: float
    ) -> None:
        runs = pd.DataFrame({"z2": [0.8, 0.2, -0.4], "y": [4, 1, 1]})
        found = compare_to_values(lm(formula, runs), values)
        assert (round(found["ss"], 2), round(found["ss_about_values"], 2), round(found["f"], 2)) == (ss, about, f)
        assert found["df"] == len(values)
        assert found["df_about_values"] == 3
        assert found["ss_about_values"] == pytest.approx(found["ss"] + found["ss_error"])

    def test_a_stated_line_against_the_fitted_one(self) -> None:
        """Exercise 3.1(h): 59.00 and 96.79 (x 10^4) on 2 and 5 df, F = 2.342 on 2 and 3 df, p = 0.244."""
        found = compare_to_values(lm("y ~ x", MEMORY), {"Intercept": 0.6, "x": 0.25})
        assert round(found["ss"] * 1e4, 2) == 59.00
        assert round(found["ms"] * 1e4, 2) == 29.50
        assert round(found["ss_about_values"] * 1e4, 2) == 96.79
        assert (round(found["f"], 3), round(found["p_value"], 3), found["df_error"]) == (2.342, 0.244, 3.0)

    def test_one_coefficient_is_the_square_of_its_t_test(self, filtration: pd.DataFrame) -> None:
        """Exercise 3.3 (F = 2.0 for theta = 8), and generally F = t^2 with t = (b - beta0) / se(b)."""
        assert compare_to_values(lm("y ~ 1", pd.DataFrame({"y": [11, 8, 9, 10, 7]})), {"Intercept": 8})["f"] == (
            pytest.approx(2.0)
        )
        fit = lm("y ~ A + B + C + D", filtration)
        found = compare_to_values(fit, {"C": 2.0})
        t = (fit._OLS.params["C"] - 2.0) / fit._OLS.bse["C"]
        assert found["f"] == pytest.approx(t**2)
        assert found["p_value"] == pytest.approx(2 * stats.t.sf(abs(t), fit._OLS.df_resid))
        assert "ss_about_values" not in found

    def test_the_test_agrees_with_statsmodels_for_coefficients_that_are_correlated(self, paint: pd.DataFrame) -> None:
        fit = smf.ols(f"{paint.columns[3]} ~ {' + '.join(paint.columns[:2])}", data=paint).fit()
        names = list(fit.params.index[1:])
        stated = dict(zip(reversed(names), (0.1, -0.3), strict=True))  # not in the model's order
        found = compare_to_values(fit, stated)
        expected = fit.f_test((np.eye(len(fit.params))[1:], [stated[name] for name in names]))
        assert found["f"] == pytest.approx(float(np.squeeze(expected.fvalue)))
        assert found["p_value"] == pytest.approx(float(expected.pvalue))
        assert found["estimates"] == {name: pytest.approx(fit.params[name]) for name in reversed(names)}
        block = fit.normalized_cov_params.loc[list(stated), list(stated)]
        np.testing.assert_allclose(found["region"]["matrix"].to_numpy(), np.linalg.inv(block))
        assert list(found["region"]["matrix"].index) == list(stated)

    def test_every_coefficient_stated_out_of_the_model_s_order(self) -> None:
        runs = pd.DataFrame({"z2": [0.8, 0.2, -0.4], "y": [4, 1, 1]})
        found = compare_to_values(lm("y ~ z2", runs), pd.Series({"z2": 1.0, "Intercept": 0.5}))
        assert (round(found["ss"], 2), round(found["ss_about_values"], 2)) == (6.69, 8.19)

    def test_a_weighted_fit_s_total_is_its_residual_plus_the_hypothesis(self) -> None:
        runs = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6.0], "y": [1.1, 2.3, 2.8, 4.2, 5.1, 5.7]})
        fit = smf.wls("y ~ x", runs, weights=[1, 2, 1, 4, 1, 2.0]).fit()
        found = compare_to_values(fit, {"Intercept": 0.0, "x": 1.0})
        assert found["ss_about_values"] == pytest.approx(found["ss"] + found["ss_error"])
        assert found["f"] == pytest.approx(float(np.squeeze(fit.f_test((np.eye(2), [0.0, 1.0])).fvalue)))

    def test_columns_in_very_different_units_are_not_taken_as_aliased(self) -> None:
        runs = pd.DataFrame([(p, c) for p in (1e5, 2e5, 3e5) for c in (1e-4, 2e-4, 3e-4)], columns=["P", "c"])
        runs["y"] = [5.1, 5.9, 7.2, 6.0, 7.1, 7.8, 6.4, 7.0, 8.3]
        fit = smf.ols("y ~ P + I(P ** 2) + c", runs).fit()
        found = compare_to_values(fit, {"c": 1e4})
        assert found["f"] == pytest.approx(float(np.squeeze(fit.f_test("c = 10000").fvalue)))

    def test_a_fit_made_from_arrays(self, filtration: pd.DataFrame) -> None:
        exog = np.column_stack([np.ones(len(filtration)), filtration["A"].to_numpy(dtype=float)])
        fit = OLS(filtration["y"].to_numpy(dtype=float), exog).fit()
        found = compare_to_values(fit, {"x1": 2.0})
        assert found["f"] == pytest.approx(((fit.params[1] - 2.0) / fit.bse[1]) ** 2)
        assert found["estimates"] == {"x1": pytest.approx(fit.params[1])}

    def test_the_joint_region_of_two_of_three_coefficients(self) -> None:
        """Exercise 7.6(c): the 90% region for beta1, beta2 is a circle of radius 0.084 about (b1, b2)."""
        runs = pd.DataFrame([(a, b) for b in (-1, 0, 1) for a in (-1, 0, 1)], columns=["x1", "x2"])
        runs["y"] = [2.57, 3.08, 3.5, 2.42, 2.79, 3.03, 2.07, 2.52, 2.95]
        found = compare_to_values(lm("y ~ x1 + x2", runs), {"x1": 0.0, "x2": 0.0}, alpha=0.10)
        region = found["region"]
        assert region["level"] == pytest.approx(0.9)
        np.testing.assert_allclose(region["matrix"].to_numpy(), 6 * np.eye(2), atol=1e-12)
        assert round(math.sqrt(region["bound"] / 6), 3) == 0.084
        # a point on the boundary is rejected at exactly alpha
        edge = found["estimates"] | {"x1": found["estimates"]["x1"] + math.sqrt(region["bound"] / 6)}
        assert compare_to_values(lm("y ~ x1 + x2", runs), edge)["p_value"] == pytest.approx(0.10)

    def test_the_bound_of_the_whole_coefficient_vector(self) -> None:
        """Exercise 3.4(f): p s^2 F(2, 4, 0.95) = 2(26.716)(6.944) = 371.04, which the book prints as 3.61."""
        runs = pd.DataFrame({"z1": [3, 4, 5, 6, 7, 8], "z2": [6, 4, 7, 3, 6, 4], "y": [176, 192, 262, 230, 308, 312]})
        found = compare_to_values(lm("y ~ z1 + z2 - 1", runs), {"z1": 0, "z2": 0})
        assert round(found["ms_error"], 3) == 26.716
        assert round(found["region"]["bound"], 2) == 371.04

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ({}, "at least one"),
            ({"z": 1.0}, "no coefficient"),
            ({"x": float("nan")}, "finite"),
        ],
    )
    def test_what_it_refuses(self, values: dict[str, float], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            compare_to_values(lm("y ~ x", MEMORY), values)

    @pytest.mark.filterwarnings("ignore:The design matrix is rank-deficient")  # statsmodels, fitting the aliased model
    def test_it_refuses_a_robust_covariance_and_a_fit_that_is_not_least_squares(self) -> None:
        with pytest.raises(ValueError, match="not a robust one"):
            compare_to_values(smf.ols("y ~ x", MEMORY).fit(cov_type="HC0"), {"x": 0.0})
        with pytest.raises(ValueError, match="least-squares fit"):
            compare_to_values(smf.quantreg("y ~ x", MEMORY).fit(), {"x": 0.0})

    def test_it_refuses_a_residual_of_0_here_and_in_compare_models(self) -> None:
        runs = pd.DataFrame({"x": [1.0, 2, 3], "y": [3.0, 3, 3]})
        with pytest.raises(ValueError, match="residual sum of squares is 0"):
            compare_to_values(lm("y ~ 1", runs), {"Intercept": 2.0})
        with pytest.raises(ValueError, match="residual sum of squares is 0"):
            compare_models(lm("y ~ 1", runs), lm("y ~ x", runs))

    def test_it_refuses_a_coefficient_stated_twice(self) -> None:
        with pytest.raises(ValueError, match="once"):
            compare_to_values(lm("y ~ x", MEMORY), pd.Series([0.0, 1.0], index=["x", "x"]))

    def test_it_refuses_an_alpha_outside_0_and_1_aliased_columns_and_no_residual(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            compare_to_values(lm("y ~ x", MEMORY), {"x": 0.0}, alpha=0.0)
        with pytest.raises(ValueError, match="alpha"):
            compare_to_values(lm("y ~ x", MEMORY), {"x": 0.0}, alpha=1.0)
        doubled = MEMORY.assign(w=2 * MEMORY["x"])
        with pytest.raises(ValueError, match="not independent"):
            compare_to_values(smf.ols("y ~ x + w", data=doubled).fit(), {"x": 0.0})
        with pytest.raises(ValueError, match="no residual"):
            compare_to_values(smf.ols("y ~ x + I(x**2) + I(x**3) + I(x**4)", data=MEMORY).fit(), {"x": 0.0})
