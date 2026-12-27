import inspect
import re
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.exceptions import NotFittedError

from process_improve import tool_safety
from process_improve.regression.methods import (
    OLS,
    multiple_linear_regression,
    repeated_median_slope,
    robust_regression,
)
from process_improve.regression.tools import (
    RobustRegressionInput,
    _default_n_boot,
    get_regression_tool_specs,
)
from process_improve.tool_safety import ToolInputInvalidError, safe_execute_tool_call
from process_improve.tool_spec import execute_tool_call
from tests._invariance import assert_unchanged, scale_column


@pytest.fixture
def repeated_median() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fixture for the repeated median slope calculation."""
    x = np.array([0, 1, 2, 3])
    y = np.array([5, 1, 6, 72])

    divzero_x = np.array([2, 2, 3, 4])
    divzero_y = np.array([0, 1, 2, 3])
    return x, y, divzero_x, divzero_y


def test__repeated_median(repeated_median: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
    """
    Test the repeated median slope calculation.

    (1-5)/1 ; (6-5)/2 ; (72-5)/3   => 0.5
    (1-5)/-1 ; (6-1)/1 ; (72-1)/3   => 5
    (5-6)/-2 ; (1-6)/1 ; (72-6)/2   => 5
    (5-72)/-3 ; (1-72)/-2 ; (6-72)/1   => something (23.67)
    -------
    overall median of (0.5, 5, 5 and something) is (5+5)/2 = 5
    """
    x, y, *_ = repeated_median
    assert repeated_median_slope(x, y) == 5.0


def test__repeated_median_catch_division_by_zero(
    repeated_median: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Ensure division by zero does not crash the algorithm."""
    *_, divzero_x, divzero_y = repeated_median
    assert repeated_median_slope(divzero_x, divzero_y) == 1.0


@pytest.fixture
def multiple_linear_regression_data() -> tuple[np.ndarray, np.ndarray]:
    """
    Verify the linear regression calculation matches the output from R.

    > x = c(0.019847603, 0.039695205, 0.059542808, 0.07939041, 0.099238013,
            0.119085616, 0.138933218)
    > y = c(0.2, 0.195089996, 0.284090012, 0.37808001, 0.46638, 0.561559975,
            0.652559996)
    > summary(lm(y~x))
    Call:
    lm(formula = y ~ x)
    Residuals:
            1         2         3         4         5         6         7
    0.052417 -0.033668 -0.025843 -0.013029 -0.005904  0.008101  0.017925
    Coefficients:
                Estimate Std. Error t value Pr(>|t|)
    (Intercept)  0.06641    0.02710   2.451   0.0579 .
    x            4.08993    0.30530  13.396 4.15e-05 ***
    ---
    Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    Residual standard error: 0.03206 on 5 degrees of freedom
    Multiple R-squared:  0.9729, Adjusted R-squared:  0.9675
    F-statistic: 179.5 on 1 and 5 DF,  p-value: 4.148e-05
    > confint(lm(y~x))
                    2.5 %    97.5 %
    (Intercept) -0.003253309 0.1360676
    x            3.305124756 4.8747402
    > max(residuals(lm(y~x)))
    [1] 0.05241749
    > min(residuals(lm(y~x)))
    [1] -0.03366786

    >hatvalues(lm(y~x))
    0.4642857 0.2857143 0.1785714 0.1428571 0.1785714 0.2857143 0.4642857

    > cooks.distance(model)
    1           2           3           4           5           6           7
    2.161740342 0.308710432 0.085960163 0.016051677 0.004486278 0.017871649 0.252805729

    > predict(lm(y~x), data.frame(x=c(0.019847603,0.138933218)), interval="predict")
            fit        lwr       upr
    1 0.1475825 0.04784391 0.2473211
    2 0.6346346 0.53489603 0.7343732
    """
    X = np.array(
        [
            0.019847603,
            0.039695205,
            0.059542808,
            0.07939041,
            0.099238013,
            0.119085616,
            0.138933218,
        ]
    ).reshape(7, 1)
    y = np.array([0.2, 0.195089996, 0.284090012, 0.37808001, 0.46638, 0.561559975, 0.652559996])
    return X, y


def test_inconsistent_sizes() -> None:
    """Dimension mismatches are rejected, and the saturated boundary case is characterized.

    These three shapes were listed as TODOs here for years while the test body asserted
    nothing at all. The behavior is correct; only the assertions were missing.
    """
    rng = np.random.default_rng(3)

    # Row mismatch: 5 rows of X against 7 of y.
    with pytest.raises(ValueError, match=r"X and y must have the same number of rows: got 5 and 7"):
        multiple_linear_regression(rng.normal(size=(5, 2)), rng.normal(size=7))

    # n = 5, k = 4 + intercept = 5: exactly saturated, so it fits, but there are no
    # residual degrees of freedom. R2 is 1 by construction and the standard errors are 0 / 0:
    # NaN, where they were infinite, so the coefficients carry no usable inference.
    with pytest.warns(RuntimeWarning, match=r"5 coefficients and 5 rows") as record:
        saturated = multiple_linear_regression(rng.normal(size=(5, 4)), rng.normal(size=5))

    assert len(record) == 1
    assert saturated["R2"] == pytest.approx(1.0)
    assert np.isnan(np.asarray(saturated["standard_errors"])).all()

    # n = 5, k = 5 + intercept = 6: more columns than rows, so it cannot be fitted.
    with pytest.raises(ValueError, match=r"N >= K"):
        multiple_linear_regression(rng.normal(size=(5, 5)), rng.normal(size=5))


def test_regression_model_with_intercept(multiple_linear_regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """Can we reproduce the R output for single column X.

    * model output
    * confidence intervals
    """
    X, y = multiple_linear_regression_data
    out = multiple_linear_regression(X, y, fit_intercept=True, na_rm=False)
    assert out["N"] == 7
    assert isinstance(out["intercept"], float)
    assert len(out["coefficients"]) == 1
    assert out["conf_intervals"].shape == (1, 2)
    assert out["conf_interval_intercept"].shape == (2,)

    assert out["SE"] == pytest.approx(0.03206, abs=1e-5)
    assert out["R2"] == pytest.approx(0.9729, rel=1e-5)
    assert out["intercept"] == pytest.approx(0.06641, abs=1e-5)
    assert out["coefficients"][0] == pytest.approx(4.08993, rel=1e-6)
    assert out["conf_intervals"][0] == pytest.approx([3.30512, 4.87474], rel=1e-5)
    assert out["conf_interval_intercept"] == pytest.approx([-0.003253309, 0.1360676], rel=1e-6)
    assert np.max(out["residuals"]) == pytest.approx(0.05241749, rel=1e-7)
    assert np.min(out["residuals"]) == pytest.approx(-0.03366786, rel=1e-7)

    # Residuals:
    #        1         2         3         4         5         6         7
    # 0.052417 -0.033668 -0.025843 -0.013029 -0.005904  0.008101  0.017925
    assert out["residuals"][0] == pytest.approx(0.052417, abs=1e-6)
    assert out["residuals"][1] == pytest.approx(-0.033668, abs=1e-6)
    assert out["residuals"][5] == pytest.approx(0.008101, abs=1e-6)
    assert out["residuals"][6] == pytest.approx(0.017925, abs=1e-6)

    # Hat values:
    # 0.4642857 0.2857143 0.1785714 0.1428571 0.1785714 0.2857143 0.4642857
    assert out["leverage"][0] == pytest.approx(0.4642857, abs=1e-6)
    assert out["leverage"][1] == pytest.approx(0.2857143, abs=1e-6)
    assert out["leverage"][2] == pytest.approx(0.1785714, abs=1e-6)
    assert out["leverage"][3] == pytest.approx(0.1428571, abs=1e-6)

    # Influence (Cook's D):
    # 2.161740342 0.308710432 0.085960163 0.016051677 0.004486278 0.017871649 0.252805729
    assert out["influence"][0] == pytest.approx(2.161740342, abs=1e-6)
    assert out["influence"][1] == pytest.approx(0.308710432, abs=1e-6)
    assert out["influence"][2] == pytest.approx(0.085960163, abs=1e-6)
    assert out["influence"][6] == pytest.approx(0.252805729, abs=1e-6)

    # Prediction interval at the extremes
    assert out["pi_range"][0, 1] == pytest.approx(0.04784391, abs=1e-8)
    assert out["pi_range"][0, 2] == pytest.approx(0.2473211, abs=1e-8)
    assert out["pi_range"][-1, 1] == pytest.approx(0.53489603, abs=1e-8)
    assert out["pi_range"][-1, 2] == pytest.approx(0.7343732, abs=1e-7)


def test__regression_model_no_intercept(multiple_linear_regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """Can  == pytest.approx( reproduce the R output for single rel 1E-9.

    > summary(lm(y~x+0))
    Call:
    lm(formula = y ~ x + 0)
    Residuals:
        Min        1Q    Median        3Q       Max
    -0.008637 -0.005542  0.000253  0.003448  0.105543
    Coefficients:
    Estimate Std. Error t value Pr(>|t|)
    x   4.7591     0.1849   25.74 2.27e-07 ***
    ---
    Signif. codes:  0 �***� 0.001 �**� 0.01 �*� 0.05 �.� 0.1 � � 1
    Residual standard error: 0.04343 on 6 degrees of freedom
    Multiple R-squared:  0.991, Adjusted R-squared:  0.9895
    F-statistic: 662.4 on 1 and 6 DF,  p-value: 2.268e-07
    > confint(lm(y~x+0))
        2.5 %  97.5 %
    x 4.306636 5.21157
    """
    X, y = multiple_linear_regression_data
    out = multiple_linear_regression(X, y, fit_intercept=False)

    assert len(out["coefficients"]) == 1
    assert out["conf_intervals"].shape == (1, 2)
    assert np.isnan(out["intercept"])

    assert out["SE"] == pytest.approx(0.04343, abs=1e-5)
    assert out["R2"] == pytest.approx(0.991, abs=1e-4)
    assert out["coefficients"][0] == pytest.approx(4.7591, rel=1e-6)
    assert out["conf_intervals"][0] == pytest.approx([4.306636, 5.21157], rel=1e-6)
    assert np.max(out["residuals"]) == pytest.approx(0.105543, abs=1e-6)
    assert np.min(out["residuals"]) == pytest.approx(-0.008637, abs=1e-6)


def test__regression_model_missing_values() -> None:
    """Test the regression model with missing values."""
    X, y = np.array([1, 2, 3, 4, 5]), np.array([2, np.nan, 4, np.nan, 9])
    out = multiple_linear_regression(X, y, na_rm=True, fit_intercept=True)
    assert out["intercept"] == pytest.approx(-0.25)
    assert out["coefficients"][0] == pytest.approx(1.75)
    assert out["SE"] == pytest.approx(1.225, abs=1e-3)
    assert out["R2"] == pytest.approx(0.9423, abs=1e-4)
    assert len(out["residuals"]) == 5  # not 3!
    assert out["residuals"] == pytest.approx([0.5, np.nan, -1.0, np.nan, 0.5], rel=1e-6, nan_ok=True)
    assert np.isnan(out["residuals"][1])
    assert np.isnan(out["residuals"][3])


def test_input_pandas(multiple_linear_regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """
    Pandas and Numpy inputs should be acceptable. Replicate a test used above, but with
    Pandas as the inputs.
    """
    x_, y_ = multiple_linear_regression_data
    x = pd.DataFrame(x_)
    y = pd.DataFrame(y_)
    out = multiple_linear_regression(x, y)
    assert out["SE"] == pytest.approx(0.03206, abs=1e-5)


def test_input_transposed_vector(multiple_linear_regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """
    Make the vector a column vector first.
    Also use a mix of Pandas (y) and Numpy (x).
    """
    X, y_ = multiple_linear_regression_data
    x = X.copy().T
    y = pd.DataFrame(y_)

    # There is a difference with a transposed array
    with pytest.raises(ValueError, match=r"N >= K: You need at least as many rows .*"):
        _ = multiple_linear_regression(x, y)


def test_input_one_data_point() -> None:
    """Cannot work: fit a line with 1 datapoint."""
    x = np.array([2])
    y = np.array([-5])
    out = multiple_linear_regression(x, y)
    assert out["N"] is None
    assert np.isnan(out["coefficients"])
    assert np.isnan(out["residuals"])


@pytest.fixture
def simple_robust_regression_data() -> tuple[np.ndarray, np.ndarray]:
    """
    Check the simple robust regression model.

    Validated against a data set where the values were calculated by hand/Excel. Can we reproduce the manually
    calculated output?

    # Check against R as well (results from the robust output below all agree well.)
    ---------------------------
    R version 3.6.0 (2019-04-26) -- "Planting of a Tree"
    Copyright (C) 2019 The R Foundation for Statistical Computing
    Platform: x86_64-w64-mingw32/x64 (64-bit)

    > x <- c(0.0599125391, 0.0998562289, 0.1397959245, 0.1797268338, 0.2496405722)
    > y <- c(0.2788299918, 0.4663000107, 0.6585199833, 0.8372399807, 1.1684000492)
    > model <- lm(y ~  x)
    > summary(model)

    Call:
    lm(formula = y ~ x)

    Residuals:
             1          2          3          4          5
    -0.0010087 -0.0005354  0.0047065 -0.0035104  0.0003479

    Coefficients:
                Estimate Std. Error t value Pr(>|t|)
    (Intercept) -0.0006424  0.0037744   -0.17    0.876
    x            4.6815091  0.0236153  198.24 2.83e-07
    ---
    Residual standard error: 0.003459 on 3 degrees of freedom
    Multiple R-squared:  0.9999, Adjusted R-squared:  0.9999
    F-statistic: 3.93e+04 on 1 and 3 DF,  p-value: 2.83e-07

    > confint(model)
                    2.5 %     97.5 %
    (Intercept) -0.01265427 0.01136939
    x            4.60635459 4.75666351

    """
    X = np.array(
        [
            0.0599125391,
            0.0998562289,
            0.1397959245,
            0.1797268338,
            0.2496405722,
        ]
    ).reshape(5, 1)
    y = np.array(
        [
            0.2788299918,
            0.4663000107,
            0.6585199833,
            0.8372399807,
            1.1684000492,
        ]
    )
    return X, y


def test_regression_simple_robust(simple_robust_regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """Tests the simple robust regression model.

    The intervals checked by hand are the least-squares ones, which the option keeps (#953).
    """
    X, y = simple_robust_regression_data
    out = robust_regression(X, y, intervals="least_squares")

    assert isinstance(out["intercept"], float)
    assert len(out["coefficients"]) == 1
    assert out["conf_interval_intercept"].shape == (2,)
    assert out["conf_intervals"].shape == (1, 2)

    assert out["SE"] == pytest.approx(0.003554009, abs=1e-10)
    assert out["R2"] == pytest.approx(0.999919429560, rel=1e-6)
    assert out["intercept"] == pytest.approx(-0.00218, abs=1e-5)
    assert out["coefficients"][0] == pytest.approx(4.69038, rel=1e-6)
    assert out["conf_intervals"][0] == pytest.approx([4.61316875, 4.76759488], rel=1e-8)
    assert out["conf_interval_intercept"] == pytest.approx([-0.0145235437, 0.0101581595], rel=1e-8)
    assert out["residuals"][0:5] == pytest.approx([0.0, 0.000118863, 0.005006413, -0.0035648, -0.000326859], abs=1e-9)


def test_robust_regression_t_value_is_populated(
    simple_robust_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """`t_value` holds the per-coefficient t-statistic, as in the OLS sibling.

    Regression test: the key was documented but only ever initialized to NaN,
    because the critical value was computed into a local variable, used for the
    interval widths, and never assigned back. This fails on the pre-fix code.
    """
    X, y = simple_robust_regression_data
    out = robust_regression(X, y, intervals="least_squares")

    assert np.all(np.isfinite(out["t_value"])), "t_value must be populated, not left as NaN"
    assert len(out["t_value"]) == len(out["coefficients"])

    # The documented meaning: coefficient divided by its standard error.
    assert out["t_value"][0] == pytest.approx(out["coefficients"][0] / out["standard_errors"][0], rel=1e-12)

    # It is NOT the critical value used to build the intervals: the interval
    # half-width divided by the standard error is that separate quantity.
    critical = (out["conf_intervals"][0][1] - out["coefficients"][0]) / out["standard_errors"][0]
    assert out["t_value"][0] != pytest.approx(critical, rel=1e-6)

    # The sibling function reports the same statistic under the same key, so
    # both are finite, one per coefficient, and consistent with coef / SE.
    ols_out = multiple_linear_regression(X.reshape(-1, 1), y)
    assert len(ols_out["t_value"]) == len(ols_out["coefficients"])
    assert ols_out["t_value"][0] == pytest.approx(ols_out["coefficients"][0] / ols_out["standard_errors"][0], rel=1e-6)


def test_robust_regression_t_value_nan_when_undefined() -> None:
    """`t_value` is NaN exactly where the standard error is undefined."""
    # No variation in x: the standard error cannot be formed.
    out = robust_regression(np.array([4.0, 4, 4, 4, 4]), np.array([1.0, 2, 3, 4, 5]))
    assert np.isnan(out["t_value"]).all()

    # Fewer than three usable observations: the degenerate early-return stub.
    stub = robust_regression(np.array([1.0, 2]), np.array([1.0, 2]))
    assert np.isnan(stub["t_value"]).all()


def test_simple_robust_regression_corner_case() -> None:
    """Tests some corner cases."""
    # No variation in x-space
    x = np.array([4, 4, 4, 4, 4])
    y = np.array([1, 2, 3, 4, 5])
    out = robust_regression(x, y)
    assert np.isnan(out["standard_error_intercept"])
    assert np.isnan(out["standard_errors"][0])
    assert np.isnan(out["conf_intervals"][0][0])
    assert np.isnan(out["conf_intervals"][0][1])


def test_simple_robust_regression_missing_values() -> None:
    """Test y length less than 2 because of nan values."""

    x = np.array([1, 2, 3, 4, 5])
    y = np.array([np.nan, np.nan, np.nan, np.nan, 1])
    out = robust_regression(x, y)
    assert np.isnan(out["standard_error_intercept"])
    assert np.isnan(out["standard_errors"][0])
    assert np.isnan(out["conf_intervals"][0][0])
    assert np.isnan(out["conf_intervals"][0][1])


class TestRobustRegressionPandasSeriesInput:
    """`robust_regression` accepts Series, and pairs them by position, not by index.

    Internally it does `pd.DataFrame(x.values)`, which drops the index and rebuilds a
    fresh `RangeIndex` on both vectors. That is the only correct reading of two
    independent measurement vectors, and it is worth pinning: the obvious alternative
    implementation, `pd.concat([x, y], axis=1)`, would align on the index instead and
    silently turn two disjoint indexes into a frame of NaN.
    """

    @staticmethod
    def _data() -> tuple[np.ndarray, np.ndarray]:
        x = np.array([1.0, 2, 3, 4, 5, 6, 7])
        y = 3.0 - 1.5 * x
        y[4] += 20.0  # one gross outlier, which the repeated median should ignore
        return x, y

    def test_series_gives_the_same_answer_as_ndarray(self) -> None:
        x, y = self._data()
        from_arrays = robust_regression(x, y, intervals="least_squares")
        from_series = robust_regression(
            pd.Series(x, name="dose"), pd.Series(y, name="response"), intervals="least_squares"
        )

        assert from_series["N"] == from_arrays["N"]
        assert from_series["coefficients"] == pytest.approx(from_arrays["coefficients"])
        assert from_series["intercept"] == pytest.approx(from_arrays["intercept"])
        assert from_series["residuals"] == pytest.approx(from_arrays["residuals"])
        assert from_series["coefficients"][0] == pytest.approx(-1.5)

    def test_disjoint_indexes_are_paired_by_position(self) -> None:
        """Index labels carry no meaning here; aligning on them would give all-NaN."""
        x, y = self._data()
        x_s = pd.Series(x, index=range(100, 107))
        y_s = pd.Series(y, index=range(7))
        assert not x_s.index.intersection(y_s.index).size  # nothing to align on

        out = robust_regression(x_s, y_s, intervals="least_squares")
        assert out["N"] == 7
        assert out["coefficients"][0] == pytest.approx(-1.5)

    def test_na_rm_drops_missing_rows_from_a_series(self) -> None:
        """`na_rm` sees Series gaps, and the surviving rows fit the same line."""
        x, y = self._data()
        y_with_gaps = pd.Series(y).copy()
        y_with_gaps.iloc[[1, 3]] = np.nan

        out = robust_regression(pd.Series(x), y_with_gaps, intervals="least_squares")
        assert out["N"] == 5
        assert out["coefficients"][0] == pytest.approx(-1.5)


def test_simple_regression_no_error() -> None:
    """Tests cases where there is perfect fit."""
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([9, 8, 7, 6, 5])
    robust = robust_regression(x, y)
    regular = multiple_linear_regression(x, y, fit_intercept=True)
    assert robust["influence"] == pytest.approx(regular["influence"])
    assert robust["influence"] == pytest.approx([0] * 5)
    assert robust["conf_intervals"][0] == pytest.approx(regular["conf_intervals"][0])
    assert robust["coefficients"] == pytest.approx(regular["coefficients"])


def test_simple_robust_regression_no_intercept(simple_robust_regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """Test simple robust regression with fit_intercept=False."""
    X, y = simple_robust_regression_data
    out = robust_regression(X.ravel(), y, fit_intercept=False, intervals="least_squares")

    # Basic structure checks
    assert out["intercept"] == 0.0  # Should be exactly 0.0, not None or np.nan
    assert len(out["coefficients"]) == 1
    assert out["conf_intervals"].shape == (1, 2)
    assert np.isnan(out["standard_error_intercept"])
    assert np.array_equal(out["conf_interval_intercept"], np.array([np.nan, np.nan]), equal_nan=True)
    assert out["k"] == 1  # Only one parameter (slope)

    # Fitted values should pass through origin
    assert out["fitted_values"][0] == out["coefficients"][0] * X.ravel()[0]

    # Check that residuals are calculated correctly
    expected_fitted = out["coefficients"][0] * X.ravel()
    assert out["fitted_values"] == pytest.approx(expected_fitted)
    assert out["residuals"] == pytest.approx(y - expected_fitted)

    # Leverage should be calculated using distance from origin
    x_vals = X.ravel()
    expected_leverage = np.power(x_vals, 2) / np.sum(x_vals**2)
    assert out["leverage"] == pytest.approx(expected_leverage)

    # Standard error should be calculated with df = n - 1
    n = len(x_vals)
    expected_df = n - 1
    residual_ssq = np.sum(out["residuals"] ** 2)
    expected_se = np.sqrt(residual_ssq / expected_df)
    assert out["SE"] == pytest.approx(expected_se)


def test_simple_robust_regression_compare_with_regular_no_intercept() -> None:
    """Compare simple robust regression with regular regression for no-intercept case."""
    # Use simple linear data where robust and regular should be similar
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([2, 4, 6, 8, 10])  # Perfect linear relationship through origin

    robust_out = robust_regression(x, y, fit_intercept=False)
    regular_out = multiple_linear_regression(x, y, fit_intercept=False)

    # Both should have intercept = 0 (robust) or np.nan (regular)
    assert robust_out["intercept"] == 0.0
    assert np.isnan(regular_out["intercept"])

    # Coefficients should be very close for this linear data
    assert robust_out["coefficients"][0] == pytest.approx(regular_out["coefficients"][0], rel=1e-3)

    # Both should have k=1 (one parameter)
    assert robust_out["k"] == 1
    assert regular_out["k"] == 1

    # Standard error calculations should use same degrees of freedom
    assert len(x) - robust_out["k"] == len(x) - regular_out["k"]


# -------------------------------------------------------------------------
# OLS class
# -------------------------------------------------------------------------


def test_ols_attributes_match_r(multiple_linear_regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """OLS().fit() should reproduce the R lm() reference values exactly."""
    X, y = multiple_linear_regression_data
    model = OLS().fit(X, y)

    assert model.is_fitted_
    assert model.n_samples_ == 7
    assert model.n_features_in_ == 1
    assert model.df_resid_ == 5
    assert model.df_model_ == 1
    assert model.intercept_ == pytest.approx(0.06641, abs=1e-5)
    assert model.coefficients_[0] == pytest.approx(4.08993, rel=1e-6)
    assert model.standard_error_intercept_ == pytest.approx(0.02710, abs=1e-5)
    assert model.standard_errors_[0] == pytest.approx(0.30530, abs=1e-5)
    assert model.t_value_intercept_ == pytest.approx(2.451, abs=1e-3)
    assert model.t_values_[0] == pytest.approx(13.396, abs=1e-3)
    assert model.p_value_intercept_ == pytest.approx(0.0579, abs=1e-4)
    assert model.p_values_[0] == pytest.approx(4.148e-05, rel=1e-3)
    assert model.r2_ == pytest.approx(0.9729, rel=1e-5)
    assert model.adj_r2_ == pytest.approx(0.9675, abs=1e-4)
    assert model.se_ == pytest.approx(0.03206, abs=1e-5)
    assert model.f_statistic_ == pytest.approx(179.5, rel=1e-3)
    assert model.f_pvalue_ == pytest.approx(4.148e-05, rel=1e-3)
    assert model.conf_intervals_[0] == pytest.approx([3.30512, 4.87474], rel=1e-5)
    assert model.conf_interval_intercept_ == pytest.approx([-0.003253309, 0.1360676], rel=1e-6)


def test_ols_summary_contains_r_style_blocks(
    multiple_linear_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """The summary should look like R's summary(lm(...)) output."""
    X, y = multiple_linear_regression_data
    model = OLS().fit(X, y)
    summary = model.summary()

    assert "Call:" in summary
    assert "Residuals:" in summary
    assert "Coefficients:" in summary
    assert "(Intercept)" in summary
    assert "Estimate" in summary
    assert "Std. Error" in summary
    assert "t value" in summary
    assert "Pr(>|t|)" in summary
    assert "Signif. codes" in summary
    assert "Residual standard error:" in summary
    assert "Multiple R-squared:" in summary
    assert "Adjusted R-squared:" in summary
    assert "F-statistic:" in summary

    # Significance codes should appear for the highly-significant slope.
    assert "***" in summary
    # repr should match summary when fitted.
    assert repr(model) == summary
    # str(model) is also the summary.
    assert str(model) == summary


def test_ols_unfitted_repr_is_sklearn_style() -> None:
    """An unfit model should show the default sklearn-style class repr (not the summary)."""
    model = OLS()
    text = repr(model)
    assert text.startswith("OLS(")
    # No fitted-only sections.
    assert "Coefficients:" not in text
    assert "Residual standard error" not in text

    # Non-default parameters appear in the sklearn repr.
    text_nondefault = repr(OLS(fit_intercept=False, conflevel=0.99))
    assert "fit_intercept=False" in text_nondefault
    assert "conflevel=0.99" in text_nondefault


def test_ols_predict_matches_fitted_values(
    multiple_linear_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """predict() on the training data should equal fitted_values_."""
    X, y = multiple_linear_regression_data
    model = OLS().fit(X, y)
    np.testing.assert_allclose(model.predict(X), model.fitted_values_, rtol=1e-12)

    # predict on a held-out grid follows intercept + slope * x.
    x_new = np.array([0.05, 0.10, 0.15]).reshape(-1, 1)
    expected = model.intercept_ + model.coefficients_[0] * x_new.ravel()
    np.testing.assert_allclose(model.predict(x_new), expected, rtol=1e-12)


def test_ols_predict_wrong_shape_raises(
    multiple_linear_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """predict() must reject an X whose feature count differs from fit (SEC-23)."""
    X, y = multiple_linear_regression_data
    model = OLS().fit(X, y)  # fitted with a single feature
    assert model.n_features_in_ == 1

    with pytest.raises(ValueError, match=r"X has 2 feature\(s\), but OLS was fitted with 1"):
        model.predict(np.ones((3, 2)))

    # The correct shape still returns finite predictions.
    good = model.predict(np.array([[0.05], [0.10]]))
    assert good.shape == (2,)
    assert np.all(np.isfinite(good))


@pytest.mark.parametrize("data", [None, ([1.0], [2.0])], ids=["never fitted", "fitted on one row"])
def test_ols_prediction_interval_refuses_a_model_that_is_not_fitted(data: tuple[list, list] | None) -> None:
    """It raises NotFittedError, as predict() does; an assert stood here, which python -O removes (#1169)."""
    model = OLS() if data is None else OLS().fit(np.array(data[0]), np.array(data[1]))
    with pytest.raises(NotFittedError, match=r"^OLS must be fitted before calling prediction_interval\(\)\.$"):
        model.prediction_interval(1.0)


def test_ols_prediction_interval_matches_pi_range_grid(
    multiple_linear_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """prediction_interval() on the pi_range_ grid reproduces the stored grid."""
    X, y = multiple_linear_regression_data
    model = OLS().fit(X, y)
    grid_x = model.pi_range_[:, 0]
    pi = model.prediction_interval(grid_x)
    np.testing.assert_allclose(pi.lower, model.pi_range_[:, 1], rtol=1e-9)
    np.testing.assert_allclose(pi.upper, model.pi_range_[:, 2], rtol=1e-9)


def test_ols_prediction_band_of_a_near_perfect_fit_has_zero_width() -> None:
    """A near-perfect fit still gets its pi_range_ grid, of zero width: it was NaN below a tiny se_ (#513)."""
    x = np.arange(1.0, 11.0)
    model = OLS().fit(x, 2.0 * x + 1.0)
    assert model.se_ < np.finfo(np.float32).eps

    grid = model.pi_range_
    assert isinstance(grid, np.ndarray)
    assert grid.shape == (50, 3)
    np.testing.assert_allclose(grid[:, 1], 2.0 * grid[:, 0] + 1.0, atol=1e-9)
    np.testing.assert_allclose(grid[:, 2], grid[:, 1], atol=1e-9)
    assert "pi_range" in model.to_dict()


def test_robust_regression_intervals_widen_with_an_outlier_the_slope_resists() -> None:
    """One outlier widens the least-squares intervals around the robust line, and not the bootstrap ones (#953)."""
    x = np.arange(1.0, 11.0)
    y = 2.0 * x + 1.0 + np.array([0.1, -0.1, 0.05, -0.05, 0.1, -0.1, 0.05, -0.05, 0.1, -0.1])
    with_outlier = y.copy()
    with_outlier[4] += 100.0

    def width(out: dict) -> float:
        return float(np.diff(out["conf_intervals"][0])[0])

    clean = robust_regression(x, y, intervals="bootstrap")
    dirty = robust_regression(x, with_outlier, intervals="bootstrap")
    assert dirty["coefficients"][0] == pytest.approx(clean["coefficients"][0], abs=0.02)
    # Resamples that draw the outlier twice or more out of ten points move the slope a little.
    assert width(dirty) < 3 * width(clean)

    clean_ls = robust_regression(x, y, intervals="least_squares")
    dirty_ls = robust_regression(x, with_outlier, intervals="least_squares")
    assert width(dirty_ls) > 100 * width(clean_ls)
    assert width(dirty_ls) > 50 * width(dirty)


def test_ols_prediction_interval_at_arbitrary_x(
    multiple_linear_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """prediction_interval() works at any x, including outside the training range."""
    X, y = multiple_linear_regression_data
    model = OLS().fit(X, y)
    x_new = np.array([-5.0, 0.0, 100.0])
    pi = model.prediction_interval(x_new)

    np.testing.assert_allclose(pi.predicted, model.predict(x_new.reshape(-1, 1)), rtol=1e-12)
    assert np.all(pi.lower < pi.predicted)
    assert np.all(pi.predicted < pi.upper)

    # A higher confidence level widens the interval.
    pi_99 = model.prediction_interval(x_new, conflevel=0.99)
    assert np.all((pi_99.upper - pi_99.lower) > (pi.upper - pi.lower))


def test_ols_prediction_interval_scalar_and_no_intercept(
    multiple_linear_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Scalar input is treated as one point, and no-intercept models are supported."""
    X, y = multiple_linear_regression_data

    # Scalar input.
    pi_scalar = OLS().fit(X, y).prediction_interval(0.12)
    assert pi_scalar.predicted.shape == (1,)
    assert pi_scalar.lower[0] < pi_scalar.upper[0]

    # No-intercept model.
    model = OLS(fit_intercept=False).fit(X, y)
    pi = model.prediction_interval(np.array([0.05, 0.10, 0.15]))
    assert pi.predicted.shape == (3,)
    assert np.all(pi.lower < pi.upper)


def test_ols_prediction_interval_multifeature() -> None:
    """prediction_interval() supports multi-feature models and single-point input."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    y = pd.Series(X["a"] * 2.0 - X["b"] + 0.5 + rng.normal(scale=0.1, size=40), name="y")
    model = OLS().fit(X, y)

    pi = model.prediction_interval([[0.0, 0.0], [1.0, -1.0]])
    assert pi.predicted.shape == (2,)
    assert np.all(pi.lower < pi.upper)

    # A bare 1-D array is treated as one multi-feature point.
    pi_single = model.prediction_interval(np.array([0.5, 0.5]))
    assert pi_single.predicted.shape == (1,)

    with pytest.raises(ValueError, match="feature"):
        model.prediction_interval([[1.0, 2.0, 3.0]])


def test_ols_no_intercept(multiple_linear_regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """OLS with fit_intercept=False should match R's summary(lm(y~x+0))."""
    X, y = multiple_linear_regression_data
    model = OLS(fit_intercept=False).fit(X, y)

    assert np.isnan(model.intercept_)
    assert len(model.coefficients_) == 1
    assert model.coefficients_[0] == pytest.approx(4.7591, rel=1e-6)
    assert model.se_ == pytest.approx(0.04343, abs=1e-5)
    assert model.r2_ == pytest.approx(0.991, abs=1e-4)

    summary = model.summary()
    assert "(Intercept)" not in summary
    assert "+ 0" in summary  # formula shows no-intercept form


def test_ols_to_dict_matches_legacy_function(
    multiple_linear_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """OLS.to_dict() must return the same dict as multiple_linear_regression()."""
    X, y = multiple_linear_regression_data
    expected = multiple_linear_regression(X, y, fit_intercept=True, na_rm=False)
    got = OLS(na_rm=False).fit(X, y).to_dict()

    assert got["N"] == expected["N"]
    assert got["intercept"] == pytest.approx(expected["intercept"])
    np.testing.assert_allclose(got["coefficients"], expected["coefficients"])
    np.testing.assert_allclose(got["standard_errors"], expected["standard_errors"])
    assert got["R2"] == pytest.approx(expected["R2"])
    assert got["SE"] == pytest.approx(expected["SE"])


def test_ols_pandas_dataframe_with_named_columns() -> None:
    """Feature names from a DataFrame should appear in the summary's formula and coefficient table."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.standard_normal((40, 2)), columns=["temperature", "pressure"])
    y = pd.Series(X["temperature"] * 2 - X["pressure"] + 0.5 + 0.1 * rng.standard_normal(40), name="yield")

    model = OLS().fit(X, y)
    summary = model.summary()

    assert "yield ~ temperature + pressure" in summary
    assert "temperature" in summary
    assert "pressure" in summary
    assert model.feature_names_in_ == ["temperature", "pressure"]
    assert model.target_name_ == "yield"


def test_ols_fit_with_non_default_pandas_index() -> None:
    """A DataFrame/Series whose index is not 0..N-1 must still fit.

    Regression test: ``y`` was rebuilt with a fresh RangeIndex while ``X`` kept
    its original index, so statsmodels rejected the design matrix with
    "The indices for endog and exog are not aligned".
    """
    rng = np.random.default_rng(7)
    n = 30
    # A non-default index: e.g. the rows survived a filter on a larger frame.
    odd_index = pd.Index(range(100, 100 + 2 * n, 2))
    X = pd.DataFrame(rng.standard_normal((n, 2)), columns=["a", "b"], index=odd_index)
    y = pd.Series(X["a"] * 1.5 - X["b"] + 0.3 + 0.05 * rng.standard_normal(n), index=odd_index, name="resp")

    model = OLS().fit(X, y)
    assert model.is_fitted_ is True

    # A DatetimeIndex is another common non-default index.
    date_index = pd.date_range("2024-01-01", periods=n, freq="D")
    X_dt = X.set_axis(date_index, axis=0)
    y_dt = y.set_axis(date_index, axis=0)
    model_dt = OLS().fit(X_dt, y_dt)
    assert model_dt.is_fitted_ is True

    # The index must not change the fitted result: same data, default index.
    model_plain = OLS().fit(X.reset_index(drop=True), y.reset_index(drop=True))
    np.testing.assert_allclose(model.coefficients_, model_plain.coefficients_, rtol=1e-12)
    np.testing.assert_allclose(model.intercept_, model_plain.intercept_, rtol=1e-12)

    # na_rm path also reindexes X internally; a non-default index must work there too.
    X_na = X.copy()
    X_na.iloc[3, 0] = np.nan
    model_na = OLS(na_rm=True).fit(X_na, y)
    assert model_na.is_fitted_ is True
    assert model_na.n_samples_ == n - 1


def test_ols_handles_insufficient_data() -> None:
    """A fit with 1 datapoint should mark the model as unfit but not raise."""
    model = OLS().fit(np.array([2.0]), np.array([5.0]))
    assert model.is_fitted_ is False
    # Summary returns a graceful message rather than crashing.
    assert "not been fitted" in model.summary()


def test_ols_predict_accepts_dataframe_series_and_1d_numpy() -> None:
    """predict() should accept pandas DataFrame / Series and 1-D numpy arrays."""
    rng = np.random.default_rng(11)
    X_df = pd.DataFrame(rng.standard_normal((30, 2)), columns=["a", "b"])
    y = X_df @ [1.0, -1.0] + 0.5 * rng.standard_normal(30)
    model = OLS().fit(X_df, y)

    # DataFrame input
    pred_df = model.predict(X_df)
    np.testing.assert_allclose(pred_df, model.fitted_values_, rtol=1e-12)

    # 1-D numpy input on a single-feature model
    X1d_train = rng.standard_normal(30)
    y1d = 2.0 * X1d_train + 0.1 * rng.standard_normal(30)
    m1 = OLS().fit(X1d_train, y1d)
    pred_1d = m1.predict(np.array([0.1, 0.5, -0.2]))
    expected = m1.intercept_ + m1.coefficients_[0] * np.array([0.1, 0.5, -0.2])
    np.testing.assert_allclose(pred_1d, expected, rtol=1e-12)

    # pd.Series input
    pred_series = m1.predict(pd.Series([0.1, 0.5, -0.2]))
    np.testing.assert_allclose(pred_series, expected, rtol=1e-12)


def test_ols_summary_with_nonsignificant_coefficient() -> None:
    """The summary should render rows for non-significant coefficients without crashing."""
    rng = np.random.default_rng(2)
    # Pure noise: neither slope is meaningfully different from zero.
    X = pd.DataFrame(rng.standard_normal((20, 2)), columns=["x1", "x2"])
    y = pd.Series(rng.standard_normal(20), name="noise")
    model = OLS().fit(X, y)
    summary = model.summary()

    assert "x1" in summary
    assert "x2" in summary
    # All rows should be present even when no coefficient hits the *** threshold.
    assert summary.count("\n") > 5


def test_ols_missing_values_preserve_residual_shape() -> None:
    """Residuals should preserve the original y shape with NaN at dropped rows."""
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, np.nan, 4.0, np.nan, 9.0])
    model = OLS(na_rm=True).fit(X, y)

    assert model.is_fitted_
    assert len(model.residuals_) == 5  # original length
    assert np.isnan(model.residuals_[1])
    assert np.isnan(model.residuals_[3])
    assert model.intercept_ == pytest.approx(-0.25)
    assert model.coefficients_[0] == pytest.approx(1.75)


def test_ols_names_a_series_predictor_after_the_series() -> None:
    """A Series predictor keeps its name in the model (or is called x1 without one), and fits as an array does."""
    rng = np.random.default_rng(4)
    x = np.arange(10.0)
    y = 2.0 * x + 1.0 + rng.normal(scale=0.1, size=10)
    named = OLS().fit(pd.Series(x, name="t"), y)
    unnamed = OLS().fit(pd.Series(x), y)
    plain = OLS().fit(x, y)

    assert (named.feature_names_in_, unnamed.feature_names_in_) == (["t"], ["x1"])
    assert "formula: y ~ t" in named.summary()
    np.testing.assert_allclose(named.coefficients_, plain.coefficients_)
    assert named.intercept_ == pytest.approx(plain.intercept_)


@pytest.mark.parametrize("model", ["intercept", "origin", "a constant among the columns"])
def test_ols_reports_one_r_squared_the_one_of_statsmodels(model: str) -> None:
    """Without an intercept, y = 53 + 2x gave an R-squared of 0.86, and beside it 28.4 and -18.9."""
    rng = np.random.default_rng(9)
    x = np.linspace(0, 10, 30)
    y = 53 + 2 * x + rng.normal(size=30)
    X = np.column_stack([x, np.full(30, 7.0)]) if model == "a constant among the columns" else x
    expected = sm.OLS(y, sm.add_constant(x) if model == "intercept" else X).fit()
    found = multiple_linear_regression(X, y, fit_intercept=model == "intercept")
    for name in ("R2", "R2_regression_based", "R2_residual_based"):
        assert found[name] == pytest.approx(expected.rsquared, rel=1e-9), name
    by_hand = 1 - np.sum(expected.resid**2) / np.sum((y - (0 if model == "origin" else y.mean())) ** 2)
    assert found["R2"] == pytest.approx(by_hand, rel=1e-9)


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_ols_with_as_many_rows_as_coefficients_solves_them_and_says_what_it_cannot_estimate(
    fit_intercept: bool,
) -> None:
    """The coefficients solve the equations, and nothing that rests on the error is given a value, or infinity."""
    rng = np.random.default_rng(2)
    k = 4
    X, y = rng.normal(size=(k, k - fit_intercept)), rng.normal(size=k)
    with pytest.warns(RuntimeWarning, match=r"^The fit has 4 coefficients and 4 rows") as record:
        model = OLS(fit_intercept=fit_intercept).fit(X, y)
    assert [w.filename for w in record] == [__file__], "one warning, and none of NumPy's"
    solved = np.linalg.solve(np.column_stack([np.ones(k), X]) if fit_intercept else X, y)
    np.testing.assert_allclose(model.coefficients_, solved[int(fit_intercept) :])
    np.testing.assert_allclose(model.predict(X), y)
    assert (model.r2_, model.df_resid_) == (pytest.approx(1.0), 0)
    for name in ("standard_errors_", "t_values_", "p_values_", "conf_intervals_", "conf_interval_intercept_"):
        assert np.isnan(getattr(model, name)).all(), name
    for name in ("standard_error_intercept_", "adj_r2_", "se_", "f_statistic_", "f_pvalue_"):
        assert np.isnan(getattr(model, name)), name
    interval = model.prediction_interval(X)
    assert np.isnan([interval["lower"], interval["upper"]]).all()


def test_ols_summary_says_when_the_f_statistic_is_not_available() -> None:
    """A line through two points has no residual degrees of freedom, so there is no F-test to quote."""
    with pytest.warns(RuntimeWarning, match="none is left to estimate the error from"):
        model = OLS().fit([1.0, 2.0], [1.0, 3.0])
    assert model.is_fitted_
    assert "F-statistic: not available" in model.summary().splitlines()


@pytest.mark.parametrize(
    ("helper", "value", "expected"),
    [
        (OLS._signif_code, np.nan, " "),
        (OLS._signif_code, 0.005, "** "),
        (OLS._signif_code, 0.02, "*  "),
        (OLS._fmt_number, np.nan, "       NaN"),
        (OLS._fmt_number, 0.0, "   0.00000"),
        (OLS._fmt_pvalue, np.nan, "       NaN"),
    ],
    ids=[
        "code-for-no-p-value",
        "code-below-1-percent",
        "code-below-5-percent",
        "number-missing",
        "number-zero",
        "p-value-missing",
    ],
)
def test_ols_summary_cells_follow_rs_layout(helper: Callable[[float], str], value: float, expected: str) -> None:
    """Significance codes and number cells read as R's summary(lm()) prints them, NaN included."""
    assert helper(value) == expected


def test_robust_regression_keeps_incomplete_rows_when_na_rm_is_false() -> None:
    """With na_rm=False an incomplete row stays in: N counts it, and R2 and SE come out NaN.

    The slope and intercept do not move, because the repeated median and the median
    intercept skip an incomplete pair on their own.
    """
    x = np.arange(10.0)
    y = 2.0 * x + 1.0 + np.random.default_rng(0).normal(scale=0.1, size=10)
    x[3] = np.nan
    kept = robust_regression(x, y, na_rm=False, intervals="least_squares")
    dropped = robust_regression(x, y, intervals="least_squares")

    assert (kept["N"], dropped["N"]) == (10, 9)
    assert kept["coefficients"][0] == pytest.approx(dropped["coefficients"][0])
    assert kept["intercept"] == pytest.approx(dropped["intercept"])
    assert np.isnan(kept["R2"])
    assert np.isnan(kept["SE"])


def test_repeated_median_nowarn_accepts_two_points() -> None:
    """With nowarn=True two points are enough: the slope is that of the line through them."""
    with pytest.raises(ValueError, match="More than two samples"):
        repeated_median_slope(np.array([0.0, 1.0]), np.array([1.0, 3.0]))
    assert repeated_median_slope(np.array([0.0, 1.0]), np.array([1.0, 3.0]), nowarn=True) == pytest.approx(2.0)


def test_the_old_simple_robust_regression_name_says_what_replaced_it() -> None:
    """The renamed function points to its new name and import, rather than a bare missing attribute."""
    from process_improve.regression import _robust_regression

    with pytest.raises(
        AttributeError,
        match=(
            r"^'simple_robust_regression' has been renamed to 'robust_regression'\. "
            r"Use: from process_improve\.regression\.methods import robust_regression$"
        ),
    ):
        _ = _robust_regression.simple_robust_regression


# ---------------------------------------------------------------------------
# Agent-tool wrappers: process_improve.regression.tools
# ---------------------------------------------------------------------------


def test_robust_regression_tool_recovers_known_line() -> None:
    """The wrapper should recover the slope/intercept of an exact line."""
    rng = np.random.default_rng(11)
    x = list(np.arange(0.0, 10.0, 0.1))
    y = [2.0 * xi + 1.0 + 0.01 * float(rng.standard_normal()) for xi in x]
    result = execute_tool_call("robust_regression", {"x": x, "y": y})

    assert "error" not in result
    assert result["slope"] == pytest.approx(2.0, abs=0.05)
    assert result["intercept"] == pytest.approx(1.0, abs=0.1)
    assert result["n"] == len(x)
    assert result["r2"] > 0.99
    assert result["confidence_level"] == 0.95
    assert len(result["fitted_values"]) == len(x)
    assert len(result["residuals"]) == len(x)
    # Confidence interval and prediction intervals should be present and well-shaped.
    assert "slope_confidence_interval" in result
    assert "prediction_interval_x" in result
    assert "prediction_interval_lower" in result
    assert "prediction_interval_upper" in result
    assert (
        len(result["prediction_interval_x"])
        == len(result["prediction_interval_lower"])
        == len(result["prediction_interval_upper"])
    )


def test_robust_regression_tool_no_intercept() -> None:
    """fit_intercept=False forces the line through the origin."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [3.0, 6.0, 9.0, 12.0, 15.0, 18.0]
    result = execute_tool_call(
        "robust_regression",
        {"x": x, "y": y, "fit_intercept": False, "confidence_level": 0.99},
    )

    assert "error" not in result
    assert result["slope"] == pytest.approx(3.0, abs=1e-6)
    assert result["intercept"] == pytest.approx(0.0, abs=1e-6)
    assert result["confidence_level"] == 0.99


def test_robust_regression_tool_returns_error_on_mismatched_lengths() -> None:
    """Length-mismatched inputs (both above the pydantic min_length) surface as an error dict."""
    result = execute_tool_call(
        "robust_regression",
        {"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0]},
    )
    assert "error" in result


def test_robust_regression_tool_refuses_more_points_than_it_fits_in_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Above 1,500 points a hosted call is refused by the input contract, before a worker starts, and says why.

    At 5,000 points the call took 31 s in-process and timed out (#1130).
    """

    def no_worker(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a worker was started")

    monkeypatch.setattr(tool_safety, "_create_pool", no_worker)
    x = np.arange(5_000.0).tolist()
    with pytest.raises(
        ToolInputInvalidError,
        match=(
            r"robust_regression fits at most 1,500 points as a tool; got 5,000\. Each bootstrap resample refits "
            r"the repeated median.*Fit a random sample of 1,500 points"
        ),
    ):
        safe_execute_tool_call("robust_regression", {"x": x, "y": x})


def test_robust_regression_tool_states_its_limit_and_accepts_it() -> None:
    """The schema an agent reads gives the limit, and a call of exactly that size passes the contract."""
    spec = next(s for s in get_regression_tool_specs() if s["name"] == "robust_regression")
    properties = spec["input_schema"]["properties"]
    assert properties["x"]["maxItems"] == properties["y"]["maxItems"] == 1_500
    assert "at most 1,500 points" in spec["description"]

    x = np.arange(1_500.0).tolist()
    assert len(RobustRegressionInput.model_validate({"x": x, "y": x}).x) == 1_500


def test_robust_regression_tool_refuses_more_resamples_than_fit_in_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit n_boot counts toward the work the contract allows, and the refusal says what to lower.

    999 resamples of 1,500 points took about 26 s and timed out, although the points passed (#1169).
    """

    def no_worker(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a worker was started")

    monkeypatch.setattr(tool_safety, "_create_pool", no_worker)
    x = np.arange(1_500.0).tolist()
    with pytest.raises(
        ToolInputInvalidError,
        match=(
            r"robust_regression draws at most 39 bootstrap resamples of 1,500 points as a tool; got n_boot=999\. "
            r"Each resample refits the repeated median.*Pass n_boot=39 or fewer"
        ),
    ):
        safe_execute_tool_call("robust_regression", {"x": x, "y": x, "n_boot": 999})


@pytest.mark.parametrize(
    ("n_points", "most"),
    [(1_500, 39), (1_000, 89), (301, 992), (300, 999), (3, 1_000)],
)
def test_robust_regression_tool_takes_resamples_up_to_the_work_of_its_default_at_the_limit(
    n_points: int, most: int
) -> None:
    """(n_boot + 1) fits of n_points ** 2 slopes may not exceed the fit and 39 resamples of 1,500 points."""
    x = np.arange(float(n_points)).tolist()
    assert RobustRegressionInput.model_validate({"x": x, "y": x, "n_boot": most}).n_boot == most
    if most < 1_000:
        with pytest.raises(ValueError, match=rf"at most {most:,} bootstrap resamples of {n_points:,} points"):
            RobustRegressionInput.model_validate({"x": x, "y": x, "n_boot": most + 1})


@pytest.mark.parametrize("n_points", [3, 197, 198, 500, 1_000, 1_001, 1_499, 1_500])
def test_robust_regression_tool_takes_its_own_default_resamples(n_points: int) -> None:
    """The default for any number of points the tool fits is within the work it allows."""
    x = np.arange(float(n_points)).tolist()
    n_boot = _default_n_boot(n_points)
    assert RobustRegressionInput.model_validate({"x": x, "y": x, "n_boot": n_boot}).n_boot == n_boot


def test_robust_regression_tool_needs_three_complete_pairs() -> None:
    """Three values that leave two complete pairs have no line to fit, and the error says so.

    The fit returns its empty result in that case, and the tool used to fail while
    formatting it, with "'float' object is not iterable".
    """
    result = execute_tool_call("robust_regression", {"x": [1.0, 2.0, float("nan")], "y": [1.0, 2.0, 3.0]})
    assert result == {"error": "robust_regression needs at least three complete (x, y) pairs to fit a line."}


def test_repeated_median_tool_matches_underlying_method() -> None:
    """The wrapper's slope must match the underlying repeated_median_slope."""
    rng = np.random.default_rng(13)
    x = np.linspace(0.0, 10.0, 50)
    y = 1.5 * x - 4.0 + rng.standard_normal(50) * 0.05
    result = execute_tool_call("repeated_median", {"x": list(x), "y": list(y)})

    assert "error" not in result
    assert result["n"] == len(x)
    assert result["slope"] == pytest.approx(repeated_median_slope(x, y), rel=1e-9)


def test_repeated_median_tool_returns_error_on_bad_input() -> None:
    """Non-numeric input is rejected by the pydantic contract."""
    with pytest.raises(ToolInputInvalidError):
        execute_tool_call("repeated_median", {"x": ["a", "b"], "y": [1.0, 2.0]})


def test_repeated_median_tool_reports_the_methods_error() -> None:
    """Input the contract accepts but the method refuses comes back as the method's message."""
    result = execute_tool_call("repeated_median", {"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0]})
    assert result == {"error": "Vectors x and y must have the same length."}


def test_get_regression_tool_specs_lists_both_tools() -> None:
    """The module-level convenience returns both registered specs."""
    specs = get_regression_tool_specs()
    names = {spec.get("name") for spec in specs}
    assert {"robust_regression", "repeated_median"}.issubset(names)


class TestLeverageAndInfluence:
    """`leverage_` and `influence_` hold for any number of predictors (#545).

    Both used to be computed only for a single predictor with an intercept, and to
    hold a lone ``nan`` otherwise, which is silent when a reader applies the
    single-predictor recipe to a multiple regression. They now come from the
    hat-matrix diagonal of the fitted model matrix, so they are defined wherever
    the model is, and agree with the reference implementation in statsmodels.
    """

    @staticmethod
    def _reference(X: pd.DataFrame, y: pd.Series, *, fit_intercept: bool) -> tuple[np.ndarray, np.ndarray]:
        sm = pytest.importorskip("statsmodels.api")
        from statsmodels.stats.outliers_influence import OLSInfluence

        exog = sm.add_constant(X) if fit_intercept else X
        influence = OLSInfluence(sm.OLS(y, exog).fit())
        return np.asarray(influence.hat_matrix_diag), np.asarray(influence.cooks_distance[0])

    @pytest.fixture
    def data(self) -> tuple[pd.DataFrame, pd.Series]:
        rng = np.random.default_rng(7)
        n = 40
        X = pd.DataFrame(
            {"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)},
        )
        X.loc[0, "a"] = 6.0  # one high-leverage row, so the test has something to detect
        y = pd.Series(2.0 + 3.0 * X["a"] - 1.5 * X["b"] + rng.normal(scale=0.4, size=n), name="y")
        return X, y

    @pytest.mark.parametrize("columns", [["a"], ["a", "b"], ["a", "b", "c"]])
    def test_matches_statsmodels_with_intercept(self, data: tuple[pd.DataFrame, pd.Series], columns: list[str]) -> None:
        X, y = data
        model = OLS().fit(X[columns], y)
        hat, cooks = self._reference(X[columns], y, fit_intercept=True)
        assert model.leverage_ == pytest.approx(hat)
        assert model.influence_ == pytest.approx(cooks)

    def test_matches_statsmodels_without_intercept(self, data: tuple[pd.DataFrame, pd.Series]) -> None:
        X, y = data
        model = OLS(fit_intercept=False).fit(X[["a", "b"]], y)
        hat, cooks = self._reference(X[["a", "b"]], y, fit_intercept=False)
        assert model.leverage_ == pytest.approx(hat)
        assert model.influence_ == pytest.approx(cooks)

    def test_leverage_sums_to_the_parameter_count(self, data: tuple[pd.DataFrame, pd.Series]) -> None:
        """A property of the hat matrix: its trace is the number of parameters."""
        X, y = data
        model = OLS().fit(X, y)
        assert float(np.sum(model.leverage_)) == pytest.approx(4.0)  # intercept plus three predictors
        assert model.leverage_.shape == (len(y),)
        assert model.influence_.shape == (len(y),)

    def test_high_leverage_row_is_flagged(self, data: tuple[pd.DataFrame, pd.Series]) -> None:
        X, y = data
        model = OLS().fit(X, y)
        assert int(np.argmax(model.leverage_)) == 0
        assert model.leverage_[0] > 4.0 / len(y)  # above the 2k/n rule of thumb

    def test_saturated_fit_reports_zero_influence(self) -> None:
        """With as many parameters as rows there is no residual to redistribute."""
        X = pd.DataFrame({"a": [0.0, 1.0, 2.0]})
        y = pd.Series([1.0, 3.0, 2.0])
        model = OLS().fit(pd.concat([X, X**2], axis=1).set_axis(["a", "a2"], axis=1), y)
        assert np.all(np.isfinite(model.leverage_))
        assert model.influence_ == pytest.approx(np.zeros(3))

    @pytest.mark.parametrize(("column", "factor"), [("y", 1e-12), ("y", 1e-6), ("y", 1e6), ("a", 1e-6), ("a", 1e6)])
    def test_cooks_distance_does_not_depend_on_the_units(
        self, data: tuple[pd.DataFrame, pd.Series], column: str, factor: float
    ) -> None:
        """It was zero for every row when the residual standard error was below 1.2e-7 (UNI-22, #1972)."""
        X, y = data
        names = list(X.columns)

        def distances(table: pd.DataFrame) -> np.ndarray:
            return OLS().fit(table[names], table["y"]).influence_

        runs = X.assign(y=y)
        assert_unchanged(distances, runs, scale_column(runs, column, factor), rtol=1e-6)
        _, cooks = self._reference(X, y, fit_intercept=True)
        assert distances(scale_column(runs, column, factor)) == pytest.approx(cooks)

    def test_cooks_distance_of_a_small_noise_on_a_large_response(self) -> None:
        """Noise of 1e-9 of the response is noise, not rounding error."""
        x = np.arange(1.0, 21.0)
        y = 1e6 + x + 1e-3 * np.random.default_rng(1).normal(size=20)
        _, cooks = self._reference(pd.DataFrame({"a": x}), pd.Series(y), fit_intercept=True)
        assert cooks.max() > 0.1
        assert OLS().fit(x, y).influence_ == pytest.approx(cooks, rel=1e-4)

    @pytest.mark.parametrize("factor", [1e-12, 1.0, 1e12])
    def test_an_exact_fit_reports_zero_influence_in_any_units(self, factor: float) -> None:
        """The columns 1, x, x^2, x^3 are ill-conditioned, so the residuals of an exact fit are not that small."""
        x = np.linspace(1.0, 100.0, 40)
        X = pd.DataFrame({"x": x, "x2": x**2, "x3": x**3})
        y = pd.Series(3.0 + 2.0 * x - 0.7 * x**2 + 0.1 * x**3) * factor
        assert np.array_equal(OLS().fit(X, y).influence_, np.zeros(40))

    def test_one_row_at_leverage_one_does_not_blank_the_others(self) -> None:
        """A single determined row reads zero; the rest keep their own values.

        An indicator column that is on for exactly one row fits that row exactly, so its
        leverage is 1 and its Cook's distance is not defined by the usual ratio. That is
        a property of that row, not of the fit, so the other rows still report.
        """
        rng = np.random.default_rng(3)
        n = 12
        X = pd.DataFrame({"a": rng.normal(size=n), "only_row_0": np.eye(n)[0]})
        y = pd.Series(rng.normal(size=n))
        model = OLS().fit(X, y)
        assert model.leverage_[0] == pytest.approx(1.0)
        assert model.influence_[0] == 0.0
        assert np.count_nonzero(model.influence_[1:]) == n - 1
        assert np.all(np.isfinite(model.influence_))


class TestRepeatedMedianSlopeMissingValues:
    """NaN handling in `repeated_median_slope`. Regression tests for #558.

    Non-finite pairs are dropped pairwise before any slope is formed. Previously the
    inner `np.nanmedian` received an all-NaN list for every point whose `y` was
    missing: it warned and returned NaN, and the outer median then quietly dropped
    those entries, so the slope came from whichever points happened to be clean.
    """

    def test_clean_input_is_unaffected(self) -> None:
        slope = repeated_median_slope(np.array([0.0, 1, 2, 3]), np.array([5.0, 5.5, 6, 6.5]))
        assert slope == pytest.approx(0.5)

    def test_nan_pairs_are_dropped_without_warning(self) -> None:
        """A NaN in y drops that pair; no RuntimeWarning escapes."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            slope = repeated_median_slope(np.array([0.0, 1, 2, 3]), np.array([5.0, np.nan, 6, 72]))

        assert np.isfinite(slope)

    def test_too_few_finite_pairs_raises(self) -> None:
        with pytest.raises(ValueError, match=r"at least 3 finite \(x, y\) pairs; got 2 of 4"):
            repeated_median_slope(np.array([0.0, 1, 2, 3]), np.array([5.0, np.nan, np.nan, 6]))

    def test_all_missing_raises_rather_than_returning_nan(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(ValueError, match=r"got 0 of 4"):
                repeated_median_slope(np.array([0.0, 1, 2, 3]), np.full(4, np.nan))

    def test_infinities_are_treated_as_non_finite(self) -> None:
        with pytest.raises(ValueError, match=r"got 2 of 4"):
            repeated_median_slope(np.array([0.0, 1, 2, 3]), np.array([5.0, np.inf, -np.inf, 6]))

    def test_pandas_series_input(self) -> None:
        """Series inputs reach the finite mask as arrays, after the internal coercion."""
        slope = repeated_median_slope(pd.Series([0.0, 1, 2, 3]), pd.Series([5.0, 5.5, 6, 6.5]))
        assert slope == pytest.approx(0.5)

    def test_all_equal_x_still_returns_nan_without_warning(self) -> None:
        """The documented degenerate case: no slope is defined anywhere."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            slope = repeated_median_slope(np.array([2.0, 2, 2, 2]), np.array([5.0, 1, 6, 72]))

        assert np.isnan(slope)


# ---------------------------------------------------------------------------
# #953: the vectorized repeated median, and intervals that resist outliers
# ---------------------------------------------------------------------------


def _repeated_median_by_loop(x: np.ndarray, y: np.ndarray) -> float:
    """Compute the repeated median as it was before #953, one pair at a time, kept as the reference."""
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    medians = []
    for i in range(len(x)):
        inner = [(y[j] - y[i]) / (x[j] - x[i]) for j in range(len(x)) if j != i and x[j] - x[i] != 0]
        medians.append(np.median(inner) if inner else np.nan)
    return float("nan") if np.all(np.isnan(medians)) else float(np.nanmedian(medians))


def _ties_and_gaps(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Forty points on eight x values, so many pairs tie, with NaN and infinite values in both vectors."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 8, size=40).astype(float)
    y = 3.0 * x + rng.standard_t(2, size=40)
    x[[3, 17]] = [np.nan, np.inf]
    y[[5, 17, 30]] = [np.nan, -np.inf, np.nan]
    return x, y


@pytest.mark.parametrize(
    ("x", "y"),
    [
        pytest.param(*_ties_and_gaps(0), id="ties-and-non-finite-0"),
        pytest.param(*_ties_and_gaps(1), id="ties-and-non-finite-1"),
        pytest.param(np.arange(25.0), np.random.default_rng(2).normal(size=25), id="no-ties"),
        pytest.param(np.array([0, 1, 2, 3]), np.array([5, 1, 6, 72]), id="integers"),
        pytest.param(np.array([1.0, 1, 1, 1, 2]), np.array([0.0, 1, 2, 3, 9]), id="one-point-off-the-tie"),
        pytest.param(np.array([2.0, 2, 3, 4]), np.array([0.0, 1, 2, 3]), id="even-row-counts"),
        pytest.param(np.array([0.0, 1.0]), np.array([1.0, 3.0]), id="two-points"),
    ],
)
def test_repeated_median_gives_the_slope_of_the_pairwise_loop(x: np.ndarray, y: np.ndarray) -> None:
    """The N x N version returns the loop's slope exactly: ties, dropped non-finite pairs and even counts included."""
    assert repeated_median_slope(x, y, nowarn=True) == _repeated_median_by_loop(x, y)


def test_repeated_median_with_every_x_tied_is_nan_as_in_the_loop() -> None:
    """No pair has two x values, so neither version has a slope to report."""
    x, y = np.full(6, 3.0), np.arange(6.0)
    assert np.isnan(_repeated_median_by_loop(x, y))
    assert np.isnan(repeated_median_slope(x, y))


def _line_with_outliers(rng: np.random.Generator, n: int = 30, fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Points on y = 1 + 2x with unit noise, and ``fraction`` of them moved 40 units above the line."""
    x = np.linspace(0.0, 10.0, n)
    y = 1.0 + 2.0 * x + rng.normal(size=n)
    moved = rng.choice(n, size=round(fraction * n), replace=False)
    y[moved] += 40.0
    return x, y


def test_robust_regression_bootstrap_interval_is_reproducible_from_its_seed() -> None:
    """The intervals come from resamples seeded by random_state: the same seed gives the same numbers."""
    x, y = _line_with_outliers(np.random.default_rng(5))
    boot = {"intervals": "bootstrap"}
    first, again = robust_regression(x, y, random_state=7, **boot), robust_regression(x, y, random_state=7, **boot)
    other = robust_regression(x, y, random_state=8, **boot)

    for key in ("conf_intervals", "conf_interval_intercept", "pi_range"):
        np.testing.assert_array_equal(first[key], again[key])
    assert not np.array_equal(first["conf_intervals"], other["conf_intervals"])
    # The default seed is fixed, so a call without one is reproducible too.
    np.testing.assert_array_equal(
        robust_regression(x, y, **boot)["pi_range"], robust_regression(x, y, **boot)["pi_range"]
    )


def test_robust_regression_bootstrap_intervals_have_the_documented_shapes() -> None:
    """The bootstrap fills the same keys, in the same shapes, as the least-squares intervals."""
    x, y = _line_with_outliers(np.random.default_rng(6))
    boot = robust_regression(x, y, pi_resolution=17, intervals="bootstrap")
    ls = robust_regression(x, y, pi_resolution=17, intervals="least_squares")

    for key in ("conf_intervals", "conf_interval_intercept", "pi_range"):
        assert boot[key].shape == ls[key].shape
    np.testing.assert_array_equal(boot["pi_range"][:, 0], ls["pi_range"][:, 0])
    lower, upper = boot["conf_intervals"][0]
    assert lower < boot["coefficients"][0] < upper
    lower, upper = boot["conf_interval_intercept"]
    assert lower < boot["intercept"] < upper
    assert np.all(boot["pi_range"][:, 1] < boot["pi_range"][:, 2])


def test_robust_regression_bootstrap_without_intercept_leaves_its_interval_undefined() -> None:
    """A line forced through the origin has no intercept to bound, whichever intervals are asked for."""
    x, y = _line_with_outliers(np.random.default_rng(7))
    out = robust_regression(x, y - 1.0, fit_intercept=False, intervals="bootstrap")
    assert np.isnan(out["conf_interval_intercept"]).all()
    assert out["conf_intervals"][0][0] < 2.0 < out["conf_intervals"][0][1]


def test_robust_regression_bootstrap_without_a_resampled_slope_gives_nan_intervals() -> None:
    """Three points on two x values: a lone resample can draw one x only, and then no interval exists."""
    x, y = np.array([1.0, 1.0, 2.0]), np.array([1.0, 2.0, 4.0])
    # Seed 4's one resample draws the third point three times.
    assert np.random.default_rng(4).integers(0, 3, size=(1, 3)).tolist() == [[2, 2, 2]]

    out = robust_regression(x, y, intervals="bootstrap", n_boot=1, random_state=4)
    assert np.isnan(out["conf_intervals"]).all()
    assert np.isnan(out["conf_interval_intercept"]).all()
    assert np.isnan(out["pi_range"][:, 1:]).all()
    assert out["coefficients"][0] == pytest.approx(2.5)


@pytest.mark.slow
def test_robust_regression_bootstrap_interval_covers_the_slope_with_outliers() -> None:
    """With 20% of the points moved far off the line, the bootstrap interval still covers the true slope.

    It covers at about its nominal 95% over repeated data sets, and it is several times narrower than the
    least-squares interval on the same data, which the moved points widen.
    """
    rng = np.random.default_rng(953)
    covered, ratio = [], []
    for _ in range(200):
        x, y = _line_with_outliers(rng, n=60)
        boot = robust_regression(x, y, intervals="bootstrap", n_boot=199, random_state=rng)
        ls = robust_regression(x, y, intervals="least_squares")
        lower, upper = boot["conf_intervals"][0]
        covered.append(lower <= 2.0 <= upper)
        ratio.append(np.diff(ls["conf_intervals"][0])[0] / (upper - lower))

    # 200 data sets put the binomial standard error of a 95% coverage at 1.5 percentage points.
    assert 0.92 <= np.mean(covered) <= 0.99
    assert np.median(ratio) > 5


@pytest.mark.slow
def test_robust_regression_bootstrap_and_least_squares_agree_without_outliers() -> None:
    """On a clean line with normal noise the two kinds of interval are about as wide.

    The bootstrap slope interval is a little wider, because it measures the spread of the
    repeated-median slope, which uses the data less efficiently than least squares does.
    """
    rng = np.random.default_rng(1953)
    slope_ratio, band_ratio = [], []
    for _ in range(50):
        x, y = _line_with_outliers(rng, fraction=0.0)
        boot = robust_regression(x, y, intervals="bootstrap", n_boot=199, random_state=rng)
        ls = robust_regression(x, y, intervals="least_squares")
        slope_ratio.append(np.diff(boot["conf_intervals"][0])[0] / np.diff(ls["conf_intervals"][0])[0])
        band_ratio.append(np.mean(np.diff(boot["pi_range"][:, 1:]) / np.diff(ls["pi_range"][:, 1:])))

    assert 0.9 < np.median(slope_ratio) < 1.6
    assert 0.8 < np.median(band_ratio) < 1.25


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"intervals": "percentile"}, r"intervals must be 'bootstrap' or 'least_squares'; got 'percentile'"),
        ({"intervals": "bootstrap", "n_boot": 0}, r"n_boot must be a positive integer; got 0"),
    ],
)
def test_robust_regression_rejects_unknown_interval_options(kwargs: dict, message: str) -> None:
    """A misspelt method or an empty bootstrap is refused rather than silently falling back."""
    x, y = _line_with_outliers(np.random.default_rng(8))
    with pytest.raises(ValueError, match=message):
        robust_regression(x, y, **kwargs)


# ---------------------------------------------------------------------------
# 2.3.1: least-squares intervals by default again, with the bootstrap announced for 3.0
# ---------------------------------------------------------------------------


def test_robust_regression_default_gives_least_squares_intervals_and_announces_the_bootstrap(
    simple_robust_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Without ``intervals``, a call gets 2.2.2's least-squares numbers and one FutureWarning about 3.0.

    The numbers are those checked by hand in ``test_regression_simple_robust``. The warning points at
    the caller's line, and the result carries its text, for a tool or an agent that sees no warning.
    """
    X, y = simple_robust_regression_data
    frame = inspect.currentframe()
    assert frame is not None
    with pytest.warns(FutureWarning) as record:
        out, line = robust_regression(X, y), frame.f_lineno

    assert len(record) == 1
    assert (record[0].filename, record[0].lineno) == (__file__, line)
    assert str(record[0].message) == out["intervals_note"]
    assert re.match(
        r"process_improve\.regression\.robust_regression's default intervals='least_squares' is deprecated "
        r"since 2\.3\.1 and will change to intervals='bootstrap' in 3\.0",
        out["intervals_note"],
    )
    assert "Pass intervals='least_squares' to keep these numbers, or intervals='bootstrap'" in out["intervals_note"]

    assert out["conf_intervals"][0] == pytest.approx([4.61316875, 4.76759488], rel=1e-8)
    assert out["conf_interval_intercept"] == pytest.approx([-0.0145235437, 0.0101581595], rel=1e-8)
    np.testing.assert_array_equal(out["pi_range"], robust_regression(X, y, intervals="least_squares")["pi_range"])


@pytest.mark.parametrize(
    ("x", "y", "kwargs"),
    [
        pytest.param(*_line_with_outliers(np.random.default_rng(11)), {"intervals": "least_squares"}, id="least-sq"),
        pytest.param(
            *_line_with_outliers(np.random.default_rng(11)), {"intervals": "bootstrap", "n_boot": 9}, id="boot"
        ),
        pytest.param(np.array([1.0, 2.0]), np.array([1.0, 3.0]), {}, id="two-points"),
        pytest.param(np.array([2.0, 2, 2, 2, 2]), np.array([1.0, 2, 3, 2.5, 1.5]), {}, id="no-spread-in-x"),
        pytest.param(np.array([1.0, 2, np.nan, 4, 5]), np.array([3.0, 5, 7, 9, 12]), {"na_rm": False}, id="nan-kept"),
        pytest.param(np.arange(1.0, 6), 10.0 - np.arange(1.0, 6), {}, id="perfect-fit"),
        pytest.param(0.1 * np.arange(1, 21), 0.07 * np.arange(1, 21) - 0.3, {}, id="perfect-up-to-rounding"),
        pytest.param(np.arange(1.0, 6), 2.0 * np.arange(1.0, 6), {"fit_intercept": False}, id="perfect-no-intercept"),
    ],
)
def test_robust_regression_is_quiet_when_intervals_is_chosen_or_the_change_leaves_them(
    x: np.ndarray, y: np.ndarray, kwargs: dict
) -> None:
    """Passing ``intervals``, to either value, is silent, and so is a fit whose intervals the change leaves alone.

    Those are the fits whose intervals are NaN either way, and a perfect fit, whose intervals have zero width
    either way: every resample lies on its line (#1132).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out = robust_regression(x, y, **kwargs)
    assert "intervals_note" not in out


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("intervals", ["least_squares", "bootstrap"])
@pytest.mark.parametrize(("x_factor", "y_factor"), [(1e-6, 1.0), (1e6, 1.0), (1.0, 1e-9), (1.0, 1e6), (1e-9, 1e-9)])
def test_robust_regression_does_not_depend_on_the_units(
    x_factor: float, y_factor: float, intervals: str, fit_intercept: bool
) -> None:
    """In small units x had "no variation" and no intervals, and no point had an influence (UNI-21, #1972)."""
    x, y = _line_with_outliers(np.random.default_rng(11))

    def fit(table: pd.DataFrame) -> dict:
        """Fit the line and take the units out of its numbers, by the largest x and the largest y."""
        out = robust_regression(
            table["x"], table["y"], fit_intercept=fit_intercept, intervals=intervals, n_boot=50, random_state=1
        )
        unit_x, unit_y = table["x"].abs().max(), table["y"].abs().max()
        units = {"coefficients": unit_y / unit_x, "standard_errors": unit_y / unit_x, "conf_intervals": unit_y / unit_x}
        units |= dict.fromkeys(["intercept", "standard_error_intercept", "conf_interval_intercept", "SE"], unit_y)
        units |= {"pi_range": np.array([unit_x, unit_y, unit_y]), "t_value": 1, "leverage": 1, "influence": 1}
        return {key: np.asarray(out[key]) / unit for key, unit in units.items()}

    runs = pd.DataFrame({"x": x, "y": y})
    changed = scale_column(scale_column(runs, "x", x_factor), "y", y_factor)
    for key, value in fit(runs).items():
        if fit_intercept or not key.endswith("_intercept"):  # through the origin those two are NaN
            assert np.isfinite(value).all()
        assert_unchanged(fit, runs, changed, read=lambda out, key=key: out[key], atol=1e-12)


def test_robust_regression_finds_no_variation_in_x_that_differs_by_rounding_error() -> None:
    """Values of 0.3 and 0.1 + 0.2 are one value: there is no slope's standard error to give, in any units."""
    x, y = np.array([0.3, 0.1 + 0.2, 0.3, 0.1 + 0.2, 0.3]), np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    for factor in (1e-9, 1.0, 1e9):
        out = robust_regression(x * factor, y, intervals="least_squares")
        assert np.isnan(out["standard_errors"][0])
        assert out["leverage"] == pytest.approx(np.full(5, 0.2))


def test_robust_regression_perfect_fit_has_the_same_intervals_either_way() -> None:
    """The bootstrap gives a perfect fit's least-squares intervals, which is why the default stays quiet there."""
    x = 0.1 * np.arange(1, 21)
    y = 0.07 * np.arange(1, 21) - 0.3
    ls = robust_regression(x, y, intervals="least_squares")
    boot = robust_regression(x, y, intervals="bootstrap", n_boot=99)
    for key in ("conf_intervals", "conf_interval_intercept", "pi_range"):
        np.testing.assert_allclose(boot[key], ls[key], rtol=0, atol=1e-15)


def test_robust_regression_in_small_units_still_announces_the_bootstrap() -> None:
    """A perfect fit is judged against the size of the data, not a fixed tolerance: noise in nanounits warns."""
    x = np.arange(1.0, 21)
    with pytest.warns(FutureWarning, match="will change to intervals='bootstrap' in 3.0"):
        out = robust_regression(x, 1e-9 * (x + np.sin(x)))
    assert out["SE"] < 1e-8
    assert "intervals_note" in out


def test_robust_regression_tool_keeps_the_bootstrap_intervals_without_a_warning() -> None:
    """The tool chooses ``intervals="bootstrap"``, so it returns 2.3.0's intervals and no FutureWarning."""
    x, y = _line_with_outliers(np.random.default_rng(12))
    result = execute_tool_call("robust_regression", {"x": list(x), "y": list(y), "n_boot": 99})
    boot = robust_regression(x, y, intervals="bootstrap", n_boot=99)

    assert "library_warnings" not in result
    assert result["slope_confidence_interval"] == pytest.approx(boot["conf_intervals"][0].tolist())
    assert result["prediction_interval_lower"] == pytest.approx(boot["pi_range"][:, 1].tolist())
    assert result["prediction_interval_upper"] == pytest.approx(boot["pi_range"][:, 2].tolist())


def test_robust_regression_tool_declares_and_honours_its_seed() -> None:
    """The tool states its RNG contract, and the same seed returns the same intervals."""
    spec = next(s for s in get_regression_tool_specs() if s["name"] == "robust_regression")
    assert spec["rng"] == {"uses_rng": True, "seed_param": "random_state", "default_seed": 0}
    assert "bootstrap" in spec["description"]

    x, y = _line_with_outliers(np.random.default_rng(9))
    payload = {"x": list(x), "y": list(y), "n_boot": 99}
    first = execute_tool_call("robust_regression", payload)
    assert first == execute_tool_call("robust_regression", payload)
    assert first["slope_confidence_interval"][0] < 2.0 < first["slope_confidence_interval"][1]
    reseeded = execute_tool_call("robust_regression", {**payload, "random_state": 1})
    assert reseeded["slope_confidence_interval"] != first["slope_confidence_interval"]
    assert first["n_boot"] == 99


@pytest.mark.parametrize(
    ("n_points", "n_boot"), [(3, 999), (197, 999), (198, 994), (500, 156), (1_000, 39), (5_000, 39)]
)
def test_robust_regression_tool_draws_fewer_resamples_as_the_points_grow(n_points: int, n_boot: int) -> None:
    """Up to 1,000 points the default bootstrap does at most the work of 39 resamples of 1,000 points (#1095).

    Each resample costs time in proportion to the square of the number of points, so a fixed 999 took
    the tool past its 10 s timeout above about 800 points. Above 1,000 points the default stays at 39,
    the fewest on which a 95% percentile interval rests.
    """
    assert _default_n_boot(n_points) == n_boot
    assert n_boot * min(n_points, 1_000) ** 2 <= 39 * 1_000**2


def test_robust_regression_tool_fits_a_thousand_points_with_its_default_resamples() -> None:
    """A call with 1,000 points draws 39 resamples, says so, and its interval holds the slope."""
    x, y = _line_with_outliers(np.random.default_rng(10), n=1_000)

    out = execute_tool_call("robust_regression", {"x": list(x), "y": list(y)})

    assert out["n_boot"] == 39
    assert out["slope_confidence_interval"][0] < out["slope"] < out["slope_confidence_interval"][1]


# --------------------------------------------------------------------------- a line through the origin (#1513)
#: The report's data: a line with the intercept -0.5, which a line through the origin fits with another slope.
ORIGIN_X = np.array([10.0, 12, 14, 16, 18, 20])
ORIGIN_Y = 0.2 * ORIGIN_X - 0.5


def _sum_abs_residuals(slope: float, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.abs(y - slope * x).sum())


def test_robust_regression_through_the_origin_fits_its_slope_for_that_line() -> None:
    """The slope is not that of the line with an intercept, set on the origin: it is fitted through the origin."""
    with_intercept = robust_regression(ORIGIN_X, ORIGIN_Y, intervals="least_squares")
    through = robust_regression(ORIGIN_X, ORIGIN_Y, fit_intercept=False, intervals="least_squares")
    assert with_intercept["coefficients"] == pytest.approx([0.2])
    assert through["intercept"] == 0.0
    # The weighted median of y / x with weights x: the ratios, in order, reach half the weight between 14 and 16.
    assert through["coefficients"] == pytest.approx([0.16875])
    assert through["fitted_values"] == pytest.approx(0.16875 * ORIGIN_X)
    assert through["residuals"] == pytest.approx(ORIGIN_Y - 0.16875 * ORIGIN_X)
    assert _sum_abs_residuals(0.2, ORIGIN_X, ORIGIN_Y) == pytest.approx(3.0), (
        "the slope up to 2.6.5: every residual -0.5"
    )
    assert _sum_abs_residuals(through["coefficients"][0], ORIGIN_X, ORIGIN_Y) == pytest.approx(0.5625)


@pytest.mark.parametrize("seed", range(20))
def test_robust_regression_through_the_origin_has_the_least_sum_of_absolute_residuals(seed: int) -> None:
    """No slope fits better: one of the ratios y / x always does as well as any, and none does better than this."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-5, 5, size=int(rng.integers(3, 15)))
    y = 1.5 * x + rng.normal(size=x.size) + rng.uniform(-2, 2)
    slope = robust_regression(x, y, fit_intercept=False, intervals="least_squares")["coefficients"][0]
    best = min(_sum_abs_residuals(ratio, x, y) for ratio in y / x)
    assert _sum_abs_residuals(slope, x, y) == pytest.approx(best)


def test_robust_regression_through_the_origin_keeps_a_line_that_passes_through_it() -> None:
    """Data on a line through the origin give that line, as before, with x below zero too."""
    x = np.array([-4.0, -2, 1, 3, 5, 8])
    out = robust_regression(x, 2.5 * x, fit_intercept=False, intervals="least_squares")
    assert out["coefficients"] == pytest.approx([2.5])
    assert out["residuals"] == pytest.approx(np.zeros(x.size), abs=1e-12)


def test_robust_regression_through_the_origin_resists_an_outlier_in_y() -> None:
    """One wild y moves the least-squares slope through the origin a long way, and this one hardly."""
    x = np.arange(1.0, 12.0)
    y = 3.0 * x
    y[4] = 400.0
    robust = robust_regression(x, y, fit_intercept=False, intervals="least_squares")["coefficients"][0]
    least_squares = float(np.sum(x * y) / np.sum(x * x))
    assert robust == pytest.approx(3.0)
    assert least_squares > 6.0


def test_robust_regression_through_the_origin_weighs_each_ratio_by_its_x() -> None:
    """A point near the origin, whose ratio is mostly noise, does not decide the slope; one at x = 0 says nothing."""
    x = np.array([0.0, 0.01, 0.02, 10.0, 20.0])
    y = np.array([7.0, 5.0, -3.0, 20.0, 41.0])
    out = robust_regression(x, y, fit_intercept=False, intervals="least_squares")
    # The ratios, in order: -150 (weight 0.02), 2 (10), 2.05 (20), 500 (0.01). Half the weight, 15.015, is at 2.05.
    assert out["coefficients"] == pytest.approx([2.05])
    assert float(np.median(y[1:] / x[1:])) == pytest.approx(2.025), "the unweighted median lets the two noisy ratios in"


def test_slopes_through_origin_takes_the_middle_of_a_gap_and_is_the_median_for_equal_weights() -> None:
    """Where the weights either side of a gap are equal every slope in it fits as well: its middle, as np.median."""
    from process_improve.regression._robust_regression import _slopes_through_origin

    even = np.array([1.0, 2.0, 3.0, 10.0])
    assert _slopes_through_origin(np.ones(4), even) == pytest.approx([np.median(even)])
    assert _slopes_through_origin(np.full(4, 0.1), 0.1 * even) == pytest.approx([2.5]), "weights whose sum rounds"
    odd = np.array([5.0, 1.0, 2.0, 3.0, 10.0])
    assert _slopes_through_origin(np.ones(5), odd) == pytest.approx([3.0])
    # Weights 3, 1 and 2 on the ratios 1, 2 and 4: half of 6 is reached exactly at the first, so the gap is 1 to 2.
    assert _slopes_through_origin(np.array([3.0, 1.0, 2.0]), np.array([3.0, 2.0, 8.0])) == pytest.approx([1.5])
    # A point at x = 0 between them has no weight, and does not narrow the gap.
    assert _slopes_through_origin(np.array([3.0, 0.0, 1.0, 2.0]), np.array([3.0, 9.0, 2.0, 8.0])) == pytest.approx(
        [1.5]
    )
    assert np.isnan(_slopes_through_origin(np.zeros(3), np.ones(3))).all(), "no x but zero: no slope"
    rows_x, rows_y = np.array([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]]), np.array([[1.0, 4.0, 4.0], [2.0, 8.0, 4.0]])
    assert _slopes_through_origin(rows_x, rows_y) == pytest.approx([1.0, 2.0]), "a slope a row"


def test_robust_regression_through_the_origin_has_the_standard_error_of_a_line_through_the_origin() -> None:
    """The slope's standard error rests on the sum of squares of x, as the leverage does, not on its spread."""
    rng = np.random.default_rng(3)
    x = np.linspace(5.0, 9.0, 12)
    y = 2.0 * x + rng.normal(scale=0.3, size=x.size)
    out = robust_regression(x, y, fit_intercept=False, intervals="least_squares")
    expected = out["SE"] / np.sqrt(np.sum(x**2))
    assert out["standard_errors"] == pytest.approx([expected])
    assert out["standard_errors"][0] < out["SE"] / np.sqrt(out["x_ssq"]) / 3, "up to 2.6.5 it was the wider of the two"
    slope = out["coefficients"][0]
    assert out["t_value"] == pytest.approx([slope / expected])
    width = out["conf_intervals"][0][1] - out["conf_intervals"][0][0]
    assert width == pytest.approx(2 * out["standard_errors"][0] * 2.200985160082949), (
        "t for 95% on 11 degrees of freedom"
    )
    assert out["x_ssq"] == pytest.approx(np.sum((x - x.mean()) ** 2)), "the key keeps its meaning"


def test_robust_regression_through_the_origin_takes_x_values_that_are_all_equal() -> None:
    """With an intercept, equal x values set no slope. Through the origin they do: the median of y over that x."""
    x, y = np.full(5, 2.0), np.array([3.0, 4.0, 5.0, 4.0, 4.0])
    through = robust_regression(x, y, fit_intercept=False, intervals="least_squares")
    assert through["coefficients"] == pytest.approx([2.0])
    assert np.isfinite(through["standard_errors"][0])
    assert np.isfinite(through["conf_intervals"]).all()
    assert through["leverage"] == pytest.approx(np.full(5, 0.2))
    boot = robust_regression(x, y, fit_intercept=False, intervals="bootstrap")
    assert boot["conf_intervals"][0][0] <= 2.0 <= boot["conf_intervals"][0][1]
    with_intercept = robust_regression(x, y, intervals="least_squares")
    assert np.isnan(with_intercept["coefficients"][0]), "unchanged: no slope without spread in x"


def test_robust_regression_through_the_origin_with_every_x_zero_has_no_slope() -> None:
    out = robust_regression(np.zeros(4), np.array([1.0, 2.0, 3.0, 4.0]), fit_intercept=False, intervals="bootstrap")
    assert np.isnan(out["coefficients"][0])
    assert np.isnan(out["conf_intervals"]).all()


def test_robust_regression_bootstrap_through_the_origin_refits_each_resample_through_the_origin() -> None:
    """The interval is for the slope through the origin: it holds that slope, not the slope with an intercept."""
    out = robust_regression(ORIGIN_X, ORIGIN_Y, fit_intercept=False, intervals="bootstrap")
    lower, upper = out["conf_intervals"][0]
    assert lower <= 0.16875 <= upper
    assert upper < 0.2, "the slope of the line with an intercept lies outside it"
    assert np.isnan(out["conf_interval_intercept"]).all()
    assert np.all(out["pi_range"][:, 1] <= out["pi_range"][:, 2])
    again = robust_regression(ORIGIN_X, ORIGIN_Y, fit_intercept=False, intervals="bootstrap")
    np.testing.assert_array_equal(out["conf_intervals"], again["conf_intervals"])


def test_bootstrap_lines_through_the_origin_are_the_weighted_median_of_each_resample() -> None:
    from process_improve.regression._robust_regression import _bootstrap_lines, _slopes_through_origin

    slopes, intercepts, _ = _bootstrap_lines(ORIGIN_X, ORIGIN_Y, False, 25, np.random.default_rng(11))
    picks = np.random.default_rng(11).integers(0, ORIGIN_X.size, size=(25, ORIGIN_X.size))
    np.testing.assert_allclose(slopes, _slopes_through_origin(ORIGIN_X[picks], ORIGIN_Y[picks]))
    assert not intercepts.any()


def test_robust_regression_with_an_intercept_is_as_it_was() -> None:
    """The line with an intercept, and its bootstrap, are untouched by the fit through the origin: 2.6.5's numbers."""
    y = ORIGIN_Y + np.array([0.0, 0.3, -0.2, 0.1, 0.0, -0.1])
    out = robust_regression(ORIGIN_X, y, intervals="bootstrap")
    assert out["coefficients"] == pytest.approx([0.15])
    assert out["intercept"] == pytest.approx(0.4)
    assert out["conf_intervals"] == pytest.approx(np.array([[0.05, 0.2833333333]]))
    assert out["conf_interval_intercept"] == pytest.approx(np.array([-1.8, 1.405]))


def test_robust_regression_through_the_origin_makes_the_checks_the_slope_makes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same limits either way: too many points are refused unless nowarn says otherwise."""
    from process_improve.config import settings

    monkeypatch.setattr(settings, "max_regression_points", 8)
    x = np.arange(1.0, 11.0)
    with pytest.raises(ValueError, match="exceeds the SEC-19 cap of 8"):
        robust_regression(x, 2 * x, fit_intercept=False, intervals="least_squares")
    out = robust_regression(x, 2 * x, fit_intercept=False, nowarn=True, intervals="least_squares")
    assert out["coefficients"] == pytest.approx([2.0])
    kept = robust_regression(
        np.array([1.0, 2.0, np.nan, 4.0, 5.0]),
        np.array([2.0, 4.0, 6.0, np.inf, 10.0]),
        fit_intercept=False,
        na_rm=False,
    )
    assert kept["coefficients"] == pytest.approx([2.0]), "pairs that are not finite are left out of the slope"


def test_robust_regression_tool_through_the_origin_returns_the_slope_through_the_origin() -> None:
    result = execute_tool_call(
        "robust_regression", {"x": ORIGIN_X.tolist(), "y": ORIGIN_Y.tolist(), "fit_intercept": False}
    )
    assert result["slope"] == pytest.approx(0.16875)
    assert result["intercept"] == 0.0
