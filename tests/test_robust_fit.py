"""Tests for ``robust_fit``: a linear model fitted by iteratively reweighted least squares (#801 F5)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from process_improve.experiments import robust_fit as exported
from process_improve.experiments.robust import _DEFAULT_TUNING, _weight_of, robust_fit

# Box and Draper (2007), Table 3.11: data (b) is data (a) with 13 added to the seventh response.
X = [4.1, 4.5, 4.7, 4.8, 5.1, 5.3, 5.6, 5.8, 6.2, 6.5, 7.0]
DATA_A = [24, 25, 30, 32, 39, 40, 45, 48, 48, 54, 63]
DATA_B = [24, 25, 30, 32, 39, 40, 58, 48, 48, 54, 63]
CENTRED_LINE = "I(x - 59.6 / 11)"
WEIGHTS = ("t", "huber", "bisquare")


def _line(response: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"x": X, "y": response})


def test_the_export_is_the_function() -> None:
    assert exported is robust_fit


@pytest.mark.parametrize(
    ("response", "printed"),
    [(DATA_A, (40.73, 13.54, 0.65, 0.76)), (DATA_B, (41.91, 13.83, 1.56, 1.83))],
)
def test_infinite_degrees_of_freedom_is_ordinary_least_squares(response: list[float], printed: tuple) -> None:
    """Table 3.12's column f = infinity: every weight 1, and the book's estimates and standard errors."""
    fit = robust_fit(_line(response), "y", CENTRED_LINE, "t", math.inf)
    assert fit["weights"].tolist() == [1.0] * 11
    assert fit["iterations"] == 0
    assert fit["converged"]
    assert fit["residual_df"] == 9
    np.testing.assert_allclose([*fit["estimates"], *fit["standard_errors"]], printed, atol=0.005)


def test_data_a_at_five_degrees_of_freedom_is_close_to_the_book() -> None:
    """Table 3.12 prints 40.85 (0.61) and 13.54 (0.70) for data (a) at f = 5.

    The book does not state its iteration scheme, and no scheme tried reproduces its weights
    (#801); converged, this fit is within 0.03 of the estimates and 0.01 of the standard errors.
    """
    fit = robust_fit(_line(DATA_A), "y", CENTRED_LINE, "t", 5)
    np.testing.assert_allclose(fit["estimates"], [40.85, 13.54], atol=0.03)
    np.testing.assert_allclose(fit["standard_errors"], [0.61, 0.70], atol=0.015)


@pytest.mark.parametrize("weight", WEIGHTS)
def test_the_outlier_weighs_least_and_moves_the_fit_less(weight: str) -> None:
    ordinary = robust_fit(_line(DATA_B), "y", CENTRED_LINE, "t", math.inf)["estimates"]
    clean = robust_fit(_line(DATA_A), "y", CENTRED_LINE, "t", math.inf)["estimates"]
    fit = robust_fit(_line(DATA_B), "y", CENTRED_LINE, weight)
    assert fit["weights"].idxmin() == 6
    assert abs(fit["estimates"]["Intercept"] - clean["Intercept"]) < abs(ordinary["Intercept"] - clean["Intercept"])


@pytest.mark.parametrize("weight", WEIGHTS)
@pytest.mark.parametrize("response", [DATA_A, DATA_B])
def test_the_result_is_a_fixed_point_of_the_reweighting(weight: str, response: list[float]) -> None:
    """At the final weights, weighted least squares gives the estimates, whose residuals give the weights back."""
    fit = robust_fit(_line(response), "y", CENTRED_LINE, weight)
    assert fit["converged"]
    exog = np.column_stack([np.ones(11), np.array(X) - 59.6 / 11])
    weights = fit["weights"].to_numpy()
    root = np.sqrt(weights)
    estimates = np.linalg.lstsq(exog * root[:, None], np.array(response) * root, rcond=None)[0]
    np.testing.assert_allclose(fit["estimates"], estimates, atol=1e-7)
    residuals = np.array(response) - exog @ estimates
    if weight == "t":
        scale = math.sqrt(weights @ residuals**2 / 9)
    else:  # each residual over sqrt(1 - h); the median leaves out the p - 1 = 1 smallest
        leverage = np.diag(exog @ np.linalg.inv(exog.T @ exog) @ exog.T)
        residuals = residuals / np.sqrt(1 - leverage)
        scale = float(np.median(np.sort(np.abs(residuals))[1:])) / 0.6745
    np.testing.assert_allclose(_weight_of(residuals / scale, weight, _DEFAULT_TUNING[weight]), weights, atol=1e-8)


def test_the_standard_errors_are_those_of_weighted_least_squares_at_the_final_weights() -> None:
    fit = robust_fit(_line(DATA_B), "y", CENTRED_LINE, "t", 3)
    exog = np.column_stack([np.ones(11), np.array(X) - 59.6 / 11])
    weights = fit["weights"].to_numpy()
    residuals = np.array(DATA_B) - exog @ fit["estimates"].to_numpy()
    variance = weights @ residuals**2 / 9
    expected = np.sqrt(np.diag(np.linalg.inv(exog.T @ (exog * weights[:, None]))) * variance)
    np.testing.assert_allclose(fit["standard_errors"], expected, rtol=1e-10)
    assert fit["residual_sd"] == pytest.approx(math.sqrt(variance))


def test_a_run_the_bisquare_drops_adds_no_degree_of_freedom() -> None:
    far = list(DATA_A)
    far[6] = 145  # 100 above the line: beyond c s, so its bisquare weight is 0
    fit = robust_fit(_line(far), "y", "x", "bisquare")
    assert fit["weights"][6] == 0
    assert fit["residual_df"] == 8


def test_a_model_with_blocks_gives_box_and_draper_s_least_squares_column() -> None:
    """Table 7.10a, f = infinity, Bacon's data: b0 = 74.20 (0.62) with the blocks sum-coded."""
    runs = pd.DataFrame(
        {
            "Block": ["1"] * 9 + ["2"] * 9 + ["3"] * 9,
            "x1": [-1, 1, -1, 1, 0, 0, 0, 0, 0, -1, 1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, -1, 1, 0],
            "x2": [-1, -1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, -1, 1, 0, -1, 1, -1, 1, 0, 0, 0, 0, 0],
            "x3": [0, 0, 0, 0, -1, 1, -1, 1, 0, 0, 0, 0, 0, -1, -1, 1, 1, 0, 0, 0, 0, 0, -1, -1, 1, 1, 0],
            "x4": [0, 0, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, 0, 0, 0, 0, -1, -1, 1, 1, 0, 0, 0, 0, 0],
            "y": [
                84.5,
                62.9,
                90.7,
                63.2,
                70.9,
                69.2,
                80.1,
                79.8,
                75.1,
                81.8,
                61.8,
                92.2,
                70.7,
                72.4,
                76.4,
                71.9,
                74.9,
                74.5,
                69.4,
                71.2,
                77.3,
                81.1,
                88.0,
                63.0,
                86.7,
                65.0,
                73.0,
            ],
        }
    )
    squares = " + ".join(f"I(x{i} ** 2)" for i in range(1, 5))
    model = f"C(Block, Sum) + (x1 + x2 + x3 + x4) ** 2 + {squares}"
    fit = robust_fit(runs, "y", model, "t", math.inf)
    assert fit["estimates"]["Intercept"] == pytest.approx(74.20, abs=0.005)
    assert fit["standard_errors"]["Intercept"] == pytest.approx(0.62, abs=0.005)
    assert fit["residual_df"] == 10


@pytest.mark.parametrize("column", ["x", "y"])
def test_a_run_missing_a_factor_setting_or_its_response_is_left_out(column: str) -> None:
    runs = _line(DATA_B)
    runs.loc[3, column] = np.nan
    with pytest.warns(UserWarning, match="1 run"):
        fit = robust_fit(runs, "y", "x")
    assert 3 not in fit["weights"].index
    assert len(fit["weights"]) == 10


def test_an_exact_fit_stops_at_once() -> None:
    fit = robust_fit(pd.DataFrame({"x": [1.0, 2, 3, 4], "y": [3.0, 5, 7, 9]}), "y", "x")
    assert fit["converged"]
    assert fit["residual_sd"] == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(fit["estimates"], [1, 2])


def test_weights_that_keep_changing_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("process_improve.experiments.robust._MOST_ITERATIONS", 2)
    with pytest.warns(ConvergenceWarning, match="still changed after 2 iterations"):
        fit = robust_fit(_line(DATA_B), "y", CENTRED_LINE, "t", 1)
    assert not fit["converged"]
    assert fit["iterations"] == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"weight": "cauchy"}, "weight must be one of"),
        ({"tuning": 0}, "tuning must be positive"),
        ({"tuning": float("nan")}, "tuning must be positive"),
        ({"response": "z"}, "not found in data"),
        ({"model": "z ~ x"}, "The formula models 'z'"),
    ],
)
def test_bad_arguments_are_refused(kwargs: dict, message: str) -> None:
    call = {"design_matrix": _line(DATA_A), "response": "y", "model": "x", **kwargs}
    with pytest.raises(ValueError, match=message):
        robust_fit(**call)


@pytest.mark.parametrize("bad", [np.inf, "high"])
def test_a_response_that_is_not_a_finite_number_is_refused(bad: object) -> None:
    runs = _line(DATA_A).astype({"y": object})
    runs.loc[2, "y"] = bad
    with pytest.raises(ValueError, match="finite number in each run"):
        robust_fit(runs, "y", "x")


def test_a_true_or_false_response_is_refused() -> None:
    runs = pd.DataFrame({"x": X, "y": [True, False] * 5 + [True]})
    with pytest.raises(ValueError, match="finite number in each run"):
        robust_fit(runs, "y", "x")


def test_numbers_held_as_objects_or_text_are_fitted_as_numbers() -> None:
    expected = robust_fit(_line(DATA_B), "y", "x")["estimates"]
    for column in (pd.Series(DATA_B, dtype=object), pd.Series(DATA_B).astype(str)):
        np.testing.assert_allclose(robust_fit(_line(DATA_B).assign(y=column), "y", "x")["estimates"], expected)


def test_a_keyword_response_is_fitted_under_a_stand_in() -> None:
    expected = robust_fit(_line(DATA_B), "y", "x")["estimates"]
    fit = robust_fit(_line(DATA_B).rename(columns={"y": "lambda"}), "lambda", "x")
    np.testing.assert_allclose(fit["estimates"], expected)
    assert list(fit["estimates"].index) == ["Intercept", "x"]


def test_run_order_and_blocks_are_not_factors() -> None:
    """A named model leaves out RunOrder and adds a Block column as sum-coded contrasts, as analyze_experiment does."""
    runs = pd.DataFrame(
        {"x1": [-1, 1] * 6, "x2": [-1, -1, 1, 1] * 3, "Block": [1] * 6 + [2] * 6, "RunOrder": range(12)}
    )
    runs["y"] = 10 + 2 * runs["x1"] - runs["x2"] + np.where(runs["Block"] == 2, 3.0, 0.0) + [0.1, -0.2] * 6
    fit = robust_fit(runs, "y", "interactions", "huber")
    assert list(fit["estimates"].index) == ["Intercept", "Block1", "x1", "x2", "x1:x2"]
    assert fit["estimates"]["Block1"] == pytest.approx(-1.5, abs=0.1)


def test_a_quadratic_model_squares_only_the_numeric_factors() -> None:
    runs = pd.DataFrame({"x": [-1.0, 0, 1] * 4, "kind": ["a"] * 6 + ["b"] * 6})
    runs["y"] = 5 + runs["x"] + runs["x"] ** 2 + np.where(runs["kind"] == "b", 2.0, 0.0) + [0.1, -0.1, 0.0, 0.2] * 3
    fit = robust_fit(runs, "y", "quadratic", "huber")
    assert "I(x ** 2)" in fit["estimates"].index
    assert not any("kind ** 2" in term for term in fit["estimates"].index)


def test_a_model_the_runs_cannot_estimate_is_refused() -> None:
    """An intercept beside mixture components that sum to 1: four terms of rank three."""
    blends = pd.DataFrame(
        {"a": [1, 0, 0, 0.5, 0.5, 0, 1 / 3, 0.6, 0.2, 0.2], "b": [0, 1, 0, 0.5, 0, 0.5, 1 / 3, 0.2, 0.6, 0.2]}
    )
    blends["c"] = 1 - blends["a"] - blends["b"]
    blends["y"] = [10.0, 12, 9, 11.5, 9.8, 10.4, 10.6, 10.5, 11.6, 9.6]
    with pytest.raises(ValueError, match="only 3 of the model's 4 terms"):
        robust_fit(blends, "y", "main_effects")


def test_bisquare_weights_that_leave_a_term_unestimable_are_refused() -> None:
    """Level c's two runs are 40 apart: the bisquare weighs both at 0, and nothing is left to estimate c."""
    runs = pd.DataFrame(
        {
            "A": ["a"] * 6 + ["b"] * 6 + ["c"] * 2,
            "y": [10.1, 9.8, 10.3, 9.9, 10.0, 10.2, 12.1, 11.8, 12.2, 11.9, 12.0, 12.3, 0.0, 40.0],
        }
    )
    with pytest.raises(ValueError, match=r"leave out the runs \[12, 13\]"):
        robust_fit(runs, "y", "A", "bisquare")


def test_the_median_scale_allows_for_the_runs_a_model_fits_by_itself() -> None:
    """Four levels of one run each are fitted exactly; the scale comes from the replicated level.

    Without the leverage adjustment and the p - 1 smallest left out, the median residual is 0 and the
    Huber fit lands on one run of level e.
    """
    runs = pd.DataFrame({"A": [*"abcd", *"eeeee"], "y": [1.0, 2, 3, 4, 10, 10.2, 9.9, 10.1, 30]})
    fit = robust_fit(runs, "y", "A", "huber")
    assert fit["weights"].idxmin() == 8
    assert fit["weights"].drop(8).min() > 0.9
    assert 0.5 < fit["residual_sd"] < 2


def test_a_model_with_no_residual_degree_of_freedom_is_refused() -> None:
    with pytest.raises(ValueError, match="no residual degree of freedom"):
        robust_fit(pd.DataFrame({"x": [1.0, 2], "y": [3.0, 4]}), "y", "x")
