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
    by_t = math.sqrt(weights @ residuals**2 / 9)  # the t weight's scale; the others take the median
    scale = by_t if weight == "t" else float(np.median(np.abs(residuals))) / 0.6745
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


def test_a_run_missing_a_factor_setting_is_left_out() -> None:
    runs = _line(DATA_B)
    runs.loc[3, "x"] = np.nan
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
        ({"response": "z"}, "is not a column"),
    ],
)
def test_bad_arguments_are_refused(kwargs: dict, message: str) -> None:
    call = {"design_matrix": _line(DATA_A), "response": "y", "model": "x", **kwargs}
    with pytest.raises(ValueError, match=message):
        robust_fit(**call)


@pytest.mark.parametrize("bad", [np.inf, np.nan, "high"])
def test_a_response_that_is_not_a_finite_number_is_refused(bad: object) -> None:
    runs = _line(DATA_A).astype({"y": object})
    runs.loc[2, "y"] = bad
    with pytest.raises(ValueError, match="finite number in every run"):
        robust_fit(runs, "y", "x")


def test_a_model_with_no_residual_degree_of_freedom_is_refused() -> None:
    with pytest.raises(ValueError, match="no residual degree of freedom"):
        robust_fit(pd.DataFrame({"x": [1.0, 2], "y": [3.0, 4]}), "y", "x")
