"""The confidence cone for the direction of steepest ascent (``sequential.steepest_ascent_cone``, #789 B3)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import NoSteepestDirectionError, analyze_experiment, steepest_ascent_cone

#: Box and Draper (2007), Table 6.2: the 2^(5-1) with x5 = x1 x2 x3 x4, in standard order, and the yields (%).
_YIELDS = [51.8, 56.3, 56.8, 48.3, 62.3, 49.8, 49.0, 46.0, 72.6, 49.5, 56.8, 63.1, 64.6, 67.8, 70.3, 49.8]


def _drug_runs() -> tuple[pd.DataFrame, pd.Series]:
    """Return Box and Draper's runs, coded, and their yields."""
    rows = [(x1, x2, x3, x4) for x4, x3, x2, x1 in itertools.product((-1, 1), repeat=4)]
    runs = pd.DataFrame(rows, columns=["x1", "x2", "x3", "x4"], dtype=float)
    runs["x5"] = runs.prod(axis=1)
    return runs, pd.Series(_YIELDS, name="y")


@pytest.fixture(scope="module")
def drug() -> dict:
    """Return the first-order fit of Box and Draper's drug manufacture, its two-factor interactions taken as error."""
    runs, y = _drug_runs()
    return analyze_experiment(runs, y, model="x1 + x2 + x3 + x4 + x5", analysis_type=["coefficients"])


def _model(slopes: list[float], unscaled: np.ndarray, *, mse: float = 1.0, df: float = 10) -> dict:
    """Return a model written out by hand: an intercept and one slope per factor, with their covariance."""
    names = [f"x{i + 1}" for i in range(len(slopes))]
    covariance = np.zeros((len(slopes) + 1, len(slopes) + 1))
    covariance[0, 0] = 1.0
    covariance[1:, 1:] = unscaled
    return {
        "coefficients": [{"term": "Intercept", "coefficient": 0.0}]
        + [{"term": name, "coefficient": slope} for name, slope in zip(names, slopes, strict=True)],
        "factor_names": names,
        "unscaled_covariance": covariance.tolist(),
        "model_summary": {"mse_residual": mse, "df_residual": df},
    }


def _uniform_directions(rng: np.random.Generator, n: int, k: int) -> pd.DataFrame:
    """Return ``n`` directions spread uniformly over all directions in ``k`` dimensions."""
    return pd.DataFrame(rng.standard_normal((n, k)), columns=[f"x{i + 1}" for i in range(k)])


# --------------------------------------------------------------------------- Box and Draper's example
def test_the_cone_over_three_of_five_slopes(drug: dict) -> None:
    """Section 6.4, from the unrounded slopes: the book's 0.4832, 44.0 degrees, 1.462 and 0.141 use them rounded."""
    cone = steepest_ascent_cone(drug, ["x1", "x2", "x3"])

    assert cone["circular"]
    assert cone["df_residual"] == 10
    assert cone["f_critical"] == pytest.approx(4.1028, abs=1e-4)
    assert cone["sin_squared"] == pytest.approx(0.48409, abs=1e-5)
    assert cone["angle_degrees"] == pytest.approx(44.088, abs=1e-3)
    assert cone["t_value"] == pytest.approx(1.4600, abs=1e-4)
    assert cone["fraction_of_directions"] == pytest.approx(0.1409, abs=1e-4)
    assert list(cone["direction_vector"]) == ["x1", "x2", "x3"]
    assert cone["gradient"]["x1"] == pytest.approx(-3.35)


def test_the_cone_over_all_five_slopes(drug: dict) -> None:
    """Equation (6.4.12): t = 3.78 and about 1% of all directions, printed from rounded slopes."""
    cone = steepest_ascent_cone(drug)

    assert cone["t_value"] == pytest.approx(3.7744, abs=1e-4)
    assert cone["fraction_of_directions"] == pytest.approx(0.00976, abs=1e-5)


def test_the_book_s_rounded_numbers_give_its_angle() -> None:
    """With the slopes rounded to two decimals and s_b = 0.97, as the book works it: sin^2 = 0.4832 at F = 4.10."""
    cone = steepest_ascent_cone(_model([-3.35, -2.16, 0.28], np.eye(3) * 0.97**2))

    assert cone["sin_squared"] * 4.10 / cone["f_critical"] == pytest.approx(0.4832, abs=1e-4)


# --------------------------------------------------------------------------- directions
def test_the_cone_s_edge_is_at_its_angle() -> None:
    """A direction just inside the half-angle is in the cone, one just outside is not, and the gradient is."""
    cone = steepest_ascent_cone(_model([3.0, 1.0, 0.5], np.eye(3) * 0.4))
    theta = math.radians(cone["angle_degrees"])
    along = np.array(list(cone["direction_vector"].values()))
    across = np.cross(along, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across)
    tilted = [np.cos(angle) * along + np.sin(angle) * across for angle in (theta - 1e-3, theta + 1e-3)]
    directions = pd.DataFrame([along, *tilted, -along], columns=["x1", "x2", "x3"])

    tested = steepest_ascent_cone(_model([3.0, 1.0, 0.5], np.eye(3) * 0.4), directions=directions)["directions"]

    assert tested["in_cone"].tolist() == [True, True, False, False]
    assert tested["f_statistic"].iloc[0] == pytest.approx(0.0, abs=1e-12)
    assert tested["p_value"].iloc[0] == pytest.approx(1.0)
    assert tested["p_value"].iloc[1] == pytest.approx(0.05, abs=1e-3)
    assert tested["f_statistic"].iloc[3] == pytest.approx(sum(np.array([3.0, 1.0, 0.5]) ** 2) / 0.4 / 2)


def test_only_a_direction_counts_not_its_length() -> None:
    model = _model([3.0, 1.0], np.eye(2) * 0.4)
    tested = steepest_ascent_cone(model, directions=[{"x1": 1.0, "x2": 2.0}, {"x1": 0.5, "x2": 1.0}])["directions"]
    assert tested["f_statistic"].iloc[0] == pytest.approx(tested["f_statistic"].iloc[1])


def test_the_fraction_of_directions_is_the_fraction_in_the_cone() -> None:
    """Directions spread uniformly over all directions fall in the cone as often as fraction_of_directions says."""
    model = _model([2.0, -1.0, 0.5, 1.5], np.eye(4) * 0.5)
    rng = np.random.default_rng(1)
    cone = steepest_ascent_cone(model, directions=_uniform_directions(rng, 20_000, 4))

    found = cone["directions"]["in_cone"].mean()
    assert found == pytest.approx(cone["fraction_of_directions"], abs=4 * math.sqrt(0.25 / 20_000))
    assert 0.1 < cone["fraction_of_directions"] < 0.9


@pytest.mark.slow
@pytest.mark.parametrize(
    "runs",
    [
        list(itertools.product((-1.0, 1.0), repeat=3)),  # a 2^3: the slopes are uncorrelated, the cone round
        [*list(itertools.product((-1.0, 1.0), repeat=3))[1:], (0.5, 0.5, -1.0), (1.0, 0.0, 0.0)],  # correlated slopes
    ],
)
def test_the_cone_holds_the_true_direction_as_often_as_its_confidence(runs: list) -> None:
    """Responses of a known gradient plus noise, refitted 4,000 times: the 95% cone holds the true direction in 95%."""
    design = np.column_stack([np.ones(len(runs)), np.array(runs)])
    unscaled = np.linalg.inv(design.T @ design)
    truth = np.array([10.0, 1.0, 0.5, -0.25])
    rng = np.random.default_rng(7)
    n_sims, covered = 4000, 0
    for _ in range(n_sims):
        y = design @ truth + rng.standard_normal(len(runs))
        fitted = unscaled @ design.T @ y
        df = len(runs) - 4
        mse = float(np.sum((y - design @ fitted) ** 2) / df)
        model = {
            "coefficients": [
                {"term": term, "coefficient": value}
                for term, value in zip(["Intercept", "x1", "x2", "x3"], fitted, strict=True)
            ],
            "factor_names": ["x1", "x2", "x3"],
            "unscaled_covariance": unscaled.tolist(),
            "model_summary": {"mse_residual": mse, "df_residual": df},
        }
        try:
            tested = steepest_ascent_cone(model, directions=[dict(zip(["x1", "x2", "x3"], truth[1:], strict=True))])
        except NoSteepestDirectionError:  # pragma: no cover - a draw with every slope exactly zero
            continue
        covered += bool(tested["directions"]["in_cone"].iloc[0])

    assert covered / n_sims == pytest.approx(0.95, abs=4 * math.sqrt(0.95 * 0.05 / n_sims))


# --------------------------------------------------------------------------- the options
def test_correlated_slopes_give_a_cone_that_is_not_round() -> None:
    unscaled = np.array([[0.5, 0.2], [0.2, 0.5]])
    cone = steepest_ascent_cone(_model([3.0, 1.0], unscaled))
    assert not cone["circular"]
    assert cone["sin_squared"] == pytest.approx(
        cone["f_critical"] / (np.array([3.0, 1.0]) @ np.linalg.inv(unscaled) @ [3.0, 1.0])
    )


def test_a_known_error_takes_chi_square() -> None:
    """With sigma known the test is chi-square on k - 1 degrees of freedom: on 2, its upper tail is exp(-x / 2)."""
    model = _model([3.0, 1.0, 0.5], np.eye(3) * 0.1)
    model["model_summary"] = {"prior_sigma": 2.0}
    cone = steepest_ascent_cone(model, significance_level=0.1, directions=[{"x1": 1.0, "x2": 0.0, "x3": 0.0}])
    assert math.isinf(cone["df_residual"])
    assert cone["f_critical"] == pytest.approx(-2 * math.log(0.1) / 2)
    statistic = cone["directions"]["f_statistic"].iloc[0]
    assert cone["directions"]["p_value"].iloc[0] == pytest.approx(math.exp(-statistic * 2 / 2))


def test_to_minimize_the_cone_is_about_the_descent() -> None:
    up = steepest_ascent_cone(_model([3.0, 1.0], np.eye(2) * 0.4))
    down = steepest_ascent_cone(_model([3.0, 1.0], np.eye(2) * 0.4), goal="minimize")
    assert down["angle_degrees"] == pytest.approx(up["angle_degrees"])
    assert down["direction_vector"]["x1"] == pytest.approx(-up["direction_vector"]["x1"])
    assert down["gradient"] == up["gradient"]


def test_slopes_lost_in_the_noise_leave_every_direction_possible() -> None:
    cone = steepest_ascent_cone(_model([0.3, -0.2], np.eye(2) * 1.0), directions=[{"x1": -1.0, "x2": 0.0}])
    assert cone["angle_degrees"] is None
    assert cone["t_value"] is None
    assert cone["fraction_of_directions"] == 1.0
    assert cone["sin_squared"] >= 1
    assert cone["directions"]["in_cone"].iloc[0]


# --------------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    ("change", "kwargs", "error", "message"),
    [
        ({"coefficients": None}, {}, ValueError, r"model has no \['coefficients'\]"),
        ({}, {"factors": ["x1", "x9"]}, ValueError, r"factors names \['x9'\]"),
        ({}, {"factors": ["x1"]}, ValueError, "two factors or more"),
        ({}, {"factors": ["x1", "x1"]}, ValueError, "two factors or more"),
        ({"unscaled_covariance": None}, {}, ValueError, "no unscaled_covariance"),
        ({"model_summary": {"mse_residual": 1.0, "df_residual": 0}}, {}, ValueError, "no estimate of the error"),
        ({"model_summary": {"mse_residual": np.nan, "df_residual": 5}}, {}, ValueError, "error variance is nan"),
        ({"model_summary": {"prior_sigma": 0.0}}, {}, ValueError, "error variance is 0.0"),
        ({}, {"goal": "best"}, ValueError, "goal must be"),
        ({}, {"significance_level": 1.5}, ValueError, "significance_level must be"),
        ({}, {"directions": [{"x1": 1.0}]}, ValueError, r"directions has no column for \['x2'\]"),
        ({}, {"directions": [{"x1": 0.0, "x2": 0.0}]}, ValueError, "not all of them zero"),
        ({}, {"directions": [{"x1": np.nan, "x2": 1.0}]}, ValueError, "finite value"),
    ],
)
def test_what_the_cone_cannot_take_is_refused(change: dict, kwargs: dict, error: type, message: str) -> None:
    model = _model([3.0, 1.0], np.eye(2) * 0.4)
    for key, value in change.items():
        if value is None:
            del model[key]
        else:
            model[key] = value
    with pytest.raises(error, match=message):
        steepest_ascent_cone(model, **kwargs)


def test_a_factor_without_a_first_order_term_is_refused() -> None:
    model = _model([3.0, 1.0], np.eye(2) * 0.4)
    model["coefficients"][2]["term"] = "x1:x2"
    with pytest.raises(ValueError, match=r"no first-order term for \['x2'\]"):
        steepest_ascent_cone(model)


def test_a_flat_model_has_no_direction() -> None:
    with pytest.raises(NoSteepestDirectionError, match=r"Every slope of \['x1', 'x2'\] is zero"):
        steepest_ascent_cone(_model([0.0, 0.0], np.eye(2) * 0.4))


def test_a_slope_that_is_not_a_number_is_refused() -> None:
    """A NaN slope made the gradient's length NaN, and the cone held every direction."""
    with pytest.raises(ValueError, match=r"slopes of \['x1', 'x2'\] are \[nan, 1.0\]"):
        steepest_ascent_cone(_model([np.nan, 1.0], np.eye(2) * 0.4))


def test_slopes_the_design_cannot_tell_apart_are_refused() -> None:
    """With B the same as A, the slopes' covariance is singular: the cone was drawn from rounding noise."""
    rows = [(a, a, c) for a in (-1.0, 1.0) for c in (-1.0, 1.0)] * 2
    runs = pd.DataFrame(rows, columns=["A", "B", "C"])
    y = pd.Series([10.0, 12.0, 15.0, 18.0, 11.0, 12.5, 15.5, 17.0], name="y")
    with pytest.warns(RuntimeWarning, match="not estimable"):
        model = analyze_experiment(runs, y, model="A + B + C", analysis_type=["coefficients"])
    with pytest.raises(ValueError, match=r"cannot estimate the slopes of \['A', 'B', 'C'\] apart"):
        steepest_ascent_cone(model)


def test_slopes_in_units_far_apart_are_not_called_singular() -> None:
    """The covariance is judged as correlations: variances 1e-10 and 1e10 are no singular matrix."""
    cone = steepest_ascent_cone(_model([3e-5, 1e5], np.diag([1e-10, 1e10]) * 0.1))
    assert cone["angle_degrees"] == pytest.approx(
        steepest_ascent_cone(_model([3.0, 1.0], np.eye(2) * 0.1))["angle_degrees"]
    )


def test_actual_units_give_the_slopes_at_the_center_only_for_a_first_order_model() -> None:
    """In actual units a first-order coefficient is the slope at T = 0 and P = 0 once T:P is in the model."""
    runs = pd.DataFrame([(t, p) for t in (100.0, 200.0) for p in (10.0, 20.0)] * 2, columns=["T", "P"])
    y = pd.Series([50.0, 58.0, 59.0, 70.0, 51.0, 57.0, 60.5, 71.0], name="y")
    coded = steepest_ascent_cone(analyze_experiment(runs, y, model="T + P", analysis_type=["coefficients"]))
    actual = analyze_experiment(runs, y, model="T + P", analysis_type=["coefficients"], coding="actual")
    assert steepest_ascent_cone(actual)["fraction_of_directions"] == pytest.approx(coded["fraction_of_directions"])
    bent = analyze_experiment(runs, y, model="T + P + T:P", analysis_type=["coefficients"], coding="actual")
    with pytest.raises(ValueError, match=r"\['P', 'T'\] are not 0 at the center of the design, and \['T:P'\] hold"):
        steepest_ascent_cone(bent)
    # Runs coded already: 0 is the center, and the slopes at the center are the first-order coefficients.
    centred = runs.assign(T=(runs["T"] - 150) / 50, P=(runs["P"] - 15) / 5)
    already = analyze_experiment(centred, y, model="T + P + T:P", analysis_type=["coefficients"], coding="actual")
    coded_bent = analyze_experiment(runs, y, model="T + P + T:P", analysis_type=["coefficients"])
    assert steepest_ascent_cone(already)["angle_degrees"] == pytest.approx(
        steepest_ascent_cone(coded_bent)["angle_degrees"]
    )


def test_one_direction_can_be_a_dict() -> None:
    cone = steepest_ascent_cone(_model([3.0, 1.0], np.eye(2) * 0.4), directions={"x1": 3.0, "x2": 1.0})
    assert cone["directions"]["in_cone"].tolist() == [True]
