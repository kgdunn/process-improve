"""The Box-Cox interval for lambda: the likelihood ratio's, and the allowances the books draw (#801 F1, F8).

Box, Hunter and Hunter (1978, sections 7.8 and 10.10) and Montgomery (2013, Equation 15.2) bound
the interval by the critical sum of squares S_min (1 + t^2 / nu), and read its limits off a plot
of S(lambda). Their critical values reproduce wherever their S_min does; their limits, read by
eye, agree with the solved ones to within 0.03.
"""

from __future__ import annotations

import itertools
import json
import warnings

import numpy as np
import pandas as pd
import pytest
from patsy import dmatrix
from scipy import stats

from process_improve.experiments import analyze_experiment, reference_catalogue
from process_improve.experiments._analyses.box_cox import (
    _profile,
    _run_box_cox,
    box_cox_profile,
    box_cox_shifted_profile,
)
from tests._rates import assert_rate


def _runs(source: str, name: str) -> pd.DataFrame:
    path = reference_catalogue._CATALOGUE_DIR / f"{source}.json"
    entry = next(e for e in json.loads(path.read_text(encoding="utf-8"))["experiments"] if e["name"] == name)
    return pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"])


def _box_cox(runs: pd.DataFrame, factors: list[str], model: str) -> dict:
    """Return the box_cox analysis, as ``analyze_experiment`` gives it for the model."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the model's own fit warns of nothing the interval depends on
        return analyze_experiment(runs[factors], runs["y"], model=model, analysis_type="box_cox")["box_cox"]


#: Each source's runs, the factors and model of its Box-Cox analysis, the library's t limits, and the printed ones.
BOOKS = [
    pytest.param(
        ("box-hunter-hunter-1978", "bhh-toxic-agents", ["poison", "treatment"], "poison + treatment"),
        (-1.168, -0.325),
        (-1.18, -0.32),
        id="bhh-7.8-toxic-agents",
    ),
    pytest.param(
        ("box-hunter-hunter-1978", "bhh-daniel-drill-2-4", ["A", "B", "C", "D"], "A + B + C + D"),
        (-0.304, 0.196),
        (-0.32, 0.21),
        id="bhh-10.10-drill",
    ),
    pytest.param(
        ("montgomery-2013", "montgomery-peak-discharge-box-cox", ["method"], "method"),
        (0.299, 0.792),
        (0.27, 0.77),
        id="montgomery-15.1.1",
    ),
]


@pytest.mark.parametrize(("entry", "solved", "printed"), BOOKS)
def test_the_t_interval_is_the_one_the_books_read_off_their_plots(entry, solved, printed):
    source, name, factors, model = entry
    found = _box_cox(_runs(source, name), factors, model)
    t_interval = found["intervals"]["t"]
    nu = found["residual_df"]
    assert t_interval["critical_sse"] == pytest.approx(found["sse"] * (1 + stats.t.ppf(0.975, nu) ** 2 / nu))
    assert t_interval["lambda_ci"] == pytest.approx(solved, abs=5e-4)
    assert t_interval["lambda_ci"] == pytest.approx(printed, abs=0.03), "read off a plot, by eye"
    likelihood = found["intervals"]["likelihood"]
    assert found["lambda_ci"] == likelihood["lambda_ci"], "lambda_ci stays the likelihood ratio's"
    assert likelihood["lambda_ci"][0] > t_interval["lambda_ci"][0]
    assert likelihood["lambda_ci"][1] < t_interval["lambda_ci"][1], "the t allowance widens it, on few df"


def test_the_critical_sums_of_squares_the_books_print():
    """BHH 7.8 prints 0.322 (1 + 4.08/42) = 0.353. BHH 10.10's 2.59 (1 + t^2/11) = 3.73 and Montgomery's 35.00 (1 +
    2.086^2/20) = 42.61 start from an S_min read off their plots; the runs give 2.539 and 35.27.
    """
    toxic = _box_cox(_runs("box-hunter-hunter-1978", "bhh-toxic-agents"), ["poison", "treatment"], "poison + treatment")
    assert (toxic["sse"], toxic["residual_df"]) == (pytest.approx(0.322, abs=5e-4), 42)
    assert toxic["intervals"]["t"]["critical_sse"] == pytest.approx(0.353, abs=5e-4)
    drill = _box_cox(_runs("box-hunter-hunter-1978", "bhh-daniel-drill-2-4"), ["A", "B", "C", "D"], "A + B + C + D")
    assert (drill["sse"], drill["residual_df"]) == (pytest.approx(2.539, abs=5e-4), 11)
    peak = _box_cox(_runs("montgomery-2013", "montgomery-peak-discharge-box-cox"), ["method"], "method")
    assert (peak["sse"], peak["residual_df"]) == (pytest.approx(35.27, abs=5e-3), 20)
    assert peak["intervals"]["t"]["critical_sse"] == pytest.approx(35.27 * (1 + 2.086**2 / 20), abs=0.01)


#: Box and Draper (2007): each case's runs, factors and model, and the 95% limits its rule (8.4.5) gives.
BOX_DRAPER = [
    pytest.param("box-draper-8-textile-transformation", "Y", "x1 + x2 + x3", (-0.194, 0.076), id="textile-8.4"),
    pytest.param(
        "box-draper-8-exercise-8-5-mooney-viscosity-silica-carbon-black",
        "y",
        "x1 + x2 + x3",
        (-2.38, 0.71),
        id="ex-8.5",
    ),
]


@pytest.mark.parametrize(("name", "response", "model", "solved"), BOX_DRAPER)
def test_the_chi2_residual_interval_is_box_and_drapers_rule(name, response, model, solved):
    """Eq. (8.4.5): ln S(lambda) - ln S(lambda_hat) <= chi2(1) / nu, on the nu residual degrees of freedom."""
    runs = _runs("box-draper-2007", name).rename(columns={response: "y"})
    found = _box_cox(runs, ["x1", "x2", "x3"], model)
    rule = found["intervals"]["chi2_residual"]
    nu = found["residual_df"]
    assert np.log(rule["critical_sse"] / found["sse"]) == pytest.approx(stats.chi2.ppf(0.95, 1) / nu)
    assert rule["lambda_ci"] == pytest.approx(solved, abs=5e-3)
    # on nu < n degrees of freedom it is wider than the likelihood ratio's interval, on the n runs
    assert rule["lambda_ci"][0] < found["intervals"]["likelihood"]["lambda_ci"][0]
    assert rule["lambda_ci"][1] > found["intervals"]["likelihood"]["lambda_ci"][1]


@pytest.mark.parametrize("interval", ["likelihood", "t", "chi2_residual"])
def test_each_end_is_where_s_lambda_meets_the_critical_value(interval):
    """The ends are solved for, not taken at a point of the 0.001 grid."""
    peak = _runs("montgomery-2013", "montgomery-peak-discharge-box-cox")
    y, exog = peak["y"].to_numpy(dtype=float), np.asarray(dmatrix("C(method)", peak), dtype=float)
    profile = _profile(y, exog)
    lmbda, (low, high) = box_cox_profile(y, exog, interval=interval)
    assert lmbda == profile.lmbda
    found = _box_cox(peak, ["method"], "method")["intervals"][interval]
    assert [low, high] == pytest.approx(found["lambda_ci"])
    for end in (low, high):
        assert profile.sse(end) == pytest.approx(found["critical_sse"], rel=1e-9)
    if interval == "likelihood":
        # 2 (L(lambda_hat) - L(lambda)) = chi2(1) at each end, with L(lambda) = -n/2 log S(lambda)
        assert len(y) * np.log(profile.sse(low) / profile.s_min) == pytest.approx(stats.chi2.ppf(0.95, 1))


#: An unreplicated 2^3 and the models that leave 0, 1 and 2 residual degrees of freedom.
CUBE = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
FEW = {0: "A * B * C", 1: "(A + B + C) ** 2", 2: "A * B + A:C + C"}


def _log_linear(rng: np.random.Generator) -> pd.DataFrame:
    """Return the runs with a response whose log is linear in the factors: the true lambda is 0."""
    return CUBE.assign(y=np.exp(3 + 0.3 * CUBE["A"] + 0.2 * CUBE["B"] + rng.normal(0, 0.1, len(CUBE))))


@pytest.mark.parametrize("residual_df", [0, 1])
def test_a_model_with_too_few_residual_df_has_no_power_and_a_note_says_why(residual_df):
    """EX5-23 (#1969): some power took the one residual to zero, and half of the intervals had no width."""
    runs = _log_linear(np.random.default_rng(0))
    model = "interactions" if residual_df else FEW[0]  # one is what the default model leaves
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the saturated fit divides by its zero degrees of freedom
        found = analyze_experiment(
            runs, response_column="y", model=model, analysis_type="box_cox", box_cox_shifts=[-1.0, 0.0, 5.0]
        )["box_cox"]
    for withheld in (found, found["shifted"]):
        assert withheld["residual_df"] == residual_df
        assert withheld["lambda"] is withheld["sse"] is None
        assert withheld["note"].startswith(f"The model leaves {residual_df} residual degree")
    assert found["lambda_ci"] is found["recommendation"] is found["transformed_values"] is None
    assert found["intervals"] == {"likelihood": None, "t": None, "chi2_residual": None}
    assert found["shifted"]["regions"] is None
    json.dumps(found)
    exog = np.asarray(dmatrix(FEW[residual_df], runs), dtype=float)
    with pytest.raises(ValueError, match=r"choosing a power by the likelihood needs 2 or more.*Fit a smaller model"):
        box_cox_profile(runs["y"].to_numpy(dtype=float), exog)
    with pytest.raises(ValueError, match=r"name the transform, such as transform='log'"):
        analyze_experiment(runs, response_column="y", model=model, transform="box_cox")


def test_a_power_and_a_shift_need_one_residual_df_more_than_a_power():
    runs = _log_linear(np.random.default_rng(0))
    exog = np.asarray(dmatrix(FEW[2], runs), dtype=float)
    found = _run_box_cox(runs, "y", exog=exog, shifts=[-1.0, 0.0, 5.0])["box_cox"]
    assert found["residual_df"] == 2
    assert found["lambda"] is not None
    assert "note" not in found
    assert found["shifted"]["lambda"] is None
    assert "choosing a power and a shift by the likelihood needs 3 or more" in found["shifted"]["note"]


@pytest.mark.parametrize("y", [[5.0] * 6, [2.0, 2.0, 4.0, 4.0, 6.0, 6.0]], ids=["constant", "on the plane"])
def test_a_response_the_model_fits_exactly_has_no_power(y):
    """Residual degrees of freedom are left, and no residual: at lambda = 1 the second lies on the line."""
    runs = pd.DataFrame({"x": [-1.0, -1.0, 0.0, 0.0, 1.0, 1.0], "y": y})
    exog = np.column_stack([np.ones(6), runs["x"]])
    found = _run_box_cox(runs, "y", exog=exog)["box_cox"]
    assert (found["lambda"], found["residual_df"]) == (None, 4)
    assert found["note"].startswith("The model fits every run exactly")
    with pytest.raises(ValueError, match="fits every run exactly"):
        box_cox_profile(runs["y"].to_numpy(), exog)


@pytest.mark.slow
def test_at_the_least_residual_df_allowed_the_t_interval_holds_the_true_power_at_its_stated_rate():
    """At one residual degree of freedom the same interval missed the true power in half of the cases."""
    exog = np.asarray(dmatrix(FEW[2], CUBE), dtype=float)

    def missed(rng: np.random.Generator) -> bool:
        low, high = box_cox_profile(_log_linear(rng)["y"].to_numpy(), exog, interval="t")[1]
        return not low <= 0 <= high

    assert_rate(missed, 0.05, draws=300)


def test_an_unknown_convention_is_refused():
    runs = _runs("montgomery-2013", "montgomery-peak-discharge-box-cox")
    exog = np.asarray(dmatrix("C(method)", runs), dtype=float)
    with pytest.raises(ValueError, match="interval must be one of"):
        box_cox_profile(runs["y"].to_numpy(dtype=float), exog, interval="symmetric")


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, float("nan"), True])
def test_an_alpha_outside_zero_to_one_is_refused(alpha):
    y = np.array([1.0, 2.0, 4.0, 3.0, 6.0, 5.0])
    exog = np.column_stack([np.ones(6), np.arange(6.0)])
    with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
        box_cox_profile(y, exog, alpha=alpha)


def test_analyze_experiment_refuses_a_significance_level_outside_zero_to_one():
    runs = pd.DataFrame({"A": [-1, 1, -1, 1, 0], "B": [-1, -1, 1, 1, 0], "y": [3.0, 5.0, 4.0, 7.0, 4.5]})
    with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
        analyze_experiment(
            runs, response_column="y", model="main_effects", analysis_type="box_cox", significance_level=0
        )


# --------------------------------------------------------------------------- the shifted family (#801 F7)
def _textile() -> tuple[np.ndarray, np.ndarray]:
    """Return Box and Draper's textile runs (Section 8.4) and their planar model's matrix."""
    runs = _runs("box-draper-2007", "box-draper-8-textile-transformation")
    return runs["Y"].to_numpy(dtype=float), np.asarray(dmatrix("x1 + x2 + x3", runs), dtype=float)


def test_the_textile_runs_need_no_shift_as_box_and_draper_find():
    """Box and Draper, p. 292, from Figure 8.10: "There is no indication that a nonzero value of lambda2 is needed"."""
    y, exog = _textile()
    found = box_cox_shifted_profile(y, exog, np.linspace(-85.0, 500.0, 118))
    assert (found["lambda"], found["shift"]) == (pytest.approx(-0.041, abs=1e-3), pytest.approx(-7.2, abs=0.1))
    assert found["residual_df"] == 23
    assert found["at_end"] is None
    assert all(region["unshifted_inside"] for region in found["regions"].values())
    # The least S over every shift is below the unshifted one, which the one-power analysis finds.
    assert found["sse"] <= _profile(y, exog).s_min
    assert len(found["sse_grid"]) == 118
    assert len(found["sse_grid"][0]) == len(found["lambdas"]) == 601


def test_the_shift_a_response_was_made_with_is_found_and_s_is_the_likelihood():
    """Runs whose log of y + 15 is linear in the factors: the pair chosen is near (0, 15)."""
    rng = np.random.default_rng(1)
    settings = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=3)))
    exog = np.column_stack([np.ones(len(settings)), settings])
    y = np.exp(3 + settings @ [0.6, -0.4, 0.3] + rng.normal(0, 0.05, len(settings))) - 15.0
    found = box_cox_shifted_profile(y, exog, np.linspace(-y.min() + 0.5, 60.0, 120))
    assert (found["lambda"], found["shift"]) == (pytest.approx(0.0, abs=0.1), pytest.approx(15.0, abs=1.0))
    assert found["regions"]["likelihood"]["unshifted_inside"] is None, "a response below 0 needs a shift"

    def log_likelihood(power: float, shift: float) -> float:
        shifted = y + shift
        z = (shifted**power - 1) / power
        resid = z - exog @ np.linalg.lstsq(exog, z, rcond=None)[0]
        return -len(y) / 2 * np.log(resid @ resid) + (power - 1) * np.log(shifted).sum()

    assert -len(y) / 2 * np.log(found["sse"]) == pytest.approx(log_likelihood(found["lambda"], found["shift"]))


def test_a_coarse_grid_of_shifts_finds_the_pair_a_fine_one_does():
    """The shift is refined with the power free, not held near its grid point."""
    settings = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)))
    exog = np.column_stack([np.ones(9), settings])
    y = np.array([3.94, 4.338, 4.947, 5.631, 6.83, 8.053, 10.4, 13.012, 17.204])
    coarse = box_cox_shifted_profile(y, exog, np.linspace(-3.55, 51.6, 10))
    fine = box_cox_shifted_profile(y, exog, np.linspace(-3.55, 51.6, 400))
    assert (coarse["lambda"], coarse["shift"]) == (
        pytest.approx(fine["lambda"], abs=1e-3),
        pytest.approx(fine["shift"], abs=1e-2),
    )
    assert coarse["sse"] == pytest.approx(fine["sse"], rel=1e-6)


def test_a_shift_near_minus_the_least_response_is_not_taken_for_a_fit():
    """S falls to 0 as the shift nears -90, the least textile response; the pair is the minimum inside."""
    y, exog = _textile()
    found = box_cox_shifted_profile(y, exog, [-89.999, -85.0, 0.0, 100.0, 500.0])
    assert (found["lambda"], found["shift"]) == (pytest.approx(-0.041, abs=1e-3), pytest.approx(-7.2, abs=0.1))
    assert all(region["unshifted_inside"] for region in found["regions"].values())


@pytest.mark.parametrize(("shifts", "end"), [([20.0, 30.0, 40.0], "lower"), ([12.0, 13.0, 14.0], "upper")])
def test_a_pair_at_an_end_of_the_shifts_has_no_regions(shifts, end):
    """Runs made with a shift of 15: a range on either side of it holds no minimum."""
    rng = np.random.default_rng(1)
    settings = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=3)))
    exog = np.column_stack([np.ones(len(settings)), settings])
    y = np.exp(3 + settings @ [0.6, -0.4, 0.3] + rng.normal(0, 0.05, len(settings))) - 15.0
    found = box_cox_shifted_profile(y, exog, shifts)
    assert found["at_end"] == end
    assert found["shift"] == pytest.approx(shifts[0] if end == "lower" else shifts[-1])
    assert found["regions"] is None


def test_the_two_powers_regions_take_two_degrees_of_freedom():
    y, exog = _textile()
    found = box_cox_shifted_profile(y, exog, [-80.0, 0.0, 80.0], alpha=0.1)
    s_min, nu, n = found["sse"], found["residual_df"], len(y)
    regions = {name: region["critical_sse"] for name, region in found["regions"].items()}
    assert regions["likelihood"] == pytest.approx(s_min * np.exp(stats.chi2.ppf(0.9, 2) / n))
    assert regions["chi2_residual"] == pytest.approx(s_min * np.exp(stats.chi2.ppf(0.9, 2) / nu))
    assert regions["t"] == pytest.approx(s_min * (1 + 2 * stats.f.ppf(0.9, 2, nu) / nu))
    assert regions["t"] == pytest.approx(regions["chi2_residual"]), "1 + 2 F / nu = exp(chi2_2 / nu)"
    assert found["confidence_level"] == pytest.approx(0.9)


def test_a_shifted_response_the_model_fits_exactly_has_no_pair():
    found = box_cox_shifted_profile(np.full(6, 5.0), np.ones((6, 1)), [0.0, 1.0, 2.0])
    assert found["lambda"] is found["shift"] is found["regions"] is None
    assert found["note"].startswith("The model fits every run exactly")


@pytest.mark.parametrize(
    ("shifts", "message"),
    [
        ([1.0], "two or more finite values in increasing order"),
        ([2.0, 1.0], "two or more finite values in increasing order"),
        ([0.0, float("inf")], "two or more finite values in increasing order"),
        ([-3.0, 1.0], "the shifts must be above -2; the first is -3"),
        (5.0, "got 5.0"),
        ([0.0, 1e12], r"must be at most 6.99999e\+06, a million times the response's range"),
    ],
)
def test_shifts_that_cannot_be_searched_are_refused(shifts, message):
    y = np.array([2.0, 5.0, 4.0, 9.0, 3.0])
    with pytest.raises(ValueError, match=message):
        box_cox_shifted_profile(y, np.ones((5, 1)), shifts)


def test_shifts_where_s_overflows_are_refused():
    y = np.array([1e-200, 5.0, 4.0, 9.0, 3.0])
    with pytest.raises(ValueError, match="S overflows at the shift 0"):
        box_cox_shifted_profile(y, np.ones((5, 1)), [0.0, 1.0])


def test_shifts_without_the_box_cox_analysis_are_refused():
    runs = pd.DataFrame({"x": [-1.0, -1.0, 0.0, 0.0, 1.0, 1.0], "y": [1.0, 1.5, 2.0, 2.5, 7.0, 8.0]})
    with pytest.raises(ValueError, match="add it to analysis_type"):
        analyze_experiment(runs, response_column="y", model="main_effects", box_cox_shifts=[0.0, 1.0])


def test_the_box_cox_analysis_adds_the_shifted_family_when_given_shifts():
    runs = pd.DataFrame({"x": [-1.0, -1.0, 0.0, 0.0, 1.0, 1.0], "y": [-1.0, -0.5, 2.0, 2.5, 7.0, 8.0]})
    found = analyze_experiment(
        runs, response_column="y", model="main_effects", analysis_type="box_cox", box_cox_shifts=[1.5, 3.0, 6.0]
    )["box_cox"]
    assert found["error"] == "Box-Cox requires all positive response values."
    assert found["shifted"]["shifts"] == [1.5, 3.0, 6.0]
    exog = np.column_stack([np.ones(6), runs["x"]])
    assert found["shifted"]["sse"] == pytest.approx(box_cox_shifted_profile(runs["y"], exog, [1.5, 3.0, 6.0])["sse"])
    positive = _run_box_cox(runs.assign(y=runs["y"] + 2), "y", exog=exog, shifts=[-0.5, 0.0, 2.0, 10.0, 50.0])[
        "box_cox"
    ]
    assert positive["shifted"]["regions"]["likelihood"]["unshifted_inside"] is not None
    assert "shifted" not in _run_box_cox(runs.assign(y=runs["y"] + 2), "y", exog=exog)["box_cox"]
