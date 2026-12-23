"""Generalized linear models in ``analyze_experiment``, checked against Montgomery (2013), section 15.1.

The coupon redemptions (Table 15.1) are fitted by Minitab's binary logistic regression, the grill
defects (Table 15.4) by a Poisson model and the worsted yarn's cycles to failure (Table 15.6) by a
gamma model with a log link, both in SAS's GENMOD.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import reference_catalogue
from process_improve.experiments._analyses.glm import GlmSpec, run_glm
from process_improve.experiments._tools.analyze_experiment import AnalyzeExperimentInput, analyze_experiment_tool
from process_improve.experiments.analysis import analyze_experiment


def _runs(name: str) -> pd.DataFrame:
    source = json.loads((reference_catalogue._CATALOGUE_DIR / "montgomery-2013.json").read_text(encoding="utf-8"))
    entry = next(e for e in source["experiments"] if e["name"] == name)
    return pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"]).astype(float)


@pytest.fixture(scope="module")
def coupons() -> pd.DataFrame:
    return _runs("montgomery-coupon-logistic-regression").assign(n=1000.0)


def test_logistic_regression_reproduces_minitab(coupons):
    """Minitab's reduced model: coefficients, standard errors, z, odds ratios and the fit statistics."""
    out = analyze_experiment(
        coupons,
        response_column="redeemed",
        model="redeemed ~ A + B + C + B:C",
        analysis_type="glm",
        family="binomial",
        trials="n",
    )["glm"]
    rows = {row["term"]: row for row in out["coefficients"]}
    assert rows["A"]["coefficient"] == pytest.approx(0.168675, abs=5e-7)
    assert rows["A"]["std_error"] == pytest.approx(0.0254235, abs=5e-8)
    assert rows["B:C"]["z_value"] == pytest.approx(-1.61, abs=0.005)
    assert rows["C"]["p_value"] == pytest.approx(0.364, abs=5e-4)
    assert (rows["A"]["exp_coefficient"], rows["A"]["exp_ci_low"], rows["A"]["exp_ci_high"]) == pytest.approx(
        (1.18, 1.13, 1.24), abs=0.005
    )
    assert out["log_likelihood_trials"] == pytest.approx(-4615.346, abs=5e-4)
    fit = out["goodness_of_fit"]
    assert (fit["pearson"]["statistic"], fit["pearson"]["df"], fit["pearson"]["p_value"]) == pytest.approx(
        (1.53593, 3, 0.674), abs=5e-4
    )
    assert fit["deviance"]["statistic"] == pytest.approx(1.53602, abs=5e-5)
    hosmer = fit["hosmer_lemeshow"]  # eight distinct runs, each its own group
    assert (hosmer["statistic"], hosmer["df"], hosmer["p_value"]) == pytest.approx((1.53593, 6, 0.957), abs=5e-4)


def test_one_trial_per_row_gives_the_same_fit_as_the_counts(coupons):
    """Successes out of trials, or each trial as its own 0/1 row: the same coefficients and standard errors."""
    small = coupons.assign(n=20.0, redeemed=lambda d: np.round(d["redeemed"] / 50))
    rows = [{"A": r.A, "B": r.B, "C": r.C, "y": float(i < r.redeemed)} for r in small.itertuples() for i in range(20)]
    grouped = run_glm(small, "redeemed ~ A + B", GlmSpec("binomial", trials="n"))
    single = run_glm(pd.DataFrame(rows), "y ~ A + B", "binomial")
    for a, b in zip(grouped["coefficients"], single["coefficients"], strict=True):
        assert (a["coefficient"], a["std_error"]) == pytest.approx((b["coefficient"], b["std_error"]), rel=1e-6)


def test_poisson_means_and_their_intervals_reproduce_genmod():
    """The grill defects: the fitted mean of runs 1 and 2 with its 95% interval, from exp of the linear predictor's."""
    out = run_glm(_runs("montgomery-grill-defects-glm"), "c ~ D + F + B:G", "poisson")
    assert [row["coefficient"] for row in out["coefficients"]] == pytest.approx(
        [1.128, -0.896, -1.176, -0.737], abs=5e-4
    )
    first, second = out["fitted"][:2]
    assert (first["predicted"], first["ci_low"], first["ci_high"]) == pytest.approx((51.26, 42.45, 61.90), abs=0.005)
    assert (second["predicted"], second["ci_low"], second["ci_high"]) == pytest.approx((11.74, 8.14, 16.94), abs=0.005)
    assert out["dispersion"] == 1.0


def test_gamma_intervals_follow_the_package_convention_asked_for():
    """GENMOD's maximum-likelihood dispersion and observed information reproduce Montgomery's intervals; R's do not."""
    yarn = _runs("montgomery-worsted-yarn-glm")
    sas = run_glm(yarn, "cycles ~ x1 + x2 + x3", GlmSpec("gamma", link="log", dispersion="ml", information="observed"))
    first = sas["fitted"][0]
    assert (first["predicted"], first["ci_low"], first["ci_high"]) == pytest.approx((680.52, 583.83, 793.22), abs=0.005)
    r_like = run_glm(yarn, "cycles ~ x1 + x2 + x3", GlmSpec("gamma", link="log"))
    assert r_like["fitted"][0]["predicted"] == pytest.approx(first["predicted"])  # the same fit,
    assert r_like["fitted"][0]["ci_low"] < first["ci_low"]  # a wider interval
    assert r_like["dispersion"] == pytest.approx(r_like["pearson_chi2"] / r_like["df_residual"])
    assert [row["coefficient"] for row in sas["coefficients"]] == pytest.approx([6.35, 0.84, -0.63, -0.39], abs=0.005)


def test_observed_and_expected_information_agree_under_the_canonical_link():
    defects = _runs("montgomery-grill-defects-glm")
    expected = run_glm(defects, "c ~ D + F", GlmSpec("poisson", information="expected"))
    observed = run_glm(defects, "c ~ D + F", GlmSpec("poisson", information="observed"))
    for a, b in zip(expected["coefficients"], observed["coefficients"], strict=True):
        assert a["std_error"] == pytest.approx(b["std_error"], rel=1e-8)


def test_a_mean_is_predicted_at_new_settings_with_its_interval():
    yarn = _runs("montgomery-worsted-yarn-glm")
    centre = pd.DataFrame({"x1": [0.0], "x2": [0.0], "x3": [0.0]})
    out = analyze_experiment(
        yarn,
        response_column="cycles",
        model="cycles ~ x1 + x2 + x3",
        analysis_type="glm",
        family="gamma",
        link="log",
        new_points=centre,
    )["glm"]
    predicted = out["predictions"][0]
    assert predicted["predicted"] == pytest.approx(np.exp(out["coefficients"][0]["coefficient"]))
    assert predicted["ci_low"] < predicted["predicted"] < predicted["ci_high"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "needs a family"),
        ({"family": "normal"}, "family must be one of"),
        ({"family": "binomial", "link": "nope"}, "link must be one of"),
        ({"family": "poisson", "trials": 1000}, "for the binomial family"),
        ({"family": "binomial", "trials": "missing"}, "not in the data"),
        ({"family": "gamma", "dispersion": "moments"}, "dispersion must be"),
        ({"family": "gamma", "dispersion": -1.0}, "must be positive"),
        ({"family": "gamma", "information": "fisher"}, "information must be"),
        ({"family": "gamma", "transform": "log"}, "without a transform"),
    ],
)
def test_a_glm_that_cannot_be_fitted_as_asked_is_refused(coupons, options, message):
    with pytest.raises(ValueError, match=message):
        analyze_experiment(coupons, response_column="redeemed", analysis_type="glm", **options)


def test_a_trials_column_with_a_zero_is_refused_as_a_list_with_one_is(coupons):
    """#1001: a zero count in the column reached statsmodels, which divided by it and asked to be reported."""
    coupons = coupons.assign(n=[0.0, *coupons["n"].iloc[1:]])
    options = {"response_column": "redeemed", "model": "main_effects", "analysis_type": "glm", "family": "binomial"}
    for trials in ("n", coupons["n"].tolist()):
        with pytest.raises(ValueError, match="Every run's number of trials must be positive"):
            analyze_experiment(coupons, trials=trials, **options)


def test_the_trials_column_is_not_a_factor(coupons):
    out = analyze_experiment(
        coupons, response_column="redeemed", model="main_effects", analysis_type="glm", family="binomial", trials="n"
    )
    assert out["factor_names"] == ["A", "B", "C"]
    assert [row["term"] for row in out["glm"]["coefficients"]] == ["Intercept", "A", "B", "C"]


def test_the_tool_fits_a_glm(coupons):
    spec = AnalyzeExperimentInput(
        design_matrix=coupons.drop(columns="n").to_dict("records"),
        response_column="redeemed",
        model="main_effects",
        analysis_type="glm",
        family="binomial",
        trials=1000,
    )
    result = analyze_experiment_tool(spec)
    assert result["glm"]["coefficients"][1]["exp_coefficient"] == pytest.approx(1.18, abs=0.005)


@pytest.mark.parametrize(
    ("family", "dispersion"),
    [("gamma", None), ("inverse_gaussian", None), ("gaussian", "deviance"), ("gamma", "ml"), ("poisson", "pearson")],
)
def test_a_saturated_model_cannot_estimate_its_dispersion(family, dispersion):
    """#1680: two runs, two parameters, so no residual df: a dispersion to estimate is refused by name."""
    runs = pd.DataFrame({"A": [-1.0, 1.0], "y": [2.0, 3.0]})
    options = {"family": family} | ({"dispersion": dispersion} if dispersion else {})
    with pytest.raises(ValueError, match=r"fits every run exactly \(it has as many estimable terms as runs\)"):
        analyze_experiment(runs, response_column="y", analysis_type="glm", **options)


@pytest.mark.parametrize(("family", "dispersion"), [("gaussian", "pearson"), ("gamma", "deviance")])
def test_an_exact_fit_with_residual_df_cannot_estimate_its_dispersion(family, dispersion):
    """Four runs, two terms, and the response a line in A: the estimate would be zero (or -1e-16)."""
    runs = pd.DataFrame({"A": [-1.0, 1.0, -1.0, 1.0], "y": [2.0, 3.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="fits every run exactly, so the dispersion"):
        analyze_experiment(runs, response_column="y", analysis_type="glm", family=family, dispersion=dispersion)


@pytest.mark.parametrize("family", ["poisson", "gamma"])
def test_aliased_terms_are_named(family):
    """B is A in every run: the information matrix is singular, and the refusal says which term to drop."""
    runs = pd.DataFrame({"A": [-1.0, 1.0, -1.0, 1.0], "B": [-1.0, 1.0, -1.0, 1.0], "y": [2.0, 5.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match=r"cannot tell the terms \['B'\] apart"):
        analyze_experiment(runs, response_column="y", model="A + B", analysis_type="glm", family=family)


@pytest.mark.parametrize("family", ["poisson", "binomial"])
def test_a_maximum_likelihood_dispersion_is_refused_for_counts(family):
    runs = pd.DataFrame({"A": [-1.0, 1.0, -1.0, 1.0], "y": [0.0, 1.0, 1.0, 1.0]})
    with pytest.raises(ValueError, match="has no dispersion to maximize"):
        analyze_experiment(runs, response_column="y", analysis_type="glm", family=family, dispersion="ml")


@pytest.mark.parametrize("options", [{"family": "poisson"}, {"family": "gamma", "dispersion": 2.0}])
def test_a_saturated_model_with_a_fixed_dispersion_is_fitted(options):
    runs = pd.DataFrame({"A": [-1.0, 1.0], "y": [2.0, 3.0]})
    fit = analyze_experiment(runs, response_column="y", analysis_type="glm", **options)["glm"]
    assert fit["df_residual"] == 0.0
    assert fit["dispersion_method"] == "fixed"


def test_the_tool_returns_the_refusal_of_a_saturated_model():
    spec = AnalyzeExperimentInput(
        design_matrix=[{"A": -1, "y": 2.0}, {"A": 1, "y": 3.0}],
        response_column="y",
        analysis_type="glm",
        family="gamma",
    )
    assert "remove a term, add runs" in analyze_experiment_tool(spec)["error"]


@pytest.fixture(scope="module")
def mixed_factors() -> pd.DataFrame:
    """Return Poisson counts over a temperature in its own units, a factor of two labels and one of three."""
    rows = [(t, s, m) for t in (150.0, 200.0) for s in ("hi", "lo") for m in ("x", "y", "z")] * 2
    runs = pd.DataFrame(rows, columns=["T", "S", "M"])
    mean = np.exp(1.5 + 0.004 * (runs["T"] - 150) + 0.2 * (runs["S"] == "hi") + 0.4 * (runs["M"] == "z"))
    return runs.assign(y=np.random.default_rng(1).poisson(mean).astype(float))


def _glm(runs: pd.DataFrame, **options: object) -> dict:
    return analyze_experiment(
        runs, response_column="y", model="main_effects", analysis_type="glm", family="poisson", **options
    )["glm"]


def test_the_glm_names_its_terms_as_the_least_squares_coefficients_do(mixed_factors):
    """Coded by default: T from -1 to +1, S one -1/+1 column, M effects coded; 'actual' gives the 2.8.0 fit."""
    least_squares = analyze_experiment(
        mixed_factors, response_column="y", model="main_effects", analysis_type="coefficients"
    )
    coded, actual = _glm(mixed_factors), _glm(mixed_factors, coding="actual")
    assert [r["term"] for r in coded["coefficients"]] == [r["term"] for r in least_squares["coefficients"]]
    assert [r["term"] for r in actual["coefficients"]] == ["Intercept", "S[T.lo]", "M[T.y]", "M[T.z]", "T"]
    assert (coded["coding"], actual["coding"]) == ("coded", "actual")
    assert coded["factor_coding"] == {"T": {"low": 150.0, "high": 200.0}, "S": {"low": "hi", "high": "lo"}}
    assert coded["coefficients_actual"] == actual["coefficients"]
    same = ("fitted", "deviance", "aic", "goodness_of_fit")
    assert {key: coded[key] for key in same} == {key: actual[key] for key in same}


def test_an_effects_coded_ratio_is_against_the_geometric_mean_over_the_levels(mixed_factors):
    """The exp of M[S.x] is the mean at x over the geometric mean of the means at x, y and z, other factors held."""
    points = pd.DataFrame({"T": 175.0, "S": "hi", "M": ["x", "y", "z"]})
    found = _glm(mixed_factors, new_points=points)
    means = np.array([p["predicted"] for p in found["predictions"]])
    ratio = next(r["exp_coefficient"] for r in found["coefficients"] if r["term"] == "M[S.x]")
    assert ratio == pytest.approx(means[0] / np.exp(np.log(means).mean()), rel=1e-6)


def test_a_model_that_coding_changes_is_named(mixed_factors):
    """T:S without T is another model once T is centered: the warning says so, as for least squares."""
    with pytest.warns(UserWarning, match="fits the data differently"):
        analyze_experiment(
            mixed_factors, response_column="y", model="y ~ S + T:S", analysis_type="glm", family="poisson"
        )


def test_the_log_likelihood_of_counts_is_the_binomial_one_and_not_multiplied_by_the_trials():
    """Each run's log probability enters once: scipy's binomial mass at the fitted means, trials unequal."""
    signs = np.array([[a, b, c] for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)])
    trials = np.array([8.0, 40, 12, 25, 30, 9, 16, 21])
    runs = pd.DataFrame(signs, columns=list("ABC")).assign(n=trials, passed=[3.0, 22, 5, 9, 21, 5, 8, 17])
    singles = pd.DataFrame(
        [{"A": r.A, "B": r.B, "C": r.C, "y": float(i < r.passed)} for r in runs.itertuples() for i in range(int(r.n))]
    )
    gaps = {}
    for rhs, p in (("A + B + C", 4), ("(A + B + C)**2", 7)):
        out = run_glm(runs, f"passed ~ {rhs}", GlmSpec("binomial", trials="n"))
        means = [row["predicted"] for row in out["fitted"]]
        expected = stats.binom.logpmf(runs["passed"], trials, means).sum()
        assert out["log_likelihood"] == pytest.approx(expected, rel=1e-9)
        assert out["aic"] == pytest.approx(-2 * expected + 2 * p, rel=1e-9)
        # The binomial coefficients do not depend on the model, so one row per trial compares models alike.
        gaps[rhs] = out["aic"] - run_glm(singles, f"y ~ {rhs}", "binomial")["aic"]
    assert gaps["A + B + C"] == pytest.approx(gaps["(A + B + C)**2"], rel=1e-7)


@pytest.mark.parametrize("family", ["gaussian", "gamma", "inverse_gaussian"])
def test_a_family_whose_dispersion_is_estimated_has_no_chi_squared_test_of_its_fit(family):
    """The statistic is the dispersion times a chi-squared, so its p-value gave the units of the response."""
    rng = np.random.default_rng(4)
    x = np.repeat([-1.0, 1.0], 8)
    runs = pd.DataFrame({"x": x, "y": 50 + 3 * x + rng.standard_normal(16)})
    out = run_glm(runs, "y ~ x", GlmSpec(family, link="log"))
    for name, value in (("pearson", out["pearson_chi2"]), ("deviance", out["deviance"])):
        assert out["goodness_of_fit"][name] == {"statistic": value, "df": 14.0, "p_value": None}
    assert "dispersion" in out["goodness_of_fit_note"]


def test_a_known_dispersion_gives_a_test_of_the_fit_that_does_not_depend_on_the_units():
    """With sigma squared given, the gaussian statistic over it is chi-squared: the same p-value in any units."""
    rng = np.random.default_rng(4)
    x = np.repeat([-1.0, 1.0], 8)
    runs = pd.DataFrame({"x": x, "y": 50 + 3 * x + rng.standard_normal(16)})
    rss = float(np.sum((runs["y"] - runs.groupby("x")["y"].transform("mean")) ** 2))
    for unit in (0.01, 1.0, 100.0):
        scaled = runs.assign(y=runs["y"] * unit)
        out = run_glm(scaled, "y ~ x", GlmSpec("gaussian", dispersion=unit**2))
        assert out["goodness_of_fit"]["pearson"]["p_value"] == pytest.approx(stats.chi2.sf(rss, 14), rel=1e-6)
        assert "goodness_of_fit_note" not in out


def test_an_over_dispersed_count_is_still_tested_against_a_dispersion_of_1():
    """Estimating the dispersion of a count does not change the question its fit is tested on."""
    defects = _runs("montgomery-grill-defects-glm")
    fixed = run_glm(defects, "c ~ D + F", "poisson")
    estimated = run_glm(defects, "c ~ D + F", GlmSpec("poisson", dispersion="pearson"))
    assert estimated["goodness_of_fit"] == fixed["goodness_of_fit"]
    assert fixed["goodness_of_fit"]["pearson"]["p_value"] is not None
