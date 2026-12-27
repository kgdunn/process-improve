"""Generalized linear models in ``analyze_experiment``, checked against Montgomery (2013), section 15.1.

The coupon redemptions (Table 15.1) are fitted by Minitab's binary logistic regression, the grill
defects (Table 15.4) by a Poisson model and the worsted yarn's cycles to failure (Table 15.6) by a
gamma model with a log link, both in SAS's GENMOD.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import integrate, optimize, stats
from statsmodels.formula import api as smf

from process_improve.experiments import reference_catalogue
from process_improve.experiments._analyses.glm import (
    LINKS,
    GlmSpec,
    NotConvergedError,
    _refuse_an_end,
    _refuse_unsettled,
    _separation,
    run_glm,
)
from process_improve.experiments._tools.analyze_experiment import AnalyzeExperimentInput, analyze_experiment_tool
from process_improve.experiments.analysis import analyze_experiment
from process_improve.tool_spec import execute_tool_call
from tests._rates import assert_rate

#: A 2^3 factorial, one run at each corner.
CUBE = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))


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
    # Eight distinct runs, each its own group: the statistic is Pearson's, and so is its reference, on the 8
    # settings less the 5 terms. The source refers it to the groups less two, 6, for a p-value of 0.957.
    hosmer = fit["hosmer_lemeshow"]
    assert (hosmer["statistic"], hosmer["df"], hosmer["p_value"]) == pytest.approx((1.53593, 3, 0.674), abs=5e-4)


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


def test_a_gaussian_identity_model_is_least_squares_with_its_t_tests():
    """Least squares by statsmodels on the same runs has 4 residual degrees of freedom, and its tests read the t."""
    runs = CUBE.assign(y=np.random.default_rng(11).normal(50, 1, 8))
    out = run_glm(runs, "y ~ A + B + C", "gaussian", new_points=pd.DataFrame({"A": [0.5], "B": [0.0], "C": [-1.0]}))
    own = smf.ols("y ~ A + B + C", runs).fit()
    assert out["reference_distribution"] == "t on 4 degrees of freedom"
    limits = own.conf_int()
    for row in out["coefficients"]:
        term = row["term"]
        assert (row["z_value"], row["p_value"]) == pytest.approx((own.tvalues[term], own.pvalues[term]), rel=1e-6)
        assert (row["ci_low"], row["ci_high"]) == pytest.approx(tuple(limits.loc[term]), rel=1e-6)
    mean = own.get_prediction(pd.DataFrame({"A": [0.5], "B": [0.0], "C": [-1.0]})).summary_frame().iloc[0]
    predicted = out["predictions"][0]
    assert (predicted["ci_low"], predicted["ci_high"]) == pytest.approx(
        (mean["mean_ci_lower"], mean["mean_ci_upper"]), rel=1e-6
    )


@pytest.mark.parametrize("dispersion", ["pearson", "deviance"])
def test_an_over_dispersed_count_is_tested_on_the_t_and_a_plain_one_on_the_normal(dispersion):
    """The dispersion is what decides: a count with an estimated one is tested on t, as any other family."""
    defects = _runs("montgomery-grill-defects-glm")
    plain, over = (run_glm(defects, "c ~ D + F", GlmSpec("poisson", dispersion=d)) for d in (None, dispersion))
    assert plain["reference_distribution"] == "normal"
    assert over["reference_distribution"] == f"t on {len(defects) - 3} degrees of freedom"
    for found, tail in ((plain, stats.norm), (over, stats.t(len(defects) - 3))):
        for row in found["coefficients"]:
            assert row["p_value"] == pytest.approx(2 * tail.sf(abs(row["z_value"])), rel=1e-9)


def test_a_maximum_likelihood_dispersion_keeps_the_normal_and_says_how_far_that_is_from_the_level():
    """The convention of the software it reproduces; its rate is a closed form for a gaussian response."""
    runs = CUBE.assign(y=np.random.default_rng(11).normal(50, 1, 8))
    out = run_glm(runs, "y ~ A + B + C", GlmSpec("gaussian", dispersion="ml"))
    assert out["reference_distribution"] == "normal"
    # The root of 8 / 4 times a t on 4 degrees of freedom is beyond 1.96: by numerical integration of its density.
    beyond, _ = integrate.quad(stats.t(4).pdf, 1.959964 / np.sqrt(2), np.inf)
    assert f"in about {200 * beyond:.0f}% of experiments" in out["dispersion_note"]
    assert "dispersion_note" not in run_glm(runs, "y ~ A + B + C", "gaussian")


@pytest.mark.slow
@pytest.mark.parametrize("n_factors", [3, 4], ids=["8 runs", "16 runs"])
@pytest.mark.parametrize("family", ["gaussian", "gamma"])
def test_a_null_factor_is_called_real_at_the_rate_stated_when_the_dispersion_is_estimated(family, n_factors):
    """Read on the normal distribution the rate was 12% in 8 runs, with 4 residual degrees of freedom."""
    design = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=n_factors)), columns=list("ABCD")[:n_factors])

    def called(rng: np.random.Generator) -> bool:
        y = rng.normal(50, 1, len(design)) if family == "gaussian" else rng.gamma(20, 1, len(design))
        found = run_glm(design.assign(y=y), "y ~ A + B + C", GlmSpec(family, link="log" if family == "gamma" else None))
        return found["coefficients"][1]["p_value"] < 0.05

    assert_rate(called, 0.05, draws=1500)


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


@pytest.mark.parametrize("link", ["log", "identity", "sqrt"])
def test_a_poisson_response_of_zeros_alone_is_refused(link):
    """The fit stopped on statsmodels' "The first guess on the deviance function returned a nan"."""
    runs = pd.DataFrame({"A": [-1.0, 1.0, -1.0, 1.0], "y": [0, 0, 0, 0]})
    with pytest.raises(ValueError, match="Every count is 0, so a Poisson model has no rate to estimate"):
        analyze_experiment(runs, response_column="y", model="A", analysis_type="glm", family="poisson", link=link)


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


# --------------------------------------------------------------------------- separated results (INF-01, #1969)
#: A coefficient with no finite estimate has none of these.
WITHHELD = ("std_error", "z_value", "p_value", "ci_low", "ci_high")
SQUARE = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=2)), columns=["A", "B"])


def _separated(runs: pd.DataFrame, model: str = "main_effects", **options: object) -> dict:
    """Return the generalized linear model of runs that separate, checking that the caller is warned of it once."""
    with pytest.warns(UserWarning, match="The results separate") as told:
        found = analyze_experiment(runs, response_column="y", model=model, analysis_type="glm", **options)["glm"]
    assert [str(w.message) for w in told] == [found["separation"]["note"]]
    return found


@pytest.mark.parametrize("coding", ["auto", "actual"])
def test_a_factor_that_decides_the_outcome_is_named_and_not_given_a_wald_p_value(coding):
    """Its p-value was 0.9992."""
    runs = SQUARE.loc[np.repeat(range(4), 3)].reset_index(drop=True).assign(y=lambda d: (d["A"] > 0) * 1.0)
    found = _separated(runs.assign(A=runs["A"] + 300), family="binomial", coding=coding)
    assert found["separation"]["terms_whose_removal_ends_it"] == ["A"]
    assert found["separation"]["terms_without_finite_estimate"] == ["A", "B"], "with every run at 0 or 1, none is left"
    assert found["separation"]["runs"] == list(range(12))
    for row in found["coefficients"]:
        assert {value for key, value in row.items() if key != "term"} == {None}, "22.6 was where the search stopped"
    note = found["separation"]["note"]
    assert "Neither the size of their effects nor a p-value can be estimated from these runs" in note
    assert "not evidence of an effect" in note
    assert "No other run is left to settle a coefficient, so none has an estimate, the intercept's included." in note
    assert "give the passes out of trials, or fit a model with fewer terms" in note


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
@pytest.mark.parametrize("cell", [0.0, 20.0], ids=["all fail", "all pass"])
def test_a_cell_that_is_all_0_or_all_1_leaves_the_other_estimates_as_the_other_runs_give_them(link, cell):
    """Quasi-complete separation: B is estimated from the labels whose outcome varies, and tested as usual."""
    runs = pd.DataFrame(list(itertools.product(["cold", "hot", "mid"], [-1.0, 1.0])), columns=["T", "B"])
    runs["y"] = np.where(runs["T"] == "hot", cell, 9.0 + 2 * runs["B"])
    found = _separated(runs, family="binomial", trials=20, link=link)
    assert found["separation"]["terms_whose_removal_ends_it"] == ["T"]
    assert found["separation"]["terms_without_finite_estimate"] == ["T"]
    assert found["separation"]["runs"] == [2, 3]
    rows = {row["term"]: row for row in found["coefficients"]}
    assert all(rows["T[S.hot]"][key] is None for key in ("coefficient", *WITHHELD))
    assert "The intercept rests on those runs too, and has no estimate either." in found["separation"]["note"]
    rest = runs[runs["T"] != "hot"]
    alone = analyze_experiment(
        rest, response_column="y", model="main_effects", analysis_type="glm", family="binomial", trials=20, link=link
    )["glm"]
    expected = next(row for row in alone["coefficients"] if row["term"] == "B")
    for key in ("coefficient", *WITHHELD):
        assert rows["B"][key] == pytest.approx(expected[key], rel=1e-4)


def test_a_cell_of_counts_of_zero_separates_a_poisson_model():
    """B is estimated from the other cell, whose counts of 10 and 14 give its standard error."""
    runs = pd.concat([SQUARE] * 2, ignore_index=True)
    runs["y"] = np.where(runs["A"] > 0, 0.0, 6.0 + runs["B"])
    found = _separated(runs, family="poisson")
    assert found["separation"]["terms_without_finite_estimate"] == ["A"]
    assert "a mean of exactly 0" in found["separation"]["note"]
    assert found["coefficients"][2]["std_error"] == pytest.approx(np.sqrt((1 / 10 + 1 / 14) / 4), rel=1e-4)


def test_a_count_of_one_and_a_chance_of_one_under_the_log_link_are_no_ends():
    """A mean count goes on past 1, and under the log link a chance of 1 is reached at a predictor of 0."""
    counts = pd.concat([SQUARE] * 2, ignore_index=True)
    counts["y"] = np.where(counts["A"] > 0, 1.0, 5.0)
    assert "separation" not in run_glm(counts, "y ~ A + B", "poisson")
    passed = pd.DataFrame({"A": [-1.0, -1.0, 1.0, 1.0], "y": [8.0, 9.0, 0.0, 0.0]})
    assert run_glm(passed, "y ~ A", GlmSpec("binomial", link="log", trials=20))["separation"][
        "terms_whose_removal_ends_it"
    ] == ["A"]


def test_two_terms_that_separate_only_together_each_end_it():
    """The outcome is the sign of A + B, and neither factor alone puts the passes to one side."""
    runs = pd.DataFrame({"A": [-1.0, 0.5, 1.0, -0.5], "B": [0.5, -1.0, -0.5, 1.0], "y": [0.0, 0.0, 1.0, 1.0]})
    separation = _separated(runs, family="binomial")["separation"]
    assert separation["terms_whose_removal_ends_it"] == ["A", "B"]
    assert "The results do not separate without A or without B." in separation["note"]


def test_one_corner_that_passes_separates_without_either_factor():
    """Every run passes at A and B high and fails elsewhere: at A low alone, every run fails."""
    runs = pd.concat([SQUARE] * 2, ignore_index=True).assign(y=lambda d: (d["A"] + d["B"] > 0) * 1.0)
    separation = _separated(runs, family="binomial")["separation"]
    assert separation["terms_whose_removal_ends_it"] == []
    assert separation["terms_without_finite_estimate"] == ["A", "B"]


@pytest.mark.parametrize(("model", "ending"), [("main_effects", []), ("A + B", ["A"])])
def test_a_factor_that_separates_nothing_is_not_said_to(model, ending):
    """A decides the outcome, C goes up with A, and B has no part in it; "through A, B, C" was the note."""
    runs = pd.DataFrame({
        "A": [-1.0, -0.9, -0.8, -0.7, 0.7, 0.8, 0.9, 1.0],
        "B": [1.0, -1.0] * 4,
        "C": [-1.0, -0.5, -1.0, -0.2, 0.5, 1.0, 0.2, 1.0],
    })  # fmt: skip
    separation = _separated(runs.assign(y=(runs["A"] > 0) * 1.0), model=model, family="binomial")["separation"]
    assert separation["terms_whose_removal_ends_it"] == ending
    assert separation["terms_without_finite_estimate"] == [*("AB" if ending else "ABC")]
    assert "through" not in separation["note"]
    assert ("No single term is what separates the results" in separation["note"]) == (not ending)


def test_a_parent_of_an_interaction_of_labels_does_not_end_the_separation():
    """36 runs of L by M with one cell all 0: the formula without L codes L:M in full, and spans the same model."""
    runs = pd.DataFrame(list(itertools.product("ab", "pqr")) * 6, columns=["L", "M"])
    runs["y"] = np.random.default_rng(1).integers(0, 2, 36).astype(float)
    runs.loc[(runs["L"] == "a") & (runs["M"] == "p"), "y"] = 0.0
    separation = _separated(runs, model="y ~ L * M", family="binomial")["separation"]
    assert separation["terms_whose_removal_ends_it"] == ["L:M"]
    assert "The results do not separate without L:M." in separation["note"]
    assert "separation" in run_glm(runs, "y ~ M + L:M", "binomial")
    assert "separation" in run_glm(runs, "y ~ L + L:M", "binomial")


@pytest.mark.slow
def test_the_terms_that_end_a_separation_are_those_a_refit_without_them_finds():
    """Random designs of a numeric factor and two of labels with an interaction, each refitted without each term."""
    rng = np.random.default_rng(31)
    compared = {True: 0, False: 0}
    for draw in range(150):
        n = int(rng.integers(8, 33))
        runs = pd.DataFrame(
            {"A": rng.uniform(-1, 1, n), "L": rng.choice(list("pqr"), n), "M": rng.choice(list("uv"), n)}
        )
        chance = 1 / (1 + np.exp(-(draw % 4) * 2 * runs["A"] + rng.normal(0, 0.5, n)))
        runs["y"] = (rng.random(n) < chance).astype(float)
        terms = [["A", "L", "M", "L:M"], ["A", "L", "A:L"]][draw % 2]
        try:
            found = run_glm(runs, f"y ~ {' + '.join(terms)}", "binomial")
        except ValueError:  # a cell without a run
            continue
        if "separation" not in found:
            continue
        for term in terms:
            left = " + ".join(t for t in terms if t != term)
            try:
                ends = "separation" not in run_glm(runs, f"y ~ {left}", "binomial")
            except ValueError:
                continue
            assert (term in found["separation"]["terms_whose_removal_ends_it"]) == ends, (draw, term)
            compared[ends] += 1
    assert min(compared.values()) >= 20


def test_the_terms_are_judged_on_the_runs_that_were_fitted():
    """np.log(x) has no value in the first run, which is left out; without that term it would come back."""
    runs = pd.DataFrame({
        "x": [-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "B": [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        "y": [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    }, index=[0, 0, 1, 2, 3, 4, 5])  # fmt: skip
    found = run_glm(runs, "y ~ np.log(x) + B", "binomial")
    assert found["separation"]["terms_whose_removal_ends_it"] == ["np.log(x)"]
    assert len(found["fitted"]) == 6


def test_a_model_of_one_term_and_no_intercept_can_lose_it():
    runs = pd.DataFrame({"x": [-1.0, -2.0, 1.0, 2.0], "y": [0.0, 0.0, 1.0, 1.0]})
    assert run_glm(runs, "y ~ x - 1", "binomial")["separation"]["terms_whose_removal_ends_it"] == ["x"]


def test_results_that_are_all_the_same_are_not_laid_on_a_term():
    found = _separated(pd.concat([SQUARE] * 2).assign(y=0.0), family="binomial")
    assert found["separation"]["terms_whose_removal_ends_it"] == []
    assert "Every result is the same." in found["separation"]["note"]


def test_a_model_of_the_intercept_alone_separates_when_every_result_is_the_same():
    separation = run_glm(SQUARE.assign(y=1.0), "y ~ 1", "binomial")["separation"]
    assert separation["terms_without_finite_estimate"] == []
    assert "no finite estimate: the intercept." in separation["note"]


def test_one_factor_separates_when_its_ranges_for_0_and_1_meet_in_a_point_at_most():
    """The closed form of Albert and Anderson's condition for one numeric factor, on 300 draws of 6 runs."""
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(300):
        x, y = rng.integers(0, 5, 6), rng.integers(0, 2, 6)
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        zero, one = x[y == 0], x[y == 1]
        expected = zero.max() <= one.min() or one.max() <= zero.min()
        exog = np.column_stack([np.ones(6), 350.0 + 0.01 * x])
        diverging, separated = _separation(exog, np.where(y == 1, 1, -1))
        assert diverging.any() == separated.any() == expected
        seen.add(bool(expected))
    assert seen == {True, False}


def test_a_steep_fit_that_is_not_separated_keeps_its_wald_tests():
    """Its means are within 1e-12 of 0 and 1 at the ends, and its estimate is finite: the middle runs overlap."""
    x = np.array([-60.0, -40.0, -1.0, 0.0, 1.0, 40.0, 60.0])
    runs = pd.DataFrame({"x": x, "y": [0.0, 0.0, 3.0, 10.0, 17.0, 20.0, 20.0]})
    found = run_glm(runs, "y ~ x", GlmSpec("binomial", trials=20))
    assert min(row["predicted"] for row in found["fitted"]) < 1e-12
    assert "separation" not in found
    assert found["coefficients"][1]["p_value"] < 0.001
    assert found["goodness_of_fit"]["hosmer_lemeshow"]["p_value"] > 0.99, "it was not a number: 0 over 0 at x = 60"


def test_the_tool_passes_the_separation_on_and_gives_no_p_value():
    runs = [{"A": a, "B": b, "y": int(a > 0)} for a in (-1, 1) for b in (-1, 1) for _ in range(3)]
    found = execute_tool_call(
        "analyze_experiment",
        {"design_matrix": runs, "response_column": "y", "analysis_type": "glm", "family": "binomial",
         "model": "main_effects"},
    )  # fmt: skip
    assert found["glm"]["coefficients"][1]["p_value"] is None
    assert [w["message"] for w in found["library_warnings"]] == [found["glm"]["separation"]["note"]]
    json.dumps(found)


def test_a_null_response_separates_as_often_as_the_guide_says():
    """All 254 outcomes of a 2^3 that are not all alike, each as likely as another when no factor has an effect."""
    cube = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    exog = np.column_stack([np.ones(8), cube])
    outcomes = [np.array(y) for y in itertools.product([-1, 1], repeat=8) if len(set(y)) > 1]
    complete = [_separation(exog, sides)[1].all() for sides in outcomes]
    assert len(outcomes) == 254
    assert np.mean(complete) == pytest.approx(0.40, abs=0.005)


@pytest.mark.slow
@pytest.mark.parametrize("trials", [1, 5], ids=["0 or 1", "none or all of 5"])
@pytest.mark.parametrize("dispersion", ["pearson", "deviance"])
def test_no_separated_fit_reads_its_dispersion_off_rounding(dispersion, trials):
    """Every outcome of a 2^3: the estimate was 5e-10, and factors without any evidence came out at p = 2e-19."""
    cube = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
    spec = GlmSpec("binomial", trials=trials, dispersion=dispersion)
    withheld = 0
    for outcome in itertools.product([0.0, float(trials)], repeat=8):
        if len(set(outcome)) == 1:
            continue
        found = run_glm(cube.assign(y=outcome), "y ~ A + B + C", spec)
        given = [row["p_value"] for row in found["coefficients"] if row["p_value"] is not None]
        assert min(given, default=1.0) > 1e-6
        if len(found.get("separation", {}).get("runs", [])) == 8:
            withheld += 1
            assert found["dispersion"] is None
            assert found["dispersion_method"] == dispersion
            assert found["dispersion_note"].startswith("The dispersion is not estimated where the results separate")
            assert {row[key] for row in found["coefficients"] for key in WITHHELD} == {None}
            assert {row[key] for row in found["fitted"] for key in ("ci_low", "ci_high")} == {None}
    assert withheld == 102


@pytest.mark.parametrize("dispersion", ["pearson", "deviance"])
def test_beside_a_separated_label_an_estimated_dispersion_gives_no_test(dispersion):
    """One degree of freedom is left in the other runs, and a null B came out below 0.05 in 28% of draws."""
    runs = pd.DataFrame(list(itertools.product("abc", [-1.0, 1.0])), columns=["T", "B"])
    runs["y"] = [9.0, 12.0, 0.0, 0.0, 8.0, 13.0]
    found = _separated(runs, family="binomial", trials=20, dispersion=dispersion)
    fixed = _separated(runs, family="binomial", trials=20)
    assert found["dispersion"] is None
    assert found["dispersion_note"].startswith("The dispersion is not estimated where the results separate")
    assert {row[key] for row in found["coefficients"] for key in WITHHELD} == {None}
    assert {row[key] for row in found["fitted"] for key in ("ci_low", "ci_high")} == {None}
    assert found["coefficients"][-1]["coefficient"] == pytest.approx(fixed["coefficients"][-1]["coefficient"])
    assert fixed["coefficients"][-1]["p_value"] is not None, "with the dispersion fixed, B is tested"
    assert "dispersion_note" not in fixed


@pytest.mark.parametrize("dispersion", ["pearson", "deviance"])
def test_counts_that_the_model_fits_exactly_are_refused_wherever_the_search_stops(dispersion):
    """The chances 0.2, 0.5 and 0.8 lie on a logistic line in x; no run is at 0 or 1, so nothing separates."""
    for trials in (1, 10, 1e4, 1e8, 1e10, 1e12):
        runs = pd.DataFrame({"x": [-1.0, 0.0, 1.0] * 2, "y": np.array([0.2, 0.5, 0.8] * 2) * trials})
        with pytest.raises(ValueError, match="fits every run exactly, so the dispersion"):
            run_glm(runs, "y ~ x", GlmSpec("binomial", trials=trials, dispersion=dispersion))
        with pytest.raises(ValueError, match="fits every run exactly, so the dispersion"):
            run_glm(runs.assign(y=0.3 * trials), "y ~ x", GlmSpec("binomial", trials=trials, dispersion=dispersion))


@pytest.mark.parametrize("trials", [1, 1e4, 1e8, 1e10, 1e12])
def test_a_good_fit_of_large_counts_is_not_taken_for_an_exact_one(trials):
    """Binomial noise on the same line: at 1e8 trials the fit was refused, though its dispersion is about 1."""
    chance = np.array([0.2, 0.5, 0.8] * 4)
    noise = np.random.default_rng(0).normal(size=12) * np.sqrt(chance * (1 - chance) * trials)
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1.0]) if trials == 1 else np.round(chance * trials + noise)
    runs = pd.DataFrame({"x": [-1.0, 0.0, 1.0] * 4, "y": y})
    found = run_glm(runs, "y ~ x", GlmSpec("binomial", trials=trials, dispersion="pearson"))
    assert 0.2 < found["dispersion"] < 3


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_whether_a_gaussian_fit_is_exact_does_not_depend_on_the_units(scale):
    """The tolerance was 1e-10 at least, so every response in units a billion times larger was fitted exactly."""
    runs = pd.DataFrame({"A": [-1.0, 1.0, -1.0, 1.0], "y": scale * np.array([2.0, 3.0, 2.1, 3.2])})
    assert run_glm(runs, "y ~ A", "gaussian")["dispersion"] == pytest.approx(0.0125 * scale**2)
    with pytest.raises(ValueError, match="fits every run exactly"):
        run_glm(runs.assign(y=scale * np.array([2.0, 3.0, 2.0, 3.0])), "y ~ A", "gaussian")


def _null_wald_p_value(rng: np.random.Generator, replicates: int, formula: str) -> float | None:
    """Return the Wald p-value given for A in a 2^4 of runs that pass or fail by the toss of a coin."""
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=4)) * replicates, columns=list("ABCD"))
    y = rng.integers(0, 2, len(runs)).astype(float)
    return run_glm(runs.assign(y=y), formula, "binomial")["coefficients"][1]["p_value"]


@pytest.mark.slow
def test_with_many_runs_the_wald_test_of_a_null_factor_holds_its_level():
    """320 runs of one unit each, none of which separates."""
    assert_rate(lambda rng: _null_wald_p_value(rng, 20, "y ~ A + B + C + D") < 0.05, 0.05, draws=1500)


@pytest.mark.slow
@pytest.mark.parametrize("formula", ["y ~ A + B + C + D", "y ~ (A + B + C + D) ** 2"], ids=["main", "interactions"])
def test_in_a_small_design_the_wald_p_values_given_are_not_below_their_level_too_often(formula):
    """In 16 runs the test does not reach its 5%: 0.6% of the main effects tested, and none beside the interactions.

    It therefore calls few factors real by chance, and has little power to find one that is.
    """
    rng = np.random.default_rng(0)
    given = [p for p in (_null_wald_p_value(rng, 1, formula) for _ in range(300)) if p is not None]
    assert len(given) > 10
    assert np.mean(np.array(given) < 0.05) < 0.03


@pytest.mark.slow
def test_no_outcome_of_eight_single_runs_gives_a_main_effect_a_small_p_value():
    """The guide says that the least p-value over every outcome of an unreplicated 2^3 is 0.178."""
    cube = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
    given = []
    for outcome in itertools.product([0.0, 1.0], repeat=8):
        if len(set(outcome)) > 1:
            rows = run_glm(cube.assign(y=outcome), "y ~ A + B + C", "binomial")["coefficients"][1:]
            given += [row["p_value"] for row in rows if row["p_value"] is not None]
    assert len(given) > 300
    assert min(given) == pytest.approx(0.178, abs=5e-4)


# --------------------------------------------------------------------------- a search that found no maximum (EX5-03)
def test_a_search_that_ran_away_is_refused_and_not_printed_as_a_fit():
    """Every term had p = 0.0, and statsmodels says of this fit that it converged."""
    runs = pd.DataFrame({
        "A": [-1.0, -2.0, -1.0, 2.0, 2.0, 1.0, 0.0, -3.0, 1.0, 1.0],
        "B": [2.0, 0.0, -3.0, 0.0, -3.0, 0.0, -2.0, -2.0, 0.0, 3.0],
        "y": [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
    })  # fmt: skip
    with pytest.raises(NotConvergedError, match="did not settle: it stopped where a further step would still move"):
        run_glm(runs, "y ~ A + B", GlmSpec("binomial", link="cloglog"))
    assert "separation" not in run_glm(runs, "y ~ A + B", "binomial"), "the canonical link the message names fits them"


@pytest.mark.parametrize(
    ("spec", "y", "said"),
    [
        (GlmSpec("binomial", link="log", trials=10), [10.0, 4.0, 10.0, 5.0], r"labelled \[0, 2\] to a chance of 1"),
        (GlmSpec("binomial", link="identity", trials=10), [10.0, 4.0, 10.0, 5.0], "to a chance of 1"),
        (GlmSpec("binomial", link="identity", trials=10), [0.0, 4.0, 0.0, 5.0], "to a chance of 0"),
        # On its way to 0 the search can step below it, and then fails: the processor's rounding decides which.
        (GlmSpec("poisson", link="identity"), [0.0, 4.0, 0.0, 5.0], "to a mean count of 0|means outside the range"),
    ],
)
def test_a_mean_at_an_end_that_the_link_reaches_is_refused_by_name(spec, y, said):
    """The estimate is where the likelihood is cut off, and the Wald test of a null factor there gave p < 1e-6."""
    runs = SQUARE.assign(y=y).rename(columns={"A": "B", "B": "A"})
    with pytest.raises(NotConvergedError, match=said):
        run_glm(runs, "y ~ A", spec)


@pytest.mark.parametrize("size", [1e-3, 1.0, 1e6])
def test_a_mean_that_the_search_left_just_short_of_an_end_is_at_it(size):
    """The search creeps up to an end. For a count the end is told beside the largest mean, whatever its size."""
    mu = size * np.array([5e-5, 1.0, 2.0])
    counts, runs = size * np.array([0.0, 1.0, 2.0]), pd.DataFrame({"A": [-1.0, 0.0, 1.0]})
    with pytest.raises(NotConvergedError, match=r"labelled \[0\] to a mean count of 0"):
        _refuse_an_end(mu, counts, runs, "poisson", "identity")
    _refuse_an_end(mu + 0.01 * size, counts, runs, "poisson", "identity")
    _refuse_an_end(mu, counts, runs, "poisson", "log")


def test_a_search_that_fails_on_its_way_is_refused_with_a_way_out():
    """It was "NaN, inf or invalid value detected in weights, estimation infeasible.", from statsmodels."""
    runs = pd.DataFrame({
        "A": [2.0, 1.0, 0.0, -2.0, -1.0, -3.0, -3.0, -3.0],
        "B": [-2.0, 2.0, 1.0, 3.0, 0.0, 1.0, 3.0, 2.0],
        "y": [12.5, 4.9, 0.5, 0.2, 0.8, 0.3, 0.2, 0.2],
    })  # fmt: skip
    with pytest.raises(NotConvergedError, match=r"failed.* Use the family's canonical link or the log link"):
        run_glm(runs, "y ~ A + B", "inverse_gaussian")
    assert np.isfinite(run_glm(runs, "y ~ A + B", GlmSpec("inverse_gaussian", link="log"))["aic"])


def test_a_singular_information_matrix_is_no_settled_search():
    """Two columns alike give no step to take, which is not a step of nothing."""
    exog = np.column_stack([np.ones(6), np.ones(6)])
    model = sm.GLM(np.arange(1.0, 7.0), exog, family=sm.families.Poisson())
    with pytest.raises(NotConvergedError, match="did not settle"):
        _refuse_unsettled(model, np.zeros(2), 1.0, separated=False)


def test_the_tool_says_that_the_search_found_no_maximum():
    found = execute_tool_call(
        "analyze_experiment",
        {"design_matrix": SQUARE.assign(y=[10, 10, 4, 5]).to_dict("records"), "response_column": "y", "model": "A",
         "analysis_type": "glm", "family": "binomial", "link": "log", "trials": 10},
    )  # fmt: skip
    assert "to a chance of 1, the end of its range" in found["error"]


@pytest.mark.parametrize("family", ["gamma", "inverse_gaussian", "gaussian"])
def test_a_saturated_model_with_a_fixed_dispersion_fits_the_results_themselves(family):
    """The search stopped after one step: the means were 3.8, 8.1, 12.0 and 17.5."""
    y = [3.0, 8.0, 12.0, 17.0]
    found = run_glm(SQUARE.assign(y=y), "y ~ A * B", GlmSpec(family, link="log", dispersion=0.1))
    assert [row["predicted"] for row in found["fitted"]] == pytest.approx(y, rel=1e-5)


def _lost_likelihood(b: np.ndarray, exog: np.ndarray, y: np.ndarray, family: str, link: str) -> float:
    """Return minus the log-likelihood of ``y`` out of 6 units, or of counts, from SciPy's mass functions."""
    mean = LINKS[link]().inverse(exog @ b)
    if family == "poisson":
        return -stats.poisson.logpmf(y, mean).sum() if (mean > 0).all() else np.inf
    return -stats.binom.logpmf(y, 6, mean).sum() if ((mean > 0) & (mean < 1)).all() else np.inf


@pytest.mark.slow
def test_no_estimate_that_is_given_is_short_of_the_maximum():
    """SciPy's search over the likelihood itself, started at each estimate given, finds nothing higher."""
    rng = np.random.default_rng(5)
    given = 0
    binomial = [("binomial", link) for link in ("logit", "probit", "cloglog", "log", "identity")]
    for family, link in (binomial + [("poisson", link) for link in ("log", "identity", "sqrt")]) * 20:
        runs = pd.DataFrame({"A": rng.choice([-1.0, 1.0], 14), "B": rng.uniform(-1, 1, 14)})
        chance = 0.5 + 0.2 * runs["A"]
        runs["y"] = (rng.binomial(6, chance) if family == "binomial" else rng.poisson(8 * chance)).astype(float)
        try:
            found = run_glm(runs, "y ~ A + B", GlmSpec(family, link=link, trials=6 if family == "binomial" else None))
        except NotConvergedError:
            continue
        if "separation" in found:
            continue
        start = np.array([row["coefficient"] for row in found["coefficients"]])
        args = (np.column_stack([np.ones(14), runs["A"], runs["B"]]), runs["y"].to_numpy(), family, link)
        options = {"xatol": 1e-9, "fatol": 1e-12}
        best = optimize.minimize(_lost_likelihood, start, args=args, method="Nelder-Mead", options=options)
        assert _lost_likelihood(start, *args) - best.fun < 1e-5, (family, link)
        given += 1
    assert given > 100


# --------------------------------------------------------------------------- Hosmer and Lemeshow's test (EX5-04)
def _hosmer(runs: pd.DataFrame, formula: str, trials: float = 1.0) -> dict:
    return run_glm(runs, formula, GlmSpec("binomial", trials=trials))["goodness_of_fit"]["hosmer_lemeshow"]


def test_replicates_of_a_setting_are_one_group_whose_test_is_pearson_s_on_the_settings():
    """160 runs of one unit at 8 settings: the chi-squared of the 8 by 2 table, on the 8 less the 4 terms."""
    runs = pd.concat([CUBE] * 20, ignore_index=True)
    runs["y"] = (np.random.default_rng(4).random(160) < 0.5 + 0.2 * runs["A"]).astype(float)
    at = runs.groupby(["A", "B", "C"], as_index=False)["y"].sum()
    logit = sm.GLM(
        np.column_stack([at["y"], 20 - at["y"]]), sm.add_constant(at[["A", "B", "C"]]), sm.families.Binomial()
    )
    expected = 20 * logit.fit().mu
    statistic = float(((at["y"] - expected) ** 2 / (expected * (1 - expected / 20))).sum())
    found = _hosmer(runs, "y ~ A + B + C")
    assert (found["statistic"], found["df"]) == pytest.approx((statistic, 4), rel=1e-6)
    assert found["p_value"] == pytest.approx(stats.chi2.sf(statistic, 4), rel=1e-6)
    assert "note" not in found


def test_a_model_with_a_term_for_every_setting_leaves_nothing_to_test_the_fit_by():
    """Its p-value was 1.0 on two degrees of freedom, which reads as a model shown to be good."""
    found = _hosmer(SQUARE.assign(y=[3.0, 9.0, 12.0, 8.0]), "y ~ A * B", trials=20)
    assert (found["df"], found["p_value"]) == (0, None)
    assert "nothing is left to test its fit by" in found["note"]


def test_separated_results_have_no_hosmer_and_lemeshow_p_value():
    found = _hosmer(pd.concat([SQUARE] * 3).assign(y=lambda d: (d["A"] > 0) * 1.0), "y ~ A + B")
    assert found["p_value"] is None
    assert found["note"].startswith("The results separate")


@pytest.mark.parametrize("rhs", ["A + B + C + D", "(A + B + C + D) ** 2"])
def test_ten_groups_of_a_factorial_s_settings_have_no_p_value_on_eight_degrees_of_freedom(rhs):
    """The statistic averages 6 and 2.6 when the model is true, not 8, and 1.2% or none of true models were rejected."""
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=4)), columns=list("ABCD"))
    runs["y"] = np.random.default_rng(2).binomial(40, 1 / (1 + np.exp(-0.2 - 0.5 * runs["A"]))).astype(float)
    found = _hosmer(runs, f"y ~ {rhs}", trials=40)
    assert (found["df"], found["p_value"]) == (8, None)
    assert "Read the pearson test" in found["note"]


@pytest.mark.slow
@pytest.mark.parametrize("many", [False, True], ids=["8 settings", "200 settings"])
def test_a_true_model_is_rejected_by_hosmer_and_lemeshow_at_the_rate_stated(many):
    """On the groups less two, 6 degrees of freedom, a true model of the 8 settings was rejected in 1.8% of draws."""
    if many:
        runs = pd.DataFrame(np.random.default_rng(1).normal(size=(200, 2)), columns=["A", "B"]).assign(C=0.0)
    else:
        runs = CUBE
    chance = 1 / (1 + np.exp(-0.2 - 0.8 * runs["A"] + 0.4 * runs["B"]))
    formula, trials = ("y ~ A + B", 1) if many else ("y ~ A + B + C", 40)

    def rejected(rng: np.random.Generator) -> bool:
        return _hosmer(runs.assign(y=rng.binomial(trials, chance).astype(float)), formula, trials)["p_value"] < 0.05

    assert_rate(rejected, 0.05, draws=1500)


# --------------------------------------------------------------------------- a response outside its family (EX5-25)
@pytest.mark.parametrize(
    ("spec", "y", "said"),
    [
        (GlmSpec("binomial", trials=20), [3, 9, 25, 8], r"from 0 to the run's number of trials; in 1 of .* 25 \(lab"),
        (GlmSpec("binomial", trials=20), [3, 9, -1, 8], "from 0 to the run's number of trials"),
        (GlmSpec("binomial"), [3, 9, 0, 8], "0 or 1 in each run without trials; in 3 of .* give the number tested"),
        (GlmSpec("poisson"), [3, 9, -1, 8], r"poisson response is a count, 0 or more; .* -1 \(labelled \[12\]\)"),
        (GlmSpec("gamma", link="log"), [3, 9, 0, 8], "gamma response is above 0; .* use family='gaussian'"),
        (GlmSpec("gamma", link="log"), [3, 9, -1, 8], "gamma response is above 0"),
        (GlmSpec("inverse_gaussian", link="log"), [3, 9, 0, 8], "An inverse gaussian response is above 0"),
    ],
)
def test_a_response_outside_the_range_of_its_family_is_refused_by_name(spec, y, said):
    """Each was fitted: counts without their trials had a coefficient of 8e14 and a log-likelihood of -inf."""
    runs = SQUARE.assign(y=np.array(y, dtype=float)).set_axis([10, 11, 12, 13])
    with pytest.raises(ValueError, match=said):
        run_glm(runs, "y ~ A", spec)


@pytest.mark.parametrize(
    ("spec", "y"),
    [
        (GlmSpec("binomial", trials=20), [0, 20, 9, 12]),
        (GlmSpec("binomial"), [0.25, 0.75, 0.5, 0.4]),
        (GlmSpec("poisson"), [0, 7, 2.5, 3]),
        (GlmSpec("gaussian"), [-3, 0, 2, 1]),
        (GlmSpec("gamma", link="log"), [1e-9, 3e-9, 2e-9, 1.5e-9]),
    ],
)
def test_a_response_at_the_ends_of_its_range_is_fitted(spec, y):
    found = run_glm(SQUARE.assign(y=np.array(y, dtype=float)), "y ~ A", spec)
    assert np.isfinite(found["coefficients"][1]["coefficient"])


def test_the_tool_refuses_counts_given_without_their_trials():
    found = execute_tool_call(
        "analyze_experiment",
        {"design_matrix": SQUARE.assign(y=[3, 9, 8, 14]).to_dict("records"), "response_column": "y", "model": "A",
         "analysis_type": "glm", "family": "binomial"},
    )  # fmt: skip
    assert "give the number tested in each run as trials" in found["error"]


@pytest.mark.parametrize(
    ("family", "link", "trials", "responses"),
    [
        ("binomial", "identity", 1e6, [31, 44, 38, 29, 310, 290, 333, 301]),
        ("binomial", "log", 1e6, [999969, 999956, 999962, 999971, 999690, 999710, 999667, 999699]),
        ("poisson", "identity", None, [0, 2, 1, 2, 20100, 19900, 20050, 20010]),
    ],
)
def test_a_mean_close_to_an_end_is_fitted_when_its_runs_are_not_at_the_end(family, link, trials, responses):
    """36 defects in a million is a small chance and not one of 0: with one factor each mean is that of its runs."""
    runs = pd.DataFrame({"A": [-1.0] * 4 + [1.0] * 4, "y": np.array(responses, dtype=float)})
    fit = run_glm(runs, "y ~ A", GlmSpec(family, link=link, trials=trials))
    means = runs.groupby("A")["y"].transform("mean") / (trials or 1)
    assert [row["predicted"] for row in fit["fitted"]] == pytest.approx(means.tolist(), rel=1e-6)
