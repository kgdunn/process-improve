"""Tests for the split-plot REML analysis (#630).

The reference is Box, Hunter and Hunter's corrosion experiment (chapter 9): a balanced
split plot, for which REML and Satterthwaite reproduce the classical split-plot ANOVA
exactly. Unbalanced designs are checked against statsmodels' general ``MixedLM``.
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from patsy import dmatrices

from process_improve.experiments import DesignResult, Factor, datasets, evaluate_design, generate_design
from process_improve.experiments._analyses.lack_of_fit import _run_lack_of_fit
from process_improve.experiments._analyses.split_plot import RemlFit, _deviance, _score, _sum_code, fit_reml
from process_improve.experiments._moment_aberration import moment_aberration
from process_improve.experiments.analysis import analyze_experiment


def _corrosion() -> pd.DataFrame:
    """Return the corrosion data, with temperature as a three-level category, as the book analyzes it."""
    return datasets.corrosion().astype({"Temperature": str})


def _classical_anova(df: pd.DataFrame) -> dict[str, float]:
    """Return the sums of squares of the corrosion split plot, from group means, as in BHH Table 9.2."""
    y = df["Resistance"]

    def between(*by: str) -> float:
        return float(((df.groupby(list(by))["Resistance"].transform("mean") - y.mean()) ** 2).sum())

    ss = {"T": between("Temperature"), "C": between("Coating")}
    ss["wp_error"] = between("Heat") - ss["T"]
    ss["TC"] = between("Temperature", "Coating") - ss["T"] - ss["C"]
    ss["sp_error"] = float(((y - y.mean()) ** 2).sum()) - between("Heat") - ss["C"] - ss["TC"]
    return ss


def _terms(X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return the contrast matrix selecting each model term's columns, the intercept left out."""
    eye = np.eye(X.shape[1])
    return {term: eye[cols] for term, cols in X.design_info.term_name_slices.items() if term != "Intercept"}


@pytest.fixture(scope="module")
def corrosion_fit():
    """REML fit of the full temperature x coating model to the corrosion data."""
    df = _corrosion()
    y, X = dmatrices("Resistance ~ C(Temperature, Sum) * C(Coating, Sum)", df, return_type="dataframe")
    return df, X, fit_reml(y.to_numpy().ravel(), X.to_numpy(), df["Heat"].to_numpy())


class TestCorrosionTextbook:
    """Box, Hunter and Hunter, chapter 9: REML equals the classical split-plot ANOVA."""

    def test_the_data_give_the_published_sums_of_squares(self) -> None:
        """BHH Table 9.2: temperature 26,519, heats 14,440, coatings 4,289, interaction 3,270, error 1,121."""
        ss = _classical_anova(_corrosion())
        assert {key: round(value) for key, value in ss.items()} == {
            "T": 26519,
            "wp_error": 14440,
            "C": 4289,
            "TC": 3270,
            "sp_error": 1121,
        }

    def test_variance_components_are_the_anova_estimates(self, corrosion_fit) -> None:
        """Residual variance = subplot error MS; whole-plot variance = (heats MS - error MS) / 4 bars."""
        df, _, fit = corrosion_fit
        ss = _classical_anova(df)
        ms_wp, ms_sp = ss["wp_error"] / 3, ss["sp_error"] / 9
        assert fit.sigma2 == pytest.approx(ms_sp, rel=1e-12)
        assert fit.sigma2_wp == pytest.approx((ms_wp - ms_sp) / 4, rel=1e-12)

    def test_temperature_is_tested_against_the_heats(self, corrosion_fit) -> None:
        """The whole-plot factor's F is MS_T / MS_heats on (2, 3) df: 2.75, not significant."""
        df, X, fit = corrosion_fit
        ss = _classical_anova(df)
        f_value, df_den = fit.wald_test(_terms(X)["C(Temperature, Sum)"])
        assert f_value == pytest.approx((ss["T"] / 2) / (ss["wp_error"] / 3), rel=1e-10)
        assert round(f_value, 2) == 2.75
        assert df_den == pytest.approx(3.0, rel=1e-10)

    @pytest.mark.parametrize(
        ("term", "key", "df_num"), [("C(Coating, Sum)", "C", 3), ("C(Temperature, Sum):C(Coating, Sum)", "TC", 6)]
    )
    def test_subplot_terms_are_tested_against_the_bars(self, corrosion_fit, term: str, key: str, df_num: int) -> None:
        """Coating and the interaction are tested against the subplot error, on 9 df."""
        df, X, fit = corrosion_fit
        ss = _classical_anova(df)
        f_value, df_den = fit.wald_test(_terms(X)[term])
        assert f_value == pytest.approx((ss[key] / df_num) / (ss["sp_error"] / 9), rel=1e-10)
        assert df_den == pytest.approx(9.0, rel=1e-10)

    def test_a_contrast_across_both_strata_gets_the_classical_satterthwaite_df(self, corrosion_fit) -> None:
        """Coating C1 at 360 against C1 at 370 mixes both errors: Satterthwaite's 1946 formula, exactly.

        Each cell mean is over two heats, so the difference has variance
        ``s2_wp + s2 = MS_heats / 4 + 3 MS_error / 4``, with ``(a + b)^2 / (a^2 / 3 + b^2 / 9)`` df.
        """
        df, X, fit = corrosion_fit
        ss = _classical_anova(df)
        a, b = ss["wp_error"] / 3 / 4, 3 * ss["sp_error"] / 9 / 4
        cells = X.groupby([df["Temperature"], df["Coating"]]).mean()
        contrast = (cells.loc[("360", "C1")] - cells.loc[("370", "C1")]).to_numpy()
        assert contrast @ fit.cov_beta @ contrast == pytest.approx(a + b, rel=1e-10)
        assert fit.satterthwaite_df(contrast) == pytest.approx((a + b) ** 2 / (a**2 / 3 + b**2 / 9), rel=1e-10)


def _unbalanced_split_plot(seed: int = 7) -> pd.DataFrame:
    """Seven whole plots of 2 to 5 runs: whole-plot factor A, subplot factor B, s2_wp = 2, s2 = 1."""
    rng = np.random.default_rng(seed)
    sizes = [2, 3, 4, 5, 3, 4, 2]
    plot = np.repeat(np.arange(len(sizes)), sizes)
    a = np.repeat(np.tile([-1.0, 1.0], 4)[: len(sizes)], sizes)
    b = rng.uniform(-1, 1, len(plot))
    u = rng.normal(0, np.sqrt(2.0), len(sizes))[plot]
    y = 10 + 3 * a - 2 * b + 1.5 * a * b + u + rng.normal(0, 1.0, len(plot))
    return pd.DataFrame({"plot": plot, "A": a, "B": b, "y": y})


class TestAgainstMixedLM:
    """On an unbalanced split plot, the estimates are statsmodels' REML estimates."""

    def test_estimates_match_mixedlm(self) -> None:
        """Fixed effects and both variance components agree with MixedLM(reml=True)."""
        df = _unbalanced_split_plot()
        y, X = dmatrices("y ~ A * B", df, return_type="dataframe")
        fit = fit_reml(y.to_numpy().ravel(), X.to_numpy(), df["plot"].to_numpy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = smf.mixedlm("y ~ A * B", df, groups=df["plot"]).fit(reml=True)
        np.testing.assert_allclose(fit.beta, reference.fe_params.to_numpy(), rtol=1e-4)
        assert fit.sigma2 == pytest.approx(reference.scale, rel=1e-3)
        assert fit.sigma2_wp == pytest.approx(float(reference.cov_re.iloc[0, 0]), rel=1e-3)

    def test_the_estimate_is_a_stationary_point_no_worse_than_mixedlm(self) -> None:
        """The REML score is zero at the estimate, and the deviance is not above MixedLM's."""
        df = _unbalanced_split_plot()
        y, X = dmatrices("y ~ A * B", df, return_type="dataframe")
        y_, X_ = y.to_numpy().ravel(), X.to_numpy()
        fit = fit_reml(y_, X_, df["plot"].to_numpy())
        Z = pd.get_dummies(df["plot"]).to_numpy(dtype=float)
        eta = fit.sigma2_wp / fit.sigma2
        assert abs(_score(eta, y_, X_, Z)) < 1e-9
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = smf.mixedlm("y ~ A * B", df, groups=df["plot"]).fit(reml=True)
        eta_reference = float(reference.cov_re.iloc[0, 0]) / reference.scale
        assert _deviance(eta, y_, X_, Z) <= _deviance(eta_reference, y_, X_, Z) + 1e-12

    def test_whole_plot_effects_get_fewer_df_than_subplot_effects(self) -> None:
        """A's coefficient is judged on about the whole-plot error df; B's on about the subplot df."""
        df = _unbalanced_split_plot()
        y, X = dmatrices("y ~ A * B", df, return_type="dataframe")
        fit = fit_reml(y.to_numpy().ravel(), X.to_numpy(), df["plot"].to_numpy())
        eye = np.eye(X.shape[1])
        df_a, df_b = (fit.satterthwaite_df(eye[X.columns.get_loc(name)]) for name in ("A", "B"))
        # 7 whole plots - intercept - A = 5 whole-plot error df; 23 runs - 7 plots - B - A:B = 14 subplot df.
        assert 4.0 < df_a < 6.5
        assert 12.0 < df_b < 16.0


#: Reference values from R: the data, the script that computes them and its README.
_LMER_FIXTURE = Path(__file__).parent / "fixtures" / "split_plot_lmer"

#: lme4 estimates by numerical optimization, which agrees with the closed form here to
#: about 2e-7, so this leaves a wide margin; Kenward-Roger's df are exact.
_R_RTOL = 1e-5


class TestAgainstLmerTest:
    """Agreement with lme4, lmerTest and pbkrtest; see ``tests/fixtures/split_plot_lmer``.

    The estimates, standard errors and variance components are lme4's. The Satterthwaite
    df here use the expected information, as Kenward and Roger (1997) do, so they equal
    pbkrtest's Kenward-Roger df. lmerTest's Satterthwaite df use the observed information
    instead, and are a little larger in an unbalanced design; in a balanced one all agree.
    """

    @pytest.fixture(scope="class")
    def reference(self) -> dict:
        """Return the R results written by the fixture's ``reference.R``."""
        return json.loads((_LMER_FIXTURE / "reference.json").read_text(encoding="utf-8"))

    @pytest.fixture(scope="class")
    def unbalanced(self) -> dict:
        """Return the split-plot analysis of the unbalanced fixture data."""
        df = pd.read_csv(_LMER_FIXTURE / "unbalanced.csv")
        return analyze_experiment(
            df, response_column="y", model="y ~ A * B", whole_plot="plot", analysis_type="split_plot"
        )["split_plot"]

    @pytest.fixture(scope="class")
    def corrosion(self) -> dict:
        """Return the split-plot analysis of the corrosion experiment."""
        return _analyse(_corrosion().drop(columns="Position"), whole_plot="Heat")["split_plot"]

    def test_unbalanced_variance_components_are_lme4s(self, unbalanced: dict, reference: dict) -> None:
        """REML whole-plot and residual variances."""
        for component, value in reference["unbalanced"]["variance_components"].items():
            assert unbalanced["variance_components"][component] == pytest.approx(value, rel=_R_RTOL)

    def test_unbalanced_estimates_and_standard_errors_are_lme4s(self, unbalanced: dict, reference: dict) -> None:
        """Fixed effects and their standard errors."""
        rows = {row["term"]: row for row in unbalanced["coefficients"]}
        for term, expected in reference["unbalanced"]["coefficients"].items():
            row = rows["Intercept" if term == "(Intercept)" else term]
            assert row["coefficient"] == pytest.approx(expected["estimate"], rel=_R_RTOL)
            assert row["std_error"] == pytest.approx(expected["std_error"], rel=_R_RTOL)

    def test_unbalanced_df_are_kenward_rogers(self, unbalanced: dict, reference: dict) -> None:
        """The df equal pbkrtest's, and fall below lmerTest's observed-information Satterthwaite df."""
        rows = {row["term"]: row for row in unbalanced["coefficients"]}
        for term, expected in reference["unbalanced"]["coefficients"].items():
            dof = rows["Intercept" if term == "(Intercept)" else term]["df"]
            assert dof == pytest.approx(expected["df_kenward_roger"], rel=_R_RTOL)
            assert dof < expected["df_satterthwaite"]

    def test_with_the_observed_information_the_df_are_lmertests(self, reference: dict) -> None:
        """The Satterthwaite df of lmerTest use the observed REML information, as information='observed' does."""
        df = pd.read_csv(_LMER_FIXTURE / "unbalanced.csv")
        found = analyze_experiment(
            df,
            response_column="y",
            model="y ~ A * B",
            whole_plot="plot",
            analysis_type="split_plot",
            information="observed",
        )["split_plot"]
        assert found["information"] == "observed"
        for row in found["coefficients"]:
            expected = reference["unbalanced"]["coefficients"][
                "(Intercept)" if row["term"] == "Intercept" else row["term"]
            ]
            assert row["df"] == pytest.approx(expected["df_satterthwaite"], rel=1e-6)

    def test_corrosion_matches_all_three(self, corrosion: dict, reference: dict) -> None:
        """The balanced textbook split plot: the variance components, F, df and p agree everywhere."""
        for component, value in reference["corrosion"]["variance_components"].items():
            assert corrosion["variance_components"][component] == pytest.approx(value, rel=_R_RTOL)
        tests = {row["source"]: row for row in corrosion["tests"]}
        for term, expected in reference["corrosion"]["tests"].items():
            row = tests[term]
            assert row["df"] == expected["df"]
            assert row["F"] == pytest.approx(expected["F"], rel=_R_RTOL)
            assert row["p_value"] == pytest.approx(expected["p_value"], rel=_R_RTOL)
            assert row["df_denominator"] == pytest.approx(expected["df_satterthwaite"], rel=_R_RTOL)
            assert row["df_denominator"] == pytest.approx(expected["df_kenward_roger"], rel=1e-12)


class TestCombinedDegreesOfFreedom:
    """A multi-df term's directions are combined by matching the F distribution's mean (Fai and Cornelius)."""

    @staticmethod
    def _fit_with_direction_df(nu_1: float, nu_2: float) -> RemlFit:
        """Return a two-coefficient fit whose unit directions have Satterthwaite df ``nu_1`` and ``nu_2``.

        With ``cov_beta = I`` and ``vc_cov = I``, direction ``j`` has df ``2 / g_j^2``,
        where ``g_j`` is the j-th diagonal element of the first derivative matrix.
        """
        return RemlFit(
            beta=np.array([1.0, 2.0]),
            cov_beta=np.eye(2),
            sigma2_wp=1.0,
            sigma2=1.0,
            vc_cov=np.eye(2),
            dcov=np.stack([np.diag(np.sqrt([2.0 / nu_1, 2.0 / nu_2])), np.zeros((2, 2))]),
            whole_plot_error_df=1,
            subplot_error_df=1,
            cov_beta_kr=np.eye(2),
        )

    def test_unequal_df_combine_to_the_mean_matching_value(self) -> None:
        """Direction df (4, 8): E = 4/2 + 8/6 = 10/3, so the term has 2E / (E - 2) = 5 df; F averages the squares."""
        f_value, dof = self._fit_with_direction_df(4.0, 8.0).wald_test(np.eye(2))
        assert dof == pytest.approx(5.0, rel=1e-12)
        assert f_value == pytest.approx((1.0 + 4.0) / 2)

    def test_a_direction_with_two_df_or_fewer_gives_two(self) -> None:
        """The F distribution has no mean at 2 df or fewer, so the combined df is 2, as lmerTest sets it."""
        _, dof = self._fit_with_direction_df(2.0, 8.0).wald_test(np.eye(2))
        assert dof == 2.0


class TestBoundary:
    """A whole-plot variance estimated as zero gives exactly the OLS fit."""

    def test_no_whole_plot_variation_gives_ols(self) -> None:
        """With the noise centered within every whole plot, eta is 0 and the fit is ordinary least squares."""
        df = _unbalanced_split_plot()
        rng = np.random.default_rng(3)
        noise = rng.normal(0, 1.0, len(df))
        noise -= pd.Series(noise).groupby(df["plot"]).transform("mean").to_numpy()
        df["y"] = 10 + 3 * df["A"] - 2 * df["B"] + noise
        y, X = dmatrices("y ~ A * B", df, return_type="dataframe")
        fit = fit_reml(y.to_numpy().ravel(), X.to_numpy(), df["plot"].to_numpy())
        ols = smf.ols("y ~ A * B", df).fit()
        assert fit.sigma2_wp == 0.0
        np.testing.assert_allclose(fit.beta, ols.params.to_numpy(), rtol=1e-12)
        assert fit.sigma2 == pytest.approx(ols.mse_resid, rel=1e-12)

    def test_no_run_to_run_variation_stops_at_the_largest_ratio(self) -> None:
        """With no error inside the whole plots the deviance falls without end; the search stops at its edge."""
        df = _unbalanced_split_plot()
        whole_plot_error = np.random.default_rng(5).normal(0, 2.0, df["plot"].max() + 1)[df["plot"]]
        df["y"] = 10 + 3 * df["A"] - 2 * df["B"] + whole_plot_error
        y, X = dmatrices("y ~ A + B", df, return_type="dataframe")
        fit = fit_reml(y.to_numpy().ravel(), X.to_numpy(), df["plot"].to_numpy())
        assert fit.sigma2_wp / fit.sigma2 == pytest.approx(1e8)
        np.testing.assert_allclose(fit.beta[2], -2.0, rtol=1e-6)


class TestEstimability:
    """The fit refuses models whose terms or variance components cannot be separated."""

    def test_aliased_terms_are_refused(self) -> None:
        """A column that duplicates another makes the model matrix rank deficient."""
        df = _unbalanced_split_plot().assign(A2=lambda d: 2 * d["A"])
        y, X = dmatrices("y ~ A + A2 + B", df, return_type="dataframe")
        with pytest.raises(ValueError, match="rank"):
            fit_reml(y.to_numpy().ravel(), X.to_numpy(), df["plot"].to_numpy())

    def test_no_whole_plot_error_df_is_refused(self) -> None:
        """A whole-plot factor with a different level in every whole plot leaves nothing to estimate s2_wp."""
        df = _unbalanced_split_plot().assign(W=lambda d: d["plot"].astype(str))
        y, X = dmatrices("y ~ W + B", df, return_type="dataframe")
        with pytest.raises(ValueError, match="whole-plot error"):
            fit_reml(y.to_numpy().ravel(), X.to_numpy(), df["plot"].to_numpy())

    def test_no_subplot_error_df_is_refused(self) -> None:
        """One run per whole plot: the two variances cannot be told apart."""
        df = _unbalanced_split_plot()
        y, X = dmatrices("y ~ A + B", df, return_type="dataframe")
        with pytest.raises(ValueError, match="subplot error"):
            fit_reml(y.to_numpy().ravel(), X.to_numpy(), np.arange(len(df)))


def _analyse(df: pd.DataFrame, **kwargs) -> dict:
    """Run ``analyze_experiment`` on the corrosion response, ``split_plot`` by default."""
    kwargs.setdefault("analysis_type", "split_plot")
    return analyze_experiment(df, response_column="Resistance", **kwargs)


def _tests_by_source(result: dict) -> dict[str, dict]:
    """Return the split-plot F-tests keyed by term."""
    return {row["source"]: row for row in result["split_plot"]["tests"]}


class TestAnalyzeExperiment:
    """``analyze_experiment(..., analysis_type="split_plot")`` on the corrosion data."""

    @pytest.fixture
    def corrosion(self) -> pd.DataFrame:
        """Return the corrosion data with the heats as the default ``WholePlot`` column."""
        return _corrosion().drop(columns="Position").rename(columns={"Heat": "WholePlot"})

    def test_reproduces_the_textbook_split_plot_anova(self, corrosion: pd.DataFrame) -> None:
        """Temperature is tested against the heats and is not significant; coating and the interaction are."""
        result = _analyse(corrosion)["split_plot"]
        tests = _tests_by_source({"split_plot": result})
        assert list(tests) == ["Temperature", "Coating", "Temperature:Coating"]
        assert [tests[s]["stratum"] for s in tests] == ["whole_plot", "subplot", "subplot"]
        assert [tests[s]["df"] for s in tests] == [2, 3, 6]
        np.testing.assert_allclose([tests[s]["df_denominator"] for s in tests], [3, 9, 9], rtol=1e-10)
        assert round(tests["Temperature"]["F"], 2) == 2.75
        assert tests["Temperature"]["p_value"] == pytest.approx(0.2093, abs=1e-4)
        assert result["significant_terms"] == ["Coating", "Temperature:Coating"]
        assert result["not_significant_terms"] == ["Temperature"]
        assert result["error_df"] == {"whole_plot": 3, "subplot": 9}
        assert result["n_whole_plots"] == 6
        assert result["variance_components"]["eta"] == pytest.approx(1172.1666666666667 / 124.54166666666667)

    def test_ordinary_least_squares_reaches_the_opposite_conclusions(self, corrosion: pd.DataFrame) -> None:
        """OLS finds temperature significant and coating not: the false positive and negative split plots risk."""
        with pytest.warns(UserWarning, match="ordinary least squares"):
            ols = _analyse(corrosion, analysis_type="anova")
        ols_p = {row["source"]: row["p_value"] for row in ols["anova_table"] if row["p_value"] is not None}
        reml_p = {source: row["p_value"] for source, row in _tests_by_source(_analyse(corrosion)).items()}
        assert ols_p["Temperature"] < 0.05 < reml_p["Temperature"]
        assert reml_p["Coating"] < 0.05 < ols_p["Coating"]

    def test_coefficients_carry_their_stratum_and_df(self, corrosion: pd.DataFrame) -> None:
        """Each coefficient is labeled in sum coding, with its own df: 3 for temperature, 9 for coating."""
        coefficients = {row["term"]: row for row in _analyse(corrosion)["split_plot"]["coefficients"]}
        assert coefficients["Temperature[S.360]"]["stratum"] == "whole_plot"
        assert coefficients["Temperature[S.360]"]["df"] == pytest.approx(3.0)
        assert coefficients["Coating[S.C1]"]["stratum"] == "subplot"
        assert coefficients["Coating[S.C1]"]["df"] == pytest.approx(9.0)
        row = coefficients["Coating[S.C1]"]
        assert row["ci_low"] < row["coefficient"] < row["ci_high"]
        # The intercept is the grand mean in sum coding.
        assert coefficients["Intercept"]["coefficient"] == pytest.approx(corrosion["Resistance"].mean())

    def test_a_named_column_gives_the_same_analysis(self, corrosion: pd.DataFrame) -> None:
        """``whole_plot="Heat"`` analyses exactly as the default ``WholePlot`` column does, and is not a factor."""
        named = _analyse(corrosion.rename(columns={"WholePlot": "Heat"}), whole_plot="Heat")
        default = _analyse(corrosion)
        assert named["factor_names"] == default["factor_names"] == ["Temperature", "Coating"]
        assert named["split_plot"]["tests"] == default["split_plot"]["tests"]
        assert named["split_plot"]["whole_plot_column"] == "Heat"

    def test_the_run_order_does_not_matter(self, corrosion: pd.DataFrame) -> None:
        """Shuffling the runs changes nothing: the whole plots come from the labels, not the row order."""
        shuffled = corrosion.sample(frac=1.0, random_state=1)
        expected = _tests_by_source(_analyse(corrosion))
        for source, row in _tests_by_source(_analyse(shuffled)).items():
            assert row["F"] == pytest.approx(expected[source]["F"], rel=1e-9)

    def test_a_repeated_index_is_read_by_position(self, corrosion: pd.DataFrame) -> None:
        """Two frames stacked without a new index: the whole plots still line up with their runs."""
        stacked = corrosion.set_axis(list(range(12)) * 2)
        expected = _tests_by_source(_analyse(corrosion))
        for source, row in _tests_by_source(_analyse(stacked)).items():
            assert row["F"] == pytest.approx(expected[source]["F"], rel=1e-9)

    def test_factors_named_like_patsy_functions(self, corrosion: pd.DataFrame) -> None:
        """Factors called ``C`` and ``Sum`` are sum-coded like any other; the analysis is unchanged."""
        renamed = corrosion.rename(columns={"Temperature": "Sum", "Coating": "C"})
        tests = _tests_by_source(_analyse(renamed))
        assert list(tests) == ["Sum", "C", "Sum:C"]
        assert tests["Sum"]["F"] == pytest.approx(_tests_by_source(_analyse(corrosion))["Temperature"]["F"])

    def test_blocks_are_tested_together_in_the_whole_plot_stratum(self, corrosion: pd.DataFrame) -> None:
        """Heats 1-3 and 4-6 as two blocks: one ``Block`` test, against the whole-plot error, not a factor term."""
        blocked = corrosion.assign(Block=np.where(corrosion["WholePlot"] <= 3, 1, 2))
        result = _analyse(blocked)["split_plot"]
        tests = _tests_by_source({"split_plot": result})
        assert tests["Block"]["df"] == 1
        assert tests["Block"]["stratum"] == "whole_plot"
        assert "Block" not in result["significant_terms"] + result["not_significant_terms"]
        assert result["error_df"]["whole_plot"] == 2

    def test_a_transform_is_analysed_on_its_scale(self, corrosion: pd.DataFrame) -> None:
        """``transform="log"`` gives the analysis of the logged response."""
        logged = corrosion.assign(Resistance=np.log(corrosion["Resistance"]))
        expected = _tests_by_source(_analyse(logged))
        for source, row in _tests_by_source(_analyse(corrosion, transform="log")).items():
            assert row["F"] == pytest.approx(expected[source]["F"], rel=1e-9)

    def test_a_run_with_no_whole_plot_label_is_left_out(self, corrosion: pd.DataFrame) -> None:
        """A missing label drops that run, with the usual warning."""
        corrosion = corrosion.astype({"WholePlot": float})
        corrosion.loc[1, "WholePlot"] = np.nan
        with pytest.warns(UserWarning, match="1 run"):
            result = _analyse(corrosion)
        assert result["model_summary"]["n_obs"] == 23

    def test_a_zero_whole_plot_variance_is_noted(self) -> None:
        """When REML puts the whole-plot variance at zero, a note says the estimates are OLS's."""
        df = _unbalanced_split_plot().rename(columns={"plot": "WholePlot"})
        rng = np.random.default_rng(3)
        noise = rng.normal(0, 1.0, len(df))
        df["y"] = 10 + 3 * df["A"] - 2 * df["B"] + noise - pd.Series(noise).groupby(df["WholePlot"]).transform("mean")
        result = analyze_experiment(df, response_column="y", analysis_type="split_plot")
        assert result["split_plot"]["variance_components"]["whole_plot"] == 0.0
        assert "estimated as zero" in result["split_plot_note"]


#: Montgomery (2013), Table 14.16: the tensile strength of paper, one row per cooking temperature (degrees F).
#: Each row's nine values run over replicates 1 to 3 and, within each, the pulp preparation methods 1 to 3.
_TENSILE = {
    "200": [30, 34, 29, 28, 31, 31, 31, 35, 32],
    "225": [35, 41, 26, 32, 36, 30, 37, 40, 34],
    "250": [37, 38, 33, 40, 42, 32, 41, 39, 39],
    "275": [36, 42, 36, 41, 40, 40, 40, 44, 45],
}


def _tensile() -> pd.DataFrame:
    """Return Montgomery's tensile-strength split plot: each batch of pulp (a method in a replicate) is a whole plot."""
    runs = [
        (replicate, method, temperature, float(strength))
        for temperature, strengths in _TENSILE.items()
        for (replicate, method), strength in zip(itertools.product("123", "123"), strengths, strict=True)
    ]
    df = pd.DataFrame(runs, columns=["replicate", "method", "temperature", "strength"])
    return df.assign(batch=df["replicate"] + df["method"])


class TestCodingDoesNotChangeTheTests:
    """A main effect tested beside its own interaction gets the same test under any coding of its factor (#805).

    Under patsy's default treatment coding, the method's coefficients are its effects at 200 degrees
    only, so a test on them gave F = 2.05 on 15.5 df (p = 0.16). Montgomery (2013), Table 14.19,
    JMP's REML analysis, prints the marginal (Type III) tests.
    """

    CODINGS: ClassVar[dict[str, str]] = {
        "plain names": "replicate + method + temperature + method:temperature",
        "treatment": "C(replicate) + C(method) + C(temperature) + C(method):C(temperature)",
        "sum": "C(replicate, Sum) + C(method, Sum) + C(temperature, Sum) + C(method, Sum):C(temperature, Sum)",
        "reordered levels": "replicate + C(method, levels=['3', '1', '2']) * C(temperature, Treatment('275'))",
    }

    #: Table 14.19, "Fixed Effect Tests": numerator df, denominator df, F ratio and Prob > F.
    TABLE_14_19 = ((2, 4, 7.0781, 0.0485), (3, 18, 36.4266, None), (6, 18, 3.1538, 0.0271))

    @staticmethod
    def _analyse(model: str) -> dict:
        return analyze_experiment(
            _tensile(), model=model, response_column="strength", analysis_type="split_plot", whole_plot="batch"
        )["split_plot"]

    @pytest.mark.parametrize("coding", list(CODINGS))
    def test_the_fixed_effect_tests_are_table_14_19s(self, coding: str) -> None:
        tests = self._analyse(self.CODINGS[coding])["tests"][1:]  # the replicates are first
        for row, (df_num, df_den, f_ratio, p_value) in zip(tests, self.TABLE_14_19, strict=True):
            assert row["df"] == df_num, row["source"]
            assert row["df_denominator"] == pytest.approx(df_den, rel=1e-8), row["source"]
            assert row["F"] == pytest.approx(f_ratio, abs=5e-5), row["source"]
            assert row["p_value"] == pytest.approx(p_value if p_value is not None else 0.0, abs=5e-5), row["source"]
        assert [row["stratum"] for row in tests] == ["whole_plot", "subplot", "subplot"]

    def test_the_coefficients_stay_in_the_coding_asked_for(self) -> None:
        """Plain names keep treatment coding: ``method[T.2]`` is method 2 less method 1 at 200 degrees."""
        result = self._analyse(self.CODINGS["plain names"])
        coefficients = {row["term"]: row["coefficient"] for row in result["coefficients"]}
        assert "method[T.2]" in coefficients
        assert "method[S.1]" not in coefficients
        at_200 = _tensile().query("temperature == '200'").groupby("method")["strength"].mean()
        assert coefficients["method[T.2]"] == pytest.approx(at_200["2"] - at_200["1"], rel=1e-9)

    def test_the_variance_components_do_not_depend_on_the_coding(self) -> None:
        """JMP's residual variance, 3.9722222, the same under every coding."""
        found = [self._analyse(model)["variance_components"] for model in self.CODINGS.values()]
        for components in found:
            assert components["residual"] == pytest.approx(3.9722222, abs=5e-8)
            assert components == pytest.approx(found[0], rel=1e-9)

    def test_a_two_level_factor_as_text_is_tested_as_its_plus_minus_one_column_is(self) -> None:
        """Crossed random effects (a two-way split plot): text levels give the tests of the coded columns."""
        coded = _battery()
        as_text = coded.assign(**{name: coded[name].map({-1.0: "low", 1.0: "high"}) for name in ("x1", "x5")})
        model = "x1 + x5 + x6 + x1:x5 + x1:x6"
        numeric, text = (
            _tests_by_source(
                analyze_experiment(
                    df, model=model, response_column="ocv", analysis_type="split_plot", whole_plot=["Row", "Column"]
                )
            )
            for df in (coded, as_text)
        )
        assert set(text) == set(numeric)
        for source, row in numeric.items():
            assert text[source]["F"] == pytest.approx(row["F"], rel=1e-8), source
            assert text[source]["df_denominator"] == pytest.approx(row["df_denominator"], rel=1e-8), source


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("method", "_pi_C(method, _pi_Sum)"),
        ("C(method)", "_pi_C(method, _pi_Sum)"),
        ("C(method, Treatment('3'))", "_pi_C(method, _pi_Sum)"),
        ("C(method, levels=['3', '1', '2'])", "_pi_C(method, _pi_Sum, levels=['3', '1', '2'])"),
        ("C(method, Treatment, ['3', '1', '2'])", "_pi_C(method, _pi_Sum, levels=['3', '1', '2'])"),
        ("C(method, Sum)", "C(method, Sum)"),
        ("C(method, Sum(omit='2'))", "C(method, Sum(omit='2'))"),
        ("_pi_C(method, _pi_Sum)", "_pi_C(method, _pi_Sum)"),
        ("method > 1", "_pi_C(method > 1, _pi_Sum)"),
    ],
)
def test_sum_code(code: str, expected: str) -> None:
    """Every categorical factor's code is rewritten to sum-to-zero contrasts, its levels kept."""
    assert _sum_code(code) == expected


class TestWholePlotArguments:
    """Where the whole plots come from, and the warning when they are ignored."""

    def test_split_plot_without_whole_plots_is_refused(self) -> None:
        """No ``WholePlot`` column and no ``whole_plot`` argument: say how to give one."""
        with pytest.raises(ValueError, match="needs each run's whole plot"):
            _analyse(_corrosion().drop(columns="Position"))

    def test_an_unknown_column_is_refused(self) -> None:
        """``whole_plot`` must name a column of the data."""
        with pytest.raises(ValueError, match="not a column"):
            _analyse(_corrosion(), whole_plot="Furnace")

    def test_ordinary_least_squares_on_whole_plots_warns(self) -> None:
        """Any analysis without ``split_plot`` warns when the runs are grouped into whole plots."""
        with pytest.warns(UserWarning, match="Add 'split_plot' to analysis_type"):
            _analyse(_corrosion().drop(columns="Position"), whole_plot="Heat", analysis_type="coefficients")

    def test_no_warning_with_split_plot_or_without_whole_plots(self) -> None:
        """Neither the split-plot analysis nor a design without whole plots warns about them."""
        corrosion = _corrosion().drop(columns="Position")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _analyse(corrosion, whole_plot="Heat", analysis_type=["split_plot", "anova"])
            _analyse(corrosion.drop(columns="Heat"), analysis_type="anova")


_FACTORS = [
    Factor(name="T", low=360, high=380),
    Factor(name="P", low=1, high=3),
    Factor(name="R", low=0, high=1),
]


def _split_plot_design(**kwargs) -> DesignResult:
    """Return a D-optimal split-plot design with ``T`` hard to change (pyoptex)."""
    pytest.importorskip("pyoptex")
    kwargs.setdefault("budget", 20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate_design(
            _FACTORS, design_type="d_optimal", hard_to_change=["T"], model_type="interactions", **kwargs
        )


def _assert_hard_to_change_within_whole_plots(design: pd.DataFrame) -> None:
    """``T`` takes one setting inside every whole plot."""
    assert (design.groupby("WholePlot")["T"].agg(["min", "max"]).diff(axis=1)["max"] == 0).all()


class TestSplitPlotDesigns:
    """``generate_design(hard_to_change=...)`` labels each run's whole plot in a ``WholePlot`` column."""

    def test_the_column_is_the_metadata_from_one(self) -> None:
        """``WholePlot`` is ``metadata["whole_plot"] + 1``, and the hard-to-change factor is constant within it."""
        result = _split_plot_design()
        assert (result.design["WholePlot"] - 1).tolist() == result.metadata["whole_plot"]
        assert result.design_actual["WholePlot"].tolist() == result.design["WholePlot"].tolist()
        assert result.metadata["n_whole_plots"] == result.design["WholePlot"].nunique()
        _assert_hard_to_change_within_whole_plots(result.design)

    def test_each_replicate_has_its_own_whole_plots(self) -> None:
        """A replicate is run again from scratch: twice the whole plots, and the metadata covers every run."""
        single, double = _split_plot_design(budget=8), _split_plot_design(budget=16, n_replicates=2)
        n_plots = single.metadata["n_whole_plots"]
        assert double.metadata["n_whole_plots"] == 2 * n_plots
        assert double.design["WholePlot"].tolist() == [
            *single.design["WholePlot"].tolist(),
            *(single.design["WholePlot"] + n_plots).tolist(),
        ]
        assert len(double.metadata["whole_plot"]) == len(double.design)
        _assert_hard_to_change_within_whole_plots(double.design)

    def test_other_designs_have_no_whole_plots(self) -> None:
        """Only a split-plot design gets the column."""
        result = generate_design(_FACTORS, design_type="full_factorial")
        assert "WholePlot" not in result.design.columns

    def test_a_factor_cannot_be_named_wholeplot(self) -> None:
        """``WholePlot`` is reserved, like ``RunOrder`` and ``Block``."""
        with pytest.raises(ValueError, match="reserved"):
            generate_design([*_FACTORS[:2], Factor(name="WholePlot", low=0, high=1)], design_type="full_factorial")

    def test_the_design_is_analysed_without_naming_its_whole_plots(self) -> None:
        """Responses joined onto the design go straight into ``split_plot``; ``T`` is in the whole-plot stratum."""
        result = _split_plot_design()
        design = result.design
        rng = np.random.default_rng(0)
        whole_plot_error = rng.normal(0, 3.0, design["WholePlot"].max() + 1)[design["WholePlot"]]
        y = 50 + 4 * design["T"] + 2 * design["P"] - design["R"] + whole_plot_error + rng.normal(0, 1.0, len(design))
        analysis = analyze_experiment(design.assign(y=y), response_column="y", analysis_type="split_plot")
        assert analysis["factor_names"] == ["T", "P", "R"]
        strata = {row["source"]: row["stratum"] for row in analysis["split_plot"]["tests"]}
        assert strata == {s: "whole_plot" if s == "T" else "subplot" for s in ["T", "P", "R", "T:P", "T:R", "P:R"]}
        assert analysis["split_plot"]["n_whole_plots"] == result.metadata["n_whole_plots"]

    def test_lack_of_fit_without_factor_names_skips_the_bookkeeping_columns(self) -> None:
        """Without factor columns, lack of fit infers them, leaving out RunOrder, Block and WholePlot."""
        df = pd.DataFrame(
            {
                "A": [-1, 1, -1, 1, -1, 1, -1, 1, 0, 0],
                "B": [-1, -1, 1, 1, -1, -1, 1, 1, 0, 0],
                "y": [28.0, 36.0, 18.0, 31.0, 27.0, 37.0, 19.0, 30.0, 29.0, 31.0],
            }
        ).assign(RunOrder=range(1, 11), Block=1, WholePlot=[1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        ols = smf.ols("y ~ A + B", df).fit()
        assert _run_lack_of_fit(ols, df, "y") == _run_lack_of_fit(ols, df, "y", ["A", "B"])

    def test_design_metrics_ignore_the_column(self) -> None:
        """``evaluate_design`` and ``moment_aberration`` do not treat ``WholePlot`` as a factor."""
        result = _split_plot_design()
        without = result.design.drop(columns="WholePlot")
        assert evaluate_design(result.design, model="interactions") == evaluate_design(without, model="interactions")
        coded = result.design.drop(columns="RunOrder")
        assert moment_aberration(coded).pattern == moment_aberration(coded.drop(columns="WholePlot")).pattern


# Goos and Jones (2011), Table 8.9: a 32-run screening design in eight random blocks of four runs. JMP's
# REML analysis of it (their Table 8.11) uses Kenward and Roger's method with the observed information.
_VITAMIN = (
    "1 + + + + - + 237;1 - - + + + + 42;1 - - + - - + 29;1 - + - + - - 72;2 + + - - + - 229;2 - - - - - - 11;"
    "2 + + - - - + 235;2 - + - + + + 89;3 - + + + + - 76;3 - - - + - + 18;3 + + - + + + 246;3 + - + + - - 23;"
    "4 - - + - + - 29;4 + - - + + - 44;4 + + + - - - 228;4 + - + + + + 46;5 - + - - - + 83;5 - - - + + - 30;"
    "5 + - - - + + 60;5 + + - + - - 228;6 + - + - + - 39;6 - + + - + + 92;6 - + - - + - 76;6 - - + + - - 7;"
    "7 + + + - + + 240;7 + - - + - + 38;7 - + + + - + 74;7 - - - - + + 24;8 - + + - - - 65;8 + - + - - + 34;"
    "8 + - - - - - 24;8 + + + + + - 237"
)


def _vitamin() -> pd.DataFrame:
    rows = [run.split() for run in _VITAMIN.split(";")]
    sign = {"+": 1.0, "-": -1.0}
    return pd.DataFrame(
        [[r[0], *(sign[s] for s in r[1:7]), float(r[7])] for r in rows],
        columns=["block", "x1", "x2", "x3", "x4", "x5", "x6", "y"],
    )


class TestKenwardRoger:
    """Kenward and Roger's (1997) adjusted covariance and F test."""

    @staticmethod
    def _analyse(df: pd.DataFrame, model: str, whole_plot: str, **options: str) -> dict:
        return analyze_experiment(
            df,
            response_column=df.columns[-1],
            model=model,
            whole_plot=whole_plot,
            analysis_type="split_plot",
            **options,
        )["split_plot"]

    def test_jmp_is_kenward_roger_with_the_observed_information(self) -> None:
        """Goos and Jones's Table 8.11: standard errors, df and t ratios as JMP prints them."""
        found = self._analyse(
            _vitamin(), "y ~ x1 + x2 + x5 + x6 + x1:x2", "block", df_method="kenward_roger", information="observed"
        )
        assert found["df_method"] == "Kenward-Roger"
        printed = {  # term: standard error, df, t ratio
            "Intercept": (1.51, 6.93, 62.07),
            "x1": (0.66, 20.21, 65.34),
            "x2": (0.64, 19.70, 99.06),
            "x5": (0.66, 20.21, 9.36),
            "x6": (0.71, 21.52, 7.72),
            "x1:x2": (0.66, 20.32, 53.10),
        }
        for row in found["coefficients"]:
            std_error, dof, t_value = printed[row["term"]]
            assert row["std_error"] == pytest.approx(std_error, abs=0.005)
            assert row["df"] == pytest.approx(dof, abs=0.005)
            assert row["t_value"] == pytest.approx(t_value, abs=0.005)

    def test_the_adjustment_only_inflates_the_standard_errors(self) -> None:
        df = pd.read_csv(_LMER_FIXTURE / "unbalanced.csv")[["A", "B", "plot", "y"]]
        plain = self._analyse(df, "y ~ A * B", "plot")
        adjusted = self._analyse(df, "y ~ A * B", "plot", df_method="kenward_roger")
        for before, after in zip(plain["coefficients"], adjusted["coefficients"], strict=True):
            assert after["coefficient"] == pytest.approx(before["coefficient"], rel=1e-12)
            assert after["df"] == pytest.approx(before["df"], rel=1e-12)
            assert after["std_error"] > before["std_error"]

    def test_a_balanced_split_plot_is_left_as_it_is(self) -> None:
        """The textbook corrosion split plot: no adjustment, and the classical F tests on 3 and 9 df."""
        df = _corrosion().drop(columns="Position")
        df = df[[c for c in df.columns if c != "Resistance"] + ["Resistance"]]
        model = "Resistance ~ C(Temperature, Sum) * C(Coating, Sum)"
        plain = {row["source"]: row for row in self._analyse(df, model, "Heat")["tests"]}
        adjusted = self._analyse(df, model, "Heat", df_method="kenward_roger")
        for row in adjusted["tests"]:
            assert row["F"] == pytest.approx(plain[row["source"]]["F"], rel=1e-8)
            assert row["df_denominator"] == pytest.approx(plain[row["source"]]["df_denominator"], rel=1e-8)

    def test_one_coefficient_is_scaled_by_one_on_satterthwaites_df(self) -> None:
        """For a single row lambda = 1 and m is Satterthwaite's df: the F is the square of t on the adjusted error."""
        df = pd.read_csv(_LMER_FIXTURE / "unbalanced.csv")
        y, X = dmatrices("y ~ A * B", df, return_type="dataframe")
        fit = fit_reml(y.to_numpy().ravel(), X.to_numpy(), df["plot"].to_numpy())
        for j in range(X.shape[1]):
            unit = np.eye(X.shape[1])[j : j + 1]
            f_value, dof = fit.kenward_roger_test(unit)
            assert f_value == pytest.approx(fit.beta[j] ** 2 / fit.cov_beta_kr[j, j], rel=1e-10)
            assert dof == pytest.approx(fit.satterthwaite_df(unit[0]), rel=1e-10)

    @staticmethod
    def _days(days: str, seed: int) -> pd.DataFrame:
        """Days (blocks), three preparations (whole plots) a day and four temperatures (sub-plots), #1677."""
        rng = np.random.default_rng(seed)
        rows = []
        for day in days:
            for prep, shift in zip("ABC", (0.0, 3.0, -2.0), strict=True):
                batch = rng.normal(0, 2)
                for temp in (200, 225, 250, 275):
                    y = 30 + shift + 0.04 * temp + batch + rng.normal(0, 1)
                    rows.append({"Day": day, "Prep": prep, "Temp": str(temp), "Batch": day + prep, "y": round(y, 1)})
        return pd.DataFrame(rows)

    @pytest.mark.parametrize(("days", "error_df"), [("123", 4), ("12", 2)])
    def test_whole_plot_error_on_4_and_2_df(self, days: str, error_df: int) -> None:
        """F(q, 4) has no finite variance and F(q, 2) no finite mean: the limits, whatever the rounding (#1677).

        Seeds 26 to 28 and 37 once divided by zero on 4 df, and others returned 2.13 for 2 df. The design is
        balanced, so the tests are the classical ones, and Kenward and Roger's equal them.
        """
        model = "y ~ C(Day) + C(Prep) * C(Temp)"
        for seed in (*range(24, 40), 4):
            df = self._days(days, seed)
            plain = {row["source"]: row for row in self._analyse(df, model, "Batch")["tests"]}
            adjusted = self._analyse(df, model, "Batch", df_method="kenward_roger")["tests"]
            for row in adjusted:
                expected = plain[row["source"]]
                assert row["df_denominator"] == pytest.approx(expected["df_denominator"], abs=1e-6)
                assert row["F"] == pytest.approx(expected["F"], rel=1e-6)
            whole_plot = [row["df_denominator"] for row in adjusted if row["source"] in {"C(Day)", "C(Prep)"}]
            assert whole_plot == pytest.approx([error_df] * 2, abs=1e-6)

    def test_an_unknown_method_is_refused(self) -> None:
        with pytest.raises(ValueError, match="df_method must be one of"):
            self._analyse(_vitamin(), "y ~ x1", "block", df_method="containment")

    def test_an_unknown_information_is_refused(self) -> None:
        with pytest.raises(ValueError, match="information must be one of"):
            self._analyse(_vitamin(), "y ~ x1", "block", information="empirical")


# Goos and Jones (2011), Table 11.5: a 48-run two-way split-plot design for a battery cell, 16 rows (lots of the
# assembly stage, x1 to x4) by 6 columns (curing cycles, x5 and x6); the response is the coded open circuit voltage.
_BATTERY = (
    "1 1 - - + + - - 55;1 2 - - + + + + 26;1 3 - - + + - + 26;"
    "2 4 + - - - + - 28;2 5 + - - - + + 9;2 6 + - - - - + 12;"
    "3 1 - - - - - - 49;3 2 - - - - + + 17;3 3 - - - - - + 8;"
    "4 4 + + - + + - 28;4 5 + + - + + + 14;4 6 + + - + - + 15;"
    "5 1 - + - + - - 53;5 2 - + - + + + 27;5 3 - + - + - + 24;"
    "6 4 + - + + + - 43;6 5 + - + + + + 29;6 6 + - + + - + 26;"
    "7 1 + - - + - - 51;7 2 + - - + + + 14;7 3 + - - + - + 18;"
    "8 4 + + + - + - 40;8 5 + + + - + + 11;8 6 + + + - - + 12;"
    "9 1 + + + + - - 38;9 2 + + + + + + 16;9 3 + + + + - + 24;"
    "10 4 - + - - + - 41;10 5 - + - - + + 19;10 6 - + - - - + 5;"
    "11 1 + - + - - - 44;11 2 + - + - + + 12;11 3 + - + - - + 15;"
    "12 4 - + + + + - 52;12 5 - + + + + + 27;12 6 - + + + - + 5;"
    "13 1 - + + - - - 60;13 2 - + + - + + 19;13 3 - + + - - + 11;"
    "14 4 - - + - + - 44;14 5 - - + - + + 10;14 6 - - + - - + 7;"
    "15 1 + + - - - - 39;15 2 + + - - + + 4;15 3 + + - - - + 5;"
    "16 4 - - - + + - 49;16 5 - - - + + + 24;16 6 - - - + - + 17"
)


def _battery() -> pd.DataFrame:
    rows = [run.split() for run in _BATTERY.split(";")]
    sign = {"-": -1.0, "+": 1.0}
    return pd.DataFrame(
        [[r[0], r[1], *(sign[v] for v in r[2:8]), float(r[8])] for r in rows],
        columns=["Row", "Column", "x1", "x2", "x3", "x4", "x5", "x6", "ocv"],
    )


class TestTwoWaySplitPlot:
    """Crossed row and column random effects: Goos and Jones (2011), Tables 11.6 and 11.7, as JMP computes them."""

    MODEL = "x1 + x4 + x5 + x6 + x1:x5 + x1:x6 + x4:x6"

    def _analyse(self, df: pd.DataFrame, **kwargs) -> dict:
        kwargs = {"model": self.MODEL, "whole_plot": ["Row", "Column"]} | kwargs
        return analyze_experiment(df, response_column="ocv", analysis_type="split_plot", **kwargs)["split_plot"]

    def test_the_published_kenward_roger_fit(self) -> None:
        found = self._analyse(_battery(), df_method="kenward_roger", information="observed")
        variances = found["variance_components"]
        assert (variances["Row"], variances["Column"], variances["residual"]) == pytest.approx(
            (12.88, 12.62, 16.72), abs=0.005
        )
        rows = {row["term"]: row for row in found["coefficients"]}
        table_11_6 = {
            "Intercept": (30.25, 1.89, 4.21, 0.0001), "x1": (-3.44, 1.09, 12.69, 0.0080),
            "x5": (-0.19, 1.60, 2.69, 0.9148), "x6": (-14.38, 1.66, 2.57, 0.0057),
            "x1:x5": (-2.27, 0.62, 26.69, 0.0011), "x4:x6": (1.69, 0.63, 24.82, 0.0124),
        }  # fmt: skip
        for term, (estimate, std_error, dof, p_value) in table_11_6.items():
            row = rows[term]
            assert row["coefficient"] == pytest.approx(estimate, abs=0.0051), term  # -14.375 is printed -14.38
            assert row["std_error"] == pytest.approx(std_error, abs=0.005), term
            assert row["df"] == pytest.approx(dof, abs=0.005), term
            assert row["p_value"] == pytest.approx(p_value, abs=0.00005), term
        assert [rows[t]["stratum"] for t in ("x1", "x6", "x1:x6")] == ["Row", "Column", "residual"]
        assert found["error_df"] == {"Row": 13, "Column": 3, "residual": 25}

    def test_the_best_linear_unbiased_predictions(self) -> None:
        """Table 11.7: row 6 is the highest, 5.65, and column 6 one of the lowest, -2.79."""
        blups = self._analyse(_battery(), df_method="kenward_roger", information="observed")["blups"]
        assert blups["Row"]["6"] == pytest.approx(5.65, abs=0.005)
        assert blups["Row"]["15"] == pytest.approx(-3.49, abs=0.005)
        assert [round(blups["Column"][c], 2) for c in "123456"] == [2.90, 0.64, -0.11, -2.90, 2.25, -2.79]

    def test_the_satterthwaite_standard_errors_are_unadjusted(self) -> None:
        """Without Kenward and Roger's adjustment x5's standard error is the GLS one, 1.588, not 1.597."""
        rows = {r["term"]: r for r in self._analyse(_battery(), information="observed")["coefficients"]}
        assert rows["x5"]["std_error"] == pytest.approx(1.5878, abs=5e-5)

    def test_one_grouping_in_a_list_is_the_split_plot_analysis(self) -> None:
        df = _battery()
        listed = self._analyse(df, whole_plot=["Row"])
        named = self._analyse(df, whole_plot="Row")
        assert listed["variance_components"] == pytest.approx(named["variance_components"])
        assert set(named["blups"]["Row"]) == {str(r) for r in range(1, 17)}

    def test_four_columns_leave_the_column_variance_without_df(self) -> None:
        """Pino's plan (Table 11.1): four curing cycles for x5, x6 and x5 x6 leave nothing for the column error."""
        cycles = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        runs = [
            [str(r), str(c), x1, x5, x6, float(r + c)]
            for r, x1 in enumerate([-1, 1] * 4)
            for c, (x5, x6) in enumerate(cycles)
        ]
        df = pd.DataFrame(runs, columns=["Row", "Column", "x1", "x5", "x6", "ocv"])
        with pytest.raises(ValueError, match="No degrees of freedom are left"):
            self._analyse(df, model="x1 + x5 + x6 + x5:x6")

    def test_an_unknown_grouping_column_is_refused(self) -> None:
        with pytest.raises(ValueError, match="'Cycle' missing"):
            self._analyse(_battery(), whole_plot=["Row", "Cycle"])
