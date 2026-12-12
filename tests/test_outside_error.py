"""Standard errors and t tests from an error estimated outside the model's residual (#789 B11).

``analyze_experiment(..., error=(variance, df))`` takes an error variance from other runs or another fit,
and ``error="pure_error"`` the mean square of the replicated runs. Each printed value is from an entry of
the reference catalogue, read here from its data.
"""

from __future__ import annotations

import json
import math
from importlib import resources

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import analyze_experiment, feasible_region, steepest_ascent_cone
from process_improve.experiments.visualization import visualize_doe

pytestmark = pytest.mark.dataset

TOMATO_MODEL = "(x1 + x2) ** 2 + I(x1 ** 2) + I(x2 ** 2)"


def _runs(name: str) -> pd.DataFrame:
    """Return an entry's runs from Box and Draper's part of the reference catalogue."""
    catalogue = resources.files("process_improve.datasets.experiments") / "reference_catalogue" / "box-draper-2007.json"
    entry = next(e for e in json.loads(catalogue.read_text(encoding="utf-8"))["experiments"] if e["name"] == name)
    return pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"])


def _rows(result: dict, key: str = "coefficients") -> dict[str, dict]:
    return {row["term"]: row for row in result[key]}


@pytest.fixture(scope="module")
def tomato() -> tuple[pd.DataFrame, float]:
    """Exercise 11.8: 33 runs in two replicates, as 66 yields, and the replicates' pure-error mean square on 33 df."""
    wide = _runs("box-draper-11-ex-11-8-tomato-north-gower")
    runs = pd.concat([wide[["x1", "x2"]].assign(y=wide[rep]) for rep in ("rep1", "rep2")], ignore_index=True)
    return runs, float(((wide["rep1"] - wide["rep2"]) ** 2 / 2).sum() / 33)


class TestAnErrorFromOtherRuns:
    def test_exercise_11_8_the_standard_errors_from_the_replicates(self, tomato: tuple[pd.DataFrame, float]) -> None:
        """The answer prints 0.18, 0.25 and 0.25 from the pure-error mean square 1.46 on 33 df (p. 691)."""
        runs, pure = tomato
        assert round(pure, 2) == 1.46
        result = analyze_experiment(
            runs, response_column="y", model=TOMATO_MODEL, analysis_type="coefficients", error=(pure, 33)
        )
        rows = _rows(result)
        assert [round(rows[term]["std_error"], 2) for term in ("x1", "x2", "I(x1 ** 2)", "x1:x2")] == [
            0.18,
            0.18,
            0.25,
            0.25,
        ]
        plain = _rows(analyze_experiment(runs, response_column="y", model=TOMATO_MODEL, analysis_type="coefficients"))
        for term, row in rows.items():
            assert row["coefficient"] == pytest.approx(plain[term]["coefficient"])
            assert row["std_error"] == pytest.approx(plain[term]["std_error"] * math.sqrt(pure / 1.5862308), rel=1e-6)
            assert row["p_value"] == pytest.approx(2 * stats.t.sf(abs(row["t_value"]), 33))
            half = stats.t.ppf(0.975, 33) * row["std_error"]
            assert (row["ci_low"], row["ci_high"]) == pytest.approx(
                (row["coefficient"] - half, row["coefficient"] + half)
            )
        assert result["model_summary"]["error_variance"] == pytest.approx(pure)
        assert result["model_summary"]["error_df"] == 33

    def test_the_anova_and_the_residual_keep_the_fit_s_own_error(self, tomato: tuple[pd.DataFrame, float]) -> None:
        runs, pure = tomato
        given = analyze_experiment(
            runs, response_column="y", model=TOMATO_MODEL, analysis_type="anova", error=(pure, 33)
        )
        plain = analyze_experiment(runs, response_column="y", model=TOMATO_MODEL, analysis_type="anova")
        assert given["anova_table"] == plain["anova_table"]
        assert given["model_summary"]["mse_residual"] == pytest.approx(1.5862, abs=1e-4)
        # Read against the error given, as the standard errors are.
        assert given["model_summary"]["adequate_precision"] == pytest.approx(
            plain["model_summary"]["adequate_precision"] * math.sqrt(1.5862308 / pure), rel=1e-6
        )

    def test_the_pure_error_of_the_model_s_replicates(self, tomato: tuple[pd.DataFrame, float]) -> None:
        """Grouped on the model's factors x1 and x2, as the lack-of-fit test groups them: 72.66 on 53 df."""
        runs, _ = tomato
        result = analyze_experiment(
            runs,
            response_column="y",
            model=TOMATO_MODEL,
            analysis_type=["coefficients", "lack_of_fit"],
            error="pure_error",
        )
        summary = result["model_summary"]
        assert summary["error_df"] == result["lack_of_fit"]["df_pure_error"] == 53
        assert summary["error_variance"] == pytest.approx(result["lack_of_fit"]["ms_pure_error"])
        assert round(summary["error_variance"], 5) == 1.37094

    def test_exercise_5_22_a_saturated_fraction_tested_on_the_centre_runs(self) -> None:
        """s_e² = 95.30 on 4 df: each effect's standard error sqrt(95.30/4) = 4.88, judged on t(4) = 2.78 (p. 176)."""
        runs = _runs("box-draper-5-exercise-5-22")
        terms = (
            "x1 + x2 + x3 + x4 + x5 + x6 + x1:x2 + x1:x3 + x1:x4 + x1:x5 + x1:x6 + x2:x4 + x2:x6 + x1:x2:x4 + x1:x3:x4"
        )
        result = analyze_experiment(runs, response_column="y", model=terms, analysis_type="effects", error=(95.30, 4))
        assert list(result["effect_std_errors"].values()) == pytest.approx([math.sqrt(95.30 / 4)] * 15)
        assert round(result["effect_std_errors"]["x1"], 2) == 4.88
        limits = result["effect_limits"]
        assert limits["df"] == 4
        assert round(limits["individual_critical"], 2) == 2.78

    def test_exercise_16_5_a_prediction_of_a_saturated_mixture_fit(self) -> None:
        """s² = 1 on 20 df: the standard error of ŷ at the centroid is sqrt(51/81) = 0.7935 (p. 731)."""
        runs = _runs("box-draper-16-exercise-16-5")
        centroid = pd.DataFrame({"x1": [1 / 3], "x2": [1 / 3], "x3": [1 / 3]})
        result = analyze_experiment(
            runs,
            response_column="y",
            model="scheffe_quadratic",
            analysis_type="prediction",
            new_points=centroid,
            error=(1.0, 20),
        )
        (point,) = result["predictions"]
        half = (point["ci_high"] - point["ci_low"]) / 2
        assert round(half / stats.t.ppf(0.975, 20), 4) == 0.7935
        assert (point["pi_high"] - point["pi_low"]) / 2 == pytest.approx(
            stats.t.ppf(0.975, 20) * math.sqrt(1 + 51 / 81)
        )

    def test_the_joint_region_is_bounded_by_the_error_given(self, tomato: tuple[pd.DataFrame, float]) -> None:
        """S_R + p s² F(p, df), as the residual's own region is with s² = S_R / (n - p)."""
        runs, pure = tomato
        result = analyze_experiment(
            runs, response_column="y", model=TOMATO_MODEL, analysis_type="coefficients", error=(pure, 33)
        )
        region = result["joint_confidence_region"]
        bound = region["residual_sum_of_squares"] + 6 * pure * stats.f.ppf(0.95, 6, 33)
        assert region["sum_of_squares"] == pytest.approx(bound)


class TestWhatReadsIt:
    def test_the_cone_of_steepest_ascent_reads_the_error_given(self, tomato: tuple[pd.DataFrame, float]) -> None:
        runs, pure = tomato
        given = analyze_experiment(
            runs, response_column="y", model="x1 + x2", analysis_type="coefficients", error=(pure, 33)
        )
        written = {**given, "model_summary": {"mse_residual": pure, "df_residual": 33}}
        directions = [{"x1": 1.0, "x2": 0.5}]
        cone, expected = (steepest_ascent_cone(m, directions=directions) for m in (given, written))
        assert cone["df_residual"] == 33
        assert cone["f_critical"] == pytest.approx(expected["f_critical"])
        assert cone["directions"]["p_value"].iloc[0] == pytest.approx(expected["directions"]["p_value"].iloc[0])

    def test_the_probability_of_a_new_run_reads_the_error_given(self, tomato: tuple[pd.DataFrame, float]) -> None:
        runs, pure = tomato
        given = analyze_experiment(
            runs, response_column="y", model=TOMATO_MODEL, analysis_type="coefficients", error=(pure, 33)
        )
        summary = {k: v for k, v in given["model_summary"].items() if not k.startswith("error_")}
        written = {**given, "model_summary": {**summary, "mse_residual": pure, "df_residual": 33}}
        points = pd.DataFrame({"x1": np.linspace(-1, 1, 5), "x2": 0.0})
        region, expected = (feasible_region([m], {"y": (9, 13)}, points) for m in (given, written))
        np.testing.assert_allclose(region["probability"], expected["probability"])

    def test_the_pareto_chart_s_limits_read_the_error_s_degrees_of_freedom(self) -> None:
        """Exercise 5.22's saturated fraction has no residual: its limits are t on the 4 df of the centre runs."""
        runs = _runs("box-draper-5-exercise-5-22")
        result = analyze_experiment(
            runs, response_column="y", model="x1 + x2 + x3 + x4 + x5", analysis_type="effects", error=(95.30, 4)
        )
        limits = visualize_doe(plot_type="pareto", analysis_results=result)["data"]["metadata"]["limits"]
        assert limits["df_residual"] == 4
        assert limits["individual"] == pytest.approx(result["effect_limits"]["individual_critical"])
        assert limits["individual"] == pytest.approx(stats.t.ppf(0.975, 4))

    def test_the_cone_refuses_an_error_variance_without_its_degrees_of_freedom(
        self, tomato: tuple[pd.DataFrame, float]
    ) -> None:
        runs, pure = tomato
        given = analyze_experiment(
            runs, response_column="y", model="x1 + x2", analysis_type="coefficients", error=(pure, 33)
        )
        summary = {k: v for k, v in given["model_summary"].items() if k not in ("error_df", "df_residual")}
        with pytest.raises(ValueError, match="error_df above 0"):
            steepest_ascent_cone({**given, "model_summary": summary}, directions=[{"x1": 1.0, "x2": 0.5}])


class TestRefused:
    @pytest.mark.parametrize(
        "error",
        ["residual", (0.0, 4), (-1.0, 4), (math.inf, 4), (1.0, 0), (1.0, 2.5), (1.0,), (1.0, 4, 5), 1.0, (True, 4)],
    )
    def test_an_error_that_is_not_a_variance_and_its_degrees_of_freedom(self, error: object) -> None:
        runs = _runs("box-draper-16-exercise-16-5")
        with pytest.raises(ValueError, match="error must be 'pure_error' or"):
            analyze_experiment(
                runs, response_column="y", model="scheffe_linear", analysis_type="coefficients", error=error
            )

    def test_both_a_known_sigma_and_an_error(self) -> None:
        runs = _runs("box-draper-16-exercise-16-5")
        with pytest.raises(ValueError, match="not both"):
            analyze_experiment(runs, response_column="y", analysis_type="coefficients", sigma=1.0, error=(1.0, 20))

    def test_pure_error_without_replicated_runs(self) -> None:
        runs = _runs("box-draper-16-exercise-16-5")
        with pytest.raises(ValueError, match="needs replicated runs"):
            analyze_experiment(
                runs, response_column="y", model="scheffe_linear", analysis_type="coefficients", error="pure_error"
            )

    def test_pure_error_of_replicates_that_agree_exactly(self) -> None:
        runs = pd.DataFrame({"x": [-1.0, -1.0, 1.0, 1.0], "y": [3.0, 3.0, 5.0, 5.0]})
        with pytest.raises(ValueError, match="pure error is 0"):
            analyze_experiment(runs, response_column="y", model="x", analysis_type="coefficients", error="pure_error")

    def test_pure_error_with_weights(self) -> None:
        runs = pd.DataFrame({"x": [-1.0, -1.0, 1.0, 1.0], "y": [3.0, 3.5, 5.0, 5.4], "n": [1.0, 2.0, 1.0, 2.0]})
        with pytest.raises(ValueError, match="with weights"):
            analyze_experiment(
                runs, response_column="y", model="x", analysis_type="coefficients", weights="n", error="pure_error"
            )


class TestGiven:
    def test_a_list_and_another_fit_s_float_degrees_of_freedom_are_read(self) -> None:
        runs = pd.DataFrame({"x": [-1.0, -1.0, 1.0, 1.0], "y": [3.0, 3.5, 5.0, 5.4]})
        result = analyze_experiment(
            runs, response_column="y", model="x", analysis_type="coefficients", error=[np.float64(0.25), 4.0]
        )
        assert result["model_summary"]["error_df"] == 4
        assert _rows(result)["x"]["std_error"] == pytest.approx(0.25)
