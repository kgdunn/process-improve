"""Tests for the analyze_experiment() API (Tool 3)."""

from __future__ import annotations

import ast
import itertools
import json
import re
import warnings
from importlib import resources
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan

from process_improve.experiments import Factor, TrueProcess, generate_design
from process_improve.experiments._analyses._shared import with_block_contrasts, with_error
from process_improve.experiments._analyses.box_cox import _recommendation, box_cox_transform
from process_improve.experiments._analyses.curvature import _run_curvature_test
from process_improve.experiments._analyses.diagnostics import _in_run_order, _run_residual_diagnostics
from process_improve.experiments._analyses.lack_of_fit import _run_lack_of_fit
from process_improve.experiments._analyses.mixture import spans_constant
from process_improve.experiments._analyses.ols_extractors import _type_ii_by_rank, marginal_tests
from process_improve.experiments._analyses.prediction import _in_response_units, _run_confirmation_test
from process_improve.experiments._analyses.transforms import to_model_scale, to_original_scale, transform_label
from process_improve.experiments.analysis import (
    analyze_experiment,
    build_formula,
)
from process_improve.experiments.reference_catalogue import reference_experiments
from tests._invariance import assert_unchanged, shuffle_rows
from tests._rates import assert_rate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _two_factor_data() -> pd.DataFrame:
    """Unreplicated 2^2 factorial with response."""
    return pd.DataFrame(
        {
            "A": [-1, 1, -1, 1],
            "B": [-1, -1, 1, 1],
            "y": [28, 36, 18, 31],
        }
    )


def _two_factor_replicated() -> pd.DataFrame:
    """2^2 factorial with 2 replicates."""
    return pd.DataFrame(
        {
            "A": [-1, 1, -1, 1, -1, 1, -1, 1],
            "B": [-1, -1, 1, 1, -1, -1, 1, 1],
            "y": [28, 36, 18, 31, 27, 34, 19, 30],
        }
    )


def _two_factor_with_center() -> pd.DataFrame:
    """2^2 factorial with center points."""
    return pd.DataFrame(
        {
            "A": [-1, 1, -1, 1, 0, 0, 0],
            "B": [-1, -1, 1, 1, 0, 0, 0],
            "y": [28, 36, 18, 31, 25, 26, 24],
        }
    )


def _three_factor_data() -> pd.DataFrame:
    """2^3 factorial with response."""
    return pd.DataFrame(
        {
            "A": [-1, 1, -1, 1, -1, 1, -1, 1],
            "B": [-1, -1, 1, 1, -1, -1, 1, 1],
            "C": [-1, -1, -1, -1, 1, 1, 1, 1],
            "y": [550, 669, 604, 650, 633, 642, 601, 635],
        }
    )


# ---------------------------------------------------------------------------
# Formula builder
# ---------------------------------------------------------------------------


class TestBuildFormula:
    def test_main_effects(self) -> None:
        """Verify main_effects model produces additive-only formula."""
        f = build_formula("y", ["A", "B"], "main_effects")
        assert f == "y ~ A + B"

    def test_interactions_default(self) -> None:
        """Verify default model includes interaction terms."""
        f = build_formula("y", ["A", "B"])
        assert "**" in f or ":" in f  # patsy interaction syntax

    def test_quadratic(self) -> None:
        """Verify quadratic model includes squared terms."""
        f = build_formula("y", ["A", "B"], "quadratic")
        assert "I(A ** 2)" in f
        assert "I(B ** 2)" in f

    def test_explicit_formula_passthrough(self) -> None:
        """Verify explicit formula string passes through unchanged."""
        f = build_formula("y", ["A", "B"], "y ~ A + B + A:B")
        assert f == "y ~ A + B + A:B"

    def test_none_defaults_to_interactions(self) -> None:
        """Verify None model defaults to interactions."""
        f = build_formula("y", ["A", "B"], None)
        assert f == build_formula("y", ["A", "B"], "interactions")


# ---------------------------------------------------------------------------
# Model summary (always returned)
# ---------------------------------------------------------------------------


class TestModelSummary:
    def test_basic_summary_keys(self) -> None:
        """Verify model summary contains expected keys."""
        df = _two_factor_data()
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="coefficients")
        summary = result["model_summary"]
        assert "r_squared" in summary
        assert "r_squared_adj" in summary
        assert "r_squared_pred" in summary
        assert "adequate_precision" in summary
        assert "formula" in summary
        assert summary["n_obs"] == 4

    def test_r_squared_range(self) -> None:
        """Verify R-squared is between 0 and 1."""
        df = _two_factor_replicated()
        result = analyze_experiment(df, response_column="y", analysis_type="anova")
        r2 = result["model_summary"]["r_squared"]
        assert 0 <= r2 <= 1

    def test_a_constant_response_has_no_predictive_or_noise_scale(self) -> None:
        """With no variation to explain, predicted R-squared is 0 and the signal-to-noise ratio is unbounded."""
        df = _two_factor_data().assign(y=5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # statsmodels' own R-squared is 0/0 here
            result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="coefficients")
        assert result["model_summary"]["r_squared_pred"] == 0.0
        assert result["model_summary"]["adequate_precision"] == float("inf")


class TestRankDeficiency:
    """A rank-deficient model is still fitted by the pseudo-inverse, so the caller has
    to be told that some of the reported coefficients are not determined by the data.
    """

    @staticmethod
    def _foldover_design() -> pd.DataFrame:
        """Five-run foldover in two factors: [H; -H; 0]. Its full second-order model
        has 6 terms but rank 5, because mirror-image pairs repeat the even columns.
        """
        levels = [(1, 1), (1, -1), (-1, -1), (-1, 1), (0, 0)]
        df = pd.DataFrame(levels, columns=["A", "B"])
        df["y"] = [10.0, 12.0, 11.0, 9.0, 13.0]
        return df

    def test_full_rank_model_is_silent(self) -> None:
        df = self._foldover_design()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = analyze_experiment(df, response_column="y", model="A + B", analysis_type="coefficients")
        summary = result["model_summary"]
        assert summary["rank_deficient"] is False
        assert summary["model_rank"] == summary["n_terms"] == 3

    @staticmethod
    def _plackett_burman_runs() -> pd.DataFrame:
        """Twelve runs for eight factors, with a response driven by X1, X3 and their interaction."""
        factors = [Factor(name=f"X{i}", low=-1, high=1) for i in range(1, 9)]
        design = generate_design(factors, design_type="plackett_burman", n_center_points=0).design
        truth = TrueProcess({"Intercept": 100, "X1": 10, "X3": 7, "X7": -6, "X1:X3": 8}, sigma=1.0)
        return design.drop(columns="RunOrder").assign(y=truth.simulate(design, random_state=2))

    def test_the_default_model_falls_back_to_main_effects_when_the_design_cannot_estimate_it(self) -> None:
        """The 37-term interactions model on 12 runs reported 37 coefficients, 25 of them arbitrary."""
        with pytest.warns(UserWarning, match="main-effects model was fitted instead"):
            result = analyze_experiment(self._plackett_burman_runs(), response_column="y", analysis_type="coefficients")
        summary = result["model_summary"]
        assert summary["model"] == "main_effects"
        assert summary["rank_deficient"] is False
        assert (
            "37 terms, of which this design can estimate 12, and its interactions are not aliased in whole chains"
            in summary["model_note"]
        )
        assert len(result["coefficients"]) == 9

    def test_model_selection_still_searches_the_interactions_after_the_fallback(self) -> None:
        """The stepwise search with heredity is what recovers X7 from behind the X1:X3 interaction."""
        with pytest.warns(UserWarning, match="main-effects model was fitted instead"):
            chosen = analyze_experiment(
                self._plackett_burman_runs(), response_column="y", analysis_type="model_selection"
            )["model_selection"]
        assert chosen["candidate_model"] == "interactions"
        assert "X1:X3" in chosen["selected_terms"]

    def test_a_named_interactions_model_is_fitted_as_named(self) -> None:
        with pytest.warns(RuntimeWarning, match="not estimable"):
            result = analyze_experiment(
                self._plackett_burman_runs(), response_column="y", model="interactions", analysis_type="coefficients"
            )
        assert result["model_summary"]["rank_deficient"] is True
        assert "model_note" not in result["model_summary"]

    def test_a_regular_fraction_keeps_the_default_to_test_its_alias_chains(self) -> None:
        """2^(4-1) with D = ABC: the interactions are aliased in pairs, and each pair is tested once."""
        x = np.array(list(itertools.product([-1, 1], repeat=3)))
        df = pd.DataFrame(np.c_[x, x.prod(axis=1)], columns=list("ABCD"))
        df["y"] = 10 + 3 * df["A"] + 2 * df["A"] * df["B"] + np.random.default_rng(3).standard_normal(8)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")  # the pseudo-inverse fit warns of its rank, as it should
            summary = analyze_experiment(df, response_column="y", analysis_type="effects")["model_summary"]
        assert summary["model"] == "interactions"
        assert "model_note" not in summary
        assert not any("main-effects model was fitted instead" in str(w.message) for w in caught)

    @staticmethod
    def _missing_cell_runs() -> pd.DataFrame:
        """Twenty runs where catalyst B never meets solvent Y, with a response that has a T:P interaction."""
        factors = [
            Factor(name="T", low=150, high=200),
            Factor(name="P", low=1, high=5),
            Factor(name="catalyst", type="categorical", levels=["A", "B", "C"]),
            Factor(name="solvent", type="categorical", levels=["X", "Y"]),
        ]
        rules = ["not (catalyst == 'B' and solvent == 'Y')"]
        design = generate_design(factors, budget=20, constraints=rules, random_state=1).design.drop(columns="RunOrder")
        rng = np.random.default_rng(0)
        y = 10 + 2 * design["T"] - design["P"] + 1.5 * design["T"] * design["P"] + 3 * (design["catalyst"] == "B")
        return design.assign(y=y + rng.normal(0, 0.3, len(design)))

    def test_a_missing_cell_leaves_out_only_the_interaction_it_costs(self) -> None:
        """No design over these five cells estimates catalyst:solvent in full; T:P and the rest are fitted."""
        with pytest.warns(UserWarning, match="fitted without catalyst:solvent"):
            result = analyze_experiment(self._missing_cell_runs(), response_column="y", analysis_type="coefficients")
        summary = result["model_summary"]
        assert summary["formula"].endswith("** 2 - catalyst:solvent")
        assert summary["rank_deficient"] is False
        assert "no run has catalyst = 'B' with solvent = 'Y'" in summary["model_note"]
        coefficients = {row["term"]: row["coefficient"] for row in result["coefficients"]}
        assert "catalyst:solvent" not in " ".join(coefficients)
        assert coefficients["T:P"] == pytest.approx(1.5, abs=0.3)

    def test_a_factor_held_on_one_level_loses_its_interaction_with_that_factor(self) -> None:
        """With feed Q, A is always run low: A:feed cannot be estimated, and A:B still is."""
        runs = [(a, b, "P") for a, b in itertools.product([-1, 1], repeat=2)] * 2
        runs += [(-1, b, "Q") for b in (-1, 1, -1, 1)]
        df = pd.DataFrame(runs, columns=["A", "B", "feed"])
        df["y"] = 5 + df["A"] + 2 * df["B"] + df["A"] * df["B"] + np.random.default_rng(4).normal(0, 0.1, len(df))
        with pytest.warns(UserWarning, match="fitted without A:feed"):
            summary = analyze_experiment(df, response_column="y", analysis_type="coefficients")["model_summary"]
        assert summary["formula"].endswith("- A:feed")
        assert summary["rank_deficient"] is False

    def test_a_design_that_estimates_the_interactions_keeps_the_default(self) -> None:
        df = pd.DataFrame(list(itertools.product([-1, 1], repeat=3)), columns=["A", "B", "C"])
        df["y"] = [1.0, 2.0, 3.0, 5.0, 4.0, 6.0, 7.0, 9.5]
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            summary = analyze_experiment(df, response_column="y", analysis_type="coefficients")["model_summary"]
        assert summary["model"] == "interactions"
        assert "model_note" not in summary

    def test_a_factor_nested_through_another_s_indicators_is_ranked_as_given(self) -> None:
        """Operators 1 to 4 within each of two layouts: L + I1:o + I2:o has rank 4, though coded it would have 3.

        Coding the 0/1 indicators to -1/+1 makes I2 the negative of I1, so the coded columns lose one: the model is
        not hierarchical, and coding changes it rather than re-expressing it.
        """
        layout = np.repeat([0, 1], 12)
        operator = np.tile(np.repeat([0, 1, 2, 3], 3), 2)
        df = pd.DataFrame(
            {
                "L": np.where(layout == 0, -1.0, 1.0),
                "I1": (layout == 0).astype(float),
                "I2": (layout == 1).astype(float),
                "o": (operator == 0).astype(float) - (operator == 3),
                "y": np.random.default_rng(0).normal(size=24),
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = analyze_experiment(df, response_column="y", model="L + I1:o + I2:o", analysis_type="coefficients")
        summary = result["model_summary"]
        assert summary["rank_deficient"] is False
        assert summary["model_rank"] == summary["n_terms"] == 4

    def test_an_interaction_constant_in_the_runs_is_not_estimable_beside_the_intercept(self) -> None:
        """A * B = 1 in every run, so A:B is the intercept's column again: rank 1 of 2 (#997).

        Coded to -1/+1, A:B varies, and the model was said to estimate both of its terms: the
        warning blamed the units, and the intercept and A:B were each reported as half the mean.
        """
        df = pd.DataFrame({"A": [0.5, 1.0, 2.0, 0.25, 4.0], "B": [2.0, 1.0, 0.5, 4.0, 0.25]})
        df["y"] = [10.0, 12.0, 11.0, 15.0, 10.5]
        columns = np.column_stack([np.ones(len(df)), df["A"] * df["B"]])
        with pytest.warns(RuntimeWarning, match="not estimable") as caught:
            result = analyze_experiment(
                df, response_column="y", model="y ~ A:B", analysis_type="coefficients", coding="actual"
            )
        summary = result["model_summary"]
        assert summary["model_rank"] == np.linalg.matrix_rank(columns) == 1
        assert summary["n_terms"] == 2
        assert summary["rank_deficient"] is True
        assert summary["ill_conditioned"] is False
        assert not any("lost rank in floating point" in str(w.message) for w in caught)

    def test_rank_deficient_model_warns_and_reports(self) -> None:
        df = self._foldover_design()
        model = "A + B + I(A**2) + I(B**2) + A:B"
        with pytest.warns(RuntimeWarning, match="not estimable"):
            result = analyze_experiment(df, response_column="y", model=model, analysis_type="coefficients")
        summary = result["model_summary"]
        assert summary["n_terms"] == 6
        assert summary["model_rank"] == 5
        assert summary["rank_deficient"] is True
        # A coefficient is still reported for every requested term.
        assert len(result["coefficients"]) == 6

    @staticmethod
    def _three_factor_ccd(units: tuple[tuple[float, float], ...]) -> pd.DataFrame:
        """Return a rotatable three-factor CCD with each factor at ``centre + half_range * x``."""
        x = np.array(
            [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
            + [[s * 1.68 if i == j else 0 for j in range(3)] for i in range(3) for s in (-1, 1)]
            + [[0, 0, 0]] * 2
        )
        y = 50 + 3 * x[:, 0] - 2 * x[:, 1] + x[:, 2] - 2 * x[:, 0] ** 2 + x[:, 0] * x[:, 1]
        data = {
            name: centre + half * x[:, i] for i, (name, (centre, half)) in enumerate(zip("TPM", units, strict=True))
        }
        return pd.DataFrame({**data, "y": y + np.random.default_rng(1).normal(0, 0.3, len(x))})

    def test_unequal_units_are_not_blamed_on_the_design(self) -> None:
        """In K, Pa and s the matrix lost rank in floating point; the design can estimate all ten terms."""
        df = self._three_factor_ccd(((450.15, 0.5), (2e5, 1e3), (3600.0, 1.0)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            summary = analyze_experiment(df, response_column="y", model="quadratic", analysis_type="anova")[
                "model_summary"
            ]
        messages = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
        assert any("lost rank in floating point" in m for m in messages)
        assert not any("not estimable from this design" in m for m in messages)
        assert summary["model_rank"] == summary["n_terms"] == 10
        assert summary["rank_deficient"] is False
        assert summary["ill_conditioned"] is True

    def test_a_tiny_span_far_from_zero_is_not_blamed_on_the_design(self) -> None:
        """Spans about 1e-5 of their distance from zero: the columns as given lose rank even scaled to unit length.

        The cube of the design is a 2^3 factorial, which estimates all eight terms of T * P * M.
        """
        df = self._three_factor_ccd(((450.15, 0.005), (2e5, 10.0), (3600.0, 0.01)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = analyze_experiment(df, response_column="y", model="T * P * M", analysis_type="coefficients")
        assert not any("not estimable from this design" in str(w.message) for w in caught)
        summary = result["model_summary"]
        assert summary["model_rank"] == summary["n_terms"] == 8
        assert summary["ill_conditioned"] is True

    def test_reasonable_units_are_silent(self) -> None:
        df = self._three_factor_ccd(((723.15, 25.0), (2.0, 1.0), (1.0, 0.25)))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            summary = analyze_experiment(df, response_column="y", model="quadratic", analysis_type="anova")[
                "model_summary"
            ]
        assert summary["ill_conditioned"] is False


# ---------------------------------------------------------------------------
# ANOVA
# ---------------------------------------------------------------------------


class TestAnova:
    def test_anova_returns_table(self) -> None:
        """Verify ANOVA returns a table with source and p-value."""
        df = _two_factor_replicated()
        result = analyze_experiment(df, response_column="y", analysis_type="anova")
        assert "anova_table" in result
        table = result["anova_table"]
        assert len(table) > 0
        assert "source" in table[0]
        assert "p_value" in table[0]

    def test_anova_main_effects_model(self) -> None:
        """Verify ANOVA table includes main effect sources."""
        df = _two_factor_replicated()
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="anova")
        sources = [r["source"] for r in result["anova_table"]]
        assert "A" in sources
        assert "B" in sources

    def test_a_term_tested_two_ways_is_noted(self) -> None:
        """In an unbalanced table the ANOVA row and the t-test of a main effect differ, and a note says why."""
        df = pd.DataFrame(_full_factorial(3), columns=list("ABC"))
        df["y"] = 10 + 3 * df["A"] - 2 * df["B"] + 1.5 * df["A"] * df["B"] + np.random.default_rng(3).normal(0, 1, 8)
        df = pd.concat([df, df.iloc[[0, 3, 5]] + [0, 0, 0, 0.4]], ignore_index=True)
        result = analyze_experiment(
            df, response_column="y", model="interactions", analysis_type=["anova", "coefficients"]
        )
        anova = {row["source"]: row["p_value"] for row in result["anova_table"]}
        t_test = {row["term"]: row["p_value"] for row in result["coefficients"]}
        assert f"{anova['A']:.2g}" == f"{t_test['A']:.2g}"
        assert "A (" not in result["anova_note"]  # printed alike, the two are one test to the reader
        assert f"B ({anova['B']:.2g} and {t_test['B']:.2g})" in result["anova_note"]
        assert "adjusted for the terms that do not contain it" in result["anova_note"]
        assert "A:B (" not in result["anova_note"]  # no term contains A:B, so its two tests are one

    def test_the_note_quotes_the_coefficients_as_shown(self) -> None:
        """With the coefficients in the factors' own units, the note quotes the p-values of that table."""
        df = pd.DataFrame(_full_factorial(2), columns=list("AB")) * 50 + 100
        df["y"] = [28.0, 36, 18, 31]
        df = pd.concat([df, df.assign(y=df["y"] + [1.0, -2, 0.5, 1])], ignore_index=True)
        result = analyze_experiment(
            df, response_column="y", model="interactions", analysis_type=["anova", "coefficients"], coding="actual"
        )
        anova = {row["source"]: row["p_value"] for row in result["anova_table"]}
        t_test = {row["term"]: row["p_value"] for row in result["coefficients"]}
        assert f"A ({anova['A']:.2g} and {t_test['A']:.2g})" in result["anova_note"]

    @pytest.mark.parametrize(
        ("factor_b", "options"),
        [
            (["lo", "lo", "hi", "hi"] * 2, {}),  # balanced: a text factor is coded alike in both tables
            ([-1, -1, 1, 1] * 2, {}),
            ([-1, -1, 1, 1] * 2, {"sigma": 1.0}),  # the coefficients are then z-tests, another test
        ],
    )
    def test_an_orthogonal_design_has_no_such_note(self, factor_b: list[Any], options: dict[str, Any]) -> None:
        """With every run replicated alike the two tests of a term agree, and nothing is noted."""
        df = pd.DataFrame({"A": [-1, 1] * 4, "B": factor_b, "y": [28.0, 36, 18, 31, 27, 34, 19, 30]})
        both = analyze_experiment(
            df, response_column="y", model="interactions", analysis_type=["anova", "coefficients"], **options
        )
        assert "anova_note" not in both


#: Davies (1956), Example 5-5: the strength of synthetic yarn in four 3 x 3 Graeco-Latin squares. Each
#: run is "time day twist-draw strength"; the three times and three days of a square occur in it only.
_YARN = {
    "I": "1 4 AY 4.53;9 4 BX 4.25;12 4 CZ 3.97;1 9 CX 4.05;9 9 AZ 3.05;12 9 BY 3.61;1 12 BZ 4.4;9 12 CY 2.78;"
    "12 12 AX 3.32",
    "II": "2 1 CZ 3.58;6 1 BX 4.48;8 1 AY 4.29;2 3 AX 4.68;6 3 CY 3.85;8 3 BZ 3.23;2 6 BY 4.5;6 6 AZ 4.07;8 6 CX 3.71",
    "III": "3 5 BX 4.76;7 5 AY 3.22;10 5 CZ 4.01;3 8 CY 4.54;7 8 BZ 2.97;10 8 AX 4.1;3 10 AZ 4.3;7 10 CX 3.09;"
    "10 10 BY 3.97",
    "IV": "4 2 AZ 4.1;5 2 BY 4.18;11 2 CX 3.46;4 7 CY 4.35;5 7 AX 4.6;11 7 BZ 3.76;4 11 BX 4.26;5 11 CZ 3.35;"
    "11 11 AY 2.5",
}


def _yarn() -> pd.DataFrame:
    runs = [run.split() for runs in _YARN.values() for run in runs.split(";")]
    squares = [square for square, runs in _YARN.items() for _ in runs.split(";")]
    return pd.DataFrame(
        {
            "Square": squares,
            "Time": [time for time, *_ in runs],
            "Day": [day for _, day, *_ in runs],
            "Twist": [positions[0] for *_, positions, _ in runs],
            "Draw": [positions[1] for *_, positions, _ in runs],
            "Strength": [float(strength) for *_, strength in runs],
        }
    )


class TestNestedFactors:
    """A factor whose levels each sit inside one level of another lies in that other's columns (#789 B7).

    statsmodels' Type II table then counted every column as a degree of freedom: Davies's Example
    5-5 gave 3, 11 and 11 df for the squares, times and days, with sums of squares of 0.11, 0.41 and
    0.41 and a residual on 11 df. Each row is now worked out on the rank its term adds.
    """

    MODEL = "Square + Time + Day + Twist + Draw"

    def _anova(self) -> dict:
        with pytest.warns(RuntimeWarning, match="not estimable"):
            return analyze_experiment(_yarn(), response_column="Strength", model=self.MODEL, analysis_type="anova")

    def test_the_rows_are_the_printed_table(self) -> None:
        """Davies's table: times 6.7939 and days 2.3170 on 8 df, twist 0.5514, draw 0.6682, error 1.3413 on 12."""
        rows = {row["source"]: row for row in self._anova()["anova_table"]}
        printed = {"Time": (8, 6.7940), "Day": (8, 2.3170), "Twist": (2, 0.5514), "Draw": (2, 0.6682)}
        printed["Residual"] = (12, 1.3413)  # the times are 6.7939556 in exact arithmetic: Davies prints 6.7939
        for source, (df, sum_sq) in printed.items():
            assert rows[source]["df"] == df, source
            assert rows[source]["sum_sq"] == pytest.approx(sum_sq, abs=5e-5), source
        assert rows["Time"]["F"] == pytest.approx((6.7939556 / 8) / (1.3412667 / 12), rel=1e-6)

    def test_the_squares_are_refused_with_the_analysis_that_separates_them(self) -> None:
        result = self._anova()
        square = next(row for row in result["anova_table"] if row["source"] == "Square")
        assert (square["df"], square["sum_sq"], square["F"], square["p_value"]) == (0, 0.0, None, None)
        note = result["anova_note"]
        assert "Square cannot be tested: its columns lie in those of Time and Day" in note
        assert 'multistratum_anova(..., strata="Square/Time + Square/Day")' in note
        assert "Time is tested on 8 of its 11 degrees of freedom" in note

    def test_the_rows_add_to_the_total_less_the_squares(self) -> None:
        rows = self._anova()["anova_table"]
        total = float(((_yarn()["Strength"] - _yarn()["Strength"].mean()) ** 2).sum())
        assert sum(row["sum_sq"] for row in rows) == pytest.approx(total - 0.356075, abs=1e-6)

    def test_a_model_of_full_rank_gets_statsmodels_type_ii_table(self) -> None:
        """The rank-aware rows equal anova_lm's for an unbalanced design whose matrix has full rank."""
        rng = np.random.default_rng(5)
        cells = {("a", "x"): 2, ("a", "y"): 1, ("b", "x"): 3, ("b", "y"): 1, ("c", "x"): 2, ("c", "y"): 2}
        df = pd.DataFrame([cell for cell, count in cells.items() for _ in range(count)], columns=["A", "B"])
        df["y"] = rng.normal(10, 1, len(df)) + (df["A"] == "b") * 2.0
        fit = smf.ols("y ~ A * B", data=df).fit()
        found, notes = _type_ii_by_rank(fit, ())
        expected = sm.stats.anova_lm(fit, typ=2)
        assert notes == []
        np.testing.assert_allclose(found["sum_sq"], expected["sum_sq"], rtol=1e-10)
        np.testing.assert_allclose(found["df"], expected["df"])
        np.testing.assert_allclose(found["F"].iloc[:-1], expected["F"].iloc[:-1], rtol=1e-10)

    def test_a_term_partly_in_the_others_is_tested_on_what_it_adds(self) -> None:
        """Batches that each hold one level of A: B's six levels add three degrees of freedom beyond A's two."""
        df = pd.DataFrame({"A": list("aabbccaabbcc"), "B": list("pqrstupqrstu")})
        df["y"] = np.arange(12.0) ** 1.5
        with pytest.warns(RuntimeWarning, match="not estimable"):
            result = analyze_experiment(df, response_column="y", model="A + B", analysis_type="anova")
        rows = {row["source"]: row for row in result["anova_table"]}
        assert rows["A"]["df"] == 0
        assert rows["B"]["df"] == 3
        assert "B is tested on 3 of its 5 degrees of freedom" in result["anova_note"]
        assert 'strata="A/B"' in result["anova_note"]


# ---------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------


class TestEffects:
    def test_effects_values(self) -> None:
        """Verify effects dict contains factor names."""
        df = _two_factor_data()
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="effects")
        effects = result["effects"]
        # For coded ±1 factors, effect = 2 * coefficient
        assert "A" in effects
        assert "B" in effects

    def test_effects_are_twice_coefficients(self) -> None:
        """Verify effects equal 2x the coefficients for coded factors."""
        df = _two_factor_data()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type=["effects", "coefficients"],
        )
        for coef in result["coefficients"]:
            if coef["term"] == "A":
                a_coef = coef["coefficient"]
        assert abs(result["effects"]["A"] - 2 * a_coef) < 1e-10


# ---------------------------------------------------------------------------
# Coefficients
# ---------------------------------------------------------------------------


class TestCoefficients:
    def test_coefficients_structure(self) -> None:
        """Verify coefficient records contain all expected fields."""
        df = _two_factor_data()
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="coefficients")
        coeffs = result["coefficients"]
        assert len(coeffs) > 0
        first = coeffs[0]
        assert "term" in first
        assert "coefficient" in first
        assert "std_error" in first
        assert "t_value" in first
        assert "p_value" in first
        assert "ci_low" in first
        assert "ci_high" in first


# ---------------------------------------------------------------------------
# Significance
# ---------------------------------------------------------------------------


class TestSignificance:
    def test_significance_split(self) -> None:
        """Verify significance analysis splits terms at alpha=0.05."""
        df = _two_factor_replicated()
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="significance")
        assert "significant_terms" in result
        assert "not_significant_terms" in result
        assert result["significance_level"] == 0.05

    def test_custom_alpha(self) -> None:
        """Verify custom alpha is reflected in results."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="significance",
            significance_level=0.10,
        )
        assert result["significance_level"] == 0.10


# ---------------------------------------------------------------------------
# Residual diagnostics
# ---------------------------------------------------------------------------


class TestResidualDiagnostics:
    def test_diagnostics_keys(self) -> None:
        """Verify residual diagnostics contain all expected keys."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="residual_diagnostics",
        )
        diag = result["residual_diagnostics"]
        assert "shapiro_wilk" in diag
        assert "durbin_watson" in diag
        assert "breusch_pagan" in diag
        assert "cooks_distance" in diag
        assert "leverage" in diag
        assert "residuals" in diag
        assert "fitted_values" in diag

    def test_cooks_distance_length(self) -> None:
        """Verify Cook's distance has one value per observation."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="residual_diagnostics",
        )
        n = len(df)
        assert len(result["residual_diagnostics"]["cooks_distance"]) == n

    def test_cooks_distance_of_an_aliased_model_is_that_of_the_terms_it_estimates(self) -> None:
        """2^(4-1), D = ABC, twice: 11 terms of rank 8. Each run is deleted and the fit made again."""
        x = np.vstack([_full_factorial(3)] * 2)
        runs = pd.DataFrame(x, columns=list("ABC")).assign(D=x.prod(axis=1))
        runs["y"] = 10 + 3 * runs["A"] + np.random.default_rng(6).standard_normal(16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = analyze_experiment(
                runs, response_column="y", model="interactions", analysis_type="residual_diagnostics"
            )
        assert (found["model_summary"]["n_terms"], found["model_summary"]["model_rank"]) == (11, 8)
        exog = np.column_stack([np.ones(16), runs[list("ABCD")], *(runs["A"] * runs[other] for other in "BCD")])
        y = runs["y"].to_numpy()
        fitted = exog @ np.linalg.lstsq(exog, y)[0]
        mean_square = np.sum((y - fitted) ** 2) / 8
        for run, distance in enumerate(found["residual_diagnostics"]["cooks_distance"]):
            rest = np.arange(16) != run
            without = exog @ np.linalg.lstsq(exog[rest], y[rest])[0]
            assert distance == pytest.approx(np.sum((fitted - without) ** 2) / (8 * mean_square), rel=1e-8)

    @pytest.mark.parametrize(("centre", "half_range"), [(0.0, 1.0), (1000.0, 3.3), (150.7, 9.3), (71.3, 0.7)])
    def test_a_run_fitted_whatever_its_response_has_no_cooks_distance(self, centre: float, half_range: float) -> None:
        """Four corners alone in a block, with their interaction: each has a leverage of 1, in any units.

        In actual units the leverage came out one rounding error below 1, and Cook's distance as 6 to 10 (2,194 on
        another machine) for a run whose residual is rounding error.
        """
        corners = [(-1, -1, 10.1), (1, -1, 14.0), (-1, 1, 11.9), (1, 1, 16.1)]
        rows = [(1, centre + half_range * a, centre + half_range * b, y) for a, b, y in corners]
        runs = pd.DataFrame(
            [*rows, *((2, centre, centre, y) for y in (13.0, 13.2, 12.9))], columns=["Block", "A", "B", "y"]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = analyze_experiment(
                runs, response_column="y", model="y ~ C(Block) + A*B", analysis_type="residual_diagnostics"
            )["residual_diagnostics"]
        np.testing.assert_allclose(found["leverage"][:4], 1.0, atol=1e-8)
        for key in ("cooks_distance", "studentized_residuals", "externally_studentized_residuals"):
            assert all(value is None or np.isnan(value) for value in found[key][:4]), key
            assert np.isfinite(found[key][4:]).all(), f"the center runs keep their {key}"

    def test_studentized_residuals(self) -> None:
        """Each residual over its standard error, with s from all the runs and from the others."""
        df = _two_factor_replicated()
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="residual_diagnostics")
        diag = result["residual_diagnostics"]
        e, h = np.asarray(diag["residuals"]), np.asarray(diag["leverage"])
        n, p = len(df), 3  # the intercept and two main effects
        mse = float(np.sum(e**2)) / (n - p)
        internal = e / np.sqrt(mse * (1 - h))
        external = internal * np.sqrt((n - p - 1) / (n - p - internal**2))
        assert diag["studentized_residuals"] == pytest.approx(internal.tolist())
        assert diag["externally_studentized_residuals"] == pytest.approx(external.tolist())

    def test_a_run_left_out_keeps_the_labels_of_the_others(self) -> None:
        """With a missing response, each per-run list follows ``run_labels``, so the runs after it do not move."""
        df = _two_factor_replicated()
        df.index = [f"run {i}" for i in range(len(df))]
        df.loc["run 2", "y"] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            diag = analyze_experiment(
                df, response_column="y", model="main_effects", analysis_type="residual_diagnostics"
            )["residual_diagnostics"]
        kept = [label for label in df.index if label != "run 2"]
        assert diag["run_labels"] == kept
        assert len(diag["residuals"]) == len(diag["cooks_distance"]) == len(kept)

    def test_labels_json_cannot_write_are_given_as_text(self) -> None:
        """A ``DatetimeIndex`` gave ``Timestamp`` labels, so the result failed ``json.dumps`` (#1679)."""
        df = _two_factor_replicated()
        df.index = pd.date_range("2026-01-05", periods=len(df), freq="D")
        found = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="residual_diagnostics")
        assert found["residual_diagnostics"]["run_labels"][:2] == ["2026-01-05 00:00:00", "2026-01-06 00:00:00"]
        assert json.loads(json.dumps(found))["residual_diagnostics"]["run_labels"] == [str(at) for at in df.index]
        assert "note" not in found["residual_diagnostics"]

    @pytest.mark.parametrize(("n_runs", "model"), [(8, "main_effects"), (4, "y ~ A * B")])
    def test_a_repeated_row_label_is_noted(self, n_runs: int, model: str) -> None:
        """A repeated index gives labels that name two runs; the note says so, saturated fit (4 runs) or not."""
        df = _two_factor_replicated().head(n_runs)
        df.index = [i % 2 for i in range(n_runs)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            diag = analyze_experiment(df, response_column="y", model=model, analysis_type="residual_diagnostics")[
                "residual_diagnostics"
            ]
        assert diag["run_labels"] == list(df.index)
        assert "repeats a row label" in diag["note"]

    def test_nan_labels_are_text_and_noted_as_repeated(self) -> None:
        df = _two_factor_replicated()
        df.index = [np.nan, np.nan, *np.arange(2.0, 8.0)]
        diag = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="residual_diagnostics")[
            "residual_diagnostics"
        ]
        assert diag["run_labels"][:3] == ["nan", "nan", 2.0]
        assert "repeats a row label" in diag["note"]
        json.dumps(diag, allow_nan=False)

    def test_numpy_numbers_in_an_index_of_objects_are_numbers(self) -> None:
        df = _two_factor_replicated()
        df.index = pd.Index([np.int64(at) for at in range(len(df) - 1)] + ["last"], dtype=object)
        diag = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="residual_diagnostics")[
            "residual_diagnostics"
        ]
        assert diag["run_labels"] == [*range(len(df) - 1), "last"]
        assert all(type(at) is int for at in diag["run_labels"][:-1]), "a number JSON writes, not a numpy scalar"

    def test_the_tool_labels_the_runs_by_their_row(self) -> None:
        """Through the tool, a run's label is its row in the list of runs, from 0."""
        from process_improve.tool_spec import execute_tool_call

        rows = _two_factor_replicated().to_dict(orient="records")
        rows[2]["y"] = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = execute_tool_call(
                "analyze_experiment",
                {
                    "design_matrix": rows,
                    "response_column": "y",
                    "model": "main_effects",
                    "analysis_type": ["residual_diagnostics"],
                },
            )
        assert out["residual_diagnostics"]["run_labels"] == [i for i in range(len(rows)) if i != 2]


def _standard_order_runs(response: str) -> pd.DataFrame:
    """Return a 2^4 factorial in standard order, made in a randomized order, with a drift in run order or none.

    ``response`` is ``"drift"`` (the response climbs one unit a run, in the order the runs
    were made) or ``"random"`` (independent errors only).
    """
    df = pd.DataFrame(_full_factorial(4), columns=list("ABCD"))
    df["RunOrder"] = np.random.default_rng(7).permutation(16) + 1
    effects = 10 + 3 * df["A"] - 2 * df["B"] + 1.5 * df["C"]
    noise = np.random.default_rng(2).normal(0, 1, 16)
    df["y"] = effects + (1.0 * df["RunOrder"] + 0.3 * noise if response == "drift" else noise)
    return df


def _residual_diagnostics(df: pd.DataFrame) -> dict:
    """Return the residual diagnostics of the main-effects model of ``y``."""
    found = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="residual_diagnostics")
    return found["residual_diagnostics"]


class TestResidualsOfAnExactFit:
    """A model can fit every run exactly with degrees of freedom to spare: its residuals are then rounding (EX5-23)."""

    @pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
    @pytest.mark.parametrize("model", ["main_effects", "A"])
    def test_a_constant_response_or_an_exact_plane_has_no_residual_to_test(self, model: str, scale: float) -> None:
        """Shapiro and Wilk's statistic of y = 5 in every run was 0.849, with a p-value of 0.093."""
        df = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
        df["y"] = scale * (5.0 + (0.3 * df["A"] if model == "A" else 0.0))
        found = analyze_experiment(df, response_column="y", model=model, analysis_type="residual_diagnostics")
        assert found["model_summary"]["df_residual"] > 0
        rd = found["residual_diagnostics"]
        assert rd["shapiro_wilk"] == {"statistic": None, "p_value": None, "p_value_by_simulation": None}
        assert rd["breusch_pagan"] == {"statistic": None, "p_value": None}
        assert rd["durbin_watson"] is None
        assert rd["externally_studentized_residuals"] == rd["cooks_distance"] == [None] * 8
        assert rd["note"].startswith("The model fits every run exactly")

    @pytest.mark.parametrize("offset", [0.0, 1e6])
    def test_small_residuals_that_are_not_rounding_are_tested(self, offset: float) -> None:
        df = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
        noise = np.random.default_rng(1).normal(size=8)
        df["y"] = offset + 100 * df["A"] + 1e-3 * noise
        rd = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="residual_diagnostics")[
            "residual_diagnostics"
        ]
        residuals = sm.OLS(noise, sm.add_constant(df[list("ABC")])).fit().resid
        assert rd["shapiro_wilk"]["statistic"] == pytest.approx(stats.shapiro(residuals).statistic, rel=1e-4)
        assert rd["durbin_watson"] is not None


class TestResidualsInRunOrder:
    """#802 G3: the residuals' lag-1 autocorrelation in run order, which is why BHH randomize."""

    def test_the_statistics_are_those_of_the_residuals_sorted_on_run_order(self) -> None:
        """r1, its standard error and Durbin-Watson, worked by hand on the residuals in run order."""
        df = _standard_order_runs("random")
        diag = _residual_diagnostics(df)
        e = np.asarray(diag["residuals"])[np.argsort(df["RunOrder"].to_numpy())]
        centred = e - e.mean()
        found = diag["run_order"]
        assert found["known"] is True
        assert found["lag1_autocorrelation"] == pytest.approx((centred[:-1] @ centred[1:]) / (centred @ centred))
        assert found["std_error"] == pytest.approx(0.25)  # 1/sqrt(16)
        assert found["durbin_watson"] == pytest.approx(np.sum(np.diff(e) ** 2) / (e @ e))
        assert found["positions"] == df["RunOrder"].tolist(), "each residual's place, for the run-order plot"
        # The existing statistic keeps its meaning: the rows' order.
        rows = np.asarray(diag["residuals"])
        assert diag["durbin_watson"] == pytest.approx(np.sum(np.diff(rows) ** 2) / (rows @ rows))

    def test_a_drift_in_run_order_gives_the_note_that_the_rows_order_misses(self) -> None:
        """Entered in standard order, a drift in run order shows only when the residuals are sorted on it."""
        diag = _residual_diagnostics(_standard_order_runs("drift"))
        assert diag["run_order"]["lag1_autocorrelation"] > 2 * diag["run_order"]["std_error"]
        assert diag["run_order"]["serially_dependent"] is True
        assert diag["run_order"]["durbin_watson"] < 1.0
        assert diag["durbin_watson"] > 2.0  # in the rows' (standard) order nothing looks wrong
        assert "serially dependent" in diag["note"]

    def test_independent_errors_give_no_note(self) -> None:
        """Without a drift, the lag-1 autocorrelation in run order is within twice its standard error."""
        diag = _residual_diagnostics(_standard_order_runs("random"))
        assert abs(diag["run_order"]["lag1_autocorrelation"]) < 2 * diag["run_order"]["std_error"]
        assert diag["run_order"]["serially_dependent"] is False
        assert "note" not in diag

    def test_the_p_value_in_run_order_is_that_of_pure_noise_on_these_runs(self) -> None:
        """Residuals of a small design are not independent, so twice 1/sqrt(N) is not a test at 5%."""
        rng = np.random.default_rng(3)
        df = _standard_order_runs("random")
        found = _residual_diagnostics(df)["run_order"]
        made = df.sort_values("RunOrder")[["A", "B", "C"]].to_numpy(dtype=float)
        x = np.column_stack([np.ones(16), made])
        e = rng.standard_normal((20_000, 16)) @ (np.eye(16) - x @ np.linalg.pinv(x))
        r1 = np.abs(np.sum(e[:, 1:] * e[:, :-1], axis=1)) / np.sum(e**2, axis=1)
        assert found["p_value"] == pytest.approx(np.mean(r1 >= abs(found["lag1_autocorrelation"])), abs=0.04)
        assert _residual_diagnostics(_standard_order_runs("drift"))["run_order"]["p_value"] < 0.01

    def test_without_a_run_order_the_rows_order_is_kept_quietly(self) -> None:
        """No RunOrder column: durbin_watson as before, nothing checked in run order, and no note on every fit."""
        df = _standard_order_runs("drift")
        diag = _residual_diagnostics(df.drop(columns="RunOrder"))
        assert diag["durbin_watson"] == pytest.approx(_residual_diagnostics(df)["durbin_watson"])
        assert diag["run_order"] == {
            "known": False,
            "lag1_autocorrelation": None,
            "std_error": None,
            "p_value": None,
            "durbin_watson": None,
            "serially_dependent": None,
            "positions": None,
        }
        assert "note" not in diag

    def test_a_run_order_with_repeated_values_is_not_used(self) -> None:
        """A run order numbered again within each block does not order the runs, so the rows' order is kept."""
        diag = _residual_diagnostics(_standard_order_runs("drift").assign(RunOrder=[1, 2, 3, 4] * 4))
        assert diag["run_order"]["known"] is False
        assert "repeated values" in diag["note"]

    def test_a_run_order_with_an_infinite_value_is_not_used(self) -> None:
        """JSON cannot write an infinite position, so the plot could not draw it: the run order is not known."""
        diag = _residual_diagnostics(_standard_order_runs("drift").assign(RunOrder=[*range(1, 16), np.inf]))
        assert (diag["run_order"]["known"], diag["run_order"]["positions"]) == (False, None)
        assert "infinite" in diag["note"]

    def test_residuals_without_spread_have_no_autocorrelation(self) -> None:
        """Residuals that are all the same leave r1 as 0/0: reported as None, with no note."""
        found, note = _in_run_order(np.zeros(4), [2, 1, 4, 3], np.ones((4, 1)))
        assert found["known"] is True
        assert found["lag1_autocorrelation"] is None
        assert note is None


# ---------------------------------------------------------------------------
# Lack of fit
# ---------------------------------------------------------------------------


class TestLackOfFit:
    def test_lof_with_replicates(self) -> None:
        """Verify lack-of-fit test runs with replicated data."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="lack_of_fit",
        )
        lof = result["lack_of_fit"]
        assert "f_statistic" in lof
        assert "p_value" in lof
        assert "significant" in lof

    def test_lof_without_replicates_errors(self) -> None:
        """Verify lack-of-fit returns error without replicates."""
        df = _two_factor_data()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="lack_of_fit",
        )
        lof = result["lack_of_fit"]
        assert "error" in lof

    def test_replicates_of_a_categorical_factor_give_pure_error(self) -> None:
        """Label columns group replicates as they are (only numeric columns are rounded)."""
        df = pd.DataFrame(
            {"A": [-1, 1, -1, 1] * 2, "M": ["x", "x", "y", "y"] * 2, "y": [28, 36, 18, 31, 27, 34, 19, 30.0]}
        )
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="lack_of_fit")
        lof = result["lack_of_fit"]
        assert lof["df_pure_error"] == 4
        assert lof["ss_pure_error"] == pytest.approx(3.5)  # four pairs of replicates differing by 1 or 2
        assert lof["df_lack_of_fit"] == 1

    def test_a_model_using_every_distinct_setting_leaves_nothing_to_test(self) -> None:
        """Four distinct settings and four model terms: the residual is all pure error, and is reported (#969)."""
        result = analyze_experiment(
            _two_factor_replicated(), response_column="y", model="interactions", analysis_type="lack_of_fit"
        )
        lof = result["lack_of_fit"]
        assert "error" not in lof
        assert lof["df_pure_error"] == 4
        assert lof["ss_pure_error"] == pytest.approx(3.5)  # four pairs differing by 1, 2, 1 and 1
        assert lof["ms_pure_error"] == pytest.approx(0.875)
        assert lof["df_lack_of_fit"] == 0
        assert lof["ss_lack_of_fit"] == pytest.approx(0.0, abs=1e-9)
        assert lof["ms_lack_of_fit"] is None
        assert lof["f_statistic"] is None
        assert lof["p_value"] is None
        assert lof["significant"] is None
        assert "no degrees of freedom" in lof["note"]

    def test_identical_repeats_report_a_pure_error_of_zero(self) -> None:
        """Box and Draper (2007) Exercise 11.25, y2: the five center runs all read 0.66 (#969).

        The book prints "Untested, s^2 = 0": pure error 0 on 4 df, lack of fit on 3 df, and no F.
        """
        x1 = [-1, 1, -1, 1, -1.414, 1.414, 0, 0, 0, 0, 0, 0, 0]
        x2 = [-1, -1, 1, 1, 0, 0, -1.414, 1.414, 0, 0, 0, 0, 0]
        y2 = [0.55, 0.52, 0.67, 0.36, 0.59, 0.31, 0.54, 0.51, 0.66, 0.66, 0.66, 0.66, 0.66]
        result = analyze_experiment(
            pd.DataFrame({"x1": x1, "x2": x2}),
            pd.Series(y2, name="y2"),
            model="(x1 + x2) ** 2 + I(x1 ** 2) + I(x2 ** 2)",
            analysis_type=["anova", "lack_of_fit"],
        )
        lof = result["lack_of_fit"]
        assert "error" not in lof
        assert lof["df_pure_error"] == 4
        assert lof["ss_pure_error"] == pytest.approx(0.0, abs=1e-12)
        assert lof["ms_pure_error"] == pytest.approx(0.0, abs=1e-12)
        assert lof["df_lack_of_fit"] == 3
        assert lof["ss_lack_of_fit"] == pytest.approx(0.00321, abs=5e-6)
        assert lof["ms_lack_of_fit"] == pytest.approx(lof["ss_lack_of_fit"] / 3)
        assert lof["f_statistic"] is None
        assert lof["p_value"] is None
        assert lof["significant"] is None
        assert "pure error is zero" in lof["note"]

    def test_round_off_in_identical_repeats_is_no_pure_error(self) -> None:
        """Repeats of 3.3333333 leave ~1e-30 of round-off in their sum of squares, which must not give an F."""
        df = pd.DataFrame({"A": [-1, -0.5, 0.5, 1] + [0] * 5, "y": [1.0, 2.5, 1.5, 2.0] + [3.3333333] * 5})
        lof = analyze_experiment(df, response_column="y", model="A", analysis_type="lack_of_fit")["lack_of_fit"]
        assert lof["df_pure_error"] == 4
        assert 0 < lof["ss_pure_error"] < 1e-25  # round-off, not a spread
        assert lof["f_statistic"] is None
        assert "pure error is zero" in lof["note"]

    def test_no_factor_columns(self) -> None:
        df = _two_factor_replicated()
        fit = smf.ols("y ~ A + B", data=df).fit()
        assert _run_lack_of_fit(fit, df, "y", factor_cols=[]) == {"lack_of_fit": {"error": "No factor columns found."}}


# ---------------------------------------------------------------------------
# Curvature test
# ---------------------------------------------------------------------------


class TestCurvatureTest:
    def test_curvature_with_center_points(self) -> None:
        """Verify curvature test runs with center points."""
        df = _two_factor_with_center()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="curvature_test",
        )
        ct = result["curvature_test"]
        assert "center_point_mean" in ct
        assert "factorial_point_mean" in ct
        assert "t_statistic" in ct
        assert "p_value" in ct
        assert ct["n_center_points"] == 3
        assert ct["n_factorial_points"] == 4

    def test_the_difference_is_the_factorial_mean_less_the_centre_mean(self) -> None:
        """BHH 15.2 (p. 516): b11 + b22 = (54.3 + 60.3 + 64.6 + 68.0)/4 - (60.3 + 62.3 + 64.3)/3 = -0.50 (#796)."""
        df = pd.DataFrame({"A": [-1, 1, -1, 1, 0, 0, 0], "B": [-1, -1, 1, 1, 0, 0, 0]})
        df["y"] = [54.3, 60.3, 64.6, 68.0, 60.3, 62.3, 64.3]
        ct = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")[
            "curvature_test"
        ]
        assert ct["difference"] == pytest.approx(ct["factorial_point_mean"] - ct["center_point_mean"])
        assert ct["difference"] == pytest.approx(-0.50, abs=1e-12)
        # The three center runs give s = 2, so the difference's standard error is 2 sqrt(1/4 + 1/3).
        assert ct["std_error"] == pytest.approx(2 * np.sqrt(7 / 12))
        assert ct["t_statistic"] == pytest.approx(-0.50 / (2 * np.sqrt(7 / 12)))
        assert ct["t_statistic"] ** 2 == pytest.approx(ct["F_statistic"])

    def test_curvature_without_center_points(self) -> None:
        """Verify curvature test returns error without center points."""
        df = _two_factor_data()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="curvature_test",
        )
        assert "error" in result["curvature_test"]

    def test_curvature_needs_factorial_points(self) -> None:
        """A Box-Behnken design has center points but no run with every factor at +/-1."""
        factors = [Factor(name=n, low=-1, high=1) for n in "ABC"]
        design = generate_design(factors, design_type="box_behnken", n_center_points=3).design[list("ABC")]
        df = design.assign(y=np.arange(len(design), dtype=float))
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")
        assert result["curvature_test"] == {"error": "No factorial points found."}

    @pytest.mark.parametrize("coding", ["auto", "actual"])
    def test_factors_in_their_own_units_are_coded_first(self, coding: str) -> None:
        """#1678: a 2^3 with four center runs in its own units gives the coded runs' test, whatever the coding."""
        corners = [(t, p, d) for d in (0.5, 1.5) for p in (2, 4) for t in (140, 160)]
        df = pd.DataFrame([*corners, *[(150, 3, 1.0)] * 4], columns=["Temperature", "Pressure", "Dwell"])
        df["Strength"] = [16.3, 19.6, 16.5, 19.4, 17.3, 25.9, 17.8, 27.0, 21.4, 21.4, 21.8, 21.7]
        coded = df.assign(**{c: (df[c] - df[c].iloc[-1]) / (df[c].max() - df[c].iloc[-1]) for c in df.columns[:3]})
        found, expected = (
            analyze_experiment(
                runs, response_column="Strength", model="interactions", analysis_type="curvature_test", coding=coding
            )["curvature_test"]
            for runs in (df, coded)
        )
        assert found == pytest.approx(expected)
        assert (found["n_center_points"], found["n_factorial_points"]) == (4, 8)
        assert found["difference"] == pytest.approx(19.975 - 21.575)
        assert found["F_statistic"] == pytest.approx(160.6, abs=0.05)

    def test_the_coding_ranges_place_the_center(self) -> None:
        """The coding range places the center; 0.1 and 0.3 code to -1 and +1 only to rounding, and still count.

        A range wider than the runs puts them inside +/-1, so none is a two-level run.
        """
        df = pd.DataFrame({"A": [0.1, 0.3, 0.1, 0.3, 0.2, 0.2, 0.2], "B": [-1, -1, 1, 1, 0, 0, 0]})
        df["y"] = [54.3, 60.3, 64.6, 68.0, 60.3, 62.3, 64.3]
        options = {"response_column": "y", "model": "main_effects", "analysis_type": "curvature_test"}
        ct = analyze_experiment(df, coding={"A": {"low": 0.1, "high": 0.3}}, **options)["curvature_test"]
        assert ct["difference"] == pytest.approx(-0.50, abs=1e-12)
        wide = analyze_experiment(df, coding={"A": {"low": 0.0, "high": 0.4}}, **options)["curvature_test"]
        assert wide == {"error": "No factorial points found."}

    @pytest.mark.parametrize(
        "extra",
        [[(-1.414, 0), (1.41421, 0), (0, -1.414), (0, 1.41421)], [(2.0, 0.0)]],
        ids=["axial runs rounded differently", "a run beyond +1 on one side"],
    )
    def test_coded_runs_are_read_as_they_are(self, extra: list[tuple[float, float]]) -> None:
        """Coded runs that are not symmetric about 0 are not coded again from their own low and high."""
        runs = [(-1, -1), (1, -1), (-1, 1), (1, 1), (0, 0), (0, 0), (0, 0), *extra]
        df = pd.DataFrame(runs, columns=["A", "B"]).assign(y=np.arange(len(runs), dtype=float) ** 0.5)
        ct = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")
        assert (ct["curvature_test"]["n_center_points"], ct["curvature_test"]["n_factorial_points"]) == (3, 4)

    @staticmethod
    def _composite_in_two_blocks() -> pd.DataFrame:
        """Return a two-factor composite design: 4 corner and 3 center runs, then 4 axial and 3 center runs."""
        corners = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
        axial = [(-1.414, 0.0), (1.414, 0.0), (0.0, -1.414), (0.0, 1.414)]
        runs = pd.DataFrame([*corners, *[(0.0, 0.0)] * 3, *axial, *[(0.0, 0.0)] * 3], columns=["A", "B"])
        return runs.assign(Block=[1] * 7 + [2] * 7)

    def test_the_contrast_is_made_within_the_blocks(self) -> None:
        """The center runs of the axial block say nothing of curvature: it is block 1's corners less its centers."""
        df = self._composite_in_two_blocks()
        rng = np.random.default_rng(2)
        df["y"] = 10 + df["A"] + 5.0 * (df["Block"] == 2) + rng.normal(0, 0.3, len(df))
        ct = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")[
            "curvature_test"
        ]
        y = df["y"].to_numpy()
        difference = y[:4].mean() - y[4:7].mean()
        pure = ((y[4:7] - y[4:7].mean()) ** 2).sum() + ((y[11:] - y[11:].mean()) ** 2).sum()
        t = difference / np.sqrt(pure / 4 * (1 / 4 + 1 / 3))
        assert (ct["difference"], ct["df_pure_error"]) == (pytest.approx(difference), 4)
        assert ct["t_statistic"] == pytest.approx(t)
        assert ct["p_value"] == pytest.approx(2 * stats.t.sf(abs(t), 4))
        assert ct["F_statistic"] == pytest.approx(ct["ss_curvature"] / ct["ms_pure_error"])
        assert "adjusted for the shifts between the blocks" in ct["note"]

    @pytest.mark.slow
    @pytest.mark.parametrize("shift", [0.0, 2.0, 5.0])
    def test_a_shift_between_the_blocks_is_not_read_as_curvature(self, shift: float) -> None:
        """EX5-19 (#1969): without curvature, 5% are significant at any shift; it was 22% at 2 sd and 82% at 5."""
        df = self._composite_in_two_blocks()

        def significant(rng: np.random.Generator) -> bool:
            runs = df.assign(y=df["A"] + shift * (df["Block"] == 2) + rng.normal(size=len(df)))
            ct = _run_curvature_test(runs, "y", ["A", "B"], group_cols=["A", "B", "Block"])["curvature_test"]
            return ct["significant"]

        assert_rate(significant, 0.05, draws=500)

    @pytest.mark.parametrize("centers", [(2, 2), (3, 3)])
    def test_blocks_with_the_two_kinds_of_run_in_one_proportion_change_nothing(self, centers: tuple[int, int]) -> None:
        """A 2^3 in two blocks confounded with ABC, with as many center runs in each: the difference of the means."""
        corners = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
        corners["Block"] = np.where(corners.prod(axis=1) > 0, 2, 1)
        added = pd.DataFrame({"A": 0.0, "B": 0.0, "C": 0.0, "Block": [1] * centers[0] + [2] * centers[1]})
        df = pd.concat([corners, added], ignore_index=True)
        df["y"] = 3 * df["A"] + 4.0 * df["Block"] + np.random.default_rng(3).normal(size=len(df))
        ct = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")[
            "curvature_test"
        ]
        n_center = sum(centers)
        assert ct["difference"] == pytest.approx(df["y"][:8].mean() - df["y"][8:].mean())
        assert ct["std_error"] == pytest.approx(np.sqrt(ct["ms_pure_error"] * (1 / 8 + 1 / n_center)))
        assert "note" not in ct

    def test_a_lost_corner_run_does_not_put_the_main_effects_into_the_contrast(self) -> None:
        """The corners' mean is then off the center by the main effects: on an exact plane there is no curvature."""
        df = pd.DataFrame({"A": [-1, 1, -1, 0, 0, 0], "B": [-1, -1, 1, 0, 0, 0]})
        df["y"] = 10.0 + 5 * df["A"] + 3 * df["B"] + [0, 0, 0, -0.1, 0.0, 0.1]
        ct = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")[
            "curvature_test"
        ]
        assert ct["difference"] == pytest.approx(0.0, abs=1e-12)
        assert ct["factorial_point_mean"] - ct["center_point_mean"] == pytest.approx(-8 / 3)

    def test_center_runs_that_share_no_block_with_a_corner_give_no_verdict(self) -> None:
        df = _two_factor_with_center().assign(Block=[1, 1, 1, 1, 2, 2, 2])
        ct = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")[
            "curvature_test"
        ]
        assert set(ct) == {"error"}
        assert ct["error"].startswith("No block holds both center points and factorial points")

    def test_one_corner_beside_the_center_runs_gives_no_verdict(self) -> None:
        """A block holds both kinds of run, yet the block and the two slopes reproduce the center runs."""
        df = pd.DataFrame({"A": [0.0, 0, 0, -1, 1, -1], "B": [0.0, 0, 0, -1, -1, 1], "Block": [1, 1, 1, 1, 2, 2]})
        df["y"] = [10.1, 9.9, 10.0, 7.0, 12.0, 9.0]
        ct = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")[
            "curvature_test"
        ]
        assert set(ct) == {"error"}
        assert ct["error"].startswith("These runs cannot tell curvature from the effects of the factors and the blocks")

    def test_a_factor_of_labels_has_its_center_points_in_the_numeric_factors(self) -> None:
        """EX5-10 (#1969): a 2^2 with three center runs at each supplier was said to have no center points."""
        corners = [(a, b) for b in (150.0, 200.0) for a in (1.0, 3.0)]
        one = pd.DataFrame([*corners, *[(2.0, 175.0)] * 3], columns=["A", "B"])
        df = pd.concat([one.assign(supplier="old"), one.assign(supplier="new")], ignore_index=True)
        corner = df["A"] != 2
        df["y"] = 4.0 * (df["supplier"] == "new") + 3.0 * corner + np.random.default_rng(5).normal(0, 0.1, len(df))
        ct = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")[
            "curvature_test"
        ]
        assert (ct["n_center_points"], ct["n_factorial_points"], ct["df_pure_error"]) == (6, 8, 4)
        assert ct["difference"] == pytest.approx(df["y"][corner].mean() - df["y"][~corner].mean())
        assert ct["significant"] is True
        # Center runs at one supplier and corners at the other: their difference may be the suppliers'.
        apart = df[corner == (df["supplier"] == "new")]
        ct = analyze_experiment(apart, response_column="y", model="main_effects", analysis_type="curvature_test")[
            "curvature_test"
        ]
        assert "never at the same labels" in ct["error"]
        only = pd.DataFrame({"supplier": ["old", "old", "new", "new"], "y": [1.0, 2.0, 3.0, 5.0]})
        ct = analyze_experiment(only, response_column="y", model="main_effects", analysis_type="curvature_test")
        assert ct["curvature_test"] == {"error": "No center points in design."}

    def test_curvature_needs_replicated_runs(self) -> None:
        """One center run gives no pure error to test the curvature against."""
        df = _two_factor_with_center().iloc[:5]
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="curvature_test")
        assert result["curvature_test"] == {
            "error": "No pure error: the test needs replicated runs, such as two or more center points."
        }


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------


class TestModelSelection:
    def test_backward_selection(self) -> None:
        """Verify backward model selection returns a formula."""
        df = _three_factor_data()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="model_selection",
        )
        ms = result["model_selection"]
        assert "selected_formula" in ms
        assert "criterion" in ms
        assert ms["direction"] == "backward"

    def test_candidates_follow_the_requested_model(self) -> None:
        """A main-effects request never selects an interaction, whatever the data say (#639)."""
        ms = analyze_experiment(
            _three_factor_data(), response_column="y", model="main_effects", analysis_type="model_selection"
        )["model_selection"]
        assert all(":" not in term for term in ms["selected_terms"])
        assert ms["candidate_model"] == "main_effects"

    def test_interaction_and_its_parents_are_found_by_backward_search(self) -> None:
        rng = np.random.default_rng(1)
        x = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=4)), columns=list("ABCD"))
        y = 5 + 2 * x.A + 1.5 * x.B + 1.2 * x.A * x.B + rng.normal(0, 0.3, len(x))
        ms = analyze_experiment(x, pd.Series(y, name="y"), model="interactions", analysis_type="model_selection")[
            "model_selection"
        ]
        assert ms["selected_formula"] == "y ~ A + B + A:B"
        assert ms["direction"] == "backward"

    def test_heredity_never_leaves_an_orphan_interaction(self) -> None:
        """A:B alone in the truth: strong heredity brings in A and B, or drops A:B."""
        rng = np.random.default_rng(3)
        x = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)) * 2, columns=list("ABC"))
        y = 3 * x.A * x.B + rng.normal(0, 0.2, len(x))
        terms = analyze_experiment(x, pd.Series(y, name="y"), model="interactions", analysis_type="model_selection")[
            "model_selection"
        ]["selected_terms"]
        for term in terms:
            assert set(term.split(":")) <= set(terms)

    @pytest.mark.parametrize("seed", range(5))
    def test_supersaturated_design_finds_the_active_factors(self, seed: int) -> None:
        """16 factors in 12 runs: forward search under AICc finds X00 and X05 (#639)."""
        factors = [Factor(name=f"X{i:02d}", low=-1, high=1) for i in range(16)]
        x = generate_design(factors, design_type="supersaturated", budget=12).design_actual[[f.name for f in factors]]
        y = 10 + 4 * x["X00"] - 3 * x["X05"] + np.random.default_rng(seed).normal(0, 0.5, len(x))
        ms = analyze_experiment(x, pd.Series(y, name="y"), model="main_effects", analysis_type="model_selection")[
            "model_selection"
        ]
        assert ms["direction"] == "forward"
        assert ms["criterion"] == "aicc"
        assert {"X00", "X05"} <= set(ms["selected_terms"])
        assert len(ms["selected_terms"]) <= 5

    @pytest.mark.parametrize("criterion", ["aic", "bic"])
    def test_other_criteria(self, criterion: str) -> None:
        from process_improve.experiments._analyses.model_selection import _run_model_selection

        rng = np.random.default_rng(2)
        x = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)) * 3, columns=list("ABC"))
        x["y"] = 4 + 3 * x.A - 2 * x.C + rng.normal(0, 0.3, len(x))
        ms = _run_model_selection(x, "y", list("ABC"), "main_effects", criterion)["model_selection"]
        assert ms["criterion"] == criterion
        assert ms["selected_terms"] == ["A", "C"]

    def test_squares_need_their_main_effect(self) -> None:
        """A quadratic search adds I(A ** 2) only once A is in (strong heredity)."""
        rng = np.random.default_rng(4)
        levels = [-1.0, 0.0, 1.0]
        x = pd.DataFrame(list(itertools.product(levels, repeat=2)) * 2, columns=list("AB"))
        y = 10 + 2 * x.A - 3 * x.A**2 + rng.normal(0, 0.2, len(x))
        ms = analyze_experiment(x, pd.Series(y, name="y"), model="quadratic", analysis_type="model_selection")[
            "model_selection"
        ]
        assert "I(A ** 2)" in ms["selected_terms"]
        assert "A" in ms["selected_terms"]

    def test_a_square_without_its_main_effect_is_proposed_alone_when_freed(self) -> None:
        """B is best in the middle of its range: B^2 and no B. Strong heredity carries B in beside it."""
        from process_improve.experiments._analyses.model_selection import _proposed_terms

        rng = np.random.default_rng(4)
        x = pd.DataFrame(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)) * 2, columns=list("AB"))
        x["y"] = 10 + 2 * x.A - 3 * x.B**2 + rng.normal(0, 0.2, len(x))
        strong = analyze_experiment(x[["A", "B"]], x["y"], model="quadratic", analysis_type="model_selection")
        assert strong["model_selection"]["selected_terms"] == ["A", "B", "I(B ** 2)"]
        assert _proposed_terms(x, "y", ["A", "B"], "quadratic") == ["A", "I(B ** 2)"]

    @staticmethod
    def _three_level_runs(seed: int = 11) -> tuple[pd.DataFrame, np.random.Generator]:
        """Return a 3^2 factorial run twice, and a generator for its noise."""
        runs = pd.DataFrame(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)) * 2, columns=list("AB"))
        return runs, np.random.default_rng(seed)

    def test_a_formula_is_searched_over_its_own_terms(self) -> None:
        """A square the formula has is one the search may keep: searched as 'interactions', it had none (#1229)."""
        x, rng = self._three_level_runs()
        y = pd.Series(10 + 2 * x.A - 3 * x.A**2 + rng.normal(0, 0.2, len(x)), name="y")
        model = "y ~ A + B + A:B + I(A ** 2)"
        ms = analyze_experiment(x, y, model=model, analysis_type="model_selection")["model_selection"]
        assert ms["selected_terms"] == ["A", "I(A ** 2)"]
        assert ms["selected_formula"] == "y ~ A + I(A ** 2)"
        assert ms["candidate_model"] == model
        assert "note" not in ms
        named = analyze_experiment(x, y, model="quadratic", analysis_type="model_selection")["model_selection"]
        assert named["selected_terms"] == ms["selected_terms"], "the named model, searched over the same terms and more"

    def test_a_formula_search_brings_in_no_term_the_formula_leaves_out(self) -> None:
        x, rng = self._three_level_runs()
        y = pd.Series(10 + 2 * x.A - 3 * x.A**2 + 4 * x.B**2 + rng.normal(0, 0.2, len(x)), name="y")
        ms = analyze_experiment(x, y, model="A + B + I(A ** 2)", analysis_type="model_selection")["model_selection"]
        assert set(ms["selected_terms"]) <= {"A", "B", "I(A ** 2)"}, "B's square is real, and not the formula's"
        assert {"A", "I(A ** 2)"} <= set(ms["selected_terms"])

    def test_a_formula_term_stays_while_a_term_that_contains_it_is_in(self) -> None:
        """An interaction and no main effects: heredity keeps both, as in a named model."""
        x, rng = self._three_level_runs()
        y = pd.Series(10 + 3 * x.A * x.B + rng.normal(0, 0.2, len(x)), name="y")
        ms = analyze_experiment(x, y, model="A + B + A:B", analysis_type="model_selection")["model_selection"]
        assert ms["selected_terms"] == ["A", "B", "A:B"]

    def test_each_term_of_a_formula_needs_the_terms_of_the_formula_inside_it(self) -> None:
        from process_improve.experiments._analyses.model_selection import _formula_terms

        codes = [("A",), ("B",), ("C",), ("A", "B"), ("A", "B", "C"), ("I(A ** 2)",), ("I(D ** 2)",), ("np.log(B)",)]
        needs = {term.name: sorted(term.parents) for term in _formula_terms(codes)}
        assert needs == {
            "A": [],
            "B": [],
            "C": [],
            "A:B": ["A", "B"],
            "A:B:C": ["A", "A:B", "B", "C"],  # A:C and B:C are not the formula's, so they are not needed
            "I(A ** 2)": ["A"],
            "I(D ** 2)": [],  # the formula has no D to need
            "np.log(B)": [],  # not a whole power of a column: another term than B
        }

    def test_a_formula_without_an_intercept_is_searched_without_one(self) -> None:
        x, rng = self._three_level_runs()
        y = pd.Series(2 * x.A + rng.normal(0, 0.2, len(x)), name="y")
        ms = analyze_experiment(x, y, model="y ~ -1 + A + B", analysis_type="model_selection")["model_selection"]
        assert ms["selected_formula"] == "y ~ -1 + A"
        assert ms["n_terms"] == 1

    @staticmethod
    def _blocked_runs() -> tuple[pd.DataFrame, pd.Series]:
        """Return a 2^3 run in each of two blocks that differ by ten, with effects of A and C."""
        runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)) * 2, columns=list("ABC"))
        runs["Block"] = [1] * 8 + [2] * 8
        noise = np.random.default_rng(5).normal(0, 0.3, len(runs))
        y = 20 + 3 * runs.A - 2 * runs.C + np.where(runs.Block == 1, 5.0, -5.0) + noise
        return runs, pd.Series(y, name="y")

    @pytest.mark.parametrize(
        ("model", "blocks"),
        [("interactions", "Block"), ("y ~ A + B + C + A:B + Block", "Block"), ("y ~ A + B + C + C(Block)", "C(Block)")],
    )
    def test_the_blocks_are_in_every_model_the_search_scores(self, model: str, blocks: str) -> None:
        """Left out, as they were, ten units of block difference go to the residual and hide A and C (#1229)."""
        runs, y = self._blocked_runs()
        ms = analyze_experiment(runs, y, model=model, analysis_type="model_selection")["model_selection"]
        assert ms["selected_terms"] == ["A", "C"], "the terms chosen: the blocks are kept, not chosen"
        assert ms["selected_formula"] == f"y ~ {blocks} + A + C"
        assert ms["n_terms"] == 4, "the intercept, one block contrast, A and C"
        assert ms["r_squared_adj"] > 0.99
        # The formula is one analyze_experiment takes: it names the Block column, not the contrasts fitted for it.
        again = analyze_experiment(runs, y, model=ms["selected_formula"], analysis_type="coefficients")
        assert again["model_summary"]["r_squared_adj"] == pytest.approx(ms["r_squared_adj"])

    def test_without_the_blocks_the_search_would_have_lost_an_effect(self) -> None:
        """What the blocks are kept for: the same runs, searched with the block differences left in the residual."""
        from process_improve.experiments._analyses.model_selection import _run_model_selection

        runs, y = self._blocked_runs()
        data = runs.assign(y=y, Block1=np.where(runs.Block == 1, 1.0, -1.0))
        kept = _run_model_selection(data, "y", list("ABC"), "interactions", blocks=["Block1"])["model_selection"]
        left_out = _run_model_selection(data, "y", list("ABC"), "interactions")["model_selection"]
        assert kept["selected_terms"] == ["A", "C"]
        assert left_out["r_squared_adj"] < 0.5 < kept["r_squared_adj"]
        assert kept["selected_formula"] == "y ~ Block + A + C"

    def test_a_categorical_factor_enters_whole_and_has_no_square(self) -> None:
        """Three levels are two contrasts, kept or dropped together; a category has no square to search (#1229)."""
        levels = list(itertools.product([-1.0, 0.0, 1.0], ["p", "q", "r"])) * 2
        runs = pd.DataFrame(levels, columns=["A", "Cat"])
        rng = np.random.default_rng(7)
        shift = runs.Cat.map({"p": 0.0, "q": 4.0, "r": -4.0})
        y = pd.Series(10 + 2 * runs.A - 3 * runs.A**2 + shift + rng.normal(0, 0.2, len(runs)), name="y")
        ms = analyze_experiment(runs, y, model="quadratic", analysis_type="model_selection")["model_selection"]
        assert ms["selected_terms"] == ["A", "Cat", "I(A ** 2)"]
        assert ms["n_terms"] == 5, "the intercept, A, the category's two contrasts, and A squared"
        idle = pd.Series(10 + 2 * runs.A + rng.normal(0, 0.2, len(runs)), name="y")
        without = analyze_experiment(runs, idle, model="quadratic", analysis_type="model_selection")["model_selection"]
        assert without["selected_terms"] == ["A"], "both contrasts leave together"

    def test_a_formula_that_opens_with_minus_one_keeps_no_intercept_when_its_blocks_are_added(self) -> None:
        """The block contrasts go in front of the formula, and patsy reads ``Block1 + -1 + x`` with an intercept."""
        blends = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (1 / 3, 1 / 3, 1 / 3)]
        runs = pd.DataFrame(blends * 2, columns=["x1", "x2", "x3"])
        runs["Block"] = [1] * 7 + [2] * 7
        rng = np.random.default_rng(9)
        y = 10 * runs.x1 + 6 * runs.x2 + 8 * runs.x3 + 12 * runs.x1 * runs.x2 + np.where(runs.Block == 1, 3.0, -3.0)
        y = pd.Series(y + rng.normal(0, 0.1, len(runs)), name="y")
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the fit with an intercept was rank-deficient, and warned of it
            out = analyze_experiment(
                runs,
                y,
                model="y ~ -1 + x1 + x2 + x3 + x1:x2 + Block",
                analysis_type=["coefficients", "model_selection"],
            )
        fitted = [c["term"] for c in out["coefficients"]]
        assert fitted == ["Block1", "x1", "x2", "x3", "x1:x2"], "no intercept, as the formula asked"
        by_term = {c["term"]: c["coefficient"] for c in out["coefficients"]}
        assert by_term["x1:x2"] == pytest.approx(12, abs=0.6)
        assert by_term["Block1"] == pytest.approx(3, abs=0.1)
        assert out["model_selection"]["selected_formula"].startswith("y ~ -1 + ")
        assert "Block" in out["model_selection"]["selected_formula"]

    # ----- candidates the runs cannot tell apart: none of these could leave a search begun from them all
    @staticmethod
    def _two_cubed_twice() -> pd.DataFrame:
        return pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)) * 2, columns=list("ABC"))

    def test_an_interaction_confounded_with_the_blocks_is_no_candidate(self) -> None:
        """A 2^4 in four blocks gives ABC, ABD and so CD to the blocks: kept, CD held C and D in with it."""
        runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=4)), columns=list("ABCD"))
        runs["Block"] = (1 + (runs.A * runs.B * runs.C > 0) + 2 * (runs.A * runs.B * runs.D > 0)).astype(int)
        between = runs.Block.map({1: 6.0, 2: -6.0, 3: 2.0, 4: -2.0})
        y = pd.Series(10 + 4 * runs.A + between + np.random.default_rng(1).normal(0, 0.3, 16), name="y")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # the fit of every interaction says CD is not estimable
            ms = analyze_experiment(runs, y, model="interactions", analysis_type="model_selection")["model_selection"]
        assert ms["selected_terms"] == ["A"]
        assert (ms["direction"], ms["selected_formula"]) == ("backward", "y ~ Block + A")
        assert ms["n_terms"] == 5, "the intercept, three block contrasts and A"

    def test_of_two_aliased_interactions_the_one_whose_main_effects_are_in_enters(self) -> None:
        """A half fraction run twice has the runs for all ten terms, and AB = CD: neither left the full model."""
        half = [(a, b, c, a * b * c) for a, b, c in itertools.product([-1.0, 1.0], repeat=3)]
        runs = pd.DataFrame(half * 2, columns=list("ABCD"))
        y = 5 + 3 * runs.C + 2 * runs.D + 2.5 * runs.C * runs.D + np.random.default_rng(2).normal(0, 0.3, 16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # the fit of the ten terms says three are not estimable
            ms = analyze_experiment(runs, pd.Series(y, name="y"), model="interactions", analysis_type="model_selection")
        chosen = ms["model_selection"]
        assert chosen["selected_terms"] == ["C", "D", "C:D"], "not A:B, its alias: A and B are not in"
        assert chosen["direction"] == "forward"

    def test_a_square_of_a_factor_run_at_two_levels_is_no_candidate(self) -> None:
        """It is the intercept again. Kept, as it was, it held its main effect in the model whatever the data."""
        runs = self._two_cubed_twice()
        y = pd.Series(5 + 3 * runs.A + np.random.default_rng(3).normal(0, 0.3, 16), name="y")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # the quadratic fit says the squares are not estimable
            ms = analyze_experiment(runs, y, model="quadratic", analysis_type="model_selection")["model_selection"]
        assert (ms["selected_terms"], ms["direction"]) == (["A"], "backward")

    def test_a_factor_of_true_and_false_is_a_category_with_no_square(self) -> None:
        """Booleans are a category to patsy; counted as a number, the factor was given a square it cannot have."""
        from process_improve.experiments._analyses.model_selection import _candidates

        runs = self._two_cubed_twice().assign(Hot=lambda frame: frame.C > 0).drop(columns="C")
        _, _, terms, _ = _candidates(runs, ["A", "B", "Hot"], "quadratic", None)
        assert [t.name for t in terms if t.name.startswith("I(")] == ["I(A ** 2)", "I(B ** 2)"]
        y = pd.Series(5 + 3 * runs.A + 2 * runs.Hot + np.random.default_rng(7).normal(0, 0.3, 16), name="y")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # the quadratic fit says the squares are not estimable
            ms = analyze_experiment(runs, y, model="quadratic", analysis_type="model_selection")["model_selection"]
        assert ms["selected_terms"] == ["A", "Hot"]

    @pytest.mark.parametrize("first", ["A", "Twin"])
    def test_of_two_terms_that_score_the_same_the_one_named_first_is_taken(self, first: str) -> None:
        """Which of two terms enters must not hang on the last digits of a score.

        Twin is A moved a million-millionth of the way to B, on the side of what A leaves unexplained: it
        fits better than A by less than two equal scores may differ. The lowest score alone would take Twin
        wherever it is named, entering first or left in last. The search keeps whichever is named first.
        """
        from process_improve.experiments._analyses import model_selection as ms

        runs = self._two_cubed_twice()
        y = 5 + 3 * runs.A + np.random.default_rng(5).normal(0, 0.3, 16)
        left_by_a = y - np.polyval(np.polyfit(runs.A, y, 1), runs.A)
        runs["Twin"] = runs.A + 1e-12 * runs.B * np.sign(runs.B @ left_by_a)
        runs["y"] = y
        factors = [first, *(name for name in ("A", "Twin") if name != first)]
        terms = ms._candidate_terms(factors, "main_effects")
        score = ms._Scorer(runs, runs.y.to_numpy(), terms, "aicc")
        apart = score(frozenset({"A"})) - score(frozenset({"Twin"}))
        assert 0 < apart < ms._SAME_SCORE, "Twin scores lower, by less than two equal scores may differ"
        assert score.together() == {"A", "Twin"}, "the runs do tell the two apart, just"
        assert ms._stepwise(score, frozenset())[0] == {first}, "from none: the first named enters"
        assert ms._stepwise(score, frozenset({"A", "Twin"}))[0] == {first}, "from both: the later named leaves"
        chosen = ms._run_model_selection(runs, "y", factors, "main_effects")["model_selection"]
        assert chosen["selected_terms"] == [first]

    def test_the_candidates_are_those_the_runs_can_tell_from_what_every_model_keeps(self) -> None:
        from process_improve.experiments._analyses.model_selection import _formula_terms, _Scorer

        runs = self._two_cubed_twice()
        runs["Block1"] = runs.A * runs.B  # the blocks take AB
        runs["y"] = 1.0
        codes = [("A",), ("B",), ("C",), ("A", "B"), ("A", "B", "C"), ("I(A ** 2)",)]
        score = _Scorer(runs, runs.y.to_numpy(), _formula_terms(codes), "aicc", fixed=["Block1"])
        told = {term.name: sorted(term.parents) for term in score.terms}
        assert told == {"A": [], "B": [], "C": [], "A:B:C": ["A", "B", "C"]}, "no A:B, so A:B:C does not wait for it"
        assert score.together() == {"A", "B", "C", "A:B:C"}, "what is left, the runs estimate at once"
        nothing = _Scorer(runs, runs.y.to_numpy(), _formula_terms([("A", "B")]), "aicc", fixed=["Block1"])
        assert nothing.terms == []
        assert nothing.together() == frozenset()

    def test_the_candidates_a_search_starts_from_are_those_the_runs_estimate_together(self) -> None:
        from process_improve.experiments._analyses.model_selection import _candidate_terms, _Scorer, _Term

        half = [(a, b, c, a * b * c) for a, b, c in itertools.product([-1.0, 1.0], repeat=3)]
        runs = pd.DataFrame(half * 2, columns=list("ABCD")).assign(y=1.0)
        score = _Scorer(runs, runs.y.to_numpy(), _candidate_terms(list("ABCD"), "interactions"), "aicc")
        assert len(score.terms) == 10, "each of the ten adds to the intercept: all are candidates"
        assert score.together() == {"A", "B", "C", "D", "A:B", "A:C", "A:D"}, (
            "of each aliased pair, the one named first"
        )
        once = runs.iloc[:8]
        too_few = _Scorer(once, once.y.to_numpy(), _candidate_terms(list("ABCD"), "interactions"), "aicc")
        assert too_few.together() is None, "eight runs and eight coefficients leave nothing to judge a model by"
        # A term whose parent was not taken is not taken either: it waits for the parent to enter.
        twin = runs.assign(Twin=runs.A, Lone=runs.B * runs.C)
        terms = [_Term("A", frozenset()), _Term("Twin", frozenset()), _Term("Lone", frozenset({"Twin"}))]
        assert _Scorer(twin, twin.y.to_numpy(), terms, "aicc").together() == {"A"}

    def test_aliased_candidates_are_searched_from_both_ends_and_the_better_result_is_kept(self) -> None:
        """Forward alone never reaches an interaction one of whose main effects does nothing; backward alone
        gives an aliased interaction to the term named first. Each finds what the other cannot.
        """
        half = [(a, b, c, a * b * c) for a, b, c in itertools.product([-1.0, 1.0], repeat=3)]
        runs = pd.DataFrame(half * 2, columns=list("ABCD"))
        noise = np.random.default_rng(1).normal(0, 0.3, 16)
        found = {}
        for truth, y in (
            ("A and A:B", 10 + 3 * runs.A + 4 * runs.A * runs.B),
            ("C, D and C:D", 5 + 3 * runs.C + 2 * runs.D + 2.5 * runs.C * runs.D),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # the fit of the ten terms says three are not estimable
                ms = analyze_experiment(
                    runs, pd.Series(y + noise, name="y"), model="interactions", analysis_type="model_selection"
                )
            found[truth] = (ms["model_selection"]["selected_terms"], ms["model_selection"]["direction"])
        assert found == {"A and A:B": (["A", "B", "A:B"], "backward"), "C, D and C:D": (["C", "D", "C:D"], "forward")}

    def test_a_term_written_before_the_terms_it_contains_joins_the_start_all_the_same(self) -> None:
        """``y ~ A:B + A:C + B:C + A + B + C``: taken in the order written, no interaction had its parents yet.

        The backward search then began from the main effects alone, and an interaction of two factors that do
        nothing alone never came in: no term was selected where the same formula, main effects first, kept five.
        """
        from process_improve.experiments._analyses.model_selection import _formula_terms, _Scorer

        rng = np.random.default_rng(1)
        runs = pd.DataFrame({"A": np.tile([-1.0, 1.0], 15), "B": rng.normal(size=30)})
        runs["C"] = runs.B + 0.1 * rng.normal(size=30)
        y = pd.Series(10 * runs.A * (runs.B - runs.C) + rng.normal(0, 0.1, 30), name="y")
        codes = [("A", "B"), ("A", "C"), ("B", "C"), ("A",), ("B",), ("C",)]
        score = _Scorer(runs.assign(y=y), y.to_numpy(), _formula_terms(codes), "aicc")
        assert score.together() == {"A", "B", "C", "A:B", "A:C", "B:C"}, "every one, whatever the order they come in"
        chosen = {
            order: analyze_experiment(runs, y, model=formula, analysis_type="model_selection")["model_selection"]
            for order, formula in (
                ("first", "y ~ A + B + C + A:B + A:C + B:C"),
                ("last", "y ~ A:B + A:C + B:C + A + B + C"),
            )
        }
        assert (
            set(chosen["last"]["selected_terms"])
            == set(chosen["first"]["selected_terms"])
            == {"A", "B", "C", "A:B", "A:C"}
        )
        assert chosen["last"]["criterion_value"] == pytest.approx(chosen["first"]["criterion_value"])

    def test_candidates_the_runs_estimate_only_in_part_are_searched_from_both_ends(self) -> None:
        """An interaction of two categories, one of whose cells has no run, adds to the model and is not whole.

        Counted as estimated because it added something, it sent the search backward alone, to a model that
        scored worse than the one the forward search finds.
        """
        from process_improve.experiments._analyses import model_selection as ms

        rng = np.random.default_rng(5)
        n = int(rng.integers(24, 40))
        runs = pd.DataFrame(rng.choice([-1.0, 0.0, 1.0], size=(n, 2)), columns=list("AB"))
        runs["P"] = rng.choice(list("pqr"), n)
        runs["Q"] = rng.choice(list("uv"), n)
        runs.loc[(runs.P == "r") & (runs.Q == "v"), "Q"] = "u"  # no run of P = r with Q = v
        by_p = runs.P.map({"p": 0.0, "q": 2.0, "r": -1.0})
        y = (
            5
            + 2 * runs.A * rng.choice([0, 1])
            + by_p * rng.choice([0, 1])
            + 2 * runs.A * (runs.Q == "u") * rng.choice([0, 1])
        )
        runs["y"] = y + rng.normal(0, 0.4, n)
        terms = ms._candidate_terms(list("ABPQ"), "interactions", categorical=["P", "Q"])
        score = ms._Scorer(runs, runs.y.to_numpy(), terms, "aicc")
        assert score.together() == {term.name for term in score.terms}, "each candidate adds to those before it"
        assert not score.in_full, "and one of them is not all there"
        forward, backward = ms._stepwise(score, frozenset()), ms._stepwise(score, score.together())
        assert forward[1] < backward[1] - 1, "here the forward search finds the better model"
        assert ms._search(score) == (*forward, "forward")
        whole = ms._Scorer(runs, runs.y.to_numpy(), ms._candidate_terms(list("AB"), "interactions"), "aicc")
        assert whole.in_full, "two numeric factors, their runs spread: every candidate in full, and backward alone"
        assert ms._search(whole)[2] == "backward"

    def test_of_two_results_that_score_the_same_the_model_of_fewer_terms_is_kept(self) -> None:
        from process_improve.experiments._analyses.model_selection import _search, _Term

        class Scored:
            """A scorer of three candidates of which two are estimated together, and whose scores are given."""

            in_full = True

            def __init__(self, of_the_two: float) -> None:
                self.terms = [_Term("A", frozenset()), _Term("B", frozenset()), _Term("C", frozenset())]
                self.scores = {frozenset(): 9.0, frozenset({"A"}): 5.0, frozenset({"B", "C"}): of_the_two}

            def together(self) -> frozenset[str]:
                return frozenset({"B", "C"})

            def __call__(self, included: frozenset[str]) -> float:
                return self.scores.get(included, 99.0)

        assert _search(Scored(5.0)) == (frozenset({"A"}), 5.0, "forward"), "one term for the two, at the same score"
        assert _search(Scored(4.0)) == (frozenset({"B", "C"}), 4.0, "backward"), "the lower score, though of more terms"

    def test_the_terms_counted_are_the_coefficients_the_model_estimates(self) -> None:
        """Beside a mixture's components patsy gives a category a column for each level: one more than is estimated."""
        blends = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (1 / 3, 1 / 3, 1 / 3)]
        runs = pd.DataFrame(blends * 3, columns=["x1", "x2", "x3"])
        runs["P"] = np.repeat(list("pqr"), 7)
        shift = runs.P.map({"p": 0.0, "q": 3.0, "r": -3.0})
        y = 10 * runs.x1 + 6 * runs.x2 + 8 * runs.x3 + 12 * runs.x1 * runs.x2 + shift
        y = pd.Series(y + np.random.default_rng(3).normal(0, 0.1, len(runs)), name="y")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = "y ~ -1 + x1 + x2 + x3 + P + x1:x2"
            ms = analyze_experiment(runs, y, model=model, analysis_type="model_selection")["model_selection"]
            again = analyze_experiment(runs, y, model=ms["selected_formula"], analysis_type="coefficients")
        assert ms["n_terms"] == 6, "three components, two contrasts of the category, and the blend of x1 with x2"
        assert ms["n_terms"] == again["model_summary"]["n_terms"]
        assert again["model_summary"]["r_squared_adj"] == pytest.approx(ms["r_squared_adj"])

    def test_squares_aliased_with_each_other_do_not_cost_the_search_an_interaction(self) -> None:
        """A two-level factorial with center runs has one square to estimate, whichever factor it is named for.

        Searched forward for that, the quadratic model lost an interaction that the interactions model, which it
        contains, kept: 117 units of AICc worse, for having more to choose from.
        """
        cube = list(itertools.product([-1.0, 1.0], repeat=3))
        runs = pd.DataFrame(cube * 2 + [(0.0, 0.0, 0.0)] * 4, columns=list("ABC"))
        y = pd.Series(10 + 3 * runs.A + 4 * runs.A * runs.B + np.random.default_rng(1).normal(0, 0.3, 20), name="y")
        chosen = {}
        for model in ("interactions", "quadratic"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # the quadratic fit says two squares are not estimable
                chosen[model] = analyze_experiment(runs, y, model=model, analysis_type="model_selection")[
                    "model_selection"
                ]
        assert chosen["quadratic"]["selected_terms"] == chosen["interactions"]["selected_terms"] == ["A", "B", "A:B"]
        assert chosen["quadratic"]["criterion_value"] == pytest.approx(chosen["interactions"]["criterion_value"])

    def test_a_search_with_no_candidate_left_keeps_what_every_model_keeps(self) -> None:
        from process_improve.experiments._analyses.model_selection import _Formula, _run_model_selection

        runs = self._two_cubed_twice()
        runs["Block1"] = runs.A * runs.B
        runs["y"] = 5 + 2 * runs.Block1 + np.random.default_rng(6).normal(0, 0.3, 16)
        ms = _run_model_selection(
            runs, "y", list("ABC"), "y ~ A:B + Block", formula=_Formula([("A", "B")]), blocks=["Block1"]
        )["model_selection"]
        assert (ms["selected_terms"], ms["selected_formula"], ms["n_terms"]) == ([], "y ~ Block", 2)

    # ----- a formula with no intercept, and a formula's own terms of the blocks
    def test_a_formula_without_an_intercept_keeps_one_term_at_least(self) -> None:
        """With no intercept and no term there is no model: it was scored all the same, and the search crashed."""
        runs = self._two_cubed_twice()
        y = pd.Series(50 + np.random.default_rng(7).normal(0, 0.3, 16), name="y")  # no factor does anything
        ms = analyze_experiment(runs, y, model="y ~ 0 + A + B + C", analysis_type="model_selection")
        chosen = ms["model_selection"]
        assert len(chosen["selected_terms"]) == 1
        assert chosen["selected_formula"] == f"y ~ -1 + {chosen['selected_terms'][0]}"
        assert chosen["n_terms"] == 1

    @pytest.mark.parametrize(("active", "idle"), [("P", "Q"), ("Q", "P")])
    def test_without_an_intercept_either_of_two_categorical_factors_may_leave(self, active: str, idle: str) -> None:
        """The first is given a column for each level by patsy, and the second a column short of the constant.

        Scored from those columns alone, a model with the second and not the first had no constant, and scored
        so badly that the first factor could never leave.
        """
        import statsmodels.formula.api as smf

        from process_improve.experiments._analyses import model_selection as ms

        runs = pd.DataFrame(list(itertools.product("pqr", "uvw")) * 2, columns=["P", "Q"])
        shift = dict(zip(sorted(set(runs[active])), [0.0, 6.0, -6.0], strict=True))
        runs["y"] = 50 + runs[active].map(shift) + np.random.default_rng(1).normal(0, 0.3, len(runs))
        formula = ms._Formula([("P",), ("Q",)], intercept=False)
        chosen = ms._run_model_selection(runs, "y", ["P", "Q"], "y ~ -1 + P + Q", formula=formula)["model_selection"]
        assert (chosen["selected_terms"], chosen["selected_formula"]) == ([active], f"y ~ -1 + {active}")
        assert chosen["n_terms"] == 3, "a column for each of its levels, the constant among them"
        score = ms._Scorer(runs, runs.y.to_numpy(), ms._formula_terms(formula.terms), "aic", intercept=False)
        for kept in ([active], [idle], ["P", "Q"]):
            fitted = smf.ols(f"y ~ -1 + {' + '.join(kept)}", runs).fit()
            assert score(frozenset(kept)) == pytest.approx(fitted.aic + 2), (
                f"{kept}: statsmodels leaves the variance out"
            )

    def test_too_few_runs_to_score_any_term_without_an_intercept_are_refused(self) -> None:
        from process_improve.experiments._analyses.model_selection import _Formula, _run_model_selection

        runs = pd.DataFrame({"A": [-1.0, 1.0, 0.0], "B": [1.0, 1.0, -1.0], "y": [3.0, 5.0, 4.0]})
        formula = _Formula([("A",), ("B",)], intercept=False)
        with pytest.raises(ValueError, match="No term of the model can be scored by AICC with 3 run"):
            _run_model_selection(runs, "y", ["A", "B"], "y ~ -1 + A + B", formula=formula)
        by_aic = _run_model_selection(runs, "y", ["A", "B"], "y ~ -1 + A + B", "aic", formula=formula)
        assert by_aic["model_selection"]["selected_terms"], "AIC is defined where AICc is not"

    def test_a_formula_s_own_terms_of_the_blocks_are_all_in_every_model(self) -> None:
        """``Block:A`` was neither a candidate nor kept: the search fitted a model the formula did not ask for."""
        runs, _ = self._blocked_runs()
        slope = np.where(runs.Block == 1, 5.0, 1.0)  # the effect of A differs between the blocks
        y = pd.Series(20 + slope * runs.A - 2 * runs.C + np.random.default_rng(8).normal(0, 0.3, 16), name="y")
        model = "y ~ Block + A + B + C + Block:A"
        ms = analyze_experiment(runs, y, model=model, analysis_type="model_selection")["model_selection"]
        assert ms["selected_terms"] == ["A", "C"]
        assert ms["selected_formula"] == "y ~ Block + Block:A + A + C"
        assert ms["r_squared_adj"] > 0.99, "which it is not without the term for the blocks' slopes"
        again = analyze_experiment(runs, y, model=ms["selected_formula"], analysis_type="coefficients")
        assert again["model_summary"]["r_squared_adj"] == pytest.approx(ms["r_squared_adj"])

    @pytest.mark.parametrize("slopes", [(5.0, 0.0), (0.0, 5.0)])
    def test_a_slope_within_each_block_holds_the_factor_s_own_effect(self, slopes: tuple[float, float]) -> None:
        """``C(Block):A`` is A's slope in each block, so A is in every model: it is no term to keep or drop.

        Scored from the columns patsy codes it with beside ``A``, one slope short, the term lost A's effect
        with A, and whether A was kept turned on which block had no slope.
        """
        runs, _ = self._blocked_runs()
        slope = np.where(runs.Block == 1, *slopes)
        y = pd.Series(20 + slope * runs.A - 2 * runs.C + np.random.default_rng(8).normal(0, 0.3, 16), name="y")
        model = "y ~ C(Block) + A + B + C + C(Block):A"
        ms = analyze_experiment(runs, y, model=model, analysis_type="model_selection")["model_selection"]
        assert ms["selected_terms"] == ["C"], "the same, whichever block the slope is in"
        assert ms["selected_formula"] == "y ~ C(Block) + C(Block):A + C"
        assert ms["n_terms"] == 5, "the intercept, a block, a slope of A for each block, and C"
        again = analyze_experiment(runs, y, model=ms["selected_formula"], analysis_type="coefficients")
        assert again["model_summary"]["r_squared_adj"] == pytest.approx(ms["r_squared_adj"])
        assert ms["r_squared_adj"] > 0.99

    @pytest.mark.parametrize("without_slope", ["u", "w"])
    def test_a_subset_of_a_formula_s_terms_is_scored_as_the_model_patsy_fits_of_them(self, without_slope: str) -> None:
        """``y ~ P:x + Q:x``: a slope for each level of P, and Q's a column short beside it. The slopes go by Q.

        Scored from those columns, Q's slopes alone lacked one, and the answer turned on which level it was.
        """
        import statsmodels.formula.api as smf

        from process_improve.experiments._analyses import model_selection as ms

        grid = list(itertools.product("pqr", "uvw", [-1.0, 0.0, 1.0]))
        runs = pd.DataFrame(grid * 2, columns=["P", "Q", "x"])
        by_q = {"u": 2.0, "v": 4.0, "w": -3.0} | {without_slope: 0.0}
        runs["y"] = 10 + runs.Q.map(by_q) * runs.x + np.random.default_rng(2).normal(0, 0.3, len(runs))
        formula = ms._Formula([("P", "x"), ("Q", "x")])
        chosen = ms._run_model_selection(runs, "y", ["P", "Q", "x"], "y ~ P:x + Q:x", formula=formula)
        assert chosen["model_selection"]["selected_terms"] == ["Q:x"]
        score = ms._Scorer(runs, runs.y.to_numpy(), ms._formula_terms(formula.terms), "aic")
        for kept in (["P:x"], ["Q:x"], ["P:x", "Q:x"]):
            fitted = smf.ols(f"y ~ {' + '.join(kept)}", runs).fit()
            assert score(frozenset(kept)) == pytest.approx(fitted.aic + 2), (
                f"{kept}: statsmodels leaves the variance out"
            )

    def test_unknown_criterion(self) -> None:
        from process_improve.experiments._analyses.model_selection import _run_model_selection

        with pytest.raises(ValueError, match="aicc, aic, bic"):
            _run_model_selection(_three_factor_data(), "y", ["A", "B", "C"], "main_effects", "cp")


# ---------------------------------------------------------------------------
# Box-Cox
# ---------------------------------------------------------------------------


class TestBoxCox:
    def test_box_cox_positive_data(self) -> None:
        """Verify Box-Cox transform runs on positive data."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            analysis_type="box_cox",
        )
        bc = result["box_cox"]
        assert "lambda" in bc
        assert "recommendation" in bc
        assert len(bc["transformed_values"]) == len(df)

    def test_lambda_zero_is_the_log(self) -> None:
        y = np.array([1.0, np.e, 10.0])
        np.testing.assert_allclose(box_cox_transform(y, 0.0), np.log(y))

    def test_an_interval_without_a_named_power_recommends_the_estimate(self) -> None:
        """No named power (inverse, log, square root) lies in (0.30, 0.36), so lambda itself is suggested."""
        assert _recommendation(0.33, (0.30, 0.36)) == "power transform (lambda=0.330)"

    def test_box_cox_negative_data(self) -> None:
        """Verify Box-Cox returns error for negative data."""
        df = _two_factor_data().copy()
        df["y"] = [-1, -2, -3, -4]
        result = analyze_experiment(
            df,
            response_column="y",
            analysis_type="box_cox",
        )
        assert "error" in result["box_cox"]


# ---------------------------------------------------------------------------
# Lenth's method
# ---------------------------------------------------------------------------


class TestLenthMethod:
    def test_lenth_unreplicated(self) -> None:
        """Verify Lenth's method returns PSE, ME, and SME."""
        df = _three_factor_data()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="lenth_method",
        )
        lm_result = result["lenth_method"]
        assert "PSE" in lm_result
        assert "ME" in lm_result
        assert "SME" in lm_result
        assert len(lm_result["effects"]) > 0

    def test_lenth_has_active_flags(self) -> None:
        """Verify Lenth effects include active flags."""
        df = _three_factor_data()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="lenth_method",
        )
        for eff in result["lenth_method"]["effects"]:
            assert "active_ME" in eff
            assert "active_SME" in eff


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------


class TestConfidenceIntervals:
    def test_ci_structure(self) -> None:
        """Verify confidence interval records have ci_low and ci_high."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="confidence_intervals",
        )
        assert "confidence_intervals" in result
        assert result["confidence_level"] == 0.95
        ci = result["confidence_intervals"]
        assert len(ci) > 0
        assert "ci_low" in ci[0]
        assert "ci_high" in ci[0]

    def test_the_coefficients_intervals_are_at_the_significance_level(self) -> None:
        """At 0.10 each coefficient's interval is b +/- t(0.95, df) s, in both scales, as confidence_intervals gives it.

        The ``coefficients`` table kept its 95% intervals whatever the level asked for.
        """
        result = analyze_experiment(
            _reactor(),
            response_column="y",
            model="y ~ T * P",
            analysis_type=["coefficients", "confidence_intervals"],
            significance_level=0.10,
            coding="coded",
        )
        assert result["confidence_level"] == pytest.approx(0.90)
        t = stats.t.ppf(0.95, result["model_summary"]["df_residual"])
        for row in [*result["coefficients"], *result["coefficients_actual"]]:
            half = t * row["std_error"]
            assert row["ci_low"] == pytest.approx(row["coefficient"] - half)
            assert row["ci_high"] == pytest.approx(row["coefficient"] + half)

        def bounds(rows: list[dict]) -> dict[str, tuple[float, float]]:
            return {row["term"]: (row["ci_low"], row["ci_high"]) for row in rows}

        expected = {term: pytest.approx(interval) for term, interval in bounds(result["coefficients"]).items()}
        assert bounds(result["confidence_intervals"]) == expected


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


class TestPrediction:
    def test_prediction_with_new_points(self) -> None:
        """Verify predictions with new points include intervals."""
        df = _two_factor_replicated()
        new = pd.DataFrame({"A": [0, 0.5], "B": [0, -0.5]})
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="prediction",
            new_points=new,
        )
        preds = result["predictions"]
        assert len(preds) == 2
        assert "predicted" in preds[0]
        assert "pi_low" in preds[0]
        assert "pi_high" in preds[0]

    def test_prediction_without_new_points_errors(self) -> None:
        """Verify prediction without new_points returns error."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            analysis_type="prediction",
        )
        assert "error" in result["prediction"]


# ---------------------------------------------------------------------------
# Confirmation test
# ---------------------------------------------------------------------------


class TestConfirmationTest:
    def test_confirmation_pass(self) -> None:
        """Verify confirmation test returns results with PI check."""
        df = _two_factor_replicated()
        new = pd.DataFrame({"A": [0], "B": [0]})
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="confirmation_test",
            new_points=new,
            observed_at_new=[28.0],
        )
        ct = result["confirmation_test"]
        assert "results" in ct
        assert "all_within_PI" in ct
        assert len(ct["results"]) == 1

    def test_repeated_runs_at_one_setting_are_judged_by_their_mean(self) -> None:
        """The interval for the mean of m runs is predicted +/- t sqrt(se_fit**2 + s**2 / m)."""
        df = _two_factor_replicated()
        new = pd.DataFrame({"A": [1, 1, 1], "B": [-1, -1, -1]})
        observed = [37.0, 35.5, 36.4]
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="confirmation_test",
            new_points=new,
            observed_at_new=observed,
        )
        ct = result["confirmation_test"]
        (test,) = ct["mean_tests"]
        fit = smf.ols("y ~ A + B", data=df).fit()
        frame = fit.get_prediction(new.iloc[[0]]).summary_frame(alpha=0.05).iloc[0]
        half = stats.t.ppf(0.975, fit.df_resid) * np.sqrt(frame["mean_se"] ** 2 + fit.scale / 3)
        assert test["n_runs"] == 3
        assert test["settings"] == {"A": 1, "B": -1}
        assert test["observed_mean"] == pytest.approx(np.mean(observed))
        assert test["pi_low"] == pytest.approx(frame["mean"] - half)
        assert test["pi_high"] == pytest.approx(frame["mean"] + half)
        assert ct["confirmed"] is test["within_PI"]
        assert len(ct["results"]) == 3  # each run is still compared on its own

    def test_each_distinct_setting_gets_its_own_mean_test(self) -> None:
        df = _two_factor_replicated()
        new = pd.DataFrame({"A": [1, 0, 1, 0], "B": [-1, 0, -1, 0]})
        ct = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="confirmation_test",
            new_points=new,
            observed_at_new=[36.0, 27.0, 36.5, 26.5],
        )["confirmation_test"]
        assert [(t["settings"], t["n_runs"]) for t in ct["mean_tests"]] == [
            ({"A": 1, "B": -1}, 2),
            ({"A": 0, "B": 0}, 2),
        ]

    def test_a_shifted_mean_is_not_confirmed(self) -> None:
        df = _two_factor_replicated()
        new = pd.DataFrame({"A": [1, 1, 1], "B": [-1, -1, -1]})
        ct = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="confirmation_test",
            new_points=new,
            observed_at_new=[60.0, 61.0, 59.0],
        )["confirmation_test"]
        assert ct["confirmed"] is False

    @pytest.mark.parametrize("model", ["main_effects", "y ~ A * B * C"], ids=["main effects", "saturated"])
    @pytest.mark.parametrize("n_runs", [1, 2, 3, 8])
    def test_with_a_known_sigma_the_mean_is_judged_on_the_normal_distribution(self, model: str, n_runs: int) -> None:
        """The interval is z sqrt(se_fit**2 + sigma**2 / m), so never wider than one run's (EX5-09, #1969)."""
        runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
        runs["y"] = 10 + 2 * runs["A"] + np.random.default_rng(1).normal(size=8)
        new = pd.DataFrame({"A": [1.0], "B": [1.0], "C": [1.0]}).loc[[0] * n_runs].reset_index(drop=True)
        ct = analyze_experiment(
            runs, response_column="y", model=model, analysis_type="confirmation_test", sigma=1.0,
            new_points=new, observed_at_new=[12.0] * n_runs,
        )["confirmation_test"]  # fmt: skip
        [test] = ct["mean_tests"]
        leverage = (4 if model == "main_effects" else 8) / 8  # p / n in an orthogonal design
        half = stats.norm.ppf(0.975) * np.sqrt(leverage + 1 / n_runs)
        assert (test["pi_high"] - test["pi_low"]) / 2 == pytest.approx(half)
        assert test["pi_high"] - test["pi_low"] <= (ct["results"][0]["pi_high"] - ct["results"][0]["pi_low"]) * (
            1 + 1e-12
        )
        assert ct["confirmed"] is test["within_PI"] is not None

    @pytest.mark.slow
    @pytest.mark.parametrize("formula", ["y ~ A + B + C", "y ~ A * B * C"], ids=["main effects", "saturated"])
    def test_a_true_model_with_a_known_sigma_fails_to_confirm_at_the_stated_rate(self, formula: str) -> None:
        """Read from t on the 4 residual degrees of freedom, the rate was 0.006, and saturated there was no verdict."""
        runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
        new = pd.DataFrame({"A": [1.0] * 3, "B": [1.0] * 3, "C": [1.0] * 3})

        def not_confirmed(rng: np.random.Generator) -> bool:
            fit = smf.ols(formula, data=runs.assign(y=10 + 2 * runs["A"] + rng.normal(size=8))).fit()
            ct = _run_confirmation_test(with_error(fit, 1.0), new, list(12 + rng.normal(size=3)))["confirmation_test"]
            return ct["confirmed"] is False

        assert_rate(not_confirmed, 0.05, draws=1000)

    def test_a_fit_without_an_error_gives_no_verdict_on_the_runs(self) -> None:
        """A saturated fit has no interval: neither the mean nor a run of its own is judged against one."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the saturated fit divides by its zero degrees of freedom
            ct = analyze_experiment(
                _two_factor_data(), response_column="y", model="interactions", analysis_type="confirmation_test",
                new_points=pd.DataFrame({"A": [0.0], "B": [0.0]}), observed_at_new=[28.0],
            )["confirmation_test"]  # fmt: skip
        assert (ct["confirmed"], ct["all_within_PI"]) == (None, None)
        assert [r["within_PI"] for r in ct["results"]] == [None]

    def test_confirmation_missing_args(self) -> None:
        """Verify confirmation test returns error when args missing."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            analysis_type="confirmation_test",
        )
        assert "error" in result["confirmation_test"]


# ---------------------------------------------------------------------------
# Multiple analysis types at once
# ---------------------------------------------------------------------------


class TestMultipleAnalyses:
    def test_multiple_types(self) -> None:
        """Verify multiple analysis types run in a single call."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type=["anova", "coefficients", "effects"],
        )
        assert "anova_table" in result
        assert "coefficients" in result
        assert "effects" in result
        assert "model_summary" in result


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


class TestTransforms:
    def test_log_transform(self) -> None:
        """Verify log transform produces coefficients."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            transform="log",
            analysis_type="coefficients",
        )
        assert "coefficients" in result

    def test_sqrt_transform(self) -> None:
        """Verify sqrt transform produces coefficients."""
        df = _two_factor_replicated()
        result = analyze_experiment(
            df,
            response_column="y",
            transform="sqrt",
            analysis_type="coefficients",
        )
        assert "coefficients" in result

    def test_inverse_transform_fits_the_reciprocal(self) -> None:
        df = _two_factor_replicated()
        result = analyze_experiment(df, response_column="y", transform="inverse", analysis_type="coefficients")
        expected = smf.ols("inv_y ~ A + B", data=df.assign(inv_y=1.0 / df["y"])).fit().params
        fitted = {row["term"]: row["coefficient"] for row in result["coefficients"]}
        assert fitted["A"] == pytest.approx(expected["A"])
        assert result["model_summary"]["transform"] == "inverse"

    def test_inverse_transform_refuses_a_zero_response(self) -> None:
        df = _two_factor_replicated().assign(y=[0.0, 2, 3, 4, 5, 6, 7, 8])
        with pytest.raises(ValueError, match=r"^transform='inverse' is undefined when the response contains zero\."):
            analyze_experiment(df, response_column="y", transform="inverse", analysis_type="coefficients")

    def test_log10_transform_gives_the_common_log_analysis(self) -> None:
        """Anderson and Whitcomb, DOE Simplified (2007), Table 4-4: the tabletop hockey 2^4 in log10 of distance."""
        runs = pd.DataFrame(
            [[a, b, c, d] for d, c, b, a in itertools.product([-1, 1], repeat=4)], columns=list("ABCD"), dtype=float
        )
        distance = [38.2, 23.3, 3.0, 7.6, 110.0, 90.6, 20.6, 18.9, 36.6, 38.0, 47.4, 44.9, 190.0, 116.8, 137.5, 84.5]
        model = "B + C + D + B:D"
        found = analyze_experiment(runs, pd.Series(distance, name="y"), model=model, transform="log10")
        rows = {row["source"]: row for row in found["anova_table"]}
        printed = {"B": 0.60, "C": 1.11, "D": 0.99, "B:D": 0.53, "Residual": 0.19}
        assert {k: round(rows[k]["sum_sq"], 2) for k in printed} == printed
        assert round(rows["C"]["F"], 2) == 63.66
        natural = analyze_experiment(runs, pd.Series(distance, name="y"), model=model, transform="log")
        assert natural["anova_table"][0]["F"] == pytest.approx(rows["B"]["F"])  # the two logs test alike


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_unknown_analysis_type_raises(self) -> None:
        """Verify unknown analysis type raises ValueError."""
        df = _two_factor_data()
        with pytest.raises(ValueError, match="Unknown analysis_type"):
            analyze_experiment(df, response_column="y", analysis_type="bogus")

    def test_missing_response_column_raises(self) -> None:
        """Verify missing response column raises ValueError."""
        df = _two_factor_data()
        with pytest.raises(ValueError, match="not found"):
            analyze_experiment(df, response_column="missing")

    def test_no_response_arg_raises(self) -> None:
        """Verify omitting response argument raises ValueError."""
        df = pd.DataFrame({"A": [-1, 1], "B": [-1, 1]})
        with pytest.raises(ValueError, match="Must provide"):
            analyze_experiment(df)


# ---------------------------------------------------------------------------
# Responses as separate argument
# ---------------------------------------------------------------------------


class TestSeparateResponses:
    def test_responses_as_series(self) -> None:
        """Verify responses can be passed as a separate Series."""
        df = pd.DataFrame({"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1]})
        y = pd.Series([28, 36, 18, 31], name="y")
        result = analyze_experiment(df, responses=y, analysis_type="coefficients")
        assert "coefficients" in result

    def test_responses_as_dataframe(self) -> None:
        """Verify responses can be passed as a separate DataFrame."""
        df = pd.DataFrame({"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1]})
        y = pd.DataFrame({"y": [28, 36, 18, 31]})
        result = analyze_experiment(df, responses=y, analysis_type="coefficients")
        assert "coefficients" in result


def test_analyze_experiment_ignores_runorder_and_block_columns() -> None:
    """RunOrder / Block bookkeeping columns must not become model factors.

    A DesignResult frame carries a "RunOrder" (and optionally "Block") column;
    when the whole frame is passed with the response joined, these must not be
    crossed with the factors. RunOrder is dropped; the blocks enter once, as a
    fixed-effect contrast, never in an interaction.
    """
    df = pd.DataFrame(
        {
            "RunOrder": [1, 2, 3, 4, 5, 6, 7, 8],
            "Block": [1, 1, 1, 1, 2, 2, 2, 2],
            "A": [-1, 1, -1, 1, -1, 1, -1, 1],
            "B": [-1, -1, 1, 1, -1, -1, 1, 1],
            "y": [10, 14, 8, 12, 11, 15, 9, 13],
        }
    )
    res = analyze_experiment(df, response_column="y", model="interactions", analysis_type=["coefficients"])
    terms = [c["term"] for c in res["coefficients"]]
    assert not any("RunOrder" in t for t in terms)
    assert [t for t in terms if "Block" in t] == ["Block1"]
    # The real factors and their interaction are still present.
    assert "A" in terms
    assert "B" in terms
    assert "A:B" in terms


def test_a_response_named_yield_is_analysed() -> None:
    """'yield' is the commonest response in chemistry and a Python keyword, which patsy cannot name."""
    from process_improve.experiments import analyze_experiment

    rng = np.random.default_rng(0)
    x = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1], [0, 0], [0, 0]], dtype=float)
    data = pd.DataFrame(x, columns=["A", "B"])
    data["yield"] = 50 + 3 * x[:, 0] - 2 * x[:, 1] + rng.normal(0, 0.1, len(x))
    out = analyze_experiment(data, response_column="yield", model="main_effects", analysis_type=["coefficients"])
    assert out["model_summary"]["formula"].startswith("yield ~")
    coefficients = {c["term"]: c["coefficient"] for c in out["coefficients"]}
    assert coefficients["A"] == pytest.approx(3, abs=0.2)


@pytest.mark.parametrize("name", ["I", "C", "Q"])
def test_a_response_named_as_a_patsy_function_is_analysed(name) -> None:
    """Box and Draper's Exercise 7.9 names its responses I, II and III; a column named I hides patsy's I()."""
    from process_improve.experiments import analyze_experiment

    x = np.array([[a, b] for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)])
    data = pd.DataFrame(x, columns=["A", "B"])
    data[name] = 10 + 2 * x[:, 0] - x[:, 1] + 3 * x[:, 0] ** 2
    out = analyze_experiment(data, response_column=name, model="quadratic", analysis_type=["coefficients"])
    assert out["model_summary"]["formula"].startswith(f"{name} ~")
    coefficients = {c["term"]: c["coefficient"] for c in out["coefficients"]}
    assert coefficients["I(A ** 2)"] == pytest.approx(3)


def test_a_factor_named_with_a_keyword_raises_clearly() -> None:
    from process_improve.experiments import analyze_experiment

    data = pd.DataFrame({"lambda": [-1.0, 1.0, -1.0, 1.0], "y": [1.0, 2.0, 1.5, 2.5]})
    with pytest.raises(ValueError, match=r"keyword.*for example to 'lambda_'"):
        analyze_experiment(data, response_column="y", model="main_effects")


def _named(value: object, old: str, new: str) -> object:
    """Rename the factor ``old`` to ``new`` wherever it stands as a name of its own in a result."""
    if isinstance(value, str):
        return re.sub(rf"(?<![\w.]){re.escape(old)}(?!\w)", new, value)
    if isinstance(value, dict):
        return {_named(key, old, new): _named(entry, old, new) for key, entry in value.items()}
    if isinstance(value, list):
        return [_named(entry, old, new) for entry in value]
    return value


#: Every analysis that a design without whole plots or a count response can run.
_EVERY_LEAST_SQUARES_ANALYSIS = [
    "anova",
    "effects",
    "coefficients",
    "significance",
    "residual_diagnostics",
    "lack_of_fit",
    "curvature_test",
    "model_selection",
    "box_cox",
    "lenth_method",
    "confidence_intervals",
    "prediction",
    "confirmation_test",
]


def _box_behnken_analysis(names: list[str], model: str, coding: object = "auto") -> dict:
    """Analyze one Box-Behnken design, its first factor curved, under the factor names given."""
    from process_improve.experiments import analyze_experiment

    factors = [Factor(name=n, low=-1, high=1) for n in ("A", "B", "C")]
    runs = generate_design(factors, design_type="box_behnken", n_center_points=3, random_state=1).design
    runs = runs[["A", "B", "C"]].reset_index(drop=True)
    noise = np.random.default_rng(1).normal(0, 0.3, len(runs))
    y = 15 + 2 * runs["A"] - runs["B"] + 0.5 * runs["A"] * runs["B"] - 1.5 * runs["A"] ** 2 + noise
    data = runs.set_axis(names, axis=1).assign(y=y)
    new_points = pd.DataFrame([[0.1, 0.2, 0.0]], columns=names)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the same warnings come from both namings
        return analyze_experiment(
            data,
            response_column="y",
            model=model.format(*names),
            analysis_type=_EVERY_LEAST_SQUARES_ANALYSIS,
            coding=coding,
            new_points=new_points,
            observed_at_new=[15.0],
        )


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("quadratic", id="quadratic"),
        pytest.param("y ~ {0} * {1} + {2} + I({0} ** 2)", id="formula"),
        pytest.param("{0} + {1} + {2} + {0}:{1} + I({0} ** 2) + I({1} ** 2)", id="right-hand-side"),
    ],
)
def test_a_factor_named_i_is_analysed_as_the_same_factor_named_otherwise(model: str) -> None:
    """A factor named I hides patsy's I() in every square term; it is fitted under a stand-in, reported as I (#986)."""
    named_i = _box_behnken_analysis(["I", "B", "C"], model)
    named_x = _box_behnken_analysis(["X", "B", "C"], model)
    assert named_i == _named(named_x, "X", "I")
    assert "I(I ** 2)" in [row["term"] for row in named_i["coefficients"]]
    assert named_i["factor_names"] == ["I", "B", "C"]


def test_a_factor_named_i_beside_one_named_i_underscore_keeps_each_name() -> None:
    """The stand-in for I is I_2 when a factor is named I_, which keeps its own name; ranges are given by real name."""
    coding = {"I": {"low": -2.0, "high": 2.0}, "I_": {"low": -1.0, "high": 1.0}}
    named_i = _box_behnken_analysis(["I", "I_", "C"], "quadratic", coding=coding)
    named_x = _box_behnken_analysis(["X", "W", "C"], "quadratic", coding={"X": coding["I"], "W": coding["I_"]})
    assert named_i == _named(_named(named_x, "W", "I_"), "X", "I")
    assert {"I", "I_", "I:I_", "I(I ** 2)", "I(I_ ** 2)"} <= {row["term"] for row in named_i["coefficients"]}


def test_the_stand_in_for_a_factor_is_not_the_name_of_the_response() -> None:
    """With the response named I_, the factor I is fitted as I_2, not as a second column I_."""
    from process_improve.experiments import analyze_experiment

    axial = 2**0.5
    x = np.array([-1, 1, -1, 1, 0, 0, 0, -axial, axial, 0, 0])
    z = np.array([-1, -1, 1, 1, 0, 0, 0, 0, 0, -axial, axial])
    data = pd.DataFrame({"I": x, "P": z, "I_": 5 + x - x**2 + z + np.random.default_rng(0).normal(0, 0.1, len(x))})
    out = analyze_experiment(data, response_column="I_", model="quadratic", analysis_type="coefficients")
    assert out["model_summary"]["formula"] == "I_ ~ (I + P) ** 2 + I(I ** 2) + I(P ** 2)"
    assert out["coefficients"][4]["term"] == "I(I ** 2)"
    assert out["coefficients"][4]["coefficient"] == pytest.approx(-1, abs=0.1)


def test_refused_column_names_come_with_a_rename_that_fits() -> None:
    """The rename map in the error, pasted into ``DataFrame.rename``, gives names the model takes."""
    from process_improve.experiments import analyze_experiment

    data = pd.DataFrame(
        {"Water %": [-1.0, 1.0, -1.0, 1.0], "Temp (°C)": [-1.0, -1.0, 1.0, 1.0], "y": [1.0, 2.0, 1.5, 2.5]}
    )
    with pytest.raises(ValueError, match=r"Rename them") as refusal:
        analyze_experiment(data, response_column="y", model="main_effects")
    renames = ast.literal_eval(re.search(r"columns=(\{.*\})\)\.$", str(refusal.value)).group(1))
    result = analyze_experiment(
        data.rename(columns=renames), response_column="y", model="main_effects", analysis_type="coefficients"
    )
    assert [row["term"] for row in result["coefficients"]] == ["Intercept", "Water_pct", "Temp_deg_C"]


# ---------------------------------------------------------------------------
# Review findings: statistics checked against the textbook definitions
# ---------------------------------------------------------------------------


def _full_factorial(k: int, replicates: int = 1) -> np.ndarray:
    """Two-level full factorial in coded units, stacked ``replicates`` times."""
    return np.vstack([np.array(list(itertools.product([-1.0, 1.0], repeat=k)))] * replicates)


class TestEffectsCoding:
    """Effects are the change from the low to the high level, whatever units the factors are in."""

    def test_categorical_factor_effect_is_the_difference_of_level_means(self) -> None:
        df = pd.DataFrame({"A": [-1, 1, -1, 1], "B": ["lo", "lo", "hi", "hi"], "y": [28.0, 36.0, 18.0, 31.0]})
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="effects")
        coding = result["effects_coding"]["B"]
        high = df.y[coding["high"] == df.B].mean()
        low = df.y[coding["low"] == df.B].mean()
        assert result["effects"]["B"] == pytest.approx(high - low)
        assert abs(result["effects"]["B"]) == pytest.approx(7.5)

    def test_actual_unit_factor_effect_is_slope_times_range(self) -> None:
        df = pd.DataFrame({"A": [150, 170, 150, 170], "B": [-1, -1, 1, 1], "y": [28.0, 36.0, 18.0, 31.0]})
        result = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="effects")
        assert result["effects"]["A"] == pytest.approx(10.5)  # mean at 170 minus mean at 150
        assert result["effects"]["B"] == pytest.approx(-7.5)
        assert result["effects_coding"] == {"A": {"low": 150.0, "high": 170.0}}

    def test_lenth_uses_the_same_coded_effects(self) -> None:
        x = _full_factorial(3)
        df = pd.DataFrame(x * 10 + 100, columns=list("ABC"))  # actual units 90 and 110
        df["y"] = 50 + 4 * x[:, 0] + np.array([0.1, -0.2, 0.3, 0.0, -0.1, 0.2, -0.3, 0.1])
        lenth = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="lenth_method")
        effects = {e["term"]: e["effect"] for e in lenth["lenth_method"]["effects"]}
        assert effects["A"] == pytest.approx(8.0, abs=0.2)

    @pytest.mark.parametrize("scale", [1.0, 10.0])
    def test_a_square_is_its_coefficient_not_twice_it(self, scale: float) -> None:
        """The square's column runs from 0 to 1, so its effect is the coefficient itself (#513).

        A main effect still is twice its coefficient: the change from the low to the high
        level. ``scale`` puts A in actual units (10, 20, 30), coded to -1, 0, +1 first.
        """
        x = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)))
        noise = np.array([0.05, -0.02, 0.01, -0.04, 0.03, 0.0, -0.01, 0.02, -0.03])
        df = pd.DataFrame({"A": 20 + scale * x[:, 0] if scale != 1.0 else x[:, 0], "B": x[:, 1]})
        df["y"] = 10 + 2 * x[:, 0] + 0.5 * x[:, 1] + 3 * x[:, 0] ** 2 + noise
        for analysis in ("effects", "lenth_method"):
            result = analyze_experiment(df, response_column="y", model="quadratic", analysis_type=analysis)
            effects = (
                result["effects"]
                if analysis == "effects"
                else {e["term"]: e["effect"] for e in result["lenth_method"]["effects"]}
            )
            square = next(term for term in effects if "A ** 2" in term)
            assert effects[square] == pytest.approx(3.0, abs=0.1)
            assert effects["A"] == pytest.approx(4.0, abs=0.1)

    def test_a_three_level_categorical_has_no_single_effect(self) -> None:
        df = pd.DataFrame({"A": [-1, 1] * 3, "M": ["a", "a", "b", "b", "c", "c"], "y": [1.0, 2, 3, 4, 5, 7]})
        with pytest.raises(ValueError, match="two-level"):
            analyze_experiment(df, response_column="y", model="main_effects", analysis_type="effects")


class TestBlocks:
    """A Block column enters the model as a fixed effect (Montgomery, DAE chapter 7)."""

    @staticmethod
    def _blocked() -> pd.DataFrame:
        x = _full_factorial(3, replicates=2)
        df = pd.DataFrame(x, columns=list("ABC"))
        df["Block"] = [1] * 8 + [2] * 8
        rng = np.random.default_rng(0)
        df["y"] = 20 + 1.0 * df.A + 0.6 * df.B + np.where(df.Block == 2, 6.0, 0.0) + 0.5 * rng.standard_normal(16)
        return df

    def test_block_variation_is_removed_from_the_error(self) -> None:
        result = analyze_experiment(
            self._blocked(), response_column="y", model="main_effects", analysis_type=["anova", "significance"]
        )
        rows = {r["source"]: r for r in result["anova_table"]}
        assert rows["Block"]["df"] == 1
        assert rows["Block"]["p_value"] < 1e-6
        assert sum(r["df"] for r in result["anova_table"]) == 15
        assert set(result["significant_terms"]) == {"A", "B"}

    def test_three_blocks_are_one_anova_row_with_two_df(self) -> None:
        df = pd.DataFrame(_full_factorial(2, replicates=3), columns=["A", "B"])
        df["Block"] = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
        df["y"] = 10 + 2 * df.A + df.Block.map({"a": 0.0, "b": 3.0, "c": -1.0}) + np.linspace(-0.2, 0.2, 12)
        rows = {
            r["source"]: r for r in analyze_experiment(df, response_column="y", model="main_effects")["anova_table"]
        }
        assert rows["Block"]["df"] == 2
        assert sum(r["df"] for r in rows.values()) == 11

    def test_prediction_without_a_block_is_for_the_average_block(self) -> None:
        df = self._blocked()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            analysis_type="prediction",
            new_points=pd.DataFrame({"A": [0.0], "B": [0.0], "C": [0.0]}),
        )
        assert result["predictions"][0]["predicted"] == pytest.approx(df.y.mean())

    def test_prediction_in_a_named_block_is_for_that_block(self) -> None:
        """Each block is a whole 2^2 factorial, so at its center a block's prediction is the average of its runs."""
        df = pd.DataFrame(_full_factorial(2, replicates=3), columns=["A", "B"])
        df["Block"] = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
        df["y"] = 10 + 2 * df.A + df.Block.map({"a": 0.0, "b": 3.0, "c": -1.0}) + np.linspace(-0.2, 0.2, 12)
        points = pd.DataFrame({"A": [0.0] * 4, "B": [0.0] * 4, "Block": ["a", "b", "c", None]})
        for model in ("main_effects", "y ~ Block + A + B"):
            found = analyze_experiment(
                df, response_column="y", model=model, analysis_type="prediction", new_points=points
            )
            predicted = [p["predicted"] for p in found["predictions"]]
            block_means = df.groupby("Block")["y"].mean()
            assert predicted == pytest.approx([*block_means[["a", "b", "c"]], df.y.mean()]), model

    def test_prediction_in_a_block_the_runs_do_not_have_is_refused(self) -> None:
        points = pd.DataFrame({"A": [0.0], "B": [0.0], "C": [0.0], "Block": [3]})
        with pytest.raises(ValueError, match=r"names the blocks \['3'\], which the runs do not have"):
            analyze_experiment(
                self._blocked(),
                response_column="y",
                model="main_effects",
                analysis_type="prediction",
                new_points=points,
            )

    def test_an_explicit_formula_naming_block_fits_it_as_a_named_model_does(self) -> None:
        df = self._blocked()
        types = ["coefficients", "anova", "effects"]
        named = analyze_experiment(df, response_column="y", model="main_effects", analysis_type=types)
        explicit = analyze_experiment(df, response_column="y", model="y ~ Block + A + B + C", analysis_type=types)
        assert {c["term"]: c["coefficient"] for c in explicit["coefficients"]} == pytest.approx(
            {c["term"]: c["coefficient"] for c in named["coefficients"]}
        )
        assert [(r["source"], r["df"]) for r in explicit["anova_table"]] == [
            (r["source"], r["df"]) for r in named["anova_table"]
        ]
        assert set(explicit["effects"]) == {"A", "B", "C"}

    def test_three_blocks_named_in_a_formula_are_one_factor_not_a_number(self) -> None:
        df = pd.DataFrame(_full_factorial(2, replicates=3), columns=["A", "B"])
        df["Block"] = [1] * 4 + [2] * 4 + [3] * 4
        df["y"] = 10 + 2 * df.A + df.Block.map({1: 0.0, 2: 3.0, 3: -1.0}) + np.linspace(-0.2, 0.2, 12)
        rows = {
            r["source"]: r for r in analyze_experiment(df, response_column="y", model="Block + A + B")["anova_table"]
        }
        assert rows["Block"]["df"] == 2  # a straight line through the labels 1, 2, 3 would have one
        assert sum(r["df"] for r in rows.values()) == 11

    def test_an_explicit_formula_without_block_warns_that_blocks_are_not_modelled(self) -> None:
        with pytest.warns(UserWarning, match="blocks are not added to an explicit formula"):
            analyze_experiment(self._blocked(), response_column="y", model="A + B")

    def test_a_mixture_model_warns_that_blocks_are_not_modelled(self) -> None:
        df = pd.DataFrame(
            [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)] * 2,
            columns=["x1", "x2", "x3"],
        )
        df["Block"] = [1] * 6 + [2] * 6
        df["y"] = 10 * df.x1 + 12 * df.x2 + 8 * df.x3 + np.arange(12) * 0.01
        with pytest.warns(UserWarning, match="blocks are not added"):
            analyze_experiment(df, response_column="y", model="scheffe_linear")

    @pytest.mark.parametrize("block", ["Block", "C(Block)", "C(Block, Sum)", "C(Block, Treatment(1))"])
    def test_pure_error_is_within_blocks_however_the_formula_writes_the_block(self, block: str) -> None:
        """Box and Draper (2007), exercise 7.12: a central composite design in two blocks (#968).

        The center runs 80, 81, 79 and 71, 69, 70 give 2 + 2 = 4 on 4 df within blocks; pooled
        across blocks they gave 154 on 5 df, more than the residual, and a negative lack of fit.
        """
        r2 = np.sqrt(2)
        runs = pd.DataFrame(
            {
                "Block": [1] * 7 + [2] * 7,
                "x1": [-1, 1, -1, 1, 0, 0, 0, -r2, r2, 0, 0, 0, 0, 0],
                "x2": [-1, -1, 1, 1, 0, 0, 0, 0, 0, -r2, r2, 0, 0, 0],
                "y": [73, 85, 83, 79, 80, 81, 79, 67, 73, 69, 71, 71, 69, 70],
            }
        )
        model = f"y ~ {block} + x1 + x2 + I(x1 ** 2) + I(x2 ** 2) + x1:x2"
        lof = analyze_experiment(runs, response_column="y", model=model, analysis_type="lack_of_fit")["lack_of_fit"]
        assert (lof["ss_pure_error"], lof["df_pure_error"]) == (pytest.approx(4.0), 4)
        assert (lof["ss_lack_of_fit"], lof["df_lack_of_fit"]) == (pytest.approx(0.201, abs=5e-4), 3)

    @pytest.mark.dataset
    def test_pure_error_within_blocks_with_a_treatment_coded_block(self) -> None:
        """Box and Draper (2007), exercise 11.20 (answer p. 703): pure error 227 on 5 df, lack of fit 2,198 on 6."""
        catalogue = resources.files("process_improve.datasets.experiments") / "reference_catalogue"
        entry = next(
            e
            for e in json.loads((catalogue / "box-draper-2007.json").read_text(encoding="utf-8"))["experiments"]
            if e["name"] == "box-draper-11-ex-11-20-rubber-tensile-strength"
        )
        runs = pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"]).drop(columns="Run")
        runs["Block"] = runs["Block"].astype(int)
        squares = " + ".join(f"I(x{i} ** 2)" for i in range(1, 6))
        model = f"y ~ C(Block, Treatment(1)) + (x1 + x2 + x3 + x4 + x5) ** 2 + {squares}"
        lof = analyze_experiment(runs, response_column="y", model=model, analysis_type="lack_of_fit")["lack_of_fit"]
        assert (lof["ss_pure_error"], lof["df_pure_error"]) == (pytest.approx(227.33, abs=0.01), 5)
        assert (lof["ss_lack_of_fit"], lof["df_lack_of_fit"]) == (pytest.approx(2198.5, abs=0.1), 6)

    def test_a_reference_level_written_as_a_string_names_the_integer_levels(self) -> None:
        """Blocks numbered 1 and 2 have the integer levels; ``Treatment('1')`` names a string (follow-up to #1043)."""
        message = (
            "C(Block, Treatment('1')) asks for the level '1', which column 'Block' does not have: its levels are "
            "[1, 2]. Write the level as the column holds it, as in C(Block, Treatment(1))."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            analyze_experiment(self._blocked(), response_column="y", model="y ~ C(Block, Treatment('1')) + A + B + C")

    def test_pure_error_above_the_residual_is_an_error_not_a_negative_lack_of_fit(self) -> None:
        """Replicates grouped across blocks that the model fits: the lack of fit would be below zero (#968)."""
        df = pd.DataFrame({"Block": [1, 1, 1, 2, 2, 2], "A": [-1, 0, 0, 1, 0, 0], "y": [5, 6, 7, 15, 16, 17]})
        fit = smf.ols("y ~ C(Block) + A", data=df).fit()
        lof = _run_lack_of_fit(fit, df, "y", factor_cols=["A"])["lack_of_fit"]
        assert set(lof) == {"error"}
        assert "pure-error sum of squares" in lof["error"]

    @staticmethod
    def _three_blocks(slopes: tuple[float, float, float] = (3.0, 3.0, 3.0)) -> tuple[pd.DataFrame, pd.Series]:
        """Return a 2^3 in each of three blocks that shift the response by 0, 5 and 1, with A's slope in each."""
        runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)) * 3, columns=list("ABD"))
        runs["Block"] = [1] * 8 + [2] * 8 + [3] * 8
        slope = runs.Block.map(dict(zip((1, 2, 3), slopes, strict=True)))
        shift = runs.Block.map({1: 0.0, 2: 5.0, 3: 1.0})
        noise = np.random.default_rng(0).normal(0, 0.3, 24)
        return runs, pd.Series(20 + slope * runs.A - 2 * runs.D + shift + noise, name="y")

    @pytest.mark.parametrize(
        "model", ["y ~ Block*A + B + D", "y ~ Block + A + Block:A + B + D", "y ~ (Block + A)**2 + B + D"]
    )
    def test_the_blocks_are_levels_wherever_the_formula_names_them(self, model: str) -> None:
        """``Block*A`` fitted the block's number, a line across three blocks; now it is ``C(Block)*A`` (#1236)."""
        runs, y = self._three_blocks()
        found = analyze_experiment(runs, y, model=model, analysis_type=["coefficients", "anova", "significance"])
        reference = smf.ols("y ~ C(Block, Sum) * A + B + D", data=runs.assign(y=y)).fit()
        assert found["model_summary"]["r_squared_adj"] == pytest.approx(reference.rsquared_adj)
        rows = {r["source"]: r for r in found["anova_table"]}
        assert (rows["Block"]["df"], rows["Block:A"]["df"]) == (2, 2), "one row for each, with the blocks' two df"
        assert rows["Block:A"]["p_value"] == pytest.approx(
            float(reference.f_test("C(Block, Sum)[S.1]:A = C(Block, Sum)[S.2]:A = 0").pvalue)
        )
        assert set(found["significant_terms"]) == {"A", "D"}, "a block term is design, not a finding"

    def test_a_slope_that_differs_between_blocks_is_found_and_predicted_in_its_block(self) -> None:
        runs, y = self._three_blocks(slopes=(5.0, 1.0, 3.0))
        new = pd.DataFrame([{"A": 1.0, "B": 0.0, "D": 0.0, "Block": 2}])
        found = analyze_experiment(runs, y, model="y ~ Block*A + B + D", analysis_type="prediction", new_points=new)
        reference = smf.ols("y ~ C(Block, Sum) * A + B + D", data=runs.assign(y=y)).fit()
        assert found["predictions"][0]["predicted"] == pytest.approx(float(reference.predict(new).iloc[0]))
        anova = {r["source"]: r for r in analyze_experiment(runs, y, model="y ~ Block*A + B + D")["anova_table"]}
        assert anova["Block:A"]["p_value"] < 1e-6

    def test_model_selection_scores_a_block_term_as_its_refit_does(self) -> None:
        """The formula it returns gave 0.72 on a refit where it reported 0.9975 (#1236): they now agree."""
        runs, y = self._three_blocks(slopes=(5.0, 1.0, 3.0))
        ms = analyze_experiment(runs, y, model="y ~ Block*A + B + D", analysis_type="model_selection")
        selected = ms["model_selection"]
        assert selected["selected_formula"] == "y ~ Block + Block:A + A + D"
        again = analyze_experiment(runs, y, model=selected["selected_formula"], analysis_type="coefficients")
        assert again["model_summary"]["r_squared_adj"] == pytest.approx(selected["r_squared_adj"])

    def test_c_block_is_left_to_patsy_and_a_block_inside_i_is_a_number(self) -> None:
        runs, y = self._three_blocks()
        named = analyze_experiment(runs, y, model="y ~ C(Block) + A + B + D", analysis_type="anova")["anova_table"]
        assert {r["source"]: r["df"] for r in named}["C(Block)"] == 2
        assert with_block_contrasts("I(Block * 2) + A", ["Block1", "Block2"]) == "I(Block * 2) + A"
        assert with_block_contrasts("0 + Block:A", ["Block1", "Block2"]) == "0 + (Block1 + Block2):A"


class TestTransformedResponse:
    """The model is fitted on the transformed response; every comparison is made on that scale."""

    @staticmethod
    def _lognormal() -> pd.DataFrame:
        rng = np.random.default_rng(2)
        x = _full_factorial(3, replicates=2)
        df = pd.DataFrame(x, columns=list("ABC"))
        df["y"] = np.exp(3 + 0.5 * x[:, 0] + 0.3 * x[:, 1] + 0.05 * rng.standard_normal(len(x)))
        return df

    def test_confirmation_run_at_the_true_mean_is_inside_the_interval(self) -> None:
        result = analyze_experiment(
            self._lognormal(),
            response_column="y",
            model="main_effects",
            transform="log",
            analysis_type=["prediction", "confirmation_test"],
            new_points=pd.DataFrame({"A": [1.0], "B": [1.0], "C": [0.0]}),
            observed_at_new=[float(np.exp(3.8))],
        )
        confirmation = result["confirmation_test"]
        assert confirmation["all_within_PI"] is True
        assert confirmation["results"][0]["observed_transformed"] == pytest.approx(3.8)
        assert confirmation["scale"] == "log of the response"
        assert result["prediction_scale"] == "log of the response"

    @pytest.mark.parametrize("transform", ["log", "log10", "sqrt", "inverse", "box_cox"])
    def test_a_prediction_is_put_back_in_the_response_units(self, transform: str) -> None:
        """The median is the prediction put back; each interval's ends are put back, low before high."""
        result = analyze_experiment(
            self._lognormal(),
            response_column="y",
            model="main_effects",
            transform=transform,
            analysis_type="prediction",
            new_points=pd.DataFrame({"A": [1.0], "B": [1.0], "C": [0.0]}),
        )
        record = result["predictions"][0]
        info = {"transform": transform, "box_cox_lambda": result["model_summary"].get("box_cox_lambda")}
        back = record["response_units"]
        assert back["median"] == pytest.approx(float(to_original_scale(record["predicted"], info)))
        if transform in ("log", "log10", "box_cox"):  # the scales on which this model is the true one
            assert back["median"] == pytest.approx(np.exp(3.8), rel=0.02), "the lognormal's median, exp(3 + 0.5 + 0.3)"
        for low, high in (("ci_low", "ci_high"), ("pi_low", "pi_high")):
            # an end is None where the interval is unbounded: 1/y's prediction interval can hold 0
            assert back[low] is None or back[low] < back["median"], low
            assert back[high] is None or back["median"] < back[high], high
            if None not in (back[low], back[high]):
                assert [back[low], back[high]] == pytest.approx(
                    sorted(to_original_scale([record[low], record[high]], info))
                )

    def test_an_untransformed_prediction_has_no_second_scale(self) -> None:
        result = analyze_experiment(
            self._lognormal(),
            response_column="y",
            model="main_effects",
            analysis_type="prediction",
            new_points=pd.DataFrame({"A": [1.0], "B": [1.0], "C": [0.0]}),
        )
        assert "response_units" not in result["predictions"][0]

    @pytest.mark.parametrize(
        ("transform", "lmbda"),
        [
            ("log", None),
            ("log10", None),
            ("sqrt", None),
            ("inverse", None),
            ("box_cox", 0.37),
            ("box_cox", -0.8),
            ("box_cox", 0.0),
        ],
    )
    def test_putting_back_undoes_the_transform(self, transform: str, lmbda: float | None) -> None:
        info = {"transform": transform, "box_cox_lambda": lmbda}
        y = np.array([0.2, 1.0, 3.5, 40.0])
        assert to_original_scale(to_model_scale(y, info), info) == pytest.approx(y)

    def test_an_end_past_the_transform_s_range_is_the_response_s_edge(self) -> None:
        """√y below 0 is y = 0; 1/y through 0 leaves y unbounded on the far side of the prediction."""
        root = _in_response_units(
            {"predicted": 1.0, "ci_low": 0.5, "ci_high": 1.5, "pi_low": -0.5, "pi_high": 2.5}, {"transform": "sqrt"}
        )
        assert (root["pi_low"], root["pi_high"]) == (0.0, 6.25)
        inverse = _in_response_units(
            {"predicted": 0.5, "ci_low": 0.25, "ci_high": 1.0, "pi_low": -0.5, "pi_high": 2.0},
            {"transform": "inverse"},
        )
        assert (inverse["median"], inverse["ci_low"], inverse["ci_high"]) == (2.0, 1.0, 4.0)
        assert (inverse["pi_low"], inverse["pi_high"]) == (0.5, None)

    def test_box_cox_lambda_is_reported_and_reused(self) -> None:
        result = analyze_experiment(
            self._lognormal(),
            response_column="y",
            model="main_effects",
            transform="box_cox",
            analysis_type="confirmation_test",
            new_points=pd.DataFrame({"A": [1.0], "B": [1.0], "C": [0.0]}),
            observed_at_new=[float(np.exp(3.8))],
        )
        lmbda = result["model_summary"]["box_cox_lambda"]
        assert result["model_summary"]["transform"] == "box_cox"
        assert result["confirmation_test"]["results"][0]["observed_transformed"] == pytest.approx(
            np.expm1(lmbda * 3.8) / lmbda
        )

    @pytest.mark.parametrize(
        ("transform", "values", "match"),
        [
            ("Log", [28.0, 36, 18, 31, 29, 27], "Unknown transform"),
            ("log", [28.0, 36, -18, 31, 29, 27], "positive"),
            ("log", [28.0, 0, 18, 31, 29, 27], "positive"),
            ("box_cox", [28.0, 36, -18, 31, 29, 27], "positive"),
            ("sqrt", [28.0, 36, -18, 31, 29, 27], "non-negative"),
        ],
    )
    def test_a_transform_that_cannot_apply_raises(self, transform: str, values: list[float], match: str) -> None:
        df = pd.DataFrame({"A": [-1, 1, -1, 1, 0, 0], "B": [-1, -1, 1, 1, 0, 0], "y": values})
        with pytest.raises(ValueError, match=match):
            analyze_experiment(df, response_column="y", model="main_effects", transform=transform)


class TestTransformsWithAChosenParameter:
    """A power, Box-Cox at a lambda given and its shifted family, and the angular transform (#801 F7)."""

    @staticmethod
    def _coefficients(result: dict[str, Any]) -> dict[str, float]:
        return {row["term"]: row["coefficient"] for row in result["coefficients"]}

    def test_a_chosen_power_fits_the_response_to_that_power(self) -> None:
        """Box and Draper Table 8.1 fits Y^(-1/2): the coefficients are those of a fit of y**-0.5."""
        df = TestTransformedResponse._lognormal()
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            transform=("power", -0.5),
            analysis_type=["coefficients", "prediction"],
            new_points=pd.DataFrame({"A": [1.0], "B": [1.0], "C": [0.0]}),
        )
        expected = smf.ols("z ~ A + B + C", data=df.assign(z=df["y"] ** -0.5)).fit().params
        assert self._coefficients(result)["A"] == pytest.approx(expected["A"])
        summary = result["model_summary"]
        assert (summary["transform"], summary["power_exponent"]) == ("power", -0.5)
        assert result["prediction_scale"] == "power(p=-0.5) of the response"

    def test_box_cox_at_a_chosen_lambda_is_that_power_rescaled(self) -> None:
        """Box-Cox at a lambda given is linear in y**lambda, so its tests are the power's.

        At the lambda Box-Cox chooses, it is the fit Box-Cox makes.
        """
        df = TestTransformedResponse._lognormal()

        def fit(transform: Any) -> dict[str, Any]:  # noqa: ANN401 - a name or a tuple
            return analyze_experiment(
                df,
                response_column="y",
                model="main_effects",
                transform=transform,
                analysis_type=["anova", "coefficients"],
            )

        tests = [
            [row["p_value"] for row in fit(t)["anova_table"] if row["source"] in ("A", "B", "C")]
            for t in (("power", 0.37), ("box_cox", 0.37))
        ]
        assert len(tests[0]) == 3
        assert tests[0] == pytest.approx(tests[1])
        chosen = fit("box_cox")
        lmbda = chosen["model_summary"]["box_cox_lambda"]
        assert self._coefficients(fit(("box_cox", lmbda))) == pytest.approx(self._coefficients(chosen))

    def test_the_shifted_family_transforms_the_response_plus_its_shift(self) -> None:
        """Box and Draper Eq. (8.4.7): (Y + lambda2) to the power lambda1, here as Box-Cox.

        The shift lets it fit a response with values below 0.
        """
        df = TestTransformedResponse._lognormal().assign(y=lambda d: d["y"] - 25.0)
        assert df["y"].min() < 0
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            transform=("box_cox", 0.5, 25.0),
            analysis_type=["coefficients", "prediction"],
            new_points=pd.DataFrame({"A": [1.0], "B": [1.0], "C": [0.0]}),
        )
        expected = smf.ols("z ~ A + B + C", data=df.assign(z=box_cox_transform(df["y"] + 25.0, 0.5))).fit().params
        assert self._coefficients(result)["A"] == pytest.approx(expected["A"])
        assert result["model_summary"]["box_cox_shift"] == 25.0
        assert result["prediction_scale"] == "box_cox(lambda=0.5, shift=25) of the response"
        record = result["predictions"][0]
        assert record["response_units"]["median"] == pytest.approx((0.5 * record["predicted"] + 1.0) ** 2 - 25.0)

    def test_the_angular_transform_takes_bartlett_s_values_at_the_ends(self) -> None:
        """Box and Draper Table 18.3: arcsin (m/n)^(1/2) in degrees, with 8.30 at m = 0 and 81.70 at m = n = 12."""
        info = {"transform": "angular", "angular_trials": 12}
        assert to_model_scale(np.array([0.0, 3.0, 6.0, 12.0]), info) == pytest.approx(
            [8.30, 30.0, 45.0, 81.70], abs=0.005
        )
        df = pd.DataFrame({"A": [-1, 1, -1, 1, 0, 0], "B": [-1, -1, 1, 1, 0, 0], "m": [0, 7, 3, 12, 6, 5]})
        result = analyze_experiment(
            df,
            response_column="m",
            model="main_effects",
            transform=("angular", 12),
            analysis_type=["coefficients", "prediction"],
            new_points=pd.DataFrame({"A": [0.0], "B": [0.0]}),
        )
        expected = smf.ols("z ~ A + B", data=df.assign(z=to_model_scale(df["m"].to_numpy(float), info))).fit().params
        assert self._coefficients(result)["B"] == pytest.approx(expected["B"])
        assert result["model_summary"]["angular_trials"] == 12
        assert result["prediction_scale"] == "angular(n=12) of the response, in degrees"

    @pytest.mark.parametrize(
        "info",
        [
            {"transform": "power", "power_exponent": -0.5},
            {"transform": "power", "power_exponent": 3.0},
            {"transform": "box_cox", "box_cox_lambda": 0.5, "box_cox_shift": 1.5},
            {"transform": "box_cox", "box_cox_lambda": 0.0, "box_cox_shift": 1.5},
        ],
    )
    def test_putting_back_undoes_the_transform(self, info: dict[str, Any]) -> None:
        y = np.array([0.2, 1.0, 3.5, 40.0])
        assert to_original_scale(to_model_scale(y, info), info) == pytest.approx(y)

    def test_an_angle_put_back_is_a_count_and_one_past_the_ends_is_the_end(self) -> None:
        info = {"transform": "angular", "angular_trials": 12}
        counts = np.array([1.0, 3.0, 6.0, 11.0])
        assert to_original_scale(to_model_scale(counts, info), info) == pytest.approx(counts)
        assert to_original_scale([-5.0, 95.0], info) == pytest.approx([0.0, 12.0])
        ends = to_original_scale(to_model_scale(np.array([0.0, 12.0]), info), info)
        assert ends == pytest.approx([0.25, 11.75]), "the ends come back as Bartlett's values"

    @pytest.mark.parametrize(
        ("info", "label"),
        [
            ({"transform": "power", "power_exponent": 0.5}, "power(y, p=0.5)"),
            (
                {"transform": "box_cox", "box_cox_lambda": 0.25, "box_cox_shift": 1.0},
                "box_cox(y, lambda=0.25, shift=1)",
            ),
            ({"transform": "angular", "angular_trials": 12}, "angular(y, n=12)"),
            ({"transform": "log"}, "log(y)"),
            ({"transform": None}, "y"),
        ],
    )
    def test_a_plot_names_the_response_with_the_transform_s_parameters(self, info: dict[str, Any], label: str) -> None:
        assert transform_label(info, "y") == label

    def test_an_end_past_a_negative_power_s_range_is_unbounded(self) -> None:
        """y**-1 through 0, as 1/y: the response is unbounded on the far side of the prediction."""
        record = {"predicted": 0.5, "ci_low": 0.25, "ci_high": 1.0, "pi_low": -0.5, "pi_high": 2.0}
        found = _in_response_units(record, {"transform": "power", "power_exponent": -1.0})
        assert (found["median"], found["ci_low"], found["ci_high"]) == (2.0, 1.0, 4.0)
        assert (found["pi_low"], found["pi_high"]) == (0.5, None)

    def test_a_chosen_lambda_is_not_chosen_from_the_runs_so_weights_may_go_with_it(self) -> None:
        df = TestTransformedResponse._lognormal().assign(w=lambda d: np.where(d["A"] > 0, 2.0, 1.0))
        result = analyze_experiment(
            df,
            response_column="y",
            model="main_effects",
            transform=("box_cox", 0.0),
            weights="w",
            analysis_type="coefficients",
        )
        expected = smf.wls("z ~ A + B + C", data=df.assign(z=np.log(df["y"])), weights=df["w"]).fit().params
        assert self._coefficients(result)["A"] == pytest.approx(expected["A"])

    @pytest.mark.parametrize(
        "transform",
        [
            ("power", 0),
            ("power",),
            ("power", float("nan")),
            ("power", True),
            ("power", "2"),
            ("power", 10**400),
            ("box_cox",),
            ("box_cox", 1.0, 2.0, 3.0),
            ("angular", 2.5),
            ("angular", 0),
            ("cube", 3),
            (),
            3,
        ],
    )
    def test_a_transform_not_written_as_one_of_the_forms_is_refused(self, transform: Any) -> None:  # noqa: ANN401
        df = TestTransformedResponse._lognormal()
        with pytest.raises(ValueError, match=r"^Unknown transform"):
            analyze_experiment(df, response_column="y", model="main_effects", transform=transform)

    @pytest.mark.parametrize(
        ("transform", "values", "match"),
        [
            (
                ("power", -1),
                [28.0, 36, 0, 31, 29, 27],
                r"^transform=\('power', -1\) needs every response to be positive",
            ),
            (("power", 0.5), [28.0, 36, -1, 31, 29, 27], "non-negative"),
            (("box_cox", 1.0, 2.0), [28.0, 36, -2, 31, 29, 27], r"plus the shift to be positive; it has values <= -2"),
            (("box_cox", 0.5), [28.0, 36, 0, 31, 29, 27], "positive"),
            (("angular", 30), [28.0, 36, 18, 31, 29, 27], "^transform=\\('angular', 30\\) is for counts out of 30"),
            (("angular", 40), [28.0, 36, -1, 31, 29, 27], "from 0 to 40"),
            (("angular", 12), [0.1, 0.5, 0.9, 0.2, 0.3, 0.4], "must be a whole number"),
            (("power", 2), [1e80, 2e80, 3e80, 1e80, 2e80, 3e80], "past what double precision holds"),
            (("power", 1e-320), [28.0, 36, 18, 31, 29, 27], "the runs come out all the same"),
            (("box_cox", -400), [28.0, 36, 20, 31, 29, 27], "the runs come out all the same"),
        ],
    )
    def test_a_response_outside_the_transform_s_domain_is_refused(
        self, transform: tuple[Any, ...], values: list[float], match: str
    ) -> None:
        df = pd.DataFrame({"A": [-1, 1, -1, 1, 0, 0], "B": [-1, -1, 1, 1, 0, 0], "y": values})
        with pytest.raises(ValueError, match=match):
            analyze_experiment(df, response_column="y", model="main_effects", transform=transform)


class TestCurvaturePureError:
    """Montgomery, DAE section 6.8: F = SS_curvature / MS_pure_error on (1, nC - 1) df."""

    @staticmethod
    def _example_6_6(shift: float = 0.0) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "A": [-1, 1, -1, 1, 0, 0, 0, 0, 0],
                "B": [-1, -1, 1, 1, 0, 0, 0, 0, 0],
                "y": [39.3, 40.9, 40.0, 41.5, *(np.array([40.3, 40.5, 40.7, 40.2, 40.6]) + shift)],
            }
        )

    def test_montgomery_example_6_6(self) -> None:
        result = analyze_experiment(self._example_6_6(), response_column="y", analysis_type="curvature_test")
        curvature = result["curvature_test"]
        assert curvature["ss_curvature"] == pytest.approx(0.0027, abs=1e-4)
        assert curvature["ms_pure_error"] == pytest.approx(0.043, abs=1e-4)
        assert curvature["df_pure_error"] == 4
        assert curvature["F_statistic"] == pytest.approx(0.063, abs=1e-3)
        assert curvature["significant"] is False

    def test_real_curvature_is_detected_whatever_the_model(self) -> None:
        df = self._example_6_6(shift=1.0)
        for model in ("main_effects", "interactions"):
            curvature = analyze_experiment(df, response_column="y", model=model, analysis_type="curvature_test")[
                "curvature_test"
            ]
            assert curvature["F_statistic"] == pytest.approx(55.36, abs=0.01)
            assert curvature["p_value"] == pytest.approx(0.00174, abs=1e-5)
            assert curvature["significant"] is True

    def test_significance_level_sets_the_flag(self) -> None:
        curvature = analyze_experiment(
            self._example_6_6(shift=1.0), response_column="y", analysis_type="curvature_test", significance_level=1e-4
        )["curvature_test"]
        assert curvature["significant"] is False
        assert curvature["significance_level"] == 1e-4


class TestMixtureAnalysis:
    """Cornell's yarn-elongation data (Experiments with Mixtures, 3rd ed., Table 2.3)."""

    @staticmethod
    def _yarn() -> pd.DataFrame:
        points = {
            (1, 0, 0): [11.0, 12.4],
            (0.5, 0.5, 0): [15.0, 14.8, 16.1],
            (0, 1, 0): [8.8, 10.0],
            (0, 0.5, 0.5): [10.0, 9.7, 11.8],
            (0, 0, 1): [16.8, 16.0],
            (0.5, 0, 0.5): [17.7, 16.4, 16.6],
        }
        return pd.DataFrame([(*p, y) for p, ys in points.items() for y in ys], columns=["x1", "x2", "x3", "y"])

    def test_cox_effects_include_the_blending_terms(self) -> None:
        # Fitted model 11.7 x1 + 9.4 x2 + 16.4 x3 + 19.0 x1x2 + 11.4 x1x3 - 9.6 x2x3: the response
        # change from the opposite face's midpoint to the vertex is 1.2, -7.5 and 1.1.
        result = analyze_experiment(
            self._yarn(), response_column="y", model="scheffe_quadratic", analysis_type="effects"
        )
        assert result["effects"] == pytest.approx({"x1": 1.2, "x2": -7.5, "x3": 1.1}, abs=1e-9)
        assert result["effect_range"] == {c: pytest.approx([0.0, 1.0]) for c in ("x1", "x2", "x3")}

    def test_the_default_model_for_mixture_data_is_scheffe(self) -> None:
        result = analyze_experiment(self._yarn(), response_column="y", analysis_type="anova")
        assert result["model_summary"]["model"] == "scheffe_quadratic"
        assert result["model_summary"]["rank_deficient"] is False
        assert result["anova_table"][0]["source"] == "Linear mixture"

    def test_notes_do_not_overwrite_each_other_and_inestimable_terms_are_listed(self) -> None:
        df = self._yarn()
        df = df[(df[["x1", "x2", "x3"]] > 0).sum(axis=1) == 1].iloc[:4]  # vertices only: x1:x2:x3 inestimable
        df = pd.concat([df, self._yarn().iloc[2:5], self._yarn().iloc[9:12], self._yarn().iloc[14:]], ignore_index=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = analyze_experiment(
                df,
                response_column="y",
                model="scheffe_special_cubic",
                analysis_type=["anova", "significance", "effects", "lenth_method"],
            )
        assert "linear blending terms are tested together" in result["anova_note"]
        assert "Cox direction" in result["effects_note"]
        assert "Lenth" in result["lenth_note"]
        assert "note" not in result
        assert result["not_estimable_terms"] == ["x1:x2:x3"]


class TestMixtureConstant:
    """A mixture model holds a constant on blends rounded for printing, and from a formula too (#964)."""

    SCHEFFE_QUADRATIC = "y ~ x1 + x2 + x3 + x1:x2 + x1:x3 + x2:x3 - 1"

    @staticmethod
    def _lattice(decimals: int | None = None) -> pd.DataFrame:
        """Return a {3, 2} lattice, its centroid and three axial blends; y = 10x1 + 12x2 + 8x3 + 6x1x2 - 4x1x3 + e."""
        third, sixth = 1 / 3, 1 / 6
        blends = np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0.5, 0.5, 0],
                [0.5, 0, 0.5],
                [0, 0.5, 0.5],
                [third, third, third],
                [2 * third, sixth, sixth],
                [sixth, 2 * third, sixth],
                [sixth, sixth, 2 * third],
            ]
        )
        x1, x2, x3 = blends.T
        y = 10 * x1 + 12 * x2 + 8 * x3 + 6 * x1 * x2 - 4 * x1 * x3 + np.random.default_rng(1).normal(0, 0.5, 10)
        shown = blends if decimals is None else blends.round(decimals)
        return pd.DataFrame(shown, columns=["x1", "x2", "x3"]).assign(y=y)

    @staticmethod
    def _fit(df: pd.DataFrame, model: str | None, **kwargs: object) -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return analyze_experiment(df, response_column="y", model=model, **kwargs)

    def test_rounded_blends_give_the_centred_summary_of_the_exact_blends(self) -> None:
        exact = self._fit(self._lattice(), "scheffe_quadratic")["model_summary"]
        with pytest.warns(UserWarning, match="not to 1 exactly"):
            rounded = analyze_experiment(self._lattice(3), response_column="y", model="scheffe_quadratic")
        summary = rounded["model_summary"]
        assert exact["df_model"] == summary["df_model"] == 5
        # The blends differ in the third decimal, and the residual sum of squares is small, so the
        # two agree to the rounding of the data and not further.
        assert summary["r_squared"] == pytest.approx(exact["r_squared"], abs=1e-3)
        assert summary["f_statistic"] == pytest.approx(exact["f_statistic"], rel=0.1)
        assert summary["ss_total"] == pytest.approx(exact["ss_total"])  # about the mean, not about zero

    def test_rounded_blends_are_mixture_data_by_default(self) -> None:
        assert self._fit(self._lattice(3), None)["model_summary"]["model"] == "scheffe_quadratic"

    def test_box_draper_table_16_1_with_the_centroid_printed_as_0_333(self) -> None:
        # Box and Draper (2007), Table 16.1: the centroid printed 0.333 sums to 0.999.
        df = pd.DataFrame(
            [
                [1, 0, 0, 10.9],
                [0, 1, 0, 14.4],
                [0, 0, 1, 2.0],
                [0.5, 0.5, 0, 11.6],
                [0.5, 0, 0.5, 6.9],
                [0, 0.5, 0.5, 8.7],
                [0.333, 0.333, 0.333, 8.9],
            ],
            columns=["x1", "x2", "x3", "y"],
        )
        printed = self._fit(df, "scheffe_linear")["model_summary"]
        exact = self._fit(df.where(df != 0.333, 1 / 3), "scheffe_linear")["model_summary"]
        assert round(printed["r_squared"], 3) == round(exact["r_squared"], 3) == 0.986
        assert printed["df_model"] == exact["df_model"] == 2
        assert round(exact["f_statistic"], 1) == 144.3
        assert printed["f_statistic"] == pytest.approx(exact["f_statistic"], rel=0.01)

    @pytest.mark.parametrize("decimals", [None, 3])
    def test_an_explicit_scheffe_formula_is_analysed_as_the_scheffe_model(self, decimals: int | None) -> None:
        df = self._lattice(decimals)
        analyses = ["anova", "significance", "effects", "lenth_method"]
        keyword = self._fit(df, "scheffe_quadratic", analysis_type=analyses)
        formula = self._fit(df, self.SCHEFFE_QUADRATIC, analysis_type=analyses)
        assert formula["anova_table"][0]["source"] == "Linear mixture"
        assert formula["anova_table"] == keyword["anova_table"]
        assert formula["effects"] == pytest.approx(keyword["effects"])
        assert formula["linear_blending_p_value"] == pytest.approx(keyword["linear_blending_p_value"])
        assert formula["lenth_method"] is None
        drop = {"formula", "model"}
        assert {k: v for k, v in formula["model_summary"].items() if k not in drop} == pytest.approx(
            {k: v for k, v in keyword["model_summary"].items() if k not in drop}
        )

    def test_a_formula_of_pseudo_components_tests_its_linear_blending_as_one_block(self) -> None:
        # Box and Draper (2007), Section 16.2, Snee's gasoline blends: x1 + x2 + x3 enter as one component.
        df = pd.DataFrame(
            {
                "x1": [0.25, 0.25, 0.25, 0.15, 0.25, 0.15, 0.15, 0.15, 0.20],
                "x2": [0.4, 0.4, 0.2, 0.4, 0.2, 0.2, 0.4, 0.2, 0.3],
                "x3": [0.10, 0.03, 0.10, 0.03, 0.03, 0.10, 0.10, 0.03, 0.065],
                "x4": [0.25, 0.32, 0.45, 0.42, 0.52, 0.55, 0.35, 0.62, 0.435],
                "y": [2.6, 2.0, 1.2, 1.7, 0.7, 0.7, 1.8, 0.2, 1.2],
            }
        )
        result = self._fit(df, "y ~ I(x1 + x2 + x3) + x4 - 1", analysis_type=["anova", "effects"])
        model_rows = [row for row in result["anova_table"] if row["source"] != "Residual"]
        assert [(row["source"], row["df"]) for row in model_rows] == [("Linear mixture", 1)]
        assert result["model_summary"]["df_model"] == 1
        assert set(result["effects"]) == {"x1", "x2", "x3", "x4"}

    def test_one_linear_blending_term_has_no_linear_mixture_row(self) -> None:
        # I(x1 + x2 + x3) is the constant itself: with one linear term there are no coefficients to compare.
        result = self._fit(self._lattice(), "y ~ I(x1 + x2 + x3) + x1:x2 + x1:x3 + x2:x3 - 1")
        sources = [row["source"] for row in result["anova_table"] if row["source"] != "Residual"]
        assert sources == ["x1:x2", "x1:x3", "x2:x3"]

    def test_a_scheffe_model_of_settings_that_do_not_sum_to_1_warns(self) -> None:
        df = self._lattice()
        df.loc[7, "x1"] = 0.75  # this blend sums to 1.083
        with pytest.warns(UserWarning, match="holds no constant"):
            analyze_experiment(df, response_column="y", model="scheffe_linear")

    @pytest.mark.parametrize("analysis", ["coefficients", "split_plot"])
    def test_an_explicit_scheffe_formula_keeps_its_coefficients_in_proportions(self, analysis: str) -> None:
        # #1094: coding="auto" coded each component from -1 to +1, as for a process factor.
        df = self._lattice().assign(WholePlot=[1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        keyword = self._fit(df, "scheffe_quadratic", analysis_type=analysis)
        formula = self._fit(df, self.SCHEFFE_QUADRATIC, analysis_type=analysis)
        shown, expected = (r["split_plot"] if analysis == "split_plot" else r for r in (formula, keyword))
        assert shown["coding"] == expected["coding"] == "actual"  # #1129: split_plot said "coded"
        assert "factor_coding" not in shown  # proportions are not to be recoded by optimize_responses
        if analysis == "coefficients":
            coefficients = {row["term"]: row["coefficient"] for row in formula["coefficients"]}
            assert coefficients == pytest.approx({row["term"]: row["coefficient"] for row in keyword["coefficients"]})
            with pytest.raises(ValueError, match="mixture model has no coded scale"):
                self._fit(df, self.SCHEFFE_QUADRATIC, analysis_type=analysis, coding="coded")

    def test_only_a_fit_without_an_intercept_is_tested_for_the_constant_its_terms_make_up(self) -> None:
        df = self._lattice(3)
        assert spans_constant(smf.ols(self.SCHEFFE_QUADRATIC, df).fit())
        assert not spans_constant(smf.ols("y ~ x1 + x2", df).fit())  # its constant is the intercept

    def test_model_selection_reports_the_fit_of_rounded_blends_about_the_mean(self) -> None:
        # #1094: the selected model was refitted without the constant, so R² was about zero.
        df = self._lattice(3)
        chosen = self._fit(df, "scheffe_quadratic", analysis_type="model_selection")["model_selection"]
        selected = self._fit(df, chosen["selected_formula"])["model_summary"]
        assert chosen["r_squared"] == pytest.approx(selected["r_squared"])
        assert chosen["r_squared_adj"] == pytest.approx(selected["r_squared_adj"])


class TestAliasChainsInTests:
    """Exactly aliased terms are tested once, so the ANOVA degrees of freedom add up to N - 1."""

    def test_replicated_half_fraction(self) -> None:
        x = _full_factorial(3)
        x = np.vstack([np.c_[x, x.prod(axis=1)]] * 2)  # 2^(4-1), D = ABC, twice
        rng = np.random.default_rng(3)
        df = pd.DataFrame(x, columns=list("ABCD"))
        df["y"] = 10 + 3 * x[:, 0] + 2 * x[:, 0] * x[:, 1] + rng.standard_normal(16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = analyze_experiment(df, response_column="y", analysis_type=["anova", "significance", "effects"])
        table = result["anova_table"]
        assert sum(r["df"] for r in table) == 15
        assert sum(r["sum_sq"] for r in table) == pytest.approx(((df.y - df.y.mean()) ** 2).sum())
        assert result["significant_terms"] == ["A", "A:B + C:D"]
        assert {r["source"] for r in table} - {"Residual"} == set(result["effects"])

    def test_anova_reports_its_sum_of_squares_type_and_mean_squares(self) -> None:
        result = analyze_experiment(_two_factor_with_center(), response_column="y", model="main_effects")
        assert result["anova_type"] == "II"
        for row in result["anova_table"]:
            assert row["mean_sq"] == pytest.approx(row["sum_sq"] / row["df"])


class TestSaturatedModel:
    def test_significance_and_residual_tests_say_there_is_no_error(self) -> None:
        df = pd.DataFrame(_full_factorial(3), columns=list("ABC"))
        df["y"] = [60, 72, 54, 68, 52, 83, 45, 80.0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = analyze_experiment(
                df, response_column="y", model="(A+B+C)**3", analysis_type=["significance", "residual_diagnostics"]
            )
        assert result["significant_terms"] == []
        assert len(result["not_estimable_terms"]) == 7
        assert "lenth_method" in result["significance_note"]
        diagnostics = result["residual_diagnostics"]
        assert diagnostics["shapiro_wilk"]["p_value"] is None
        assert diagnostics["breusch_pagan"]["p_value"] is None
        assert diagnostics["run_order"]["lag1_autocorrelation"] is None
        assert "no residual degrees of freedom" in diagnostics["note"]


class TestConstantVarianceTest:
    """The Breusch-Pagan p-value against the test's distribution on this design, not the large-sample one."""

    @staticmethod
    def _duplicated_cube() -> pd.DataFrame:
        return pd.DataFrame(np.vstack([_full_factorial(3)] * 2), columns=list("ABC"))

    @staticmethod
    def _p_value(runs: pd.DataFrame, rhs: str) -> float | None:
        return _run_residual_diagnostics(smf.ols(f"y ~ {rhs}", runs).fit())["residual_diagnostics"]["breusch_pagan"][
            "p_value"
        ]

    @pytest.mark.slow
    @pytest.mark.parametrize("rhs", ["(A + B + C)**2", "A + B"])
    def test_it_rejects_a_constant_variance_at_the_stated_rate(self, rhs: str) -> None:
        """In duplicate, the interactions model was found to have an uneven spread in a third of pure noise."""
        runs = self._duplicated_cube()

        def rejected(rng: np.random.Generator) -> bool:
            return self._p_value(runs.assign(y=rng.standard_normal(16)), rhs) < 0.05

        assert_rate(rejected, 0.05, draws=300)

    def test_a_spread_that_grows_with_a_factor_is_found(self) -> None:
        x = np.repeat([-1.0, 0.0, 1.0], 12)
        runs = pd.DataFrame({"x": x, "y": np.exp(1.5 * x) * np.random.default_rng(2).standard_normal(36)})
        assert self._p_value(runs, "x") < 0.01
        assert self._p_value(runs, "x") == self._p_value(runs, "x"), "the same design has the same reference"

    @pytest.mark.parametrize("seed", [83, 84, 85])
    def test_the_order_of_the_rows_does_not_change_the_p_value(self, seed: int) -> None:
        """The same 16 runs in another order gave 0.0449 to 0.0525: the noise went to other settings."""
        runs = self._duplicated_cube().assign(y=np.random.default_rng(seed).standard_normal(16))
        for order in range(5):
            shuffled = shuffle_rows(runs, seed=order)
            assert_unchanged(lambda table: self._p_value(table, "(A + B + C)**2"), runs, shuffled, rtol=0.0)

    def test_the_p_value_is_that_of_the_statistic_simulated_through_statsmodels(self) -> None:
        """Another simulation, of the statistic statsmodels gives, on a design that is not balanced.

        The reference has 200,000 draws, so what is left is the error of the package's own draws. It stops, a
        thousand draws at a time, once 400 statistics are as large; the two are compared at 4 standard errors
        of that count: 0.06 for a p-value near 0.5, 0.01 near 0.05. (At a fixed 0.05, with a reference of 2,000
        draws, one response in fifty failed by chance, and a p-value near the level could be 0.05 off.)
        """
        rng = np.random.default_rng(11)
        runs = pd.DataFrame(rng.uniform(-1, 1, (12, 2)), columns=["A", "B"]).assign(y=0.0)
        exog = smf.ols("y ~ A * B", runs).fit().model.exog
        basis = np.linalg.qr(exog)[0]

        def statistics(responses: np.ndarray) -> np.ndarray:
            squared = (responses - responses @ basis @ basis.T) ** 2
            centered = squared - squared.mean(axis=1, keepdims=True)
            return 12 * ((centered @ basis) ** 2).sum(axis=1) / (centered**2).sum(axis=1)

        some = rng.standard_normal((20, 12))
        assert statistics(some) == pytest.approx([het_breuschpagan(y - basis @ (basis.T @ y), exog)[0] for y in some])
        noise = statistics(rng.standard_normal((200_000, 12)))
        for seed in range(8):
            y = np.random.default_rng(seed).standard_normal(12)
            as_large = float(np.mean(noise >= statistics(y[None, :])[0]))
            draws = min(1000 * np.ceil(0.4 / as_large), 10_000)
            four_errors = 4 * np.sqrt(as_large * (1 - as_large) / draws)
            assert self._p_value(runs.assign(y=y), "A * B") == pytest.approx(as_large, abs=four_errors)

    @pytest.mark.parametrize("rhs", ["A * B * C", "(A + B + C)**3 - A:B:C + I(A * B * C)"])
    def test_a_model_of_every_setting_in_duplicate_cannot_be_tested(self, rhs: str) -> None:
        """The two residuals of a setting are +e and -e: their squares are fitted exactly, whatever the response."""
        runs = self._duplicated_cube().assign(y=np.random.default_rng(3).standard_normal(16))
        found = _run_residual_diagnostics(smf.ols(f"y ~ {rhs}", runs).fit())["residual_diagnostics"]
        assert found["breusch_pagan"] == {"statistic": None, "p_value": None}
        assert "same value whatever the responses" in found["note"]
        assert found["shapiro_wilk"]["p_value"] is not None

    def test_one_residual_degree_of_freedom_cannot_be_tested(self) -> None:
        """The interactions model of one 2^3 leaves one contrast: every residual has the same size."""
        runs = pd.DataFrame(_full_factorial(3), columns=list("ABC")).assign(y=[60, 72, 54, 68, 52, 83, 45, 80.0])
        assert self._p_value(runs, "(A + B + C)**2") is None


class TestLenthDefinition:
    """Lenth (1989): PSE trims strictly below 2.5 s0, and SME uses gamma = (1 + 0.95**(1/m)) / 2."""

    def test_pse_and_sme_match_lenth(self) -> None:
        x = _full_factorial(3)
        df = pd.DataFrame(x, columns=list("ABC"))
        effects = {"A": 1.0, "B": 1.0, "C": 1.0, "A:B": 2.0, "A:C": 2.0, "B:C": 2.0, "A:B:C": 8.0}
        df["y"] = sum(e / 2 * np.prod([df[f] for f in term.split(":")], axis=0) for term, e in effects.items())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lenth = analyze_experiment(df, response_column="y", model="(A+B+C)**3", analysis_type="lenth_method")[
                "lenth_method"
            ]
        # s0 = 1.5 * 2 = 3, so 8 > 2.5 s0 is trimmed: PSE = 1.5 * median(1, 1, 1, 2, 2, 2).
        assert lenth["PSE"] == pytest.approx(2.25)
        assert lenth["SME"] / lenth["PSE"] == pytest.approx(9.008, abs=1e-3)  # Lenth's table, m = 7

    def test_an_effect_exactly_at_the_cutoff_is_trimmed(self, monkeypatch) -> None:
        """The trim is strict (|c| < 2.5 s0), checked on exact effects.

        Fitted coefficients carry rounding noise, which decides the side of an effect placed
        exactly on the cut-off, so the boundary is tested with the coefficients given directly.
        """
        from types import SimpleNamespace

        from process_improve.experiments._analyses import lenth as lenth_module

        effects = pd.Series([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 7.5], index=["A", "B", "C", "A:B", "A:C", "B:C", "A:B:C"])
        estimable = SimpleNamespace(
            coefficients=effects / 2, spans=pd.Series(2.0, index=effects.index)
        )  # -1/+1 columns
        monkeypatch.setattr(lenth_module, "estimable_effects", lambda _fit: estimable)
        monkeypatch.setattr(lenth_module, "_rotation", lambda _fit, _blocks: None)  # orthogonal columns
        fit = SimpleNamespace(model=SimpleNamespace(endog=np.arange(8.0)), df_resid=0)  # a saturated fit of 8 runs
        out = lenth_module._run_lenth_method(fit)["lenth_method"]
        # s0 = 1.5 * 2 = 3, and 7.5 = 2.5 s0 exactly: not strictly below, so it is trimmed.
        assert out["PSE"] == 2.25


class TestReviewedInputs:
    def test_lack_of_fit_uses_the_significance_level(self) -> None:
        a = 1.414
        df = pd.DataFrame(
            {
                "A": [-1, 1, -1, 1, -a, a, 0, 0, 0, 0, 0, 0, 0],
                "B": [-1, -1, 1, 1, 0, 0, -a, a, 0, 0, 0, 0, 0],
                "y": [76.5, 78.0, 77.0, 79.5, 75.6, 78.4, 77.0, 78.5, 79.9, 80.3, 80.0, 79.7, 79.8],
            }
        )
        lof = analyze_experiment(
            df, response_column="y", model="main_effects", analysis_type="lack_of_fit", significance_level=1e-6
        )["lack_of_fit"]
        assert lof["p_value"] < 0.01
        assert lof["significant"] is False

    def test_missing_responses_are_dropped_before_every_analysis(self) -> None:
        a = 1.414
        df = pd.DataFrame(
            {
                "A": [-1, 1, -1, 1, -a, a, 0, 0, 0, 0, 0, 0, 0],
                "B": [-1, -1, 1, 1, 0, 0, -a, a, 0, 0, 0, 0, 0],
                "y": [76.5, 78.0, 77.0, 79.5, 75.6, 78.4, 77.0, 78.5, np.nan, 80.3, 80.0, 79.7, 79.8],
            }
        )
        with pytest.warns(UserWarning, match="1 run"):
            result = analyze_experiment(
                df, response_column="y", model="quadratic", analysis_type=["lack_of_fit", "model_selection"]
            )
        assert result["model_summary"]["n_obs"] == 12
        assert result["lack_of_fit"]["df_pure_error"] == 3
        assert result["lack_of_fit"]["df_lack_of_fit"] == 3
        assert np.isfinite(result["model_selection"]["criterion_value"])

    def test_confirmation_needs_one_observation_per_point(self) -> None:
        new = pd.DataFrame({"A": [0.5, -0.5], "B": [0.5, 0.0]})
        for observed in ([30.0], [30.0, 31.0, 99.0]):
            with pytest.raises(ValueError, match="one observation per new point"):
                analyze_experiment(
                    _two_factor_with_center(),
                    response_column="y",
                    model="main_effects",
                    analysis_type="confirmation_test",
                    new_points=new,
                    observed_at_new=observed,
                )

    def test_a_formula_for_another_response_raises(self) -> None:
        df = _two_factor_with_center().assign(z=[1.0, 2, 3, 4, 5, 6, 7])
        with pytest.raises(ValueError, match="response being analyzed is 'y'"):
            analyze_experiment(df, response_column="y", model="z ~ A + B")

    def test_a_formula_uses_only_the_columns_it_names(self) -> None:
        df = _two_factor_replicated().assign(z=np.arange(8.0))
        lof = analyze_experiment(df, response_column="y", model="y ~ A + B", analysis_type="lack_of_fit")["lack_of_fit"]
        assert lof["df_pure_error"] == 4  # replicates over A and B; z, not in the formula, does not split them

    def test_a_formula_may_name_a_keyword_response(self) -> None:
        df = _two_factor_with_center().rename(columns={"y": "yield"})
        result = analyze_experiment(df, response_column="yield", model="yield ~ A + B")
        assert result["model_summary"]["formula"] == "yield ~ A + B"

    def test_formula_term_cap(self) -> None:
        names = [chr(65 + i) for i in range(8)]
        rng = np.random.default_rng(0)
        df = pd.DataFrame(rng.choice([-1.0, 1.0], size=(32, 8)), columns=names)
        df["y"] = rng.standard_normal(32)
        with pytest.raises(ValueError, match="max_formula_terms"):
            analyze_experiment(df, response_column="y", model="(" + "+".join(names) + ")**8")

    def test_an_unnamed_series_takes_the_response_column_name(self) -> None:
        df = _two_factor_data()[["A", "B"]]
        series = pd.Series([28.0, 36, 18, 31])
        result = analyze_experiment(df, series, response_column="y", model="main_effects", analysis_type="effects")
        assert result["effects"]["A"] == pytest.approx(10.5)
        with pytest.raises(ValueError, match="unnamed Series"):
            analyze_experiment(df, series, analysis_type="effects")

    def test_quadratic_model_skips_squares_of_categorical_factors(self) -> None:
        df = pd.DataFrame({"A": [-1, 1, -1, 1, 0, 0], "M": ["a", "b", "a", "b", "a", "b"], "y": [1.0, 2, 3, 5, 2, 3]})
        result = analyze_experiment(df, response_column="y", model="quadratic")
        assert result["model_summary"]["formula"] == "y ~ (A + M) ** 2 + I(A ** 2)"


class TestBoxCoxProfile:
    """Box and Cox (1964): lambda maximizes the profile likelihood of the fitted model."""

    def test_additive_data_need_no_transform(self) -> None:
        rng = np.random.default_rng(1)
        x = _full_factorial(3, replicates=2)
        df = pd.DataFrame(x, columns=list("ABC"))
        df["y"] = 20 + 15 * x[:, 0] + 3 * x[:, 1] + 0.5 * rng.standard_normal(len(x))
        box_cox = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="box_cox")["box_cox"]
        assert box_cox["lambda"] == pytest.approx(0.977, abs=0.002)
        assert box_cox["lambda_ci"][0] < 1.0 < box_cox["lambda_ci"][1]
        assert box_cox["recommendation"].startswith("no transform")

    def test_multiplicative_data_recommend_a_log(self) -> None:
        df = TestTransformedResponse._lognormal()
        box_cox = analyze_experiment(df, response_column="y", model="main_effects", analysis_type="box_cox")["box_cox"]
        assert box_cox["lambda_ci"][0] < 0.0 < box_cox["lambda_ci"][1]
        assert box_cox["recommendation"] == "log transform"


class TestModelSelectionCriterion:
    """AICc of Hurvich and Tsai (1989), and Scheffe models searched without an intercept."""

    def test_aicc_counts_the_error_variance(self) -> None:
        import statsmodels.formula.api as smf

        from process_improve.experiments._analyses import model_selection as ms

        x = _full_factorial(3)
        df = pd.DataFrame(x, columns=list("ABC"))
        df["y"] = 5 + 2 * x[:, 0] + x[:, 1] + 0.3 * np.random.default_rng(0).standard_normal(8)
        score = ms._Scorer(df, df.y.to_numpy(), ms._candidate_terms(list("ABC"), "main_effects"), "aicc")
        for included in (frozenset({"A", "B"}), frozenset({"A", "B", "C"})):
            n, p = 8, 1 + len(included)
            ssr = smf.ols("y ~ " + " + ".join(sorted(included)), df).fit().ssr
            hurvich_tsai = n * np.log(ssr / n) + n * (n + p) / (n - p - 2) + n * np.log(2 * np.pi)
            assert score(included) == pytest.approx(hurvich_tsai)
        saturated = ms._Scorer(df, df.y.to_numpy(), ms._candidate_terms(list("ABC"), "interactions"), "aicc")
        assert saturated(frozenset({"A", "B", "C", "A:B", "A:C"})) == np.inf  # n - p - 2 = 0

    def test_scheffe_model_selection_keeps_the_linear_blending_terms_and_no_intercept(self) -> None:
        df = TestMixtureAnalysis._yarn()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = analyze_experiment(
                df, response_column="y", model="scheffe_quadratic", analysis_type="model_selection"
            )
        chosen = result["model_selection"]
        assert chosen["selected_formula"].startswith("y ~ -1 + x1 + x2 + x3")
        assert chosen["candidate_model"] == "scheffe_quadratic"
        assert "note" not in chosen
        assert chosen["n_terms"] == len(chosen["selected_terms"])

    @pytest.mark.dataset
    @pytest.mark.parametrize("lhs", ["y ~ ", ""])
    def test_a_mixture_formula_is_searched_over_its_own_blending_terms(self, lhs: str) -> None:
        """Kurotori's propellant (Box and Draper, Table 17.1) needs its special cubic term (#1129).

        The book's quadratic leaves a residual sum of squares of 0.037, its special cubic 0.0003, and
        the special cubic's z1z2 coefficient is -0.0063. The formula was searched as 'interactions',
        with an intercept the blends already make up and without the special cubic term: it selected
        ``y ~ 1``, with an R-squared of 0.
        """
        name = "box-draper-17-kurotori-propellant"
        (case,) = [e for e in reference_experiments("box-draper-2007") if e["name"] == name]
        runs = pd.DataFrame(case["runs"]["rows"], columns=case["runs"]["columns"])[["z1", "z2", "z3", "y"]]
        formula = lhs + "z1 + z2 + z3 + z1:z2 + z1:z3 + z2:z3 + z1:z2:z3 - 1"
        chosen = {}
        for model in ("scheffe_special_cubic", formula):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                warnings.filterwarnings("ignore", "The blends sum to", UserWarning)  # thirds printed to 5 decimals
                result = analyze_experiment(runs, response_column="y", model=model, analysis_type="model_selection")
            chosen[model] = result["model_selection"]
        explicit, keyword = chosen[formula], chosen["scheffe_special_cubic"]
        assert explicit["selected_terms"] == ["z1", "z2", "z3", "z1:z3", "z2:z3", "z1:z2:z3"]  # not z1:z2
        assert explicit["selected_formula"] == keyword["selected_formula"]
        assert explicit["selected_formula"] == "y ~ -1 + z1 + z2 + z3 + z1:z3 + z2:z3 + z1:z2:z3"
        assert explicit["candidate_model"] == formula
        assert "note" not in explicit
        assert explicit["n_terms"] == 6
        assert explicit["r_squared"] == pytest.approx(keyword["r_squared"])
        assert explicit["criterion_value"] == pytest.approx(keyword["criterion_value"])

    @staticmethod
    def _blends_at_two_temperatures() -> pd.DataFrame:
        """Return the 7 blends of the simplex-centroid design at T = -1 and +1, with x1 and x3 moving with T."""
        blends = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (1 / 3, 1 / 3, 1 / 3)]
        df = pd.DataFrame([(*b, T) for T in (-1.0, 1.0) for b in blends], columns=["x1", "x2", "x3", "T"])
        x1, x2, x3, temperature = (df[c] for c in ("x1", "x2", "x3", "T"))
        y = 10 * x1 + 20 * x2 + 15 * x3 + 8 * x1 * x2 + 3 * x1 * temperature - 2 * x3 * temperature
        return df.assign(y=y + 0.3 * np.random.default_rng(0).standard_normal(len(df)))

    @staticmethod
    def _selected(df: pd.DataFrame, model: str | None) -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the standard models fitted for model_summary are rank deficient here
            return analyze_experiment(df, response_column="y", model=model, analysis_type="model_selection")[
                "model_selection"
            ]

    @pytest.mark.parametrize(
        ("model", "selected"),
        [
            (None, "y ~ -1 + x1 + x2 + x3 + x1:x2 + x1:T + x3:T"),
            ("interactions", "y ~ -1 + x1 + x2 + x3 + x1:x2 + x1:T + x3:T"),
            (
                "y ~ -1 + x1 + x2 + x3 + x1:x2 + x1:x3 + x2:x3 + x1:T + x2:T + x3:T",
                "y ~ -1 + x1 + x2 + x3 + x1:x2 + x1:T + x3:T",
            ),
            ("main_effects", "y ~ -1 + x1 + x2 + x3"),
        ],
    )
    def test_mixture_process_data_are_searched_without_an_intercept(self, model: str | None, selected: str) -> None:
        """Components beside a process factor make up the intercept, as in a Scheffe model (#1169).

        The standard models are the mixture-process models of their order, whose process main
        effects enter through x1:T, x2:T and x3:T. They were searched with an intercept beside
        x1 + x2 + x3: main effects selected y ~ x1 + x2, with an R-squared of 0.725. The formula
        keeps its linear blending terms.
        """
        chosen = self._selected(self._blends_at_two_temperatures(), model)
        assert chosen["selected_formula"] == selected
        assert chosen["n_terms"] == len(chosen["selected_terms"])  # no intercept
        assert chosen["candidate_model"] == (model or "interactions")
        assert "note" not in chosen

    def test_a_formula_over_components_keeps_a_blend_whose_vertex_is_zero(self) -> None:
        """Every linear blending term stays in, as in a Scheffe model: x3 is the response at the x3 vertex (#1169).

        Searched with heredity, x3 left the model, which then said the response there is zero.
        """
        df = self._blends_at_two_temperatures()
        df = df.assign(y=df["y"] - 15 * df["x3"] + 2 * df["x3"] * df["T"])  # nothing at the x3 vertex
        chosen = self._selected(df, "y ~ -1 + x1 + x2 + x3 + x1:x2 + x1:T")
        assert chosen["selected_formula"] == "y ~ -1 + x1 + x2 + x3 + x1:x2 + x1:T"

    def test_quadratic_on_mixture_process_data_finds_the_blending_and_the_temperature_terms(self) -> None:
        """It selected y ~ x1 + x2 + T + x1:x2 + x1:T + x2:T, with an intercept and x2:T (#1155, #1169)."""
        df = self._blends_at_two_temperatures()
        chosen, interactions = self._selected(df, "quadratic"), self._selected(df, "interactions")
        assert chosen["selected_formula"].startswith("y ~ -1 + x1 + x2 + x3 + x1:x2 + x1:T + x3:T")
        assert chosen["direction"] == "backward"
        assert chosen["r_squared"] == pytest.approx(0.9971, abs=1e-4)
        assert chosen["criterion_value"] == pytest.approx(interactions["criterion_value"])

    def test_n_terms_counts_the_intercept_like_model_summary(self) -> None:
        result = analyze_experiment(
            _three_factor_data(), response_column="y", model="main_effects", analysis_type="model_selection"
        )
        chosen = result["model_selection"]
        assert chosen["n_terms"] == len(chosen["selected_terms"]) + 1


# ---------------------------------------------------------------------------
# Terms are tested at the center of the design, whatever the factors' units
# ---------------------------------------------------------------------------


class TestTestsAtTheCentre:
    """The ANOVA and the significance list do not depend on where the factors' units put zero."""

    CCD = np.array(
        [[-1, -1], [1, -1], [-1, 1], [1, 1], [-1.414, 0], [1.414, 0], [0, -1.414], [0, 1.414], [0, 0], [0, 0]]
    )

    def _ccd(self, T: np.ndarray) -> pd.DataFrame:
        x = self.CCD
        y = 60 + x[:, 0] + 2 * x[:, 1] - 3 * x[:, 0] ** 2 - x[:, 1] ** 2 + 0.8 * x[:, 0] * x[:, 1]
        return pd.DataFrame({"T": T, "P": x[:, 1], "y": y + np.random.default_rng(3).normal(0, 0.4, len(x))})

    @staticmethod
    def _anova(data: pd.DataFrame, model: str) -> dict[str, float]:
        table = analyze_experiment(data, response_column="y", model=model, analysis_type="anova")["anova_table"]
        return {row["source"]: row["p_value"] for row in table if row["p_value"] is not None}

    def test_a_quadratic_anova_is_the_same_in_any_units(self) -> None:
        """T's test is adjusted for T**2; measured from 0 degC that turns it into a test of the curvature."""
        coded = self._anova(self._ccd(self.CCD[:, 0]), "quadratic")
        for T in (175 + 25 * self.CCD[:, 0], 448.15 + 25 * self.CCD[:, 0]):
            assert self._anova(self._ccd(T), "quadratic") == pytest.approx(coded, rel=1e-6)
        as_given = smf.ols("y ~ T + P + T:P + I(T ** 2) + I(P ** 2)", data=self._ccd(175 + 25 * self.CCD[:, 0])).fit()
        p_as_given = sm.stats.anova_lm(as_given, typ=2)["PR(>F)"]
        assert coded["T"] == pytest.approx(0.0513, abs=1e-4)  # borderline at the center
        assert p_as_given["T"] == pytest.approx(p_as_given["I(T ** 2)"], rel=0.1)  # what was reported: T**2's

    def test_significance_agrees_with_the_anova_in_any_units(self) -> None:
        """With T in degC, P's slope was tested at 0 degC (p = 0.09) and P was left out."""
        kwargs = {"response_column": "y", "model": "y ~ T * P", "analysis_type": ["anova", "significance"]}
        for T in ([150.0, 200.0, 150.0, 200.0, 175.0, 175.0], [423.15, 473.15, 423.15, 473.15, 448.15, 448.15]):
            data = pd.DataFrame({"T": T, "P": [1, 1, 3, 3, 2, 2], "y": [10.0, 18.0, 13.0, 25.0, 16.0, 16.8]})
            result = analyze_experiment(data, **kwargs)
            assert result["significant_terms"] == ["T", "P", "T:P"]

    def test_a_model_that_coding_would_change_is_tested_as_given(self) -> None:
        """``T:P`` without ``P`` is a different model once P is centered, so it is not centered."""
        data = self._ccd(175 + 25 * self.CCD[:, 0])
        expected = sm.stats.anova_lm(smf.ols("y ~ T + T:P", data=data).fit(), typ=2)["PR(>F)"].dropna()
        assert self._anova(data, "y ~ T + T:P") == pytest.approx(expected.to_dict())

    @pytest.mark.parametrize("model", ["z1 + I(z2 - 0.2 * z1) - 1", "z1 - 1"])
    def test_an_i_term_that_mixes_factors_is_tested_as_given(self, model: str) -> None:
        """Box and Draper (2007) Table 3.6: z1 and z2 - 0.2 z1 are orthogonal, so SS(z1) = 12 in either model.

        Coding z2 to -1/+1 makes I(z2 - 0.2 * z1) a column no longer orthogonal to z1, with the
        same fitted values, and SS(z1) was 14.97 (#963).
        """
        data = pd.DataFrame({"z1": [1.0, 1, 1], "z2": [0.8, 0.2, -0.4], "y": [4.0, 1, 1]})
        result = analyze_experiment(
            data, response_column="y", model=model, analysis_type=["anova", "coefficients"], coding="actual"
        )
        table = {row["source"]: row["sum_sq"] for row in result["anova_table"]}
        assert table["z1"] == pytest.approx(12.0)
        if "I(" in model:
            assert table["I(z2 - 0.2 * z1)"] == pytest.approx(4.5)
            assert table["Residual"] == pytest.approx(1.5)
            assert _terms(result) == pytest.approx({"z1": 2.0, "I(z2 - 0.2 * z1)": 2.5})

    def test_units_too_unequal_for_floating_point_are_tested_coded(self) -> None:
        """A tiny span far from zero loses the fit's rank; the coded fit, which keeps it, is tested."""
        coded = self._anova(self._ccd(self.CCD[:, 0]), "quadratic")
        assert self._anova(self._ccd(1e6 + 0.01 * self.CCD[:, 0]), "quadratic") == pytest.approx(coded, rel=1e-4)

    def test_categorical_terms_keep_their_names(self) -> None:
        data = pd.DataFrame(
            {"T": [150.0, 200.0] * 4, "S": ["Dry"] * 4 + ["Wet"] * 4, "y": [10, 18, 11, 20, 14, 22, 15, 24.0]}
        )
        result = analyze_experiment(data, response_column="y", model="y ~ T * S", analysis_type="significance")
        assert result["significant_terms"] + result["not_significant_terms"] == ["S", "T", "T:S"], "as in the ANOVA"


class TestSignificanceWithLabels:
    """The significance analysis tests a term on average over the labels of a categorical factor, as the ANOVA does."""

    @staticmethod
    def _runs(slopes: dict[str, float]) -> pd.DataFrame:
        """T, P and one factor of labels, in duplicate: T's slope is given for each label."""
        rows = [(T, P, label) for _ in range(2) for T in (-1.0, 1.0) for P in (-1.0, 1.0) for label in slopes]
        runs = pd.DataFrame(rows, columns=["T", "P", "cat"])
        noise = np.random.default_rng(5).standard_normal(len(runs))
        return runs.assign(y=50 + runs["cat"].map(slopes) * runs["T"] + noise)

    @staticmethod
    def _lists(runs: pd.DataFrame, **options: object) -> dict:
        options = {"model": "interactions", "analysis_type": ["significance", "anova", "coefficients"], **options}
        return analyze_experiment(runs, response_column="y", **options)

    def test_the_verdict_on_a_slope_does_not_depend_on_which_label_sorts_first(self) -> None:
        """T has no effect at a and a large one at b: the test at the first label left T out, or not."""
        runs = self._runs({"a": 0.0, "b": 6.0})
        found = self._lists(runs)
        swapped = self._lists(runs.assign(cat=runs["cat"].map({"a": "b", "b": "a"})))
        assert found["significant_terms"] == swapped["significant_terms"] == ["T", "T:cat"]
        # A balanced design: the ANOVA's rows and the coefficients' t-tests are the same tests.
        assert found["significant_terms"] == [r["source"] for r in found["anova_table"] if (r["p_value"] or 1) < 0.05]
        p_values = {row["term"]: row["p_value"] for row in found["coefficients"]}
        assert [t for t in ("T", "P", "cat", "T:P", "T:cat", "P:cat") if p_values[t] < 0.05] == ["T", "T:cat"]

    @pytest.mark.parametrize(
        "model", ["interactions", "y ~ (T + P + cat)**2", "y ~ (T + P + C(cat, Treatment('c')))**2"]
    )
    def test_a_factor_of_three_labels_is_one_term(self, model: str) -> None:
        """One verdict on its two degrees of freedom, not one for each contrast with the first label."""
        runs = self._runs({"a": 0.0, "b": 3.0, "c": 6.0}).drop(index=[3, 10])  # not balanced: the tests are marginal
        found = self._lists(runs, model=model)
        name = "C(cat, Treatment('c'))" if "Treatment" in model else "cat"
        assert found["significant_terms"] == ["T", f"T:{name}"]
        assert set(found["not_significant_terms"]) == {name, "P", "T:P", f"P:{name}"}

    def test_a_factor_with_one_label_is_not_estimable_and_moves_no_other_verdict(self) -> None:
        """Its only column is the constant, so nothing of it is left to test; the other terms keep their verdicts."""
        runs = self._runs({"a": 0.0, "b": 6.0})
        found = self._lists(runs, model="y ~ T + P + cat", analysis_type="significance")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the fit says, rightly, that the model matrix has lost a rank
            options = {"model": "y ~ T + P + cat + site", "analysis_type": "significance"}
            beside = self._lists(runs.assign(site="north"), **options)
        assert beside["not_estimable_terms"] == ["site"]
        assert found["not_estimable_terms"] == []
        for key in ("significant_terms", "not_significant_terms"):
            assert beside[key] == found[key]

    def test_a_factor_of_labels_alone_without_a_constant_is_tested_on_every_label(self) -> None:
        """No other term reproduces any of it: the test is that every label's mean is zero, on three degrees of freedom.

        statsmodels' own F test is not this one: it finds the constant that the three columns add up to, and tests
        that the means are equal. The p-value here is worked out by hand.
        """
        runs = self._runs({"a": 0.0, "b": 3.0, "c": 6.0})  # each mean near 50
        found = self._lists(runs, model="y ~ 0 + cat", analysis_type="significance")
        assert (found["significant_terms"], found["not_estimable_terms"]) == (["cat"], [])
        quiet = runs.assign(y=np.random.default_rng(8).standard_normal(len(runs)))  # each mean near 0
        means = quiet.groupby("cat")["y"].transform("mean")
        explained, left = float((means**2).sum()), float(((quiet["y"] - means) ** 2).sum())
        p_value = stats.f.sf((explained / 3) / (left / (len(quiet) - 3)), 3, len(quiet) - 3)
        assert p_value > 0.05
        self._assert_p_value(quiet, "cat", p_value, model="y ~ 0 + cat", analysis_type="significance")

    def test_the_p_values_are_the_marginal_tests_under_sum_to_zero_contrasts(self) -> None:
        """The Type III table of the sum-coded model in statsmodels, on unbalanced runs, decides each term."""
        runs = self._runs({"a": 0.0, "b": 3.0, "c": 6.0}).drop(index=[3, 10])
        fit = smf.ols("y ~ (T + P + C(cat, Sum))**2", runs).fit()
        expected = sm.stats.anova_lm(fit, typ=3)["PR(>F)"].drop(["Intercept", "Residual"])
        for name, p_value in expected.items():
            term = name.replace("C(cat, Sum)", "cat")
            assert term in self._lists(runs, significance_level=p_value * 1.0001)["significant_terms"]
            assert term in self._lists(runs, significance_level=p_value * 0.9999)["not_significant_terms"]

    @pytest.mark.parametrize("known", [{"sigma": 1.3}, {"error": (1.69, 7)}])
    def test_an_error_known_from_elsewhere_judges_all_the_labels_together(self, known: dict) -> None:
        """The F test's numerator is the drop in the residual sum of squares, over the error given."""
        runs = self._runs({"a": 0.0, "b": 0.8, "c": 1.6})
        rss = [smf.ols(f"y ~ {rhs}", runs).fit().ssr for rhs in ("T + P + cat", "T * cat + P")]
        ratio = (rss[0] - rss[1]) / 2 / 1.69
        p_value = stats.chi2.sf(2 * ratio, 2) if "sigma" in known else stats.f.sf(ratio, 2, 7)
        for level, where in ((p_value * 1.0001, "significant_terms"), (p_value * 0.9999, "not_significant_terms")):
            found = self._lists(runs, model="y ~ T * cat + P", significance_level=level, **known)
            assert "T:cat" in found[where]

    @pytest.mark.parametrize("how", ["filtered", "responses missing"])
    def test_a_label_no_run_is_left_with_changes_nothing(self, how: str) -> None:
        """A category stays with its column when its runs go: the fit, the lists and the ANOVA are those of the rest."""
        runs = self._runs({"a": 0.0, "b": 3.0, "c": 6.0})
        rest = runs[runs["cat"] != "c"]
        kept = runs.assign(cat=runs["cat"].astype("category"))
        kept = kept[kept["cat"] != "c"] if how == "filtered" else kept.assign(y=kept["y"].where(kept["cat"] != "c"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the runs left out are named
            found, expected = self._lists(kept), self._lists(rest)
        assert found["significant_terms"] == expected["significant_terms"] == ["T", "T:cat"]
        assert found["not_estimable_terms"] == []
        assert found["model_summary"]["rank_deficient"] is False
        assert found["anova_table"] == expected["anova_table"]

    @pytest.mark.parametrize("how", ["filtered", "responses missing"])
    @pytest.mark.parametrize("analysis", ["prediction", "confirmation_test", "glm"])
    def test_new_points_copied_from_the_runs_are_predicted_when_a_label_lost_its_runs(
        self, analysis: str, how: str
    ) -> None:
        """The points still carry the category without runs: they are predicted as points of text labels are."""
        runs = self._runs({"a": 0.0, "b": 3.0, "c": 6.0}).assign(y=lambda d: np.round(d["y"]))
        kept = runs.assign(cat=runs["cat"].astype("category"))
        kept = kept[kept["cat"] != "c"] if how == "filtered" else kept.assign(y=kept["y"].where(kept["cat"] != "c"))
        points = kept[["T", "P", "cat"]].head(2)
        options = {"analysis_type": analysis, "new_points": points}
        options |= {"observed_at_new": [50.0, 51.0]} if analysis == "confirmation_test" else {}
        options |= {"family": "poisson"} if analysis == "glm" else {}
        found = self._quiet(kept, **options)
        options["new_points"] = points.astype({"cat": str})
        expected = self._quiet(runs[runs["cat"] != "c"], **options)
        key = "predictions" if analysis == "prediction" else analysis
        assert found[key] == expected[key]

    @pytest.mark.parametrize("dtype", ["category", "str"])
    def test_a_new_point_at_a_label_without_runs_is_refused_by_name(self, dtype: str) -> None:
        runs = self._runs({"a": 0.0, "b": 3.0, "c": 6.0}).astype({"cat": dtype})
        with pytest.raises(ValueError, match=r"new_points sets cat to \['c'\], which no run has: \['a', 'b'\]"):
            self._quiet(
                runs[runs["cat"] != "c"], analysis_type="prediction", new_points=runs[["T", "P", "cat"]].head(3)
            )

    @staticmethod
    def _quiet(runs: pd.DataFrame, **options: object) -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the fit says that it lacks rank
            return TestSignificanceWithLabels._lists(runs, **options)

    def _assert_p_value(self, runs: pd.DataFrame, term: str, p_value: float, **options: object) -> None:
        above = self._quiet(runs, significance_level=p_value * 1.0001, **options)
        assert term in above["significant_terms"]
        assert term in self._quiet(runs, significance_level=p_value * 0.9999, **options)["not_significant_terms"]

    @pytest.mark.parametrize("labelled", [True, False])
    @pytest.mark.parametrize("noise", [1e-8, 1e-7, 1e-6, 1e-5, 1e-4])
    def test_the_lists_the_effects_and_the_anova_name_the_same_aliases(self, noise: float, labelled: bool) -> None:
        """D is A recorded again, to some digits: a label factor beside them split A + D, and hid its effect."""
        rng = np.random.default_rng(6)
        runs = pd.DataFrame(np.vstack([_full_factorial(3)] * 2), columns=["A", "B", "L"])
        runs["y"] = 2 * runs["A"] + rng.standard_normal(16)
        runs["D"] = runs["A"] + noise * rng.standard_normal(16)
        runs["L"] = np.where(runs["L"] > 0, "q", "p") if labelled else runs["L"]
        found = self._quiet(runs, model="main_effects", analysis_type=["significance", "anova", "effects"])
        listed = found["significant_terms"] + found["not_significant_terms"]
        assert set(listed) == set(found["effects"]) == {row["source"] for row in found["anova_table"]} - {"Residual"}
        assert ("A + D" in found["significant_terms"]) == (noise < 1e-4)

    def test_the_note_names_the_lists_that_hold_a_term_and_a_model_that_helps(self) -> None:
        """Two labels made in two blocks, four labels made in them, and the nine runs with interactions."""
        rows = [(t, x) for _ in range(3) for t in (-1.0, 1.0) for x in "pqrs"]
        runs = pd.DataFrame(rows, columns=["T", "L"]).assign(Block=lambda d: np.where(d["L"].isin(["p", "q"]), 1, 2))
        runs["y"] = np.random.default_rng(1).standard_normal(len(runs))
        nine = self._nine_runs_twice().assign(y=np.random.default_rng(8).standard_normal(18))
        two = runs[runs["L"].isin(["p", "r"])]
        for table, model, not_estimable, partial, helps in (
            (two, "main_effects", True, False, False),
            (two, "interactions", True, False, False),  # the block holds L in main_effects too
            (runs, "main_effects", False, True, False),
            (nine, "interactions", True, False, True),
        ):
            found = self._quiet(table, model=model)
            assert (bool(found["not_estimable_terms"]), "partially_tested_terms" in found) == (not_estimable, partial)
            note = found["significance_note"]
            assert ("not_estimable_terms" in note) == ("fit a model without" in note) == not_estimable
            assert ("partially_tested_terms" in note) == partial
            assert ("model='main_effects'" in note) == helps

    @staticmethod
    def _blends(rng: np.random.Generator) -> pd.DataFrame:
        """Seven blends of three components, each made on three machines, twice."""
        blends = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (1 / 3, 1 / 3, 1 / 3)]
        rows = [(*map(float, blend), machine) for _ in range(2) for blend in blends for machine in "uvw"]
        runs = pd.DataFrame(rows, columns=["x1", "x2", "x3", "s"])
        return runs.assign(y=5 * runs["x1"] + 4 * runs["x2"] + rng.standard_normal(42))

    def test_a_scheffe_model_tests_a_process_factor_of_labels_as_one_term(self) -> None:
        runs = self._blends(np.random.default_rng(3))
        full, without = (smf.ols(f"y ~ x1 + x2 {more}", runs).fit() for more in ("+ s", ""))
        self._assert_p_value(runs, "s", full.compare_f_test(without)[1], model="scheffe_linear")
        renamed = runs.assign(s=runs["s"].map({"u": "u", "v": "w", "w": "v"}))
        for model in ("scheffe_linear", "scheffe_quadratic"):
            found, swapped = (
                self._quiet(table, model=model, analysis_type="significance") for table in (runs, renamed)
            )
            for key in ("significant_terms", "not_significant_terms", "not_estimable_terms"):
                assert found[key] == swapped[key]
            assert found["linear_blending_p_value"] == pytest.approx(swapped["linear_blending_p_value"])
        assert found["not_estimable_terms"] == ["s", "x1:s", "x2:s", "x3:s"]
        assert "model='scheffe_linear'" in found["significance_note"]

    @pytest.mark.slow
    def test_a_process_factor_without_effect_is_found_at_the_stated_rate_in_a_scheffe_model(self) -> None:
        def found(rng: np.random.Generator) -> bool:
            runs = self._blends(rng)
            lists = self._quiet(runs, model="scheffe_linear", analysis_type="significance")
            return lists["significant_terms"] == ["s"]

        assert_rate(found, 0.05, draws=300)

    @staticmethod
    def _nine_runs_twice() -> pd.DataFrame:
        cells = [(i, j, (i + j) % 3) for _ in range(2) for i in range(3) for j in range(3)]
        return pd.DataFrame(cells, columns=list("ABC")).map(lambda level: "xyz"[level])

    def test_what_no_term_holds_alone_is_not_estimable_and_a_smaller_model_tests_it(self) -> None:
        """Nine runs of three factors at three labels, twice: each term lies in the others, and none in one other."""
        runs = self._nine_runs_twice()
        runs["y"] = 5 * (runs["A"] == "z") + np.random.default_rng(8).standard_normal(18)
        found = self._quiet(runs)
        assert (found["significant_terms"], found["not_significant_terms"]) == ([], [])
        assert found["not_estimable_terms"] == ["A", "B", "C", "A:B", "A:C", "B:C"]
        assert "main_effects" in found["significance_note"]
        assert "partially_tested_terms" not in found
        smaller = self._quiet(runs, model="main_effects")
        assert (smaller["significant_terms"], smaller["not_significant_terms"]) == (["A"], ["B", "C"])
        assert "significance_note" not in smaller

    def test_a_term_held_in_part_by_others_is_tested_on_the_rest_and_a_key_says_so(self) -> None:
        """One of the nine cells of L and K is empty: one contrast of the eight is common to L, K and L:K."""
        rows = [(a, x, k) for _ in range(2) for a in (-1.0, 1.0) for x in "pqr" for k in "uvw" if x + k != "rw"]
        runs = pd.DataFrame(rows, columns=["A", "L", "K"])
        runs["y"] = (
            3 * runs["A"] + (runs["L"] + runs["K"] == "qv") + np.random.default_rng(9).standard_normal(len(runs))
        )
        found = self._quiet(runs)
        assert found["partially_tested_terms"] == {
            "L": {"df_tested": 1, "df_term": 2},
            "K": {"df_tested": 1, "df_term": 2},
            "L:K": {"df_tested": 3, "df_term": 4},
        }
        assert "partially_tested_terms" in found["significance_note"]
        full, without = (smf.ols(f"y ~ A*L + A*K {more}", runs).fit() for more in ("+ L:K", ""))
        assert without.df_resid - full.df_resid == 3
        ratio = (without.ssr - full.ssr) / 3 / full.mse_resid
        self._assert_p_value(runs, "L:K", stats.f.sf(ratio, 3, full.df_resid))

    @pytest.mark.parametrize(
        ("labels", "tested"), [("pqrs", {"L": {"df_tested": 2, "df_term": 3}}), ("pr", None)], ids=["part", "whole"]
    )
    def test_the_effect_of_a_block_is_not_that_of_a_factor_of_labels(self, labels: str, tested: dict | None) -> None:
        """L holds the difference of the blocks, which alone act, in part or wholly: L keeps what is within them."""
        rows = [(t, x) for _ in range(3) for t in (-1.0, 1.0) for x in labels]
        runs = pd.DataFrame(rows, columns=["T", "L"]).assign(Block=lambda d: np.where(d["L"].isin(["p", "q"]), 1, 2))
        runs["y"] = 9.0 * runs["Block"] + np.random.default_rng(1).standard_normal(len(runs))
        found = self._quiet(runs, model="main_effects")
        assert found["significant_terms"] == []
        assert found.get("partially_tested_terms") == tested
        assert found["not_estimable_terms"] == ([] if tested else ["L"])
        if tested:
            full, without = (smf.ols(f"y ~ T + C(Block) {more}", runs).fit() for more in ("+ L", ""))
            ratio = (without.ssr - full.ssr) / 2 / full.mse_resid
            self._assert_p_value(runs, "L", stats.f.sf(ratio, 2, full.df_resid), model="main_effects")

    @pytest.mark.parametrize("word", [["A", "B", "C"], ["A", "B"]])
    def test_a_chain_aliased_through_a_factor_of_labels_is_one_entry(self, word: list[str]) -> None:
        """D = ABC, and D = AB, as a label: the lists are those of the numeric D, under the names of the effects."""
        x = np.vstack([_full_factorial(3)] * 2)
        runs = pd.DataFrame(x, columns=list("ABC"))
        runs["y"] = 10 + 3 * x[:, 0] + 2 * x[:, 0] * x[:, 1] + np.random.default_rng(1).standard_normal(16)
        numeric = runs.assign(D=runs[word].prod(axis=1))
        both = ["significance", "effects"]
        expected = self._quiet(numeric, analysis_type=both)
        found = self._quiet(numeric.assign(D=np.where(numeric["D"] > 0, "q", "p")), analysis_type=both)
        for key in ("significant_terms", "not_significant_terms", "not_estimable_terms"):
            assert set(found[key]) == set(expected[key])
        assert set(found["significant_terms"] + found["not_significant_terms"]) == set(found["effects"])
        assert "significance_note" not in found

    @pytest.mark.parametrize("active", ["D:E", "A"])
    def test_a_chain_is_tested_beside_an_interaction_it_is_not_aliased_with(self, active: str) -> None:
        """A = BC, B and C labels, D:E correlated with A: the chain is tested given D:E, as with B and C numeric."""
        b, c = np.repeat([-1.0, -1, 1, 1], 8), np.repeat([-1.0, 1, -1, 1], 8)
        d = np.tile([-1.0, 1], 16)
        runs = pd.DataFrame(
            {"A": b * c, "B": b, "C": c, "D": d, "E": d * b * c * np.tile([1, 1, 1, 1, 1, 1, -1, -1], 4)}
        )
        runs["y"] = 2 * (runs["D"] * runs["E"] if active == "D:E" else runs["A"])
        runs["y"] += np.random.default_rng(3).standard_normal(32)
        model = "y ~ A + B + C + D + E + B:C + D:E"
        labelled = runs.assign(B=np.where(b > 0, "q", "p"), C=np.where(c > 0, "q", "p"))
        found = self._quiet(labelled, model=model)
        assert found["significant_terms"] == [{"A": "A + B:C"}.get(active, active)]
        t_test = smf.ols("y ~ A + B + C + D + E + D:E", runs).fit().pvalues["A"]
        self._assert_p_value(labelled, "A + B:C", t_test, model=model)

    @pytest.mark.slow
    @pytest.mark.parametrize("design", ["aliased", "blocks", "unbalanced"])
    def test_a_term_without_effect_is_found_at_the_stated_rate(self, design: str) -> None:
        def found(rng: np.random.Generator) -> bool:
            if design == "blocks":  # four labels over two blocks, which act
                runs = pd.DataFrame({"T": np.tile([-1.0, 1], 12), "L": np.tile(list("ppqqrrss"), 3)})
                block = np.where(runs["L"].isin(["p", "q"]), -1.0, 1.0)
                rhs, inert, signal = "Block1 + T + L", "L", 3 * block
                runs = runs.assign(Block1=block)
            else:
                b, c, d, e = rng.choice([-1.0, 1], (4, 24))
                runs = pd.DataFrame({"A": b * c, "B": np.where(b > 0, "q", "p"), "C": np.where(c > 0, "q", "p")})
                runs = runs.assign(D=d, E=e, L=rng.choice(list("xyz"), 24))
                inert = "A + B:C" if design == "aliased" else "L"
                rhs, signal = "A + B + C + D + E + B:C + D:E" + " + L" * (design == "unbalanced"), 4 * d * e
            fit = smf.ols(f"y ~ {rhs}", runs.assign(y=signal + rng.standard_normal(24))).fit()
            return marginal_tests(fit, blocks=("Block1",))[0][inert] < 0.05

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert_rate(found, 0.05, draws=600)

    @pytest.mark.parametrize("design", ["nine runs", "chains", "random", "blocks"])
    def test_the_order_of_the_factors_the_rows_and_the_labels_changes_nothing(self, design: str) -> None:
        rng = np.random.default_rng(12)
        if design == "nine runs":
            runs = self._nine_runs_twice()
        elif design == "chains":
            x = np.vstack([_full_factorial(3)] * 2)
            runs = pd.DataFrame(x, columns=list("ABC")).assign(D=np.where(x.prod(axis=1) > 0, "q", "p"))
        else:
            runs = pd.DataFrame(rng.choice([-1.0, 1], (18, 4)), columns=list("ABCD"))
            runs["L"] = rng.choice(list("xyz"), 18)
        blocks = "Block1 + " if design == "blocks" else ""
        runs["Block1"] = rng.choice([-1.0, 1], len(runs))
        runs["y"] = rng.standard_normal(len(runs)) + 2 * pd.factorize(runs["A"])[0]

        def p_values(table: pd.DataFrame) -> pd.Series:
            """Return each entry's p-value, the entries and the factors in them in one order, without signs."""
            factors = " + ".join(name for name in table if name not in {"y", "Block1"})
            fit = smf.ols(f"y ~ {blocks}({factors}){'' if blocks else '**2'}", table).fit()
            found = marginal_tests(fit, blocks=("Block1",))[0]
            chains = [[":".join(sorted(term.split(":"))) for term in re.split(" [+-] ", entry)] for entry in found]
            return pd.Series(found.values(), index=[" + ".join(sorted(chain)) for chain in chains]).sort_index()

        swap = {"x": "z", "z": "x", "p": "q", "q": "p"}
        labelled = [name for name in runs if not pd.api.types.is_numeric_dtype(runs[name])]
        swapped = runs.assign(**{name: runs[name].map(lambda label: swap.get(label, label)) for name in labelled})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for changed in (runs[list(runs)[::-1]], shuffle_rows(runs), swapped):
                pd.testing.assert_index_equal(p_values(changed).index, p_values(runs).index)
                assert_unchanged(p_values, runs, changed, rtol=1e-7)


# The coefficients' scale: coding="actual", "coded", or ranges (#513)
# ---------------------------------------------------------------------------


def _reactor(kelvin: bool = False) -> pd.DataFrame:
    """Return a 2^2 factorial in actual units with two center runs: T in degC (or K), P in bar."""
    T = np.array([150.0, 200.0, 150.0, 200.0, 175.0, 175.0])
    return pd.DataFrame(
        {"T": T + 273.15 if kelvin else T, "P": [1, 1, 3, 3, 2, 2], "y": [10.0, 18.0, 13.0, 25.0, 16.0, 16.8]}
    )


def _terms(result: dict, key: str = "coefficient") -> dict[str, float]:
    return {row["term"]: row[key] for row in result["coefficients"]}


class TestCoding:
    """``coding`` sets the scale of the coefficients and their confidence intervals."""

    def test_actual_is_the_fit_as_given(self) -> None:
        result = analyze_experiment(
            _reactor(), response_column="y", model="y ~ T * P", analysis_type="coefficients", coding="actual"
        )
        assert result["coding"] == "actual"
        assert _terms(result)["T"] == pytest.approx(0.12)
        assert result["factor_coding"] == {"T": {"low": 150.0, "high": 200.0}, "P": {"low": 1.0, "high": 3.0}}

    def test_coded_coefficients_are_half_the_effects(self) -> None:
        result = analyze_experiment(
            _reactor(),
            response_column="y",
            model="y ~ T * P",
            analysis_type=["coefficients", "effects"],
            coding="coded",
        )
        assert result["coding"] == "coded"
        coefficients = _terms(result)
        for term, effect in result["effects"].items():
            assert coefficients[term] == pytest.approx(effect / 2)

    def test_a_coded_main_effect_is_tested_at_the_centre(self) -> None:
        """On the actual scale P is tested at 0 degC, and misses what the ANOVA finds."""
        kwargs = {"response_column": "y", "model": "y ~ T * P", "analysis_type": ["coefficients", "anova"]}
        actual = analyze_experiment(_reactor(), coding="actual", **kwargs)
        coded = analyze_experiment(_reactor(), coding="coded", **kwargs)
        anova_p = next(row["p_value"] for row in coded["anova_table"] if row["source"] == "P")
        assert _terms(coded, "p_value")["P"] == pytest.approx(anova_p)
        assert _terms(actual)["P"] < 0 < _terms(coded)["P"]
        assert _terms(actual, "p_value")["P"] > 0.05 > anova_p

    def test_the_unit_of_temperature_does_not_change_coded_coefficients(self) -> None:
        kwargs = {"response_column": "y", "model": "y ~ T * P", "analysis_type": "coefficients"}
        celsius, kelvin = (analyze_experiment(_reactor(k), coding="coded", **kwargs) for k in (False, True))
        assert _terms(kelvin, "p_value") == pytest.approx(_terms(celsius, "p_value"))
        actual = [
            _terms(analyze_experiment(_reactor(k), coding="actual", **kwargs), "p_value")["P"] for k in (False, True)
        ]
        assert actual[0] != pytest.approx(actual[1], rel=0.1)

    def test_a_range_puts_minus_and_plus_one_at_its_levels(self) -> None:
        """A central composite design's extremes are its axial runs; a range codes from the cube instead."""
        x = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1], [-1.414, 0], [1.414, 0], [0, -1.414], [0, 1.414], [0, 0]])
        y = 60 + 4 * x[:, 0] + 2 * x[:, 1] - 3 * x[:, 0] ** 2 - x[:, 1] ** 2 + x[:, 0] * x[:, 1]
        y = y + np.array([0.3, -0.2, 0.1, -0.1, 0.2, -0.3, 0.1, 0.2, -0.1])
        coded_data = pd.DataFrame({"T": x[:, 0], "P": x[:, 1], "y": y})
        actual_data = coded_data.assign(T=175 + 25 * coded_data["T"], P=2 + coded_data["P"])
        cube = {"T": {"low": 150, "high": 200}, "P": {"low": 1, "high": 3}}
        kwargs = {"response_column": "y", "model": "quadratic", "analysis_type": "coefficients"}
        expected = _terms(analyze_experiment(coded_data, **kwargs))
        assert _terms(analyze_experiment(actual_data, coding=cube, **kwargs)) == pytest.approx(expected)
        axial = _terms(analyze_experiment(actual_data, coding="coded", **kwargs))
        assert axial["T"] == pytest.approx(1.414 * expected["T"])

    def test_coded_data_is_left_as_it_is(self) -> None:
        kwargs = {"response_column": "y", "model": "interactions", "analysis_type": "coefficients"}
        coded = analyze_experiment(_two_factor_replicated(), coding="coded", **kwargs)
        assert coded["coefficients"] == analyze_experiment(_two_factor_replicated(), **kwargs)["coefficients"]
        assert "factor_coding" not in coded

    def test_categorical_factors(self) -> None:
        """Two levels are coded -1/+1 as for the effects; more levels get sum-to-zero contrasts."""
        T = [150.0, 200.0] * 6
        y = [10.0, 18.0, 12.0, 21.0, 9.0, 16.0, 11.0, 19.0, 12.0, 22.0, 8.0, 15.0]
        kwargs = {"response_column": "y", "model": "interactions", "analysis_type": "coefficients", "coding": "coded"}
        two = analyze_experiment(pd.DataFrame({"T": T, "S": ["Dry", "Wet"] * 3 + ["Wet", "Dry"] * 3, "y": y}), **kwargs)
        assert two["factor_coding"]["S"] == {"low": "Dry", "high": "Wet"}
        assert "S" in _terms(two)
        three = analyze_experiment(pd.DataFrame({"T": T, "S": ["a", "a", "b", "b", "c", "c"] * 2, "y": y}), **kwargs)
        assert {"S[S.a]", "S[S.b]", "T:S[S.a]", "T:S[S.b]"} <= set(_terms(three))
        assert _terms(three)["Intercept"] == pytest.approx(np.mean(y))  # balanced: the grand mean
        assert "S" not in three["factor_coding"]

    def test_confidence_intervals_follow_the_coding(self) -> None:
        result = analyze_experiment(
            _reactor(),
            response_column="y",
            model="y ~ T * P",
            analysis_type=["coefficients", "confidence_intervals"],
            coding="coded",
        )
        intervals = {row["term"]: (row["ci_low"], row["ci_high"]) for row in result["confidence_intervals"]}
        for row in result["coefficients"]:
            assert intervals[row["term"]] == pytest.approx((row["ci_low"], row["ci_high"]))

    def test_other_analyses_do_not_change(self) -> None:
        kwargs = {"response_column": "y", "model": "y ~ T * P", "analysis_type": ["anova", "effects"]}
        actual = analyze_experiment(_reactor(), **kwargs)
        coded = analyze_experiment(_reactor(), coding="coded", **kwargs)
        assert coded["anova_table"] == actual["anova_table"]
        assert coded["effects"] == actual["effects"]

    def test_a_model_that_changes_when_coded_warns(self) -> None:
        """``T:P`` without ``P`` is a different model once P is centered."""
        with pytest.warns(UserWarning, match="fits the data differently"):
            analyze_experiment(
                _reactor(), response_column="y", model="y ~ T + T:P", analysis_type="coefficients", coding="coded"
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            analyze_experiment(
                _reactor(), response_column="y", model="y ~ T * P", analysis_type="coefficients", coding="coded"
            )

    def test_badly_scaled_units_are_blamed_on_the_fit_not_the_model(self) -> None:
        """A tiny span far from zero loses the fit's rank in floating point; coding repairs it."""
        x = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1], [-1.414, 0], [1.414, 0], [0, -1.414], [0, 1.414], [0, 0]])
        y = 60 + 4 * x[:, 0] + 2 * x[:, 1] - 3 * x[:, 0] ** 2 - x[:, 1] ** 2 + np.linspace(-0.2, 0.2, 9)
        data = pd.DataFrame({"T": 1e6 + 0.01 * x[:, 0], "P": 1e7 + 0.1 * x[:, 1], "y": y})
        with pytest.warns(UserWarning, match="lost rank in floating point"):
            result = analyze_experiment(
                data, response_column="y", model="quadratic", analysis_type="coefficients", coding="coded"
            )
        reference = analyze_experiment(
            pd.DataFrame({"T": x[:, 0] / 1.414, "P": x[:, 1] / 1.414, "y": y}),
            response_column="y",
            model="quadratic",
            analysis_type="coefficients",
        )
        assert _terms(result) == pytest.approx(_terms(reference))

    def test_a_mixture_model_has_no_coded_scale(self) -> None:
        mixture = TestMixtureAnalysis._yarn()
        with pytest.raises(ValueError, match="mixture model has no coded scale"):
            analyze_experiment(
                mixture, response_column="y", model="scheffe_quadratic", analysis_type="coefficients", coding="coded"
            )
        actual = analyze_experiment(
            mixture, response_column="y", model="scheffe_quadratic", analysis_type="coefficients"
        )
        assert actual["coding"] == "actual"
        assert "factor_coding" not in actual  # proportions are not to be recoded by optimize_responses

    def test_a_range_for_a_categorical_factor_is_refused(self) -> None:
        data = pd.DataFrame({"T": [150.0, 200.0] * 2, "S": ["Dry", "Dry", "Wet", "Wet"], "y": [10.0, 18.0, 13.0, 22.0]})
        with pytest.raises(ValueError, match="'S', a categorical factor"):
            analyze_experiment(
                data,
                response_column="y",
                model="main_effects",
                analysis_type="coefficients",
                coding={"S": {"low": 0, "high": 1}},
            )

    @pytest.mark.parametrize(
        ("coding", "match"),
        [
            ("nonsense", "must be 'actual', 'coded'"),
            (3, "must be 'actual', 'coded'"),
            ({"Q": {"low": 1, "high": 2}}, "not a factor"),
            ({"T": {"low": 200, "high": 150}}, "finite low < high"),
            ({"T": (150, 200)}, "finite low < high"),
            ({"T": {"low": 150, "high": np.inf}}, "finite low < high"),
        ],
    )
    def test_invalid_coding(self, coding: object, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            analyze_experiment(
                _reactor(), response_column="y", model="y ~ T * P", analysis_type="coefficients", coding=coding
            )


_REACTOR_COEFFICIENTS = {"response_column": "y", "model": "y ~ T * P", "analysis_type": "coefficients"}


class TestDefaultCoding:
    """Since 2.0.0 the default scale of the coefficients is ``"auto"``, and a call says nothing about it."""

    def test_the_default_is_auto_and_silent(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            default = analyze_experiment(_reactor(), **_REACTOR_COEFFICIENTS)
        auto = analyze_experiment(_reactor(), coding="auto", **_REACTOR_COEFFICIENTS)
        actual = analyze_experiment(_reactor(), coding="actual", **_REACTOR_COEFFICIENTS)
        assert default["coding"] == "coded"
        assert default["coefficients"] == auto["coefficients"]
        assert default["coefficients_actual"] == actual["coefficients"]  # the scale the default gave before 2.0
        assert "coding_note" not in default

    def test_none_means_auto(self) -> None:
        none = analyze_experiment(_reactor(), coding=None, **_REACTOR_COEFFICIENTS)
        assert none["coding"] == "coded"
        assert (
            none["coefficients"]
            == analyze_experiment(_reactor(), coding="auto", **_REACTOR_COEFFICIENTS)["coefficients"]
        )

    def test_a_mixture_model_keeps_actual(self) -> None:
        kwargs = {"response_column": "y", "model": "scheffe_quadratic", "analysis_type": "coefficients"}
        default = analyze_experiment(TestMixtureAnalysis._yarn(), **kwargs)
        actual = analyze_experiment(TestMixtureAnalysis._yarn(), coding="actual", **kwargs)
        assert default["coding"] == actual["coding"] == "actual"
        assert default["coefficients"] == actual["coefficients"]

    def test_auto_codes_and_keeps_the_actual_equation(self) -> None:
        auto = analyze_experiment(_reactor(), coding="auto", **_REACTOR_COEFFICIENTS)
        coded = analyze_experiment(_reactor(), coding="coded", **_REACTOR_COEFFICIENTS)
        actual = analyze_experiment(_reactor(), coding="actual", **_REACTOR_COEFFICIENTS)
        assert auto["coding"] == "coded"
        assert auto["coefficients"] == coded["coefficients"]
        assert auto["coefficients_actual"] == actual["coefficients"]
        assert "coefficients_actual" not in actual

    def test_coded_data_has_no_second_table(self) -> None:
        data = _reactor().assign(T=[-1, 1, -1, 1, 0, 0], P=[-1, -1, 1, 1, 0, 0])
        assert "coefficients_actual" not in analyze_experiment(data, **_REACTOR_COEFFICIENTS)

    @pytest.mark.parametrize("coding", [{}, {"coding": None}], ids=["omitted", "null"])
    def test_the_agent_tool_defaults_to_auto(self, coding: dict) -> None:
        from process_improve.tool_spec import execute_tool_call

        rows = _reactor().to_dict("records")
        request = {"design_matrix": rows, "response_column": "y", "model": "y ~ T * P", "analysis_type": "coefficients"}
        default = execute_tool_call("analyze_experiment", {**request, **coding})
        assert default["coding"] == "coded"
        assert "coefficients_actual" in default
        assert "coding_note" not in default
        actual = execute_tool_call("analyze_experiment", {**request, "coding": "actual"})
        assert actual["coding"] == "actual"
        assert "coefficients_actual" not in actual


class TestNoCodedScale:
    """A term such as ``I(xi ** 0.5)`` or ``np.log(xi)`` has no value where the coded factor is negative (#963)."""

    #: Box and Draper (2007) Table 8.4, the polymer catalyst data fitted as Y = b0 + b1 xi^(1/2) in Eq. (8.5.26).
    DATA = pd.DataFrame({"xi": [0.5, 1.5, 2.5, 3.5, 4.5], "Y": [28.45, 47.78, 64.35, 74.67, 83.65]})

    @pytest.mark.parametrize(
        ("model", "column"),
        [
            ("I(xi ** 0.5)", np.sqrt),
            ("I(1 / xi)", np.reciprocal),
            ("I(xi ** -1)", np.reciprocal),
            ("np.sqrt(xi)", np.sqrt),
            ("np.reciprocal(xi)", np.reciprocal),
            ("np.log(xi)", np.log),
            ("np.log10(xi)", np.log10),
        ],
    )
    @pytest.mark.parametrize("coding", ["actual", "auto"])
    def test_it_fits_as_given(self, model: str, column, coding: str) -> None:
        result = analyze_experiment(
            self.DATA, response_column="Y", model=model, analysis_type=["anova", "coefficients"], coding=coding
        )
        expected = sm.OLS(self.DATA["Y"], sm.add_constant(column(self.DATA["xi"]))).fit()
        assert result["coding"] == "actual"
        assert [row["coefficient"] for row in result["coefficients"]] == pytest.approx(list(expected.params))
        assert result["anova_table"][0]["sum_sq"] == pytest.approx(expected.ess)
        assert result["model_summary"]["model_rank"] == 2

    @pytest.mark.parametrize("coding", ["coded", {"xi": {"low": 0.5, "high": 4.5}}])
    def test_a_coded_scale_is_refused(self, coding) -> None:
        with pytest.raises(ValueError, match="has no coded scale"):
            analyze_experiment(
                self.DATA, response_column="Y", model="I(xi ** 0.5)", analysis_type="coefficients", coding=coding
            )

    def test_a_square_keeps_the_coded_scale(self) -> None:
        result = analyze_experiment(
            self.DATA, response_column="Y", model="xi + I(xi ** 2)", analysis_type="coefficients"
        )
        assert result["coding"] == "coded"

    @pytest.mark.parametrize("analysis", ["effects", "lenth_method"])
    @pytest.mark.parametrize("model", ["I(xi ** 0.5)", "I(1 / xi)", "np.log(xi)"])
    def test_effects_are_refused(self, model: str, analysis: str) -> None:
        """Coded, xi runs from -1 to +1: the square root was NaN, so two runs were dropped, and 1 / 0 failed."""
        with pytest.raises(ValueError, match="has no coded scale"):
            analyze_experiment(self.DATA, response_column="Y", model=model, analysis_type=analysis)

    def test_effects_of_a_term_that_mixes_factors_are_refused(self) -> None:
        """Box and Draper (2007) Table 3.6: once z2 is centered, I(z2 - 0.2 * z1) is another column."""
        data = pd.DataFrame({"z1": [1.0, 1, 1], "z2": [0.8, 0.2, -0.4], "y": [4.0, 1, 1]})
        with pytest.raises(ValueError, match="has no coded scale"):
            analyze_experiment(data, response_column="y", model="z1 + I(z2 - 0.2 * z1) - 1", analysis_type="effects")

    @pytest.mark.parametrize("model", ["np.log(xi)", "I(1 / xi)"])
    def test_an_infinite_term_is_refused(self, model: str) -> None:
        """At xi = 0, where the fit failed in the SVD."""
        data = self.DATA.assign(xi=self.DATA["xi"] - 1.5)
        with pytest.raises(ValueError, match=r"is infinite at the run\(s\) labelled \[1\]"):
            analyze_experiment(data, response_column="Y", model=model, analysis_type="coefficients")

    @pytest.mark.parametrize("model", ["np.sqrt(xi)", "I(xi ** 0.5)"])
    def test_a_run_where_a_term_is_nan_is_left_out_with_a_warning(self, model: str) -> None:
        """At xi = -1 the root is NaN, and that run is left out of the fit, as a run with a missing setting is."""
        data = self.DATA.assign(xi=self.DATA["xi"] - 1.5)
        with np.errstate(invalid="ignore"), pytest.warns(UserWarning, match=r"^1 run\(s\), labelled \[0\], were left"):
            found = analyze_experiment(data, response_column="Y", model=model, analysis_type="coefficients")
        assert found["model_summary"]["n_obs"] == 4

    def test_a_numpy_term_sees_integer_factors_as_floats(self) -> None:
        """np.reciprocal of an integer divides in integers, where 1 / 2 is 0, in the fit and at the new points."""
        data = pd.DataFrame({"x": [1, 2, 4, 5, 8], "y": [10.0, 6.1, 3.0, 2.7, 1.4]})
        found = analyze_experiment(
            data,
            response_column="y",
            model="np.reciprocal(x)",
            analysis_type=["coefficients", "prediction"],
            new_points=pd.DataFrame({"x": [2]}),
        )
        expected = smf.ols("y ~ I(1 / x)", data).fit()
        assert found["coefficients"][1]["coefficient"] == pytest.approx(expected.params.iloc[1])
        assert found["predictions"][0]["predicted"] == pytest.approx(expected.predict(pd.DataFrame({"x": [2.0]}))[0])

    @pytest.mark.parametrize("analysis", ["prediction", "glm", "split_plot"])
    def test_a_new_point_where_a_term_is_nan_is_refused(self, analysis: str) -> None:
        """Patsy left the point out, so each prediction after it went to the point before."""
        data = pd.DataFrame(
            {
                "x": [1.0, 2, 4, 5, 8, 3, 6, 7],
                "w": [0, 0, 1, 1, 0, 0, 1, 1],
                "y": [1.0, 1.4, 2, 2.3, 2.8, 1.7, 2.4, 2.6],
            }
        )
        asked = {"glm": {"family": "gaussian"}, "split_plot": {"whole_plot": "w"}}.get(analysis, {})
        with (
            pytest.raises(ValueError, match=r"no value at 1 of the new points, labelled \[1\]"),
            np.errstate(invalid="ignore"),
        ):
            analyze_experiment(
                data,
                response_column="y",
                model="np.sqrt(x)",
                analysis_type=analysis,
                new_points=pd.DataFrame({"x": [4.0, -1.0, 9.0], "w": [0, 0, 1]}),
                **asked,
            )

    def test_a_transformed_response_is_pointed_to_transform(self) -> None:
        with pytest.raises(ValueError, match="transform the response with transform="):
            analyze_experiment(self.DATA, response_column="Y", model="np.log(Y) ~ xi", analysis_type="coefficients")

    def test_a_numpy_term_in_a_split_plot_is_the_column_it_computes(self) -> None:
        """Four whole plots of the hard factor w, each with the easy factor x at 1, 2 and 4."""
        rng = np.random.default_rng(7)
        runs = pd.DataFrame({"WholePlot": np.repeat([1, 2, 3, 4], 3), "w": np.repeat([-1.0, 1, -1, 1], 3)})
        runs["x"] = np.tile([1.0, 2.0, 4.0], 4)
        runs["Y"] = 3 * np.log(runs["x"]) + runs["w"] + rng.normal(0, 0.3, 4).repeat(3) + rng.normal(0, 0.1, 12)
        fits = [
            analyze_experiment(
                data, response_column="Y", model=model, analysis_type="split_plot", whole_plot="WholePlot"
            )["split_plot"]["coefficients"]
            for data, model in [(runs, "np.log(x) + w"), (runs.assign(x=np.log(runs["x"])), "x + w")]
        ]
        assert [row["term"] for row in fits[0]] == ["Intercept", "np.log(x)", "w"]
        assert [row["coefficient"] for row in fits[0]] == pytest.approx([row["coefficient"] for row in fits[1]])

    def test_the_power_law_of_the_worsted_yarn(self) -> None:
        """Box and Draper (2007) Eq. (8.3.15): ln Y on the logs of length, amplitude and load.

        Least squares gives 4.95 +- 0.26, -5.65 +- 0.39 and -3.50 +- 0.39, as the catalogue entry records
        beside the book's 4.96 +- 0.20, -5.27 +- 0.30 and -3.15 +- 0.30.
        """
        (case,) = [
            e for e in reference_experiments("box-draper-2007") if e["name"] == "box-draper-8-textile-transformation"
        ]
        coded = pd.DataFrame(case["runs"]["rows"], columns=case["runs"]["columns"])
        runs = pd.DataFrame(
            {
                "length": 300 + 50 * coded["x1"],
                "amplitude": 9 + coded["x2"],
                "load": 45 + 5 * coded["x3"],
                "Y": coded["Y"],
            }
        )
        result = analyze_experiment(
            runs,
            response_column="Y",
            model="np.log(length) + np.log(amplitude) + np.log(load)",
            analysis_type="coefficients",
            transform="log",
        )
        slopes = {row["term"]: (row["coefficient"], row["std_error"]) for row in result["coefficients"][1:]}
        assert result["coding"] == "actual"
        assert {term: (round(b, 2), round(se, 2)) for term, (b, se) in slopes.items()} == {
            "np.log(length)": (4.95, 0.26),
            "np.log(amplitude)": (-5.65, 0.39),
            "np.log(load)": (-3.50, 0.39),
        }

    def test_a_polynomial_keeps_its_effects(self) -> None:
        """Twice the coefficient on the coded xi; the square's column runs from 0 to 1, so its coefficient."""
        result = analyze_experiment(self.DATA, response_column="Y", model="xi + I(xi ** 2)", analysis_type="effects")
        coded = (self.DATA["xi"] - 2.5) / 2.0
        expected = sm.OLS(self.DATA["Y"], sm.add_constant(pd.concat([coded, coded**2], axis=1))).fit().params
        assert result["effects"] == pytest.approx({"xi": 2 * expected.iloc[1], "I(xi ** 2)": expected.iloc[2]})
        assert result["effects_coding"] == {"xi": {"low": 0.5, "high": 4.5}}

    def test_factors_already_coded_keep_their_effects(self) -> None:
        """Nothing is refitted, so the term keeps its meaning: its coefficient times its column's span of 3."""
        data = pd.DataFrame({"x": [-1.0, 0, 1, -1, 0, 1], "y": [3.0, 1, 4, 2.5, 1.2, 4.4]})
        result = analyze_experiment(data, response_column="y", model="x + I(3 * x ** 2 - 2)", analysis_type="effects")
        fit = smf.ols("y ~ x + I(3 * x ** 2 - 2)", data=data).fit()
        assert result["effects"]["I(3 * x ** 2 - 2)"] == pytest.approx(3 * fit.params["I(3 * x ** 2 - 2)"])
        assert "effects_coding" not in result


class TestStandardisedCoefficients:
    """Each coefficient's ``standardised_coefficient``: the coefficient times s(its column) / s(response)."""

    @staticmethod
    def _rows(result: dict) -> dict[str, dict]:
        return {row["term"]: row for row in result["coefficients"]}

    def test_it_is_the_coefficient_in_standard_deviations_and_the_intercept_has_none(self) -> None:
        data = pd.DataFrame({"T": [150, 200, 150, 200, 175], "P": [1, 1, 3, 3, 2], "y": [10, 14, 11, 19, 13]})
        result = analyze_experiment(
            data, response_column="y", model="y ~ T + P", analysis_type="coefficients", coding="actual"
        )
        rows = self._rows(result)
        spread = data["y"].std(ddof=1)
        for term in ("T", "P"):
            expected = rows[term]["coefficient"] * data[term].std(ddof=1) / spread
            assert rows[term]["standardised_coefficient"] == pytest.approx(expected)
        assert rows["Intercept"]["standardised_coefficient"] == 0.0

    def test_it_does_not_depend_on_the_units_of_a_main_effect(self) -> None:
        """Without interactions or squares, coding a factor rescales its coefficient and column alike."""
        data = pd.DataFrame({"T": [150, 200, 150, 200, 175], "P": [1, 1, 3, 3, 2], "y": [10, 14, 11, 19, 13]})
        common = {"response_column": "y", "model": "y ~ T + P", "analysis_type": "coefficients"}
        actual = self._rows(analyze_experiment(data, coding="actual", **common))
        coded = self._rows(analyze_experiment(data, coding="coded", **common))
        assert actual["T"]["coefficient"] != pytest.approx(coded["T"]["coefficient"])
        for term in ("T", "P"):
            assert actual[term]["standardised_coefficient"] == pytest.approx(coded[term]["standardised_coefficient"])

    def test_a_response_that_does_not_vary_has_none(self) -> None:
        data = _two_factor_data().assign(y=5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = analyze_experiment(data, response_column="y", model="y ~ A + B", analysis_type="coefficients")
        assert all(np.isnan(row["standardised_coefficient"]) for row in result["coefficients"])


#: BHH's blood coagulation times (Table 6.1): four diets, in seconds.
_BLOOD = {
    "A": [62, 60, 63, 59],
    "B": [63, 67, 71, 64, 65, 66],
    "C": [68, 66, 71, 67, 68, 68],
    "D": [56, 62, 60, 61, 63, 64, 63, 59],
}

#: NIST 5.5.4.2, yarn elongation of three-component blends (proportions X1, X2, X3).
_ELONGATION = [
    (0.0, 0.0, 1.0, 16.8), (0.0, 0.0, 1.0, 16.0), (0.0, 0.5, 0.5, 10.0), (0.0, 0.5, 0.5, 9.7),
    (0.0, 0.5, 0.5, 11.8), (0.0, 1.0, 0.0, 8.8), (0.0, 1.0, 0.0, 10.0), (0.5, 0.0, 0.5, 17.7),
    (0.5, 0.0, 0.5, 16.4), (0.5, 0.0, 0.5, 16.6), (0.5, 0.5, 0.0, 15.0), (0.5, 0.5, 0.0, 14.8),
    (0.5, 0.5, 0.0, 16.1), (1.0, 0.0, 0.0, 11.0), (1.0, 0.0, 0.0, 12.4),
]  # fmt: skip

#: Montgomery's vascular graft (Example 4.1): yield at four extrusion pressures, in six batches of resin.
_GRAFT = {
    "8500": [90.3, 89.2, 98.2, 93.9, 87.4, 97.9],
    "8700": [92.5, 89.5, 90.6, 94.7, 87.0, 95.8],
    "8900": [85.5, 90.8, 89.6, 86.2, 88.0, 93.4],
    "9100": [82.5, 89.5, 85.6, 87.4, 78.9, 90.7],
}


class TestSumsOfSquaresConventions:
    """The sums and R-squared values in the conventions sources print (#789 B1)."""

    def test_the_crude_total_is_the_correction_for_the_mean_plus_the_corrected_total(self) -> None:
        """BHH Table 6.4: 98,644 = 98,304 + 228 + 112."""
        rows = [(diet, y) for diet, values in _BLOOD.items() for y in values]
        data = pd.DataFrame(rows, columns=["diet", "y"])
        summary = analyze_experiment(data, response_column="y", model="y ~ diet")["model_summary"]
        assert summary["ss_total_uncorrected"] == pytest.approx(98644)
        assert summary["ss_mean"] == pytest.approx(98304)
        assert summary["ss_model"] == pytest.approx(228)
        assert summary["ss_residual"] == pytest.approx(112)
        assert summary["ss_total"] == pytest.approx(340)
        assert summary["coefficient_of_variation"] == pytest.approx(100 * np.sqrt(112 / 20) / 64)

    def test_a_model_without_an_intercept_gives_its_sums_about_zero_and_says_its_rows_do_not_add_up(self) -> None:
        """NIST 5.5.4.2 prints the uncorrected model and total sums, 2878.27 and 2884.83.

        The formula is the Scheffe quadratic model, and its ANOVA is that model's (#964): the linear
        blending as one block, then each blending term, none of which add up to the model's sums.
        """
        data = pd.DataFrame(_ELONGATION, columns=["X1", "X2", "X3", "y"])
        model = "y ~ X1 + X2 + X3 + X1:X2 + X1:X3 + X2:X3 - 1"
        result = analyze_experiment(data, response_column="y", model=model)
        summary = result["model_summary"]
        assert summary["ss_model_uncorrected"] == pytest.approx(2878.27, abs=0.005)
        assert summary["ss_total_uncorrected"] == pytest.approx(2884.83, abs=0.005)
        assert summary["ss_model"] == pytest.approx(128.30, abs=0.005)  # about the mean: the blends span a constant
        assert summary["ss_residual"] == pytest.approx(6.56, abs=0.005)
        assert "do not add up to a model sum of squares" in result["anova_note"]
        scheffe = analyze_experiment(data, response_column="y", model="scheffe_quadratic")
        assert result["anova_table"] == scheffe["anova_table"]
        assert result["anova_table"][0]["source"] == "Linear mixture"

    def test_a_model_with_an_intercept_has_no_such_note(self) -> None:
        rows = [(diet, y) for diet, values in _BLOOD.items() for y in values]
        data = pd.DataFrame(rows, columns=["diet", "y"])
        assert "anova_note" not in analyze_experiment(data, response_column="y", model="y ~ diet")

    def test_r_squared_without_the_blocks_as_design_expert_reports_it(self) -> None:
        """Montgomery Example 4.1: R² 0.6185, adjusted 0.5422 and predicted 0.0234, and C.V. 3.01%."""
        rows = [(p, str(b), y) for p, values in _GRAFT.items() for b, y in enumerate(values, start=1)]
        data = pd.DataFrame(rows, columns=["pressure", "Block", "y"])
        summary = analyze_experiment(data, response_column="y", model="main_effects")["model_summary"]
        assert summary["r_squared_without_blocks"] == pytest.approx(0.6185, abs=5e-5)
        assert summary["r_squared_adj_without_blocks"] == pytest.approx(0.5422, abs=5e-5)
        assert summary["r_squared_pred_without_blocks"] == pytest.approx(0.0234, abs=5e-5)
        assert summary["ss_blocks"] == pytest.approx(192.25, abs=0.005)
        assert summary["coefficient_of_variation"] == pytest.approx(3.01, abs=0.005)
        assert summary["ss_total_uncorrected"] == pytest.approx(193999.31, abs=0.005)
        unblocked = analyze_experiment(data.drop(columns="Block"), response_column="y", model="main_effects")
        assert "r_squared_without_blocks" not in unblocked["model_summary"]

    def test_with_nothing_left_to_test_the_values_without_blocks_are_none(self) -> None:
        data = pd.DataFrame({"x": [-1, 1, -1, 1], "Block": ["1", "1", "2", "2"], "y": [1.0, 3.0, 2.0, 5.0]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary = analyze_experiment(data, response_column="y", model="y ~ x + Block + x:Block")["model_summary"]
        assert summary["r_squared_without_blocks"] is None
        assert summary["coefficient_of_variation"] is None


# ---------------------------------------------------------------------------
# Data the analysis cannot use, refused by name (#1000, #1002, #1005)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gap",
    [{"y": [np.nan] * 4}, {"B": [np.nan, -1.0, np.nan, 1.0], "y": [10.0, np.nan, 11.0, np.nan]}],
    ids=["no-response", "each-run-missing-something"],
)
def test_data_with_no_complete_run_is_refused(gap):
    """#1000: with every run dropped, the fit failed inside numpy on an empty table."""
    df = pd.DataFrame({"A": [-1.0, 1.0, -1.0, 1.0], "B": [-1.0, -1.0, 1.0, 1.0], "y": [10.0, 12.0, 11.0, 15.0]})
    with pytest.raises(ValueError, match="No run has a value in every one of y, A, B"):
        analyze_experiment(df.assign(**gap), response_column="y")


def test_a_keyword_response_beside_a_column_named_like_its_stand_in_is_analysed():
    """#1002: "yield" is fitted as "yield_", which was taken, so the stand-in became "yield__", refused as dunder."""
    df = pd.DataFrame(
        {"A": [-1, 1, -1, 1, 0, 0.0], "yield": [10, 14, 11, 16, 12.5, 13.0], "yield_": [1, 2, 3, 4, 5, 6.0]}
    )
    out = analyze_experiment(df, response_column="yield", model="yield ~ A")
    x = np.column_stack([np.ones(6), df["A"]])
    _, residual, *_ = np.linalg.lstsq(x, df["yield"].to_numpy(), rcond=None)
    assert out["response_name"] == "yield"
    assert out["model_summary"]["ss_residual"] == pytest.approx(float(residual[0]))


def test_a_response_too_large_for_its_squares_is_refused_and_a_rescaled_one_fits_alike():
    """#1005: squares near 1e600 overflow; any change of units leaves R-squared and the F test alone."""
    df = pd.DataFrame(
        {"A": [-1.0, 1.0, -1.0, 1.0, 0.0], "B": [-1.0, -1.0, 1.0, 1.0, 0.0], "y": [1.0, 2.0, 1.5, 3.0, 1.8]}
    )
    base = analyze_experiment(df, response_column="y", model="y ~ A + B")["model_summary"]
    big = analyze_experiment(df.assign(y=df["y"] * 1e150), response_column="y", model="y ~ A + B")["model_summary"]
    assert big["r_squared"] == pytest.approx(base["r_squared"])
    assert big["f_p_value"] == pytest.approx(base["f_p_value"])
    with pytest.raises(ValueError, match=r"too large in its units to analyze.*largest value is 3e\+300"):
        analyze_experiment(df.assign(y=df["y"] * 1e300), response_column="y", model="y ~ A + B")


@pytest.mark.parametrize("kinds", [["effects", "lenth_method"], ["coefficients"], ["anova"]])
def test_a_fit_of_every_run_raises_no_arithmetic_warning(kinds: list[str]) -> None:
    """A saturated fit has no residual degrees of freedom (#1595): what is undefined is said without a warning."""
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
    runs["y"] = 20 + 6 * runs["A"] + np.random.default_rng(2).normal(0, 1, 8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = analyze_experiment(runs, response_column="y", model="A*B*C", analysis_type=kinds)
    assert out["model_summary"]["df_residual"] == 0
