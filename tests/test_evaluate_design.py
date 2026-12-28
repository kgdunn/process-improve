"""Tests for the evaluate_design() design quality metrics API."""

from __future__ import annotations

import itertools
import math
import warnings
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments.designs import generate_design
from process_improve.experiments.evaluate import (
    _build_model_matrix,
    _compute_d_efficiency,
    _defining_relation_from_generators,
    _multiply_words,
    _parse_word,
    _roman,
    _word_to_str,
    evaluate_design,
)
from process_improve.experiments.factor import DesignResult, Factor
from process_improve.experiments.region import DesignRegion

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _continuous_factors(n: int, names: str | None = None) -> list[Factor]:
    """Create n continuous factors with default ranges."""
    if names and len(names) >= n:
        return [Factor(name=names[i], low=0, high=10) for i in range(n)]
    return [Factor(name=f"X{i + 1}", low=0, high=10) for i in range(n)]


def _full_factorial_df(k: int, names: str = "ABCDEFGHIJ") -> pd.DataFrame:
    """Create a 2^k full factorial design as a DataFrame of -1/+1 coded values."""
    n = 2**k
    cols = {}
    for i in range(k):
        cols[names[i]] = [1 if (j >> (k - 1 - i)) & 1 else -1 for j in range(n)]
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# Model matrix construction
# ---------------------------------------------------------------------------


class TestModelMatrix:
    """Test _build_model_matrix."""

    def test_main_effects_shape(self) -> None:
        """2^3 factorial with main_effects produces (8, 4) matrix."""
        df = _full_factorial_df(3)
        X, cols, _ = _build_model_matrix(df, "main_effects", ["A", "B", "C"])
        assert X.shape == (8, 4)  # intercept + 3 main effects
        assert "Intercept" in cols

    def test_interactions_shape(self) -> None:
        """2^3 factorial with interactions produces (8, 7+1) columns."""
        df = _full_factorial_df(3)
        X, _cols, _ = _build_model_matrix(df, "interactions", ["A", "B", "C"])
        # intercept + 3 main + 3 two-factor interactions = 7
        assert X.shape == (8, 7)

    def test_quadratic_shape(self) -> None:
        """Design with quadratic model includes squared terms."""
        # CCD has 3 levels per factor, so squared terms are estimable
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="ccd", alpha="face_centered")
        df = pd.DataFrame(result.design[["A", "B"]])
        X, _cols, _ = _build_model_matrix(df, "quadratic", ["A", "B"])
        # intercept + 2 main + 1 interaction + 2 squared = 6
        assert X.shape[1] == 6

    def test_none_defaults_to_interactions(self) -> None:
        """model=None should default to interactions."""
        df = _full_factorial_df(3)
        X_none, _cols_none, _ = _build_model_matrix(df, None, ["A", "B", "C"])
        X_int, _cols_int, _ = _build_model_matrix(df, "interactions", ["A", "B", "C"])
        np.testing.assert_array_equal(X_none, X_int)

    def test_explicit_formula_with_tilde(self) -> None:
        """Explicit formula with ~ should strip the LHS."""
        df = _full_factorial_df(2)
        X, _cols, _ = _build_model_matrix(df, "y ~ A + B", ["A", "B"])
        assert X.shape == (4, 3)  # intercept + 2 main

    def test_explicit_rhs_formula(self) -> None:
        """Explicit RHS formula (no ~) should work directly."""
        df = _full_factorial_df(2)
        X, _cols, _ = _build_model_matrix(df, "A * B", ["A", "B"])
        assert X.shape[1] == 4  # intercept + A + B + A:B


# ---------------------------------------------------------------------------
# D-efficiency
# ---------------------------------------------------------------------------


class TestDEfficiency:
    """Test D-efficiency metric."""

    def test_orthogonal_full_factorial(self) -> None:
        """Orthogonal 2^2 factorial with main-effects model has D-eff = 100%."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="d_efficiency")
        assert result["d_efficiency"] == pytest.approx(100.0, rel=1e-9)

    def test_full_factorial_interactions(self) -> None:
        """2^3 full factorial with full interaction model has D-eff = 100%."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="interactions", metric="d_efficiency")
        # Seven orthogonal columns of -1 and +1 in 8 runs: X'X = 8 I, and |X'X|^(1/7) / 8 = 1.
        assert result["d_efficiency"] == pytest.approx(100.0, rel=1e-9)

    def test_singular_returns_none(self) -> None:
        """Rank-deficient design returns None for D-efficiency."""
        # 2^2 factorial trying to fit quadratic is rank-deficient
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="quadratic", metric="d_efficiency")
        assert result["d_efficiency"] is None

    def test_fractional_less_than_full(self) -> None:
        """Fractional factorial should have lower D-eff than full factorial for same model."""
        factors = _continuous_factors(4, "ABCD")
        frac = generate_design(factors, design_type="fractional_factorial", generators=["D=ABC"], n_center_points=0)
        full = generate_design(factors, design_type="full_factorial", n_center_points=0)
        d_frac = evaluate_design(frac, model="main_effects", metric="d_efficiency")["d_efficiency"]
        d_full = evaluate_design(full, model="main_effects", metric="d_efficiency")["d_efficiency"]
        assert d_frac is not None
        assert d_full is not None
        # Both should be valid; full factorial should be at least as good
        assert d_full >= d_frac - 1.0  # small tolerance


# ---------------------------------------------------------------------------
# G-efficiency
# ---------------------------------------------------------------------------


class TestGEfficiency:
    """Test G-efficiency metric."""

    def test_orthogonal_design(self) -> None:
        """Orthogonal design should have high G-efficiency."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="g_efficiency")
        assert result["g_efficiency"] is not None
        assert result["g_efficiency"] > 80.0

    def test_returns_max_prediction_variance(self) -> None:
        """G-efficiency result should include max_prediction_variance."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="g_efficiency")
        assert "max_prediction_variance" in result

    def test_singular_returns_none(self) -> None:
        """Singular design returns None for G-efficiency."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="quadratic", metric="g_efficiency")
        assert result["g_efficiency"] is None


# ---------------------------------------------------------------------------
# I-criterion
# ---------------------------------------------------------------------------


class TestAveragePredictionVariance:
    """The I-criterion: the prediction variance averaged over the region."""

    def test_two_by_two_factorial(self) -> None:
        """For a 2^2 main-effects design, f(x)'(X'X)^-1 f(x) = (1 + x1^2 + x2^2) / 4; its cube mean is 5/12."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="average_prediction_variance", n_samples=200_000)
        assert result["average_prediction_variance"] == pytest.approx(5 / 12, abs=0.005)

    def test_i_optimality_alias(self) -> None:
        df = _full_factorial_df(2)
        assert "average_prediction_variance" in evaluate_design(df, model="main_effects", metric="i_optimality")

    def test_i_efficiency_is_an_unknown_metric(self) -> None:
        """Removed in 2.0.0: the error names it and lists the metrics there are, the I-criterion among them."""
        df = _full_factorial_df(2)
        with pytest.raises(ValueError, match=r"Unknown metric\(s\): \['i_efficiency'\].*'average_prediction_variance'"):
            evaluate_design(df, model="main_effects", metric="i_efficiency")

    def test_all_metrics_include_the_i_criterion(self) -> None:
        df = _full_factorial_df(3)
        assert "average_prediction_variance" in evaluate_design(df, model="main_effects", metric="all", n_samples=1000)


# ---------------------------------------------------------------------------
# Prediction variance
# ---------------------------------------------------------------------------


class TestPredictionVariance:
    """Test prediction variance metric."""

    def test_returns_list(self) -> None:
        """Prediction variance returns a list of values, one per design point."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="prediction_variance")
        assert len(result["prediction_variance"]) == 4

    def test_hat_matrix_diagonal(self) -> None:
        """For orthogonal 2^k with full model, hat diagonal = p/N at every point."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="prediction_variance")
        # p = 4 (intercept + 3 main), N = 8; h_ii = p/N = 0.5
        for v in result["prediction_variance"]:
            assert v == pytest.approx(0.5, abs=1e-10)

    def test_includes_summary_stats(self) -> None:
        """Result should include mean, max, min."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="prediction_variance")
        assert "mean" in result
        assert "max" in result
        assert "min" in result

    def test_singular_returns_none(self) -> None:
        """Singular design returns None for prediction variance."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="quadratic", metric="prediction_variance")
        assert result["prediction_variance"] is None


# ---------------------------------------------------------------------------
# VIF
# ---------------------------------------------------------------------------


class TestVIF:
    """Test VIF metric."""

    def test_orthogonal_all_ones(self) -> None:
        """Orthogonal 2^k design has VIF = 1 for all terms."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="vif")
        vif = result["vif"]
        for name, value in vif.items():
            assert value == pytest.approx(1.0, abs=0.01), f"VIF for {name} should be 1.0"

    def test_returns_dict_keyed_by_term(self) -> None:
        """VIF returns a dict mapping term names to VIF values."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="vif")
        vif = result["vif"]
        assert isinstance(vif, dict)
        assert "A" in vif
        assert "B" in vif

    def test_excludes_intercept(self) -> None:
        """VIF should not include the intercept term."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="vif")
        vif = result["vif"]
        assert "Intercept" not in vif

    def test_singular_returns_none(self) -> None:
        """Singular design returns None for VIF."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="quadratic", metric="vif")
        assert result["vif"] is None


# ---------------------------------------------------------------------------
# Condition number
# ---------------------------------------------------------------------------


class TestConditionNumber:
    """Test condition number metric."""

    def test_orthogonal_low(self) -> None:
        """Orthogonal design should have low condition number."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="condition_number")
        assert result["condition_number"] < 5.0

    def test_always_positive(self) -> None:
        """Condition number should always be positive."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="condition_number")
        assert result["condition_number"] > 0


# ---------------------------------------------------------------------------
# Power
# ---------------------------------------------------------------------------


class TestPower:
    """Test power analysis metric."""

    def test_large_effect_near_one(self) -> None:
        """Large effect size produces power near 1.0."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="power", effect_size=10.0, sigma=1.0)
        power = result["power"]
        for name, pwr in power.items():
            assert pwr > 0.99, f"Power for {name} should be near 1.0 for large effect"

    def test_small_effect_low(self) -> None:
        """Small effect size produces low power."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="power", effect_size=0.01, sigma=1.0)
        power = result["power"]
        for name, pwr in power.items():
            assert pwr < 0.5, f"Power for {name} should be low for small effect"

    def test_more_runs_more_power(self) -> None:
        """More runs (replicated design) should yield higher power."""
        factors = _continuous_factors(3, "ABC")
        single = generate_design(factors, design_type="full_factorial", n_center_points=0, n_replicates=1)
        double = generate_design(factors, design_type="full_factorial", n_center_points=0, n_replicates=2)
        p1 = evaluate_design(single, model="main_effects", metric="power", effect_size=2.0, sigma=1.0)
        p2 = evaluate_design(double, model="main_effects", metric="power", effect_size=2.0, sigma=1.0)
        # Pick any factor - power should be higher with 2x runs
        assert p2["power"]["A"] >= p1["power"]["A"] - 0.01

    def test_power_says_when_interactions_would_bias_the_tested_coefficients(self) -> None:
        """A 12-run Plackett-Burman design reported 99% power for a factor it found 0.2% of the time.

        Each main effect carries a third of every interaction among the other factors, so an
        active interaction outside the main-effects model shrinks or inflates it.
        """
        design = generate_design(_continuous_factors(8), design_type="plackett_burman", n_center_points=0)
        result = evaluate_design(design, model="main_effects", metric="power", effect_size=6.0, sigma=3.0)
        assert result["power"]["X7"] > 0.95  # what the main-effects model alone promises
        exposure = result["alias_exposure"]
        assert set(exposure) == {f"X{i}" for i in range(1, 9)}
        assert exposure["X7"] == {"aliased_interactions": 21, "max_abs_weight": pytest.approx(1 / 3)}
        assert "real power can be much lower" in result["power_assumes"]

    @pytest.mark.parametrize(
        "kwargs",
        [{"design_type": "dsd", "n_center_points": 3}, {"design_type": "fractional_factorial", "resolution": 4}],
    )
    def test_power_has_no_alias_caveat_when_main_effects_are_clear_of_interactions(self, kwargs: dict) -> None:
        design = generate_design(_continuous_factors(8), **kwargs)
        result = evaluate_design(design, model="main_effects", metric="power", effect_size=6.0, sigma=3.0)
        assert "alias_exposure" not in result
        assert "power_assumes" not in result

    def test_power_curve_when_no_effect_size(self) -> None:
        """When effect_size is None, return power curves."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="power", sigma=1.0)
        assert "power_curves" in result
        # Each term should have a list of {effect_size, power} dicts
        for curve in result["power_curves"].values():
            assert len(curve) > 0
            assert "effect_size" in curve[0]
            assert "power" in curve[0]

    def test_saturated_model_returns_none(self) -> None:
        """Saturated model (0 residual DF) returns None for power."""
        df = _full_factorial_df(3)
        # 8 runs, interactions model = 7 params + intercept = 8 → not fully saturated
        evaluate_design(df, model="interactions", metric="power", effect_size=2.0, sigma=1.0)
        # With N=8, p=7 (intercept + 3 main + 3 2FI), df_resid = 1
        # This should still compute (1 df_resid is nonzero)
        # But a truly saturated case:
        df2 = _full_factorial_df(2)  # 4 runs
        # interactions: intercept + A + B + A:B = 4 params → 0 df_resid
        result2 = evaluate_design(df2, model="interactions", metric="power", effect_size=2.0, sigma=1.0)
        assert result2["power"] is None


# ---------------------------------------------------------------------------
# Degrees of freedom
# ---------------------------------------------------------------------------


class TestDegreesOfFreedom:
    """Test degrees of freedom metric."""

    def test_full_factorial_main_effects(self) -> None:
        """2^3 full factorial, main effects model."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="degrees_of_freedom")
        dof = result["degrees_of_freedom"]
        assert dof["model"] == 3  # 3 main effects
        assert dof["residual"] == 4  # 8 - 4
        assert dof["total"] == 7  # 8 - 1

    def test_components_sum(self) -> None:
        """df_model + df_residual + 1 (intercept) = df_total + 1 = N."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="degrees_of_freedom")
        dof = result["degrees_of_freedom"]
        assert dof["model"] + dof["residual"] + 1 == len(df)

    def test_saturated(self) -> None:
        """Saturated design has 0 residual DF."""
        df = _full_factorial_df(2)  # 4 runs
        result = evaluate_design(df, model="interactions", metric="degrees_of_freedom")
        dof = result["degrees_of_freedom"]
        assert dof["residual"] == 0

    def test_replicated_has_pure_error(self) -> None:
        """Replicated design should report pure_error and lack_of_fit DF."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0, n_replicates=2)
        metrics = evaluate_design(result, model="main_effects", metric="degrees_of_freedom")
        dof = metrics["degrees_of_freedom"]
        assert "pure_error" in dof
        assert dof["pure_error"] == 4  # 8 - 4 distinct points


# ---------------------------------------------------------------------------
# Alias structure
# ---------------------------------------------------------------------------


class TestAliasStructure:
    """Test alias structure metric."""

    def test_half_fraction(self) -> None:
        """2^(4-1) with D=ABC: main effects are aliased with 3FI."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D"]]
        result = generate_design(factors, design_type="fractional_factorial", generators=["D=ABC"], n_center_points=0)
        metrics = evaluate_design(result, metric="alias_structure")
        aliases = metrics["alias_structure"]
        assert len(aliases) > 0
        # A should be aliased with BCD
        a_alias = [a for a in aliases if a.startswith("A ")]
        assert len(a_alias) == 1
        assert "BCD" in a_alias[0]

    def test_full_factorial_no_aliases_from_generators(self) -> None:
        """Full factorial has no generators, so generator-based aliasing is empty."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)
        metrics = evaluate_design(result, metric="alias_structure")
        # No generators → falls back to correlation-based, which should find none
        aliases = metrics["alias_structure"]
        assert len(aliases) == 0

    def test_raw_dataframe_correlation_fallback(self) -> None:
        """Raw DataFrame without generators should use correlation fallback."""
        # Create a fractional factorial manually: 2^(3-1) with C=AB
        df = pd.DataFrame({"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1], "C": [1, -1, -1, 1]})
        # C = A*B, so aliasing should be detected
        metrics = evaluate_design(df, metric="alias_structure")
        aliases = metrics["alias_structure"]
        assert len(aliases) > 0


# ---------------------------------------------------------------------------
# Confounding
# ---------------------------------------------------------------------------


class TestConfounding:
    """Test confounding metric."""

    def test_res_iii(self) -> None:
        """Resolution III design has main effects confounded with 2FI."""
        # 2^(3-1) with C=AB is resolution III
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C"]]
        result = generate_design(factors, design_type="fractional_factorial", generators=["C=AB"], n_center_points=0)
        metrics = evaluate_design(result, metric="confounding")
        confounding = metrics["confounding"]
        assert len(confounding) > 0
        # A is confounded with BC
        a_conf = [c for c in confounding if c["effect"] == "A"]
        assert len(a_conf) == 1
        assert "BC" in a_conf[0]["confounded_with"]


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


class TestResolution:
    """Test resolution metric."""

    def test_from_design_result(self) -> None:
        """Resolution should be passed through from DesignResult metadata."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D", "E"]]
        result = generate_design(factors, design_type="fractional_factorial", resolution=3, n_center_points=0)
        metrics = evaluate_design(result, metric="resolution")
        assert metrics["resolution"] is not None

    def test_from_generators(self) -> None:
        """Resolution computed from generators."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D"]]
        result = generate_design(factors, design_type="fractional_factorial", generators=["D=ABC"], n_center_points=0)
        # D=ABC → I=ABCD → resolution IV
        metrics = evaluate_design(result, metric="resolution")
        res = metrics["resolution"]
        assert res == 4
        assert metrics["roman"] == "IV"

    def test_none_for_full_factorial(self) -> None:
        """Full factorial has no resolution."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)
        metrics = evaluate_design(result, metric="resolution")
        assert metrics["resolution"] is None


# ---------------------------------------------------------------------------
# Defining relation
# ---------------------------------------------------------------------------


class TestDefiningRelation:
    """Test defining relation metric."""

    def test_single_generator(self) -> None:
        """D=ABC gives I=ABCD."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D"]]
        result = generate_design(factors, design_type="fractional_factorial", generators=["D=ABC"], n_center_points=0)
        metrics = evaluate_design(result, metric="defining_relation")
        dr = metrics["defining_relation"]
        assert dr is not None
        assert any("ABCD" in word for word in dr)

    def test_two_generators(self) -> None:
        """D=AB, E=AC gives 3 defining words."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D", "E"]]
        result = generate_design(
            factors,
            design_type="fractional_factorial",
            generators=["D=AB", "E=AC"],
            n_center_points=0,
        )
        metrics = evaluate_design(result, metric="defining_relation")
        dr = metrics["defining_relation"]
        assert dr is not None
        assert len(dr) == 3  # ABD, ACE, and BCDE

    def test_none_for_non_fractional(self) -> None:
        """Full factorial returns None for defining relation."""
        df = _full_factorial_df(2)
        metrics = evaluate_design(df, metric="defining_relation")
        assert metrics["defining_relation"] is None


class TestDefiningRelationFromTheRuns:
    """#1679 item 2: a fraction given as its runs, without generators, has its defining relation found from them."""

    @staticmethod
    def _runs(**columns: str) -> pd.DataFrame:
        """Return the 8 runs of A, B and C, with each further factor the product of the factors named."""
        base = pd.DataFrame(list(itertools.product((-1, 1), repeat=3)), columns=list("ABC"))
        for name, word in columns.items():
            sign = -1 if word.startswith("-") else 1
            base[name] = sign * base[list(word.lstrip("-"))].prod(axis=1)
        return base

    @pytest.mark.parametrize(
        ("columns", "words", "resolution"),
        [
            ({"D": "ABC"}, ["I=ABCD"], 4),
            ({"D": "-ABC"}, ["I=-ABCD"], 4),
            ({"D": "AB", "E": "AC"}, ["I=ABD", "I=ACE", "I=BCDE"], 3),
        ],
    )
    def test_a_fraction_given_as_runs(self, columns: dict, words: list[str], resolution: int) -> None:
        found = evaluate_design(self._runs(**columns), metric=["defining_relation", "resolution"])
        assert (found["defining_relation"], found["resolution"]) == (words, resolution)
        assert "notes" not in found

    def test_the_same_relation_as_the_generators_give(self) -> None:
        factors = [Factor(name=n, low=0, high=10) for n in "ABCDEFG"]
        result = generate_design(factors, design_type="fractional_factorial", generators=["E=ABC", "F=-BCD", "G=ACD"])
        runs = result.design[[f.name for f in factors]]
        assert evaluate_design(runs, metric="defining_relation") == evaluate_design(result, metric="defining_relation")
        assert evaluate_design(runs, metric="resolution")["resolution"] == 4

    def test_center_runs_units_and_a_two_level_label_are_read(self) -> None:
        runs = self._runs(D="ABC")
        centres = pd.DataFrame(0, index=range(3), columns=list("ABCD"))
        assert evaluate_design(pd.concat([runs, centres]), metric="resolution")["resolution"] == 4
        runs["A"] = 150 + 25 * runs["A"]
        runs["C"] = runs["C"].map({-1: "x", 1: "y"})
        assert evaluate_design(runs, metric="defining_relation")["defining_relation"] == ["I=ABCD"]

    @pytest.mark.parametrize(
        ("design_type", "says"),
        [("plackett_burman", "not a regular fraction"), ("ccd", "two levels")],
    )
    def test_runs_that_are_not_a_regular_fraction_say_why(self, design_type: str, says: str) -> None:
        names = "ABCDEFGHIJK" if design_type == "plackett_burman" else "ABC"
        result = generate_design([Factor(name=n, low=-1, high=1) for n in names], design_type=design_type)
        found = evaluate_design(result.design[list(names)], metric=["resolution", "defining_relation"])
        assert (found["resolution"], found["defining_relation"]) == (None, None)
        assert says in found["notes"]["resolution"]

    def test_a_relation_too_long_to_list_still_gives_the_resolution(self) -> None:
        """31 factors in 32 runs have 2 to the 26 words: too many to list, yet the shortest has three letters."""
        base = pd.DataFrame(list(itertools.product((-1, 1), repeat=5)), columns=list("ABCDE"))
        words = [w for r in range(1, 6) for w in itertools.combinations("ABCDE", r)]
        runs = pd.DataFrame({f"x{i}": base[list(w)].prod(axis=1) for i, w in enumerate(words)})
        found = evaluate_design(runs, metric=["resolution", "defining_relation"])
        assert (found["resolution"], found["defining_relation"]) == (3, None)
        assert "2^26 words" in found["notes"]["defining_relation"]

    @pytest.mark.parametrize(
        ("column", "model"), [("Block", "A + B + C + D + E + Block"), ("RunOrder", "A + B + RunOrder")]
    )
    def test_a_block_or_run_order_in_the_model_is_not_a_factor_of_the_relation(self, column: str, model: str) -> None:
        """Blocks on ABC, or the run order, would otherwise add words such as ABC*Block to I = ABCDE."""
        base = pd.DataFrame(list(itertools.product((-1, 1), repeat=4)), columns=list("ABCD"))
        runs = base.assign(E=base.prod(axis=1))
        runs[column] = (base[list("ABC")].prod(axis=1) + 3) // 2 if column == "Block" else range(1, 17)
        found = evaluate_design(runs, model=model, metric=["resolution", "defining_relation", "minimum_aberration"])
        assert (found["resolution"], found["defining_relation"]) == (5, ["I=ABCDE"])
        assert found["minimum_aberration"]["wordlength_pattern"] == [0, 0, 1]

    def test_center_runs_beside_a_two_level_label(self) -> None:
        """A center run has every numeric factor at its center; a label factor has no center, so it is at a level."""
        runs = self._runs(D="ABC")
        runs["C"] = runs["C"].map({-1: "x", 1: "y"})
        centres = pd.DataFrame({"A": 0, "B": 0, "C": ["x", "y"], "D": 0})
        found = evaluate_design(pd.concat([runs, centres]), metric=["resolution", "minimum_aberration"])
        assert found["resolution"] == 4
        assert found["minimum_aberration"]["wordlength_pattern"] == [0, 1]

    @pytest.mark.parametrize(
        ("levels", "said"), [(["x"], "'Op' has 1 level:"), (["x", "y", "z"], "'Op' has 3 levels:")]
    )
    def test_a_label_factor_not_at_two_levels_is_named(self, levels: list[str], said: str) -> None:
        """A label of one level was said to have more than two, and the note did not say which (#1679)."""
        runs = self._runs(D="ABC").assign(Op=lambda frame: [levels[i % len(levels)] for i in range(len(frame))])
        found = evaluate_design(runs, model="main_effects", metric="defining_relation")
        assert found["notes"]["defining_relation"] == f"The factor {said} not a two-level fraction."


# ---------------------------------------------------------------------------
# Clear effects
# ---------------------------------------------------------------------------


class TestClearEffects:
    """Test clear effects metric."""

    def test_res_iv_clear_main_effects(self) -> None:
        """In a Resolution IV design, all main effects should be clear."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D"]]
        result = generate_design(factors, design_type="fractional_factorial", generators=["D=ABC"], n_center_points=0)
        metrics = evaluate_design(result, metric="clear_effects")
        clear = metrics["clear_effects"]
        # Resolution IV: main effects aliased only with 3FI → all main effects clear
        assert set(clear["main_effects"]) == {"A", "B", "C", "D"}


# ---------------------------------------------------------------------------
# Minimum aberration
# ---------------------------------------------------------------------------


class TestMinimumAberration:
    """Test minimum aberration metric."""

    def test_wordlength_pattern(self) -> None:
        """D=ABC gives I=ABCD (length 4), so WLP = [0, 1] for A_3=0, A_4=1."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D"]]
        result = generate_design(factors, design_type="fractional_factorial", generators=["D=ABC"], n_center_points=0)
        metrics = evaluate_design(result, metric="minimum_aberration")
        ma = metrics["minimum_aberration"]
        wlp = ma["wordlength_pattern"]
        # I=ABCD has length 4; WLP starts at A_3: A_3=0, A_4=1
        assert wlp == [0, 1]

    def test_non_fractional(self) -> None:
        """Non-fractional design returns empty WLP."""
        df = _full_factorial_df(2)
        metrics = evaluate_design(df, metric="minimum_aberration")
        assert metrics["minimum_aberration"]["wordlength_pattern"] == []


# ---------------------------------------------------------------------------
# GF(2) word arithmetic internals
# ---------------------------------------------------------------------------


class TestWordArithmetic:
    """Test internal GF(2) word parsing and multiplication."""

    def test_parse_single_char_word(self) -> None:
        """Parse 'ABC' into factor indices {0, 1, 2}."""
        result = _parse_word("ABC", ["A", "B", "C", "D"])
        assert result == frozenset({0, 1, 2})

    def test_parse_with_i_prefix(self) -> None:
        """Parse 'I=ABCD' stripping the I= prefix."""
        result = _parse_word("I=ABCD", ["A", "B", "C", "D"])
        assert result == frozenset({0, 1, 2, 3})

    def test_parse_identity(self) -> None:
        """Parse 'I' returns empty set."""
        result = _parse_word("I", ["A", "B", "C"])
        assert result == frozenset()

    def test_parse_multi_char_names_skips_unknown_characters(self) -> None:
        """With multi-character names, a character that starts no name is skipped."""
        assert _parse_word("AQBB", ["A", "BB"]) == frozenset({0, 1})

    @pytest.mark.parametrize(("n", "numeral"), [(0, "0"), (2, "II"), (12, "XII")])
    def test_resolution_as_a_roman_numeral(self, n: int, numeral: str) -> None:
        """Resolutions are written in Roman numerals; zero (no numeral exists) is written as a number."""
        assert _roman(n) == numeral

    def test_multiply_words(self) -> None:
        """Multiplying {0,1} and {1,2} gives {0,2} (symmetric difference)."""
        w1 = frozenset({0, 1})
        w2 = frozenset({1, 2})
        assert _multiply_words(w1, w2) == frozenset({0, 2})

    def test_word_to_str(self) -> None:
        """Convert indices back to string."""
        result = _word_to_str(frozenset({0, 2, 3}), ["A", "B", "C", "D"])
        assert result == "ACD"

    def test_word_to_str_identity(self) -> None:
        """Empty frozenset gives 'I'."""
        result = _word_to_str(frozenset(), ["A", "B", "C"])
        assert result == "I"

    def test_defining_relation_single_generator(self) -> None:
        """D=ABC → full relation is [ABCD]."""
        words = _defining_relation_from_generators(["D=ABC"], ["A", "B", "C", "D"])
        strs = [_word_to_str(w, ["A", "B", "C", "D"]) for w in words]
        assert "ABCD" in strs
        assert len(words) == 1

    def test_defining_relation_two_generators(self) -> None:
        """D=AB, E=AC → relations ABD, ACE, BCDE."""
        words = _defining_relation_from_generators(["D=AB", "E=AC"], ["A", "B", "C", "D", "E"])
        strs = [_word_to_str(w, ["A", "B", "C", "D", "E"]) for w in words]
        assert len(words) == 3
        assert "ABD" in strs
        assert "ACE" in strs
        assert "BCDE" in strs


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


class TestDispatcher:
    """Test the evaluate_design dispatcher."""

    def test_single_metric_string(self) -> None:
        """metric='d_efficiency' works."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="main_effects", metric="d_efficiency")
        assert "d_efficiency" in result

    def test_multiple_metrics_list(self) -> None:
        """metric=['d_efficiency', 'vif'] returns both."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric=["d_efficiency", "vif"])
        assert "d_efficiency" in result
        assert "vif" in result

    def test_unknown_metric_raises(self) -> None:
        """Unknown metric name raises ValueError."""
        df = _full_factorial_df(2)
        with pytest.raises(ValueError, match="Unknown metric"):
            evaluate_design(df, model="main_effects", metric="nonexistent")

    def test_optimality_suffix_aliases_resolve(self) -> None:
        """The opposite suffix is accepted and keyed under the canonical name."""
        df = _full_factorial_df(3)
        # d_optimality -> d_efficiency (an _efficiency metric requested by _optimality)
        via_alias = evaluate_design(df, model="main_effects", metric="d_optimality")
        via_canon = evaluate_design(df, model="main_effects", metric="d_efficiency")
        assert "d_efficiency" in via_alias
        assert "d_optimality" not in via_alias
        assert via_alias["d_efficiency"] == via_canon["d_efficiency"]
        # a_efficiency -> a_optimality. Requesting the _efficiency spelling is now
        # valid (previously an unknown-metric error); a_optimality's own output
        # already carries both a_optimality and a_efficiency keys.
        via_alias_a = evaluate_design(df, model="main_effects", metric="a_efficiency")
        assert "a_optimality" in via_alias_a

    def test_metric_alias_in_list(self) -> None:
        """Aliases resolve inside a metric list alongside canonical names."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric=["d_optimality", "vif"])
        assert "d_efficiency" in result
        assert "vif" in result

    def test_accepts_design_result(self) -> None:
        """evaluate_design accepts a DesignResult object."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)
        metrics = evaluate_design(result, model="main_effects", metric="d_efficiency")
        assert "d_efficiency" in metrics

    def test_drops_run_order_column(self) -> None:
        """RunOrder column in design should be ignored."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)
        # DesignResult has RunOrder in the design
        metrics = evaluate_design(result, model="main_effects", metric="degrees_of_freedom")
        dof = metrics["degrees_of_freedom"]
        assert dof["model"] == 2  # only A and B as factors


# ---------------------------------------------------------------------------
# Tool spec wrapper
# ---------------------------------------------------------------------------


class TestToolSpec:
    """Test the LLM tool spec wrapper."""

    def test_basic_round_trip(self) -> None:
        """Tool wrapper returns JSON-serializable output."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "evaluate_design",
            {
                "design_matrix": [
                    {"A": -1, "B": -1},
                    {"A": 1, "B": -1},
                    {"A": -1, "B": 1},
                    {"A": 1, "B": 1},
                ],
                "model": "main_effects",
                "metric": "d_efficiency",
            },
        )
        assert "error" not in result
        assert "d_efficiency" in result

    def test_multiple_metrics(self) -> None:
        """Tool wrapper supports list of metrics."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "evaluate_design",
            {
                "design_matrix": [
                    {"A": -1, "B": -1},
                    {"A": 1, "B": -1},
                    {"A": -1, "B": 1},
                    {"A": 1, "B": 1},
                ],
                "metric": ["d_efficiency", "condition_number"],
            },
        )
        assert "error" not in result
        assert "d_efficiency" in result
        assert "condition_number" in result

    def test_error_handling(self) -> None:
        """Bad metric name returns error dict."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "evaluate_design",
            {"design_matrix": [{"A": -1}, {"A": 1}], "metric": "nonexistent"},
        )
        assert "error" in result


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


class TestIntegration:
    """Integration tests: generate_design -> evaluate_design pipeline."""

    def test_full_pipeline(self) -> None:
        """Generate a design, evaluate multiple metrics."""
        factors = [
            Factor(name="Temperature", low=150, high=200, units="degC"),
            Factor(name="Pressure", low=1, high=5, units="bar"),
            Factor(name="Time", low=10, high=60, units="min"),
        ]
        result = generate_design(factors, design_type="full_factorial", n_center_points=3)
        metrics = evaluate_design(
            result,
            model="main_effects",
            metric=["d_efficiency", "vif", "degrees_of_freedom", "condition_number"],
        )
        assert metrics["d_efficiency"] is not None
        assert all(v == pytest.approx(1.0, abs=0.1) for v in metrics["vif"].values())
        assert metrics["degrees_of_freedom"]["residual"] > 0
        assert metrics["condition_number"] > 0

    def test_ccd_quadratic(self) -> None:
        """CCD with quadratic model should have valid metrics."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="ccd", alpha="face_centered", n_center_points=3)
        metrics = evaluate_design(result, model="quadratic", metric=["d_efficiency", "degrees_of_freedom"])
        assert metrics["d_efficiency"] is not None
        assert metrics["degrees_of_freedom"]["residual"] > 0

    def test_fractional_cube_ccd_quadratic_full_rank(self) -> None:
        """A fractional-cube CCD is full-rank for the full second-order model."""
        factors = _continuous_factors(5, "ABCDE")
        result = generate_design(
            factors, design_type="ccd", cube="fractional", alpha="face_centered", n_center_points=6
        )
        metrics = evaluate_design(result, model="quadratic", metric=["d_efficiency", "vif", "power"])
        assert metrics["d_efficiency"] is not None
        assert metrics["vif"] is not None

    def test_fractional_factorial_aliases(self) -> None:
        """Fractional factorial should report alias structure and resolution."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D"]]
        result = generate_design(factors, design_type="fractional_factorial", generators=["D=ABC"], n_center_points=0)
        metrics = evaluate_design(
            result,
            metric=["alias_structure", "resolution", "defining_relation", "clear_effects", "minimum_aberration"],
        )
        assert len(metrics["alias_structure"]) > 0
        assert metrics["resolution"] == 4
        assert any("ABCD" in w for w in metrics["defining_relation"])
        assert "A" in metrics["clear_effects"]["main_effects"]
        assert metrics["minimum_aberration"]["wordlength_pattern"] == [0, 1]


# ---------------------------------------------------------------------------
# New model-aware metrics: A/E-optimality, correlation, alias matrix, FDS
# ---------------------------------------------------------------------------

# Five-factor pure main-effects-plus-quadratics model (11 terms incl. intercept).
_FACTORS_5 = list("ABCDE")
_PURE_QUADRATIC_5 = "+".join(_FACTORS_5) + "+" + "+".join(f"I({n}**2)" for n in _FACTORS_5)


def _rsm_factors() -> list[Factor]:
    """Five continuous factors coded on [-1, 1]."""
    return [Factor(name=n, low=-1, high=1) for n in _FACTORS_5]


def _coded(result: object) -> pd.DataFrame:
    """Extract the coded factor columns of a DesignResult as a plain DataFrame."""
    df = pd.DataFrame(result.design)  # type: ignore[attr-defined]
    return df[[c for c in df.columns if c in _FACTORS_5]].reset_index(drop=True).astype(float)


# A 25-run OMARS design for five factors, reproducing the published reference
# row (A=2.34, E=0.93, max|r|=0.00, I=0.51, G=0.84).  It is the conference-matrix
# foldover [C; -C; C; -C; 0] (a doubled DSD core plus one center run) and is
# verified by ``is_omars``.  The enumerated OMARS catalog is not shipped with
# the package; constructive generation of OMARS designs for small factor counts
# is planned, at which point this hand-embedded fixture can be replaced.
_OMARS_25 = pd.DataFrame(
    [
        [0, 1, 1, 1, 1],
        [-1, 0, -1, 1, 1],
        [-1, 1, 1, -1, 0],
        [-1, 1, -1, 0, -1],
        [1, 1, -1, -1, 1],
        [1, 1, 0, 1, -1],
        [0, -1, -1, -1, -1],
        [1, 0, 1, -1, -1],
        [1, -1, -1, 1, 0],
        [1, -1, 1, 0, 1],
        [-1, -1, 1, 1, -1],
        [-1, -1, 0, -1, 1],
        [0, 1, 1, 1, 1],
        [-1, 0, -1, 1, 1],
        [-1, 1, 1, -1, 0],
        [-1, 1, -1, 0, -1],
        [1, 1, -1, -1, 1],
        [1, 1, 0, 1, -1],
        [0, -1, -1, -1, -1],
        [1, 0, 1, -1, -1],
        [1, -1, -1, 1, 0],
        [1, -1, 1, 0, 1],
        [-1, -1, 1, 1, -1],
        [-1, -1, 0, -1, 1],
        [0, 0, 0, 0, 0],
    ],
    columns=_FACTORS_5,
    dtype=float,
)


class TestAOptimality:
    """Test A-optimality (trace of the inverse information matrix)."""

    def test_orthogonal_design(self) -> None:
        """Orthogonal 2^3 design: A = trace((X'X)^-1) is positive and small."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="a_optimality")
        # Orthogonal: X'X = 8 I, so trace((X'X)^-1) = 4 / 8 = 0.5.
        assert result["a_optimality"] == pytest.approx(0.5, abs=1e-9)
        assert result["a_efficiency"] is not None

    def test_singular_returns_none(self) -> None:
        """Rank-deficient design returns None for A-optimality."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="quadratic", metric="a_optimality")
        assert result["a_optimality"] is None


class TestEOptimality:
    """Test E-optimality (smallest eigenvalue of X'X)."""

    def test_orthogonal_design(self) -> None:
        """Orthogonal 2^3 design: every eigenvalue of X'X equals N = 8."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="e_optimality")
        assert result["e_optimality"] == pytest.approx(8.0, abs=1e-9)

    def test_none_with_a_note_when_singular(self) -> None:
        """A rank-deficient design has no E-optimality, as it has no D- or A-optimality."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="quadratic", metric="e_optimality")
        assert result["e_optimality"] is None
        assert "rank-deficient" in result["notes"]["e_optimality"]


class TestCorrelation:
    """Test the residualized second-order correlation summary."""

    def test_keys_present(self) -> None:
        """Correlation result exposes max/mean |r|, matrix, and terms."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        result = evaluate_design(df, model=_PURE_QUADRATIC_5, metric="correlation")
        corr = result["correlation"]
        assert {"max_abs_r", "mean_abs_r", "matrix", "terms"} <= set(corr)
        assert 0.0 <= corr["max_abs_r"] <= 1.0

    def test_omars_second_order_orthogonal(self) -> None:
        """The OMARS fixture has an orthogonal second-order block (max|r| = 0)."""
        result = evaluate_design(_OMARS_25, model=_PURE_QUADRATIC_5, metric="correlation")
        assert result["correlation"]["max_abs_r"] == pytest.approx(0.0, abs=1e-9)


class TestAliasMatrix:
    """Test the general alias (bias) matrix."""

    def test_keys_present(self) -> None:
        """Alias-matrix result exposes the matrix, terms, and summary norms."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        result = evaluate_design(df, model=_PURE_QUADRATIC_5, metric="alias_matrix")
        am = result["alias_matrix"]
        assert {"matrix", "model_terms", "alias_terms", "max_abs", "max_abs_main_effect_rows", "frobenius_norm"} <= set(
            am
        )
        # Box-Behnken aliases no two-factor interactions into the pure-quadratic model.
        assert am["max_abs"] == pytest.approx(0.0, abs=1e-9)

    def test_main_effect_rows_unbiased_for_omars(self) -> None:
        """OMARS keeps main effects clear of the omitted 2fi (main-row alias = 0)."""
        result = evaluate_design(_OMARS_25, model=_PURE_QUADRATIC_5, metric="alias_matrix")
        assert result["alias_matrix"]["max_abs_main_effect_rows"] == pytest.approx(0.0, abs=1e-9)


#: Davies (1956), Table 11-21: a 2^(5-2) with x4 = x1x2x3 and x5 = -x2x3.
_DAVIES = pd.DataFrame(
    [(-1, -1, -1, -1, -1), (-1, -1, 1, 1, 1), (-1, 1, -1, 1, 1), (-1, 1, 1, -1, -1),
     (1, -1, -1, 1, -1), (1, -1, 1, -1, 1), (1, 1, -1, -1, 1), (1, 1, 1, 1, -1)],
    columns=["x1", "x2", "x3", "x4", "x5"],
)  # fmt: skip
#: A 2^2 with three center runs (Box, Hunter and Hunter, Table 15.1).
_FIRST_ORDER = pd.DataFrame(
    [(-1, -1), (1, -1), (-1, 1), (1, 1), (0, 0), (0, 0), (0, 0)], columns=["time", "temperature"]
)


def _alias(design: pd.DataFrame, model: str, alias_terms: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a saturated or small design warns about its residual degrees of freedom
        out = evaluate_design(design, model=model, metric="alias_matrix", alias_terms=alias_terms)["alias_matrix"]
    return pd.DataFrame(out["matrix"], index=out["model_terms"], columns=out["alias_terms"])


class TestAliasMatrixWithTheSquares:
    def test_davies_first_order_design_aliases_each_square_with_the_mean(self) -> None:
        """Davies, 11.33 (p. 512): b0 -> b0 + b11 + b22 + b33 + b44 + b55, and b1 -> b1 - b45."""
        alias = _alias(_DAVIES, "x1 + x2 + x3 + x4 + x5", "quadratic")
        squares = [f"I(x{i} ** 2)" for i in range(1, 6)]
        assert alias.loc["Intercept", squares].tolist() == pytest.approx([1.0] * 5)
        assert alias.loc["x1", "x4:x5"] == pytest.approx(-1.0)
        assert alias.loc[["x1", "x2", "x3", "x4", "x5"], squares].abs().max().max() == pytest.approx(0.0)

    def test_centre_runs_dilute_the_squares_in_the_mean(self) -> None:
        """A 2^2 with three center runs: the mean carries 4/7 of each square."""
        alias = _alias(_FIRST_ORDER, "time + temperature", "quadratic")
        assert alias.loc["Intercept", ["I(time ** 2)", "I(temperature ** 2)"]].tolist() == pytest.approx([4 / 7] * 2)

    def test_the_default_aliases_against_the_interactions_only(self) -> None:
        assert not any(term.startswith("I(") for term in _alias(_DAVIES, "x1 + x2 + x3 + x4 + x5", "interactions"))

    def test_a_square_in_the_model_and_a_categorical_factor_have_no_square_column(self) -> None:
        design = _FIRST_ORDER.assign(catalyst=["A", "B", "A", "B", "A", "B", "A"])
        alias = _alias(design, "time + temperature + catalyst + I(time ** 2)", "quadratic")
        assert [term for term in alias.columns if term.startswith("I(")] == ["I(temperature ** 2)"]

    def test_an_unknown_alias_set_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"alias_terms must be one of \('interactions', 'quadratic'\)"):
            evaluate_design(_DAVIES, model="x1 + x2", metric="alias_matrix", alias_terms="cubic")


#: The 12-run Plackett-Burman design in 11 factors: its first run moved along one place at a time, and a run of -1.
_PB_FIRST = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]
_PB_12 = pd.DataFrame([_PB_FIRST[-i:] + _PB_FIRST[:-i] for i in range(11)] + [[-1] * 11], columns=list("ABCDEFGHJKL"))
#: The 15-run Box-Behnken design in three factors: the 2^2 of each pair with the third at 0, and three center runs.
_BOX_BEHNKEN_15 = pd.DataFrame(
    [
        [a if k == i else b if k == j else 0 for k in range(3)]
        for i, j in itertools.combinations(range(3), 2)
        for a, b in itertools.product([-1, 1], repeat=2)
    ]
    + [[0, 0, 0]] * 3,
    columns=["A", "B", "C"],
)
#: A 2^3 in standard order (A changes fastest), and the number of each run.
_STANDARD_ORDER = pd.DataFrame(itertools.product([-1, 1], repeat=3), columns=["C", "B", "A"]).assign(time=range(1, 9))


def _columns(design: pd.DataFrame, **options: object) -> tuple[pd.DataFrame, dict]:
    """Return the column correlations as a labelled frame (NaN where there is none), and the whole result."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a saturated or small design warns about its residual degrees of freedom
        found = evaluate_design(design, metric="column_correlation", **options)["column_correlation"]
    return pd.DataFrame(found["matrix"], index=found["terms"], columns=found["terms"], dtype=float), found


class TestColumnCorrelation:
    """The correlation between every pair of columns: the model's terms and the terms left out of it."""

    def test_box_behnken_squares_correlate_at_one_in_fourteen(self) -> None:
        """Each square is 1 in 8 runs of 15 and two are 1 together in 4: r = (4/15 - (8/15)^2) / (8/15 - (8/15)^2)."""
        r, found = _columns(_BOX_BEHNKEN_15, model="quadratic")
        expected = (4 / 15 - (8 / 15) ** 2) / (8 / 15 - (8 / 15) ** 2)
        assert expected == pytest.approx(-1 / 14)
        assert r.loc["I(A ** 2)", "I(B ** 2)"] == pytest.approx(-1 / 14)
        assert found["max_abs_r"] == pytest.approx(1 / 14)
        assert found["max_abs_r_main_effects"] == 0.0
        assert found["alias_terms"] == []
        assert found["max_abs_r_model_and_alias"] == 0.0

    def test_the_squares_left_out_of_the_model_are_listed_after_it(self) -> None:
        r, found = _columns(_BOX_BEHNKEN_15, model="main_effects", alias_terms="quadratic")
        assert found["model_terms"] == ["A", "B", "C"]
        assert found["alias_terms"] == ["A:B", "A:C", "B:C", "I(A ** 2)", "I(B ** 2)", "I(C ** 2)"]
        assert found["terms"] == found["model_terms"] + found["alias_terms"]
        assert r.loc["I(A ** 2)", "I(C ** 2)"] == pytest.approx(-1 / 14)
        assert "Intercept" not in found["terms"]

    def test_plackett_burman_main_effects_are_clear_of_each_other_and_not_of_the_interactions(self) -> None:
        """Each main effect is at 1/3 with the 45 interactions of the other ten factors, and at 0 with its own ten."""
        r, found = _columns(_PB_12, model="main_effects")
        assert found["max_abs_r_main_effects"] == 0.0
        assert found["max_abs_r_model_and_alias"] == pytest.approx(1 / 3)
        assert len(found["alias_terms"]) == 55
        for factor in _PB_12.columns:
            own = [term for term in found["alias_terms"] if factor in term.split(":")]
            others = [term for term in found["alias_terms"] if factor not in term.split(":")]
            assert (len(own), len(others)) == (10, 45)
            assert r.loc[factor, own].abs().max() == 0.0
            assert r.loc[factor, others].abs().to_numpy() == pytest.approx(1 / 3)

    def test_a_half_fraction_aliases_each_main_effect_with_one_interaction(self) -> None:
        """A 2^(3-1) with C = AB: A is the column of B:C, sign and all."""
        half = pd.DataFrame([(a, b, a * b) for a, b in itertools.product([-1, 1], repeat=2)], columns=["A", "B", "C"])
        r, found = _columns(half, model="main_effects")
        assert [r.loc["A", "B:C"], r.loc["B", "A:C"], r.loc["C", "A:B"]] == pytest.approx([1.0] * 3)
        assert found["max_abs_r_model_and_alias"] == pytest.approx(1.0)
        opposite = half.assign(C=-half["C"])
        assert _columns(opposite, model="main_effects")[0].loc["A", "B:C"] == pytest.approx(-1.0)

    def test_it_is_the_correlation_numpy_gives_for_each_pair_of_columns(self) -> None:
        """Runs at unequal settings, a covariate among them: every entry against ``numpy.corrcoef``."""
        rng = np.random.default_rng(1567)
        design = pd.DataFrame(rng.uniform(-1, 1, size=(11, 3)).round(2), columns=["A", "B", "z"])
        r, found = _columns(design, model="A + B + z + A:B", alias_terms="quadratic")
        a, b, z = (design[name].to_numpy() for name in design)
        by_hand = {
            "A": a, "B": b, "z": z, "A:B": a * b, "A:z": a * z, "B:z": b * z,
            "I(A ** 2)": a**2, "I(B ** 2)": b**2, "I(z ** 2)": z**2,
        }  # fmt: skip
        assert set(found["terms"]) == set(by_hand)
        assert found["model_terms"] == ["A", "B", "z", "A:B"]
        for first, second in itertools.combinations(by_hand, 2):
            assert r.loc[first, second] == pytest.approx(np.corrcoef(by_hand[first], by_hand[second])[0, 1], abs=1e-12)
        assert np.allclose(r, r.T)
        assert (np.diag(r) == 1.0).all()
        sizes = r.abs().where(~np.eye(len(r), dtype=bool))
        assert found["max_abs_r"] == pytest.approx(np.nanmax(sizes.to_numpy()))
        model, alias = found["model_terms"], found["alias_terms"]
        assert found["max_abs_r_model_and_alias"] == pytest.approx(sizes.loc[model, alias].max().max())
        assert found["max_abs_r_main_effects"] == pytest.approx(sizes.loc[["A", "B", "z"], ["A", "B", "z"]].max().max())

    def test_a_time_trend_in_the_model_is_a_column_like_any_other(self) -> None:
        """A 2^3 in standard order: the run number is at 4, 8 and 16 over sqrt(336) with A, B and C."""
        r, _ = _columns(_STANDARD_ORDER[["A", "B", "C", "time"]], model="A + B + C + time")
        assert r.loc["time", ["A", "B", "C"]].tolist() == pytest.approx([n / math.sqrt(336) for n in (4, 8, 16)])

    def test_a_square_of_a_two_level_design_has_no_correlation(self) -> None:
        r, found = _columns(_full_factorial_df(3), model="main_effects", alias_terms="quadratic")
        squares = ["I(A ** 2)", "I(B ** 2)", "I(C ** 2)"]
        assert found["constant_terms"] == squares
        assert r.loc[squares].isna().all().all()
        assert r.loc[:, squares].isna().all().all()
        assert found["matrix"][found["terms"].index("I(A ** 2)")] == [None] * len(found["terms"])
        assert found["max_abs_r"] == 0.0  # the other terms of a full factorial are orthogonal

    def test_three_levels_run_equally_often_are_uncorrelated_in_orthogonal_contrasts(self) -> None:
        """The default coding. In effect coding, (1, 0, -1) and (0, 1, -1), the same two columns are at one half."""
        design = pd.DataFrame(itertools.product([-1, 1], ["low", "mid", "high"], [-1, 1]), columns=["A", "Grade", "B"])
        _, found = _columns(design, model="main_effects")
        assert found["model_terms"] == ["Grade[O.1]", "Grade[O.2]", "A", "B"]
        assert found["max_abs_r_main_effects"] == 0.0
        r, effect = _columns(design, model="main_effects", categorical_coding="effect")
        assert r.loc["Grade[S.high]", "Grade[S.low]"] == pytest.approx(0.5)
        assert effect["max_abs_r_main_effects"] == pytest.approx(0.5)

    def test_it_is_there_for_fewer_runs_than_terms_where_the_alias_matrix_is_not(self) -> None:
        design = _PB_12.iloc[:6, :8]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = evaluate_design(design, model="main_effects", metric=["alias_matrix", "column_correlation"])
        assert found["alias_matrix"] is None
        columns = found["column_correlation"]
        assert len(columns["model_terms"]) == 8
        expected = max(
            abs(np.corrcoef(design[a], design[b])[0, 1]) for a, b in itertools.combinations(design.columns, 2)
        )
        assert columns["max_abs_r_main_effects"] == pytest.approx(expected)

    def test_a_mixture_model_has_no_intercept_to_leave_out(self) -> None:
        """A {3, 2} simplex lattice: two components are at -1/2."""
        blends = pd.DataFrame(
            [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)], columns=["x1", "x2", "x3"]
        )
        r, found = _columns(blends, model="scheffe_linear")
        assert found["model_terms"] == ["x1", "x2", "x3"]
        assert r.loc["x1", "x2"] == pytest.approx(-0.5)

    def test_one_factor_has_one_term_and_no_pair(self) -> None:
        _, found = _columns(pd.DataFrame({"A": [-1, 0, 1]}), model="main_effects")
        assert found["terms"] == ["A"]
        assert found["matrix"] == [[1.0]]
        assert (found["max_abs_r"], found["max_abs_r_main_effects"], found["max_abs_r_model_and_alias"]) == (0, 0, 0)

    def test_all_the_metrics_include_it(self) -> None:
        assert "column_correlation" in evaluate_design(_full_factorial_df(3), model="main_effects", metric="all")


class TestFDS:
    """Test the fraction-of-design-space (FDS) curve."""

    def test_payload_and_scaling(self) -> None:
        """FDS reports region metadata, quantiles, I/G, and the xN SPV variants."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        result = evaluate_design(df, model=_PURE_QUADRATIC_5, metric="fds", random_state=1)
        fds = result["fds"]
        assert fds["region"] == "cuboidal"
        assert fds["include_vertices"] is True
        assert fds["random_seed"] == 1
        n = df.shape[0]
        assert fds["scaled_average_prediction_variance"] == pytest.approx(fds["average_prediction_variance"] * n)
        assert fds["scaled_max_prediction_variance"] == pytest.approx(fds["max_prediction_variance"] * n)
        # The maximum prediction variance is at least the region average.
        assert fds["max_prediction_variance"] >= fds["average_prediction_variance"]

    def test_quantiles_monotone(self) -> None:
        """FDS quantiles are non-decreasing in the fraction of design space."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        fds = evaluate_design(df, model=_PURE_QUADRATIC_5, metric="fds", random_state=1)["fds"]
        keys = sorted(fds["quantiles"], key=float)
        values = [fds["quantiles"][k] for k in keys]
        assert values == sorted(values)


class TestReducedFormulaRegression:
    """Regression: explicit reduced formulas must not crash the region metrics."""

    def test_i_g_efficiency_explicit_pure_quadratic(self) -> None:
        """i/g efficiency for an 11-term reduced formula no longer raises (size 11 vs 21)."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        result = evaluate_design(
            df, model=_PURE_QUADRATIC_5, metric=["average_prediction_variance", "g_efficiency"], random_state=1
        )
        assert result["average_prediction_variance"] is not None
        assert result["g_efficiency"] is not None
        assert result["average_prediction_variance"] > 0
        assert result["max_prediction_variance"] >= result["average_prediction_variance"]


class TestAggregate:
    """Test metric='all' and the evaluate_all wrapper."""

    def test_metric_all_includes_every_metric(self) -> None:
        """metric='all' returns keys for every registered metric family."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        result = evaluate_design(df, model=_PURE_QUADRATIC_5, metric="all", effect_size=1.0, random_state=1)
        for key in ("d_efficiency", "a_optimality", "e_optimality", "correlation", "alias_matrix", "fds", "power"):
            assert key in result

    def test_evaluate_all_matches_metric_all(self) -> None:
        """evaluate_all is a thin wrapper over evaluate_design(metric='all')."""
        from process_improve.experiments.evaluate import evaluate_all

        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        a = evaluate_all(df, model=_PURE_QUADRATIC_5, effect_size=1.0, random_state=1)
        b = evaluate_design(df, model=_PURE_QUADRATIC_5, metric="all", effect_size=1.0, random_state=1)
        assert set(a) == set(b)
        assert a["a_optimality"] == pytest.approx(b["a_optimality"])


class TestGoldenMetrics:
    """Regression pins to two decimals, and the same quantities worked out from the design matrix.

    The pins were recorded from a numpy/scipy implementation that is not in the repository.
    ``test_the_row_follows_from_the_design_matrix`` works each of them out again, to more digits; the largest
    prediction variance it holds to a window of 5% only, since the package finds it in a sample of the region.

    Five factors on the 11-term main-effects-plus-pure-quadratics model, all
    designs confined to [-1, 1]^5, region cuboidal with uniform sampling plus
    the 2^5 vertices (random_state=1).  Stable/deterministic metrics (A, E,
    max|r|, region-average I, VIF, alias, power) are asserted tightly; the
    Monte-Carlo region maximum (G) is asserted with a modest tolerance.
    """

    # design name -> (A, E, max|r|, region-I, region-G, max VIF,
    #                 alias max|A|, main-row alias, power main, power quad)
    GOLDEN: ClassVar[dict[str, tuple[float, ...]]] = {
        "BBD": (1.05, 2.54, 0.15, 0.18, 0.84, 1.20, 0.00, 0.00, 0.97, 0.82),
        "CCD": (2.39, 2.00, 0.75, 0.31, 0.77, 3.20, 0.00, 0.00, 0.98, 0.32),
        "OMARS": (2.34, 0.93, 0.00, 0.51, 0.84, 1.00, 1.00, 0.00, 0.99, 0.46),
        "DSD": (3.70, 0.85, 0.13, 0.71, 1.05, 1.05, 1.09, 0.00, 0.42, 0.15),
    }

    def _design(self, name: str) -> pd.DataFrame:
        if name == "BBD":
            return _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        if name == "CCD":
            return _coded(
                generate_design(
                    _rsm_factors(), design_type="ccd", cube="fractional", alpha="face_centered", n_center_points=6
                )
            )
        if name == "DSD":
            return _coded(generate_design(_rsm_factors(), design_type="dsd"))
        return _OMARS_25

    @pytest.mark.parametrize("name", ["BBD", "CCD", "OMARS", "DSD"])
    def test_golden_row(self, name: str) -> None:
        df = self._design(name)
        gA, gE, gR, gI, gG, gVIF, gAlias, gMain, gPM, gPQ = self.GOLDEN[name]
        res = evaluate_design(
            df,
            model=_PURE_QUADRATIC_5,
            metric=["a_optimality", "e_optimality", "correlation", "fds", "vif", "alias_matrix", "power"],
            effect_size=1.0,
            random_state=1,
            n_samples=100_000,
        )
        assert res["a_optimality"] == pytest.approx(gA, abs=0.01)
        assert res["e_optimality"] == pytest.approx(gE, abs=0.01)
        assert res["correlation"]["max_abs_r"] == pytest.approx(gR, abs=0.01)
        assert res["fds"]["average_prediction_variance"] == pytest.approx(gI, abs=0.01)
        assert res["fds"]["max_prediction_variance"] == pytest.approx(gG, abs=0.05)
        assert max(res["vif"].values()) == pytest.approx(gVIF, abs=0.01)
        assert res["alias_matrix"]["max_abs"] == pytest.approx(gAlias, abs=0.01)
        assert res["alias_matrix"]["max_abs_main_effect_rows"] == pytest.approx(gMain, abs=0.01)
        power_main = np.mean([res["power"][n] for n in _FACTORS_5])
        power_quad = np.mean([res["power"][c] for c in res["power"] if c.startswith("I(")])
        assert power_main == pytest.approx(gPM, abs=0.01)
        assert power_quad == pytest.approx(gPQ, abs=0.01)

    @pytest.mark.parametrize("name", ["BBD", "CCD", "OMARS", "DSD"])
    def test_the_row_follows_from_the_design_matrix(self, name: str) -> None:
        """Every column of ``GOLDEN`` from its definition, with numpy and scipy alone."""
        design = self._design(name)
        res = evaluate_design(
            design,
            model=_PURE_QUADRATIC_5,
            metric=["a_optimality", "e_optimality", "correlation", "fds", "vif", "alias_matrix", "power"],
            effect_size=1.0,
            random_state=1,
            n_samples=100_000,
        )

        def expand(points: np.ndarray) -> np.ndarray:
            return np.column_stack([np.ones(len(points)), points, points**2])

        coded = design[_FACTORS_5].to_numpy(dtype=float)
        x = expand(coded)
        inverse = np.linalg.inv(x.T @ x)
        assert res["a_optimality"] == pytest.approx(np.trace(inverse), rel=1e-9)
        assert res["e_optimality"] == pytest.approx(np.linalg.eigvalsh(x.T @ x)[0], rel=1e-9)
        r = np.corrcoef(x[:, 1:], rowvar=False)
        assert res["correlation"]["max_abs_r"] == pytest.approx(np.abs(r - np.eye(10)).max(), abs=1e-9)
        assert max(res["vif"].values()) == pytest.approx(np.diag(np.linalg.inv(r)).max(), rel=1e-9)
        products = np.column_stack([coded[:, a] * coded[:, b] for a, b in itertools.combinations(range(5), 2)])
        alias = np.abs(inverse @ x.T @ products)
        assert res["alias_matrix"]["max_abs"] == pytest.approx(alias.max(), abs=1e-9)
        assert res["alias_matrix"]["max_abs_main_effect_rows"] == pytest.approx(alias[1:6].max(), abs=1e-9)

        # The two-sided t test of a coefficient of one standard deviation, at the 5% level.
        residual_df = len(design) - 11
        critical, center = stats.t.ppf(0.975, residual_df), 1 / np.sqrt(np.diag(inverse))
        power = stats.nct.sf(critical, residual_df, center) + stats.nct.cdf(-critical, residual_df, center)
        assert [res["power"][factor] for factor in _FACTORS_5] == pytest.approx(power[1:6], abs=1e-8)
        quadratic = [value for term, value in res["power"].items() if term.startswith("I(")]
        assert quadratic == pytest.approx(power[6:], abs=1e-8)

        # The average over the cube, from the moments of a uniform variable on -1 to 1: 1/3, 1/5 and 1/9.
        moments = np.full((11, 11), 0.0)
        moments[0, 0], moments[0, 6:], moments[6:, 0], moments[6:, 6:] = 1.0, 1 / 3, 1 / 3, 1 / 9
        np.fill_diagonal(moments[1:6, 1:6], 1 / 3)
        np.fill_diagonal(moments[6:, 6:], 1 / 5)
        average = res["fds"]["average_prediction_variance"]
        assert average == pytest.approx(np.trace(inverse @ moments), abs=1e-3)  # 3e-4 off at the most, by sampling
        # The largest value over a grid of nine levels. The package takes the largest over its sample of the region,
        # which is 3.6% below it for the CCD and 2.2% for the DSD.
        grid = expand(np.array(list(itertools.product(np.linspace(-1, 1, 9), repeat=5))))
        largest = np.einsum("ij,jk,ik->i", grid, inverse, grid).max()
        assert 0.95 * largest < res["fds"]["max_prediction_variance"] <= largest * (1 + 1e-9)

    def test_omars_fixture_is_valid(self) -> None:
        """The embedded 25-run OMARS fixture really is an OMARS design."""
        from process_improve.experiments.designs_omars import is_omars

        assert _OMARS_25.shape == (25, 5)
        assert is_omars(_OMARS_25.to_numpy())


# ---------------------------------------------------------------------------
# Edge-branch coverage for the new region / metric machinery
# ---------------------------------------------------------------------------


class TestRegionAndMetricEdgeCases:
    """Cover the error/edge branches of the new model-aware metrics."""

    def test_spherical_region(self) -> None:
        """region='spherical' samples the circumscribing ball and returns finite I/G."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        result = evaluate_design(
            df, model=_PURE_QUADRATIC_5, metric="fds", region="spherical", n_samples=2000, random_state=1
        )
        assert result["fds"]["region"] == "spherical"
        assert result["fds"]["max_prediction_variance"] >= result["fds"]["average_prediction_variance"] > 0

    def test_unknown_region_raises(self) -> None:
        """An unknown region name raises ValueError."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        with pytest.raises(ValueError, match="Unknown region"):
            evaluate_design(df, model=_PURE_QUADRATIC_5, metric="fds", region="bogus")

    def test_include_vertices_false(self) -> None:
        """include_vertices=False omits the cube corners from the region sample."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        fds = evaluate_design(
            df, model=_PURE_QUADRATIC_5, metric="fds", include_vertices=False, n_samples=2000, random_state=1
        )["fds"]
        assert fds["include_vertices"] is False
        assert fds["max_prediction_variance"] > 0

    def test_average_prediction_variance_singular_returns_none(self) -> None:
        """The average prediction variance is None for a rank-deficient design."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="quadratic", metric="average_prediction_variance")
        assert result["average_prediction_variance"] is None

    def test_alias_and_fds_singular_return_none(self) -> None:
        """alias_matrix and fds are None for a rank-deficient design."""
        df = _full_factorial_df(2)
        result = evaluate_design(df, model="quadratic", metric=["alias_matrix", "fds"])
        assert result["alias_matrix"] is None
        assert result["fds"] is None

    def test_correlation_fewer_than_two_second_order(self) -> None:
        """A main-effects model has no second-order block: max|r| is 0 with a note."""
        df = _full_factorial_df(3)
        result = evaluate_design(df, model="main_effects", metric="correlation")
        corr = result["correlation"]
        assert corr["max_abs_r"] == 0.0
        assert "note" in corr

    def test_alias_matrix_all_interactions_present(self) -> None:
        """When every 2fi is already in the model there is nothing to alias against."""
        df = _full_factorial_df(3)
        # ``interactions`` includes all two-factor interactions, so the omitted set is empty.
        result = evaluate_design(df, model="interactions", metric=["alias_matrix", "correlation"])
        am = result["alias_matrix"]
        assert am["alias_terms"] == []
        assert am["max_abs"] == 0.0
        # ``correlation`` exercises the ":" interaction branch of the term classifier.
        assert result["correlation"]["max_abs_r"] >= 0.0

    def test_block_column_in_factor_names_is_dropped(self) -> None:
        """A raw DataFrame carrying a Block column drops it from the factor set."""
        df = _full_factorial_df(2)
        df = df.assign(Block=1)
        result = evaluate_design(df, model="main_effects", metric="degrees_of_freedom")
        assert result["degrees_of_freedom"]["model"] == 2  # only A and B count as factors

    def test_factors_outside_a_region_are_drawn_from_their_levels(self) -> None:
        """A region over A and B leaves C at its observed levels, so C**2 is 1 in every sampled point.

        For the main-effects model of a 2^3 that makes the average (1 + 1/3 + 1/3 + 1) / 8 = 1/3,
        against 1/4 if C were sampled uniformly too.
        """
        region = DesignRegion([Factor(name=name, low=-1, high=1) for name in "AB"])
        out = evaluate_design(
            _full_factorial_df(3),
            model="main_effects",
            metric="average_prediction_variance",
            region=region,
            n_samples=4000,
        )
        assert out["average_prediction_variance"] == pytest.approx(1 / 3, abs=0.005)

    def test_a_design_region_without_its_support_points_misses_the_corners(self) -> None:
        """The region's support points carry the worst case; without them only the interior sample counts."""
        region = DesignRegion([Factor(name=name, low=-1, high=1) for name in "ABC"])
        design = _full_factorial_df(3)

        def max_variance(*, include_vertices: bool) -> float:
            return evaluate_design(
                design,
                model="main_effects",
                metric="g_efficiency",
                region=region,
                n_samples=500,
                include_vertices=include_vertices,
            )["max_prediction_variance"]

        assert max_variance(include_vertices=True) == pytest.approx(0.5)  # a corner: (1 + 3) / 8
        assert max_variance(include_vertices=False) < 0.5

    def test_a_recorded_unconstrained_region_means_the_cube(self) -> None:
        """A box region recorded without constraints evaluates exactly as the default cuboidal region."""
        design = _full_factorial_df(3)
        region = DesignRegion([Factor(name=name, low=-1, high=1) for name in "ABC"])
        recorded = DesignResult(
            design=design,
            design_actual=design,
            run_order=list(range(1, 9)),
            design_type="full_factorial",
            n_runs=8,
            n_factors=3,
            factor_names=list("ABC"),
            metadata={"region": region.to_dict()},
        )
        kwargs = {"model": "main_effects", "metric": "g_efficiency", "n_samples": 500}
        assert evaluate_design(recorded, **kwargs) == evaluate_design(design, **kwargs)

    def test_an_explicit_mixture_formula_is_kept(self) -> None:
        """A formula is not a Scheffe model name, so it is used as written: here the linear blending model."""
        mixture = generate_design([Factor(name=name, type="mixture") for name in "ABC"], design_type="mixture")
        formula = evaluate_design(mixture, model="A + B + C - 1", metric="d_efficiency")
        named = evaluate_design(mixture, model="scheffe_linear", metric="d_efficiency")
        assert formula["d_efficiency"] == pytest.approx(named["d_efficiency"])

    def test_an_all_categorical_design(self, recwarn: pytest.WarningsRecorder) -> None:
        """Label columns are compared as-is for replicates and are never checked for coded units."""
        design = pd.DataFrame({"M": list("xyxy"), "N": list("ppqq")})
        out = evaluate_design(design, model="main_effects", metric="degrees_of_freedom")
        assert out["degrees_of_freedom"] == {"model": 2, "residual": 1, "total": 3, "pure_error": 0, "lack_of_fit": 1}
        assert not [w for w in recwarn if "coded units" in str(w.message)]

    def test_the_intercept_alone_has_no_aliases(self) -> None:
        assert evaluate_design(_full_factorial_df(3), model="1", metric="alias_structure") == {"alias_structure": []}

    def test_an_interaction_that_is_constant_is_not_clear(self) -> None:
        """With B equal to A, A:B is the constant column and A and B alias each other: only C is clear."""
        design = pd.DataFrame({"A": [-1, 1, -1, 1], "B": [-1, 1, -1, 1], "C": [-1, -1, 1, 1]})
        out = evaluate_design(design, model="main_effects", metric="clear_effects")
        assert out["clear_effects"] == {"main_effects": ["C"], "two_factor_interactions": []}

    def test_moment_aberration_needs_two_runs(self) -> None:
        out = evaluate_design(pd.DataFrame({"A": [1], "B": [-1]}), model="1", metric="moment_aberration")
        assert out["moment_aberration"] == {
            "pattern": [],
            "note": "Design has 1 run(s); at least 2 are needed to form a pair.",
        }


class TestRecordedGeneratorsAndRelations:
    """Generator metadata that yields no defining word, and a relation recorded without generators."""

    @staticmethod
    def _result(**metadata: object) -> DesignResult:
        design = _full_factorial_df(3)
        return DesignResult(
            design=design,
            design_actual=design,
            run_order=list(range(1, 9)),
            design_type="fractional_factorial",
            n_runs=8,
            n_factors=3,
            factor_names=list("ABC"),
            **metadata,
        )

    def test_a_generator_that_cancels_gives_no_defining_word(self) -> None:
        """A=A multiplies to the identity, so there is no word to read a resolution or pattern from."""
        out = evaluate_design(
            self._result(generators=["A=A"]),
            model="main_effects",
            metric=["resolution", "alias_structure", "minimum_aberration"],
        )
        assert (out["resolution"], out["roman"]) == (None, None)
        assert out["notes"]["resolution"] == "No defining relation words found."
        assert out["alias_structure"] == []
        assert out["minimum_aberration"] == {"wordlength_pattern": [], "note": "No defining relation words found."}

    def test_a_recorded_relation_is_returned_without_generators(self) -> None:
        out = evaluate_design(
            self._result(defining_relation=["I=ABC"]), model="main_effects", metric="defining_relation"
        )
        assert out == {"defining_relation": ["I=ABC"]}


class TestFDSResolution:
    """Test the tunable-resolution FDS curve."""

    def test_default_is_coarse_quantiles_only(self) -> None:
        """With fds_resolution=None the output is the backward-compatible summary."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        fds = evaluate_design(df, model=_PURE_QUADRATIC_5, metric="fds", random_state=1)["fds"]
        assert "curve" not in fds
        assert len(fds["quantiles"]) == 11
        assert fds["fds_resolution"] is None

    def test_dense_curve(self) -> None:
        """fds_resolution=200 returns length-200 monotone arrays with min/max endpoints."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        n = df.shape[0]
        fds = evaluate_design(df, model=_PURE_QUADRATIC_5, metric="fds", fds_resolution=200, random_state=1)["fds"]
        curve = fds["curve"]
        pv = np.asarray(curve["prediction_variance"])
        frac = np.asarray(curve["fraction"])
        scaled = np.asarray(curve["scaled_prediction_variance"])
        assert pv.shape == frac.shape == scaled.shape == (200,)
        assert frac[0] == 0.0
        assert frac[-1] == pytest.approx(1.0)
        assert np.all(np.diff(pv) >= -1e-12)  # non-decreasing
        assert pv[-1] == pytest.approx(fds["max_prediction_variance"])
        assert pv[0] == pytest.approx(pv.min())
        assert np.allclose(scaled, pv * n)
        # The coarse quantile summary is still present for backward compatibility.
        assert len(fds["quantiles"]) == 11

    def test_resolution_below_two_raises(self) -> None:
        """fds_resolution must be at least 2."""
        df = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        with pytest.raises(ValueError, match="fds_resolution must be at least 2"):
            evaluate_design(df, model=_PURE_QUADRATIC_5, metric="fds", fds_resolution=1)

    def test_max_reproducible_and_published_values(self) -> None:
        """A fixed (n_samples, seed) is reproducible; 120k/seed-1 hits the published maxima."""
        bbd = _coded(generate_design(_rsm_factors(), design_type="box_behnken", n_center_points=6))
        first = evaluate_design(bbd, model=_PURE_QUADRATIC_5, metric="fds", n_samples=120_000, random_state=1)
        second = evaluate_design(bbd, model=_PURE_QUADRATIC_5, metric="fds", n_samples=120_000, random_state=1)
        assert first["fds"]["max_prediction_variance"] == second["fds"]["max_prediction_variance"]
        assert first["fds"]["max_prediction_variance"] == pytest.approx(0.84, abs=0.01)


# ---------------------------------------------------------------------------
# Mixed-level (categorical + continuous) factor support
# ---------------------------------------------------------------------------
import importlib.util  # noqa: E402

_HAS_PYOPTEX = importlib.util.find_spec("pyoptex") is not None
_needs_pyoptex = pytest.mark.skipif(not _HAS_PYOPTEX, reason="optimal designs require pyoptex")


def test_build_model_matrix_mixed_quadratic_is_partial_rsm() -> None:
    """A quadratic model with a categorical factor squares only the numeric factors.

    The categorical column stays a label column that patsy contrast-codes; it is
    never manually dummy-expanded (which would create singular cross terms) and
    never squared (a category has no square).
    """
    df = pd.DataFrame(
        {
            "cat": ["A", "B", "C", "A", "B", "C"],
            "x1": [-1.0, 0.0, 1.0, 1.0, -1.0, 0.0],
            "x2": [1.0, -1.0, 0.0, 0.0, 1.0, -1.0],
        }
    )
    _X, names, _info = _build_model_matrix(df, "quadratic", ["cat", "x1", "x2"])
    flat = [n.replace(" ", "") for n in names]
    # No square of the categorical factor.
    assert not any("I(cat**2)" in n for n in flat)
    # Categorical contrasts and continuous squares are present.
    assert any(n.startswith("cat[") for n in flat)
    assert "I(x1**2)" in flat
    assert "I(x2**2)" in flat


@pytest.mark.slow
@_needs_pyoptex
def test_generate_and_evaluate_mixed_level_design() -> None:
    """End-to-end: generate an optimal mixed-level design and evaluate it.

    generate_design must return a usable DesignResult with the categorical
    factor as labels, and evaluate_design must return finite quality metrics
    (D/I/G efficiency, condition number, degrees of freedom, FDS) rather than
    None / inf as it did when the categorical was dummy-expanded.
    """
    np.random.seed(42)  # noqa: NPY002  # pyoptex coordinate exchange reads the global RNG
    factors = [
        Factor(name="catalyst", type="categorical", levels=["A", "B", "C", "D"]),
        Factor(name="temp", type="continuous", low=50, high=90),
        Factor(name="conc", type="continuous", low=0.1, high=0.5),
        Factor(name="rate", type="continuous", low=1, high=9),
    ]
    res = generate_design(factors, design_type="i_optimal", budget=44, model_type="quadratic")
    # The categorical is carried as labels in both the coded and actual designs.
    assert set(res.design["catalyst"].unique()) <= {"A", "B", "C", "D"}
    assert set(res.design_actual["catalyst"].unique()) <= {"A", "B", "C", "D"}

    design = res.design.drop(columns=["RunOrder"])
    metrics = evaluate_design(
        design,
        model="quadratic",
        metric=[
            "d_efficiency",
            "average_prediction_variance",
            "g_efficiency",
            "condition_number",
            "degrees_of_freedom",
            "fds",
        ],
    )
    assert metrics["d_efficiency"] is not None
    assert metrics["d_efficiency"] > 0
    assert metrics["average_prediction_variance"] is not None
    assert metrics["g_efficiency"] is not None
    assert np.isfinite(metrics["condition_number"])
    assert metrics["degrees_of_freedom"]["model"] > 0
    assert metrics["fds"] is not None
    assert metrics["fds"]["average_prediction_variance"] > 0


# ---------------------------------------------------------------------------
# The information matrix, the estimable interactions, and exact region values
# ---------------------------------------------------------------------------

THREE_RUNS = pd.DataFrame({"x": [-1.0, 0.0, 1.0]})
ONE_FACTOR_QUADRATIC = "x + I(x ** 2)"


class TestInformationMatrix:
    def test_a_saturated_quadratic_in_one_factor(self) -> None:
        """Three runs at -1, 0 and +1: |M| = 4, trace(M^-1) = 3 and the smallest eigenvalue 0.44."""
        found = evaluate_design(THREE_RUNS, model=ONE_FACTOR_QUADRATIC, metric="information_matrix")[
            "information_matrix"
        ]
        assert found["xtx"] == [[3.0, 0.0, 2.0], [0.0, 2.0, 0.0], [2.0, 0.0, 2.0]]
        assert found["determinant"] == pytest.approx(4.0)
        assert found["d_criterion"] == pytest.approx(4.0 ** (1 / 3))
        assert found["a_criterion"] == pytest.approx(3.0)
        assert found["e_criterion"] == pytest.approx(0.4384, abs=1e-4)
        np.testing.assert_allclose(found["inverse"], [[1.0, 0.0, -1.0], [0.0, 0.5, 0.0], [-1.0, 0.0, 1.5]], atol=1e-12)
        assert found["coefficient_variances"]["I(x ** 2)"] == pytest.approx(1.5)
        assert (found["rank"], found["n_parameters"], found["residual_df"]) == (3, 3, 0)
        assert not found["is_diagonal"]

    def test_a_model_the_runs_cannot_estimate_has_no_inverse(self) -> None:
        """The full 2^3 model on the half fraction's four runs: rank 4 of 8 columns, determinant 0."""
        half = pd.DataFrame({"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1], "C": [1, -1, -1, 1]}, dtype=float)
        found = evaluate_design(half, model="A * B * C", metric="information_matrix")["information_matrix"]
        assert (found["rank"], found["n_parameters"], found["determinant"], found["d_criterion"]) == (4, 8, 0.0, 0.0)
        assert "inverse" not in found
        assert found["residual_df"] == 0

    def test_an_orthogonal_design_has_a_diagonal_information_matrix(self) -> None:
        found = evaluate_design(_full_factorial_df(3), model="interactions", metric="information_matrix")
        assert found["information_matrix"]["is_diagonal"]
        assert found["information_matrix"]["determinant"] == pytest.approx(8.0**7)


class TestEstimableInteractions:
    def test_a_full_factorial_estimates_every_interaction_beside_its_main_effects(self) -> None:
        found = evaluate_design(_full_factorial_df(3), model="main_effects", metric="estimable_interactions")
        assert found["estimable_interactions"]["n_estimable"] == 3
        assert found["estimable_interactions"]["n_omitted"] == 3

    def test_a_resolution_iii_fraction_estimates_none(self) -> None:
        """In the 2^(3-1), AB is C: the interactions add nothing to the main effects' columns."""
        half = pd.DataFrame({"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1], "C": [1, -1, -1, 1]}, dtype=float)
        found = evaluate_design(half, model="main_effects", metric="estimable_interactions")
        assert found["estimable_interactions"]["n_estimable"] == 0


class TestExactRegionValues:
    def test_the_exact_average_of_a_quadratic_in_one_factor(self) -> None:
        """d(x) = 1 - 1.5x^2 + 1.5x^4 averages 1 - 0.5 + 0.3 = 0.8 over [-1, 1]."""
        found = evaluate_design(
            THREE_RUNS, model=ONE_FACTOR_QUADRATIC, metric="average_prediction_variance", integration="exact"
        )
        assert found["average_prediction_variance"] == pytest.approx(0.8, abs=1e-12)

    def test_the_exact_average_of_a_square_with_a_categorical_factor(self) -> None:
        """A 2^2 in x and a two-level label: d = (1 + x^2 + c^2... ) averaged exactly, the label's levels equally."""
        square = _full_factorial_df(2)
        found = evaluate_design(square, model="main_effects", metric="average_prediction_variance", integration="exact")
        assert found["average_prediction_variance"] == pytest.approx(5 / 12, abs=1e-12)
        labelled = square.assign(C=["lo", "hi", "hi", "lo"])
        exact = evaluate_design(
            labelled, model="main_effects", metric="average_prediction_variance", integration="exact"
        )
        sampled = evaluate_design(labelled, model="main_effects", metric="average_prediction_variance")
        assert exact["average_prediction_variance"] == pytest.approx(sampled["average_prediction_variance"], rel=0.01)

    def test_exact_integration_falls_back_to_the_sample_over_a_sphere(self) -> None:
        found = evaluate_design(
            _full_factorial_df(2),
            model="main_effects",
            metric="average_prediction_variance",
            integration="exact",
            region="spherical",
        )
        assert "sampled" in found["notes"]["average_prediction_variance"]

    def test_the_searched_maximum_finds_a_peak_inside_the_region(self) -> None:
        """Runs at the ends and near them, none in the middle: the variance peaks at x = 0, between samples."""
        runs = pd.DataFrame({"x": [-1.0, -0.8, 0.8, 1.0]})
        grid = np.linspace(-1, 1, 200_001)
        model = np.column_stack([np.ones_like(grid), grid, grid**2])
        design = np.column_stack([np.ones(4), runs["x"], runs["x"] ** 2])
        largest = float(np.max(np.sum((model @ np.linalg.inv(design.T @ design)) * model, axis=1)))
        searched = evaluate_design(runs, model=ONE_FACTOR_QUADRATIC, metric="g_efficiency", max_search="optimize")
        sampled = evaluate_design(runs, model=ONE_FACTOR_QUADRATIC, metric="g_efficiency", n_samples=50)
        assert searched["max_prediction_variance"] == pytest.approx(largest, rel=1e-9)
        assert sampled["max_prediction_variance"] <= searched["max_prediction_variance"]

    @pytest.mark.parametrize(("option", "value"), [("integration", "quadrature"), ("max_search", "grid")])
    def test_an_unknown_option_is_refused(self, option: str, value: str) -> None:
        with pytest.raises(ValueError, match=option):
            evaluate_design(THREE_RUNS, model=ONE_FACTOR_QUADRATIC, **{option: value})


def _wind_tunnel_design() -> pd.DataFrame:
    """Dr. Cavendish's split-plot design in Goos and Jones (2011), Figure 10.2: 10 whole plots of 5 runs.

    The ride heights (x1, x2) are the hard-to-change factors, set on a 3^2 factorial with its center
    twice. A corner whole plot runs the 2^2 in yaw and grille (x3, x4) plus its center, an edge whole
    plot the four axial points plus the center, and the two center whole plots run the center five times.
    """
    runs = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            corner = a != 0 and b != 0
            sub = [(-1, -1), (1, -1), (-1, 1), (1, 1)] if corner else [(-1, 0), (1, 0), (0, -1), (0, 1)]
            for _ in range(2 if a == b == 0 else 1):
                plot = len(runs) // 5 + 1
                cells = [(0, 0)] * 5 if a == b == 0 else [*sub, (0, 0)]
                runs += [(plot, a, b, c, d) for c, d in cells]
    return pd.DataFrame(runs, columns=["WholePlot", "x1", "x2", "x3", "x4"]).astype(float)


WIND_TUNNEL_QUADRATIC = (
    "x1 + x2 + x3 + x4 + x1:x2 + x1:x3 + x1:x4 + x2:x3 + x2:x4 + x3:x4 "
    "+ I(x1 ** 2) + I(x2 ** 2) + I(x3 ** 2) + I(x4 ** 2)"
)


def _battery_design() -> pd.DataFrame:
    """Goos and Jones (2011), Table 11.2: a 48-run two-way split-plot design, 16 rows by 6 columns.

    Each row (a lot from the assembly stage, x1 to x4) runs in three of the six columns (curing
    cycles, x5 and x6): the odd rows in cycles 1 to 3, the even rows in cycles 4 to 6.
    """
    lots = [
        "--++",
        "+---",
        "----",
        "++-+",
        "-+-+",
        "+-++",
        "+--+",
        "+++-",
        "++++",
        "-+--",
        "+-+-",
        "-+++",
        "-++-",
        "--+-",
        "++--",
        "---+",
    ]
    cycles = {1: "--", 2: "++", 3: "-+", 4: "+-", 5: "++", 6: "-+"}
    sign = {"-": -1.0, "+": 1.0}
    runs = [
        [str(row), str(column), *(sign[v] for v in lot + cycles[column])]
        for row, lot in enumerate(lots, start=1)
        for column in ((1, 2, 3) if row % 2 else (4, 5, 6))
    ]
    return pd.DataFrame(runs, columns=["Row", "Column", "x1", "x2", "x3", "x4", "x5", "x6"])


class TestSplitPlotInformation:
    def test_the_variances_of_a_published_split_plot_design(self) -> None:
        """Goos and Jones (2011), Table 10.3, Marc's column: GLS variances with sigma_gamma^2 = sigma_eps^2 = 1."""
        found = evaluate_design(
            _wind_tunnel_design(),
            model=WIND_TUNNEL_QUADRATIC,
            metric=["information_matrix", "average_prediction_variance"],
            random_effects={"WholePlot": 1.0},
            integration="exact",
        )
        variances = found["information_matrix"]["coefficient_variances"]
        expected = {"Intercept": 0.429, "x1": 0.200, "x3": 0.042, "x1:x2": 0.300, "x1:x3": 0.050}
        expected |= {"x3:x4": 0.0625, "I(x1 ** 2)": 0.554, "I(x3 ** 2)": 0.125}
        for term, value in expected.items():
            assert variances[term] == pytest.approx(value, abs=5e-4), term
        assert np.mean(list(variances.values())) == pytest.approx(0.189, abs=5e-4)
        assert found["average_prediction_variance"] == pytest.approx(0.526, abs=5e-4)
        assert "WholePlot (10 groups, ratio 1)" in found["notes"]["random_effects"]

    def test_the_variances_of_a_two_way_split_plot_design(self) -> None:
        """Goos and Jones (2011), Table 11.3: rows and columns as random effects, all three variances one."""
        found = evaluate_design(
            _battery_design(), model="interactions", metric="information_matrix", random_effects={"Row": 1, "Column": 1}
        )
        variances = found["information_matrix"]["coefficient_variances"]
        expected = {"Intercept": 0.2734, "x1": 0.0859, "x5": 0.2237, "x6": 0.2109, "x1:x2": 0.0833}
        expected |= {"x1:x5": 0.0227, "x1:x6": 0.0234, "x5:x6": 0.2237}
        for term, value in expected.items():
            assert variances[term] == pytest.approx(value, abs=5e-5), term

    def test_it_equals_the_direct_inverse_of_the_runs_covariance(self) -> None:
        rng = np.random.default_rng(3)
        design = pd.DataFrame(rng.uniform(-1, 1, size=(12, 2)), columns=["A", "B"])
        design["WholePlot"] = np.repeat([1, 2, 3, 4], [2, 3, 3, 4])
        X = np.column_stack([np.ones(12), design["A"], design["B"], design["A"] * design["B"]])
        Z = (design["WholePlot"].to_numpy()[:, None] == np.arange(1, 5)).astype(float)
        direct = X.T @ np.linalg.solve(np.eye(12) + 2.5 * Z @ Z.T, X)
        found = evaluate_design(design, model="A * B", metric="information_matrix", random_effects={"WholePlot": 2.5})
        np.testing.assert_allclose(found["information_matrix"]["xtx"], direct, rtol=1e-12)
        np.testing.assert_allclose(found["information_matrix"]["inverse"], np.linalg.inv(direct), rtol=1e-10)

    def test_a_ratio_of_zero_gives_the_ordinary_least_squares_metrics(self) -> None:
        design = _wind_tunnel_design()
        gls = evaluate_design(design, model="quadratic", metric="all", random_effects={"WholePlot": 0.0})
        ols = evaluate_design(design, model="quadratic", metric="all")
        assert gls["d_efficiency"] == pytest.approx(ols["d_efficiency"])
        assert gls["average_prediction_variance"] == pytest.approx(ols["average_prediction_variance"])
        assert "random_effects" not in ols.get("notes", {})

    def test_the_group_column_is_needed(self) -> None:
        with pytest.raises(ValueError, match="'WholePlot', which is not a column"):
            evaluate_design(_full_factorial_df(2), random_effects={"WholePlot": 1.0})

    @pytest.mark.parametrize("ratio", [-0.5, float("nan")])
    def test_a_negative_or_undefined_ratio_is_refused(self, ratio: float) -> None:
        with pytest.raises(ValueError, match="variance ratio of random effect 'WholePlot'"):
            evaluate_design(_wind_tunnel_design(), random_effects={"WholePlot": ratio})

    def test_the_tool_passes_the_ratio_on(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        rows = _wind_tunnel_design().to_dict(orient="records")
        result = execute_tool_call(
            "evaluate_design",
            {
                "design_matrix": rows,
                "model": "quadratic",
                "metric": "a_optimality",
                "random_effects": {"WholePlot": 1.0},
            },
        )
        assert "error" not in result
        assert "random_effects" in result["notes"]


class TestAFactorNamedLikeAFunction:
    """A factor named I hides patsy's I() in every square term; it is evaluated under a stand-in, named I (#986)."""

    @staticmethod
    def _evaluate(name: str, model: str, **options: object) -> dict:
        factors = [Factor(name=n, low=-1, high=1) for n in ("A", "B", "C")]
        runs = generate_design(factors, design_type="box_behnken", random_state=1).design[["A", "B", "C"]]
        return evaluate_design(runs.set_axis([name, "B", "C"], axis=1), model=model.format(name), **options)

    @pytest.mark.parametrize(
        ("model", "options"),
        [
            pytest.param("quadratic", {"metric": ["vif", "power", "alias_matrix"], "effect_size": 2.0}, id="quadratic"),
            pytest.param("interactions", {"metric": "alias_matrix", "alias_terms": "quadratic"}, id="alias-squares"),
            pytest.param("{0} * B + C + I({0} ** 2)", {"metric": ["vif", "information_matrix"]}, id="formula"),
        ],
    )
    def test_the_metrics_are_those_of_the_same_factor_named_otherwise(self, model: str, options: dict) -> None:
        from process_improve.experiments._lm import real_names

        named_i = self._evaluate("I", model, **options)
        named_x = self._evaluate("X", model, **options)
        assert named_i == real_names(named_x, {"I": "X"})  # X read as I wherever it stands as a name
        assert "I(I ** 2)" in repr(named_i)

    def test_a_region_that_names_the_factors_keeps_the_refusal(self) -> None:
        """A region's limits name the factors too, so the stand-in is not used there; the error offers a rename."""
        from process_improve.experiments.models import UnsafeFormulaError

        region = DesignRegion([Factor(name=n, low=-1, high=1) for n in ("I", "B")], constraints=["I + B <= 1"])
        runs = pd.DataFrame({"I": [-1.0, 1.0, -1.0, 0.0, 0.0, -1.0], "B": [-1.0, -1.0, 1.0, 0.0, 1.0, 0.0]})
        with pytest.raises(UnsafeFormulaError, match=r"\.rename\(columns=\{'I': 'I_'\}\)"):
            evaluate_design(runs, model="quadratic", metric="d_efficiency", region=region)


def test_a_determinant_that_rounding_turned_negative_gives_no_d_efficiency() -> None:
    """The product X'X of a full-rank design has a positive determinant; a computed one can come out negative.

    It takes columns of very different lengths that are also nearly collinear, and whether the sign turns then
    depends on the processor's linear algebra. So the sign is set here: the determinant of this matrix is -3.
    """
    turned = SimpleNamespace(is_singular=False, XtX=np.array([[1.0, 2.0], [2.0, 1.0]]), p=2, N=4)
    assert _compute_d_efficiency(turned) == {"d_efficiency": None, "note": "X'X has non-positive determinant."}
