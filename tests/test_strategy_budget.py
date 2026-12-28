"""Tests for the multi-stage DOE budget allocation logic."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest

from process_improve.experiments.designs import generate_design
from process_improve.experiments.factor import Factor
from process_improve.experiments.strategy import budget as budget_module
from process_improve.experiments.strategy.budget import (
    _stage_fractions,
    allocate_budget,
    estimate_confirmation_runs,
    estimate_rsm_runs,
    estimate_screening_runs,
)
from process_improve.experiments.strategy.domain_templates import DOMAIN_TEMPLATES
from process_improve.experiments.strategy.engine import _n_parameters


def _factors(k: int) -> list[Factor]:
    return [Factor(name=f"X{i}", low=0, high=1) for i in range(k)]


class TestEstimateScreeningRuns:
    """Run-count estimation for screening designs."""

    def test_plackett_burman_rounds_up_to_multiple_of_four(self) -> None:
        assert estimate_screening_runs(5, "plackett_burman") == 8
        assert estimate_screening_runs(7, "plackett_burman") == 8
        assert estimate_screening_runs(8, "plackett_burman") == 12

    def test_definitive_screening(self) -> None:
        assert estimate_screening_runs(4, "definitive_screening") == 13
        assert estimate_screening_runs(8, "definitive_screening") == 17

    def test_fractional_factorial_small(self) -> None:
        # Three factors have no resolution IV fraction, so the 2^3 full factorial; four take 2^(4-1)_IV.
        assert estimate_screening_runs(3, "fractional_factorial") == 8
        assert estimate_screening_runs(4, "fractional_factorial") == 8

    def test_fractional_factorial_mid_range(self) -> None:
        assert estimate_screening_runs(5, "fractional_factorial") == 16
        assert estimate_screening_runs(6, "fractional_factorial") == 16
        assert estimate_screening_runs(7, "fractional_factorial") == 16

    def test_fractional_factorial_large(self) -> None:
        assert estimate_screening_runs(8, "fractional_factorial") == 16
        assert estimate_screening_runs(10, "fractional_factorial") == 32
        assert estimate_screening_runs(11, "fractional_factorial") == 32
        assert estimate_screening_runs(14, "fractional_factorial") == 32
        assert estimate_screening_runs(16, "fractional_factorial") == 32
        assert estimate_screening_runs(17, "fractional_factorial") == 64

    # 16 to 20 factors are left out: generate_design has no resolution IV fraction tabulated for them.
    @pytest.mark.parametrize("k", [*range(4, 16), 21])
    def test_fractional_factorial_matches_generate_design(self, k: int) -> None:
        """The estimate was 32 runs for 8 factors and 64 for 12 to 15, twice what generate_design builds."""
        built = generate_design(_factors(k), design_type="fractional_factorial", resolution=4, n_center_points=0)
        assert estimate_screening_runs(k, "fractional_factorial") == built.n_runs

    def test_full_factorial(self) -> None:
        assert estimate_screening_runs(4, "full_factorial") == 16

    def test_unknown_design_falls_back_to_plackett_burman(self) -> None:
        assert estimate_screening_runs(5, "some_unknown_design") == 8


class TestEstimateRsmRuns:
    """Run-count estimation for response-surface designs."""

    def test_ccd(self) -> None:
        # factorial(3)=8 + axial(2*3)=6 + center(3) = 17
        assert estimate_rsm_runs(3, "ccd", n_center_points=3) == 17

    def test_box_behnken_known_factor_count(self) -> None:
        # BBD(4)=24 + center(3)
        assert estimate_rsm_runs(4, "box_behnken", n_center_points=3) == 27

    def test_box_behnken_unknown_factor_count_falls_back_to_ccd(self) -> None:
        # n_factors=2 is not a Box-Behnken key -> CCD-style fallback estimate
        result = estimate_rsm_runs(2, "box_behnken", n_center_points=3)
        # factorial(2)=4 + axial(2*2)=4 + center(3) = 11
        assert result == 11

    def test_d_optimal(self) -> None:
        result = estimate_rsm_runs(3, "d_optimal")
        assert result > 0
        # 1 + 2*3 + 3*2//2 = 10 terms; ceil(1.5*10) = 15
        assert result == 15

    @pytest.mark.parametrize("k", range(2, 9))
    def test_ccd_matches_generate_design(self, k: int) -> None:
        """Six and seven factors were estimated with a half-fraction cube that the plan never asked for."""
        cube = "fractional" if k >= 6 else "full"  # what recommend_strategy passes
        built = generate_design(_factors(k), design_type="ccd", n_center_points=3, alpha="rotatable", cube=cube)
        assert estimate_rsm_runs(k, "ccd", n_center_points=3) == built.n_runs

    def test_unknown_design_falls_back_to_ccd(self) -> None:
        result = estimate_rsm_runs(3, "mystery_design", n_center_points=3)
        assert result == 17


def test_estimate_confirmation_runs_has_minimum_of_three() -> None:
    assert estimate_confirmation_runs(1) == 3
    assert estimate_confirmation_runs(3) == 3
    assert estimate_confirmation_runs(8) == 8


class TestAllocateBudget:
    """Budget allocation across screening / optimization / confirmation."""

    def test_no_budget_uses_ideal_allocation(self) -> None:
        result = allocate_budget(
            total_budget=None,
            n_factors=5,
            needs_screening=True,
            needs_rsm=True,
        )
        assert result["is_tight"] is False
        assert result["warnings"] == []
        assert result["total"] == result["ideal_total"]
        assert result["total"] == result["screening"] + result["optimization"] + result["confirmation"]

    def test_full_multi_stage_allocation_sums_to_total(self) -> None:
        result = allocate_budget(
            total_budget=60,
            n_factors=5,
            needs_screening=True,
            needs_rsm=True,
        )
        assert result["screening"] > 0
        assert result["optimization"] > 0
        assert result["confirmation"] >= 3

    def test_very_tight_budget_emits_warning(self) -> None:
        result = allocate_budget(
            total_budget=3,
            n_factors=5,
            needs_screening=True,
            needs_rsm=True,
        )
        assert any("very tight" in w for w in result["warnings"])
        # remaining <= 0 path: all allocations clamp to non-negative
        assert result["screening"] >= 0
        assert result["optimization"] >= 0
        assert result["confirmation"] >= 0

    def test_tight_but_feasible_budget_emits_tight_warning(self) -> None:
        # ideal_total is 26 here (8 + 15 + 3); the smallest plan is 22 (8 + 11 + 3), so 24 is tight but feasible
        result = allocate_budget(
            total_budget=24,
            n_factors=4,
            needs_screening=True,
            needs_rsm=True,
        )
        assert result["is_tight"] is True
        assert any("tight" in w for w in result["warnings"])

    def test_screening_only(self) -> None:
        result = allocate_budget(
            total_budget=20,
            n_factors=5,
            needs_screening=True,
            needs_rsm=False,
        )
        assert result["optimization"] == 0
        assert result["confirmation"] == 3
        assert result["screening"] == 17

    def test_rsm_only(self) -> None:
        result = allocate_budget(
            total_budget=20,
            n_factors=3,
            needs_screening=False,
            needs_rsm=True,
        )
        assert result["screening"] == 0
        assert result["optimization"] == 17
        assert result["confirmation"] == 3

    def test_no_screening_no_rsm_assigns_all_to_confirmation(self) -> None:
        result = allocate_budget(
            total_budget=12,
            n_factors=3,
            needs_screening=False,
            needs_rsm=False,
        )
        assert result["screening"] == 0
        assert result["optimization"] == 0
        assert result["confirmation"] == 12


GRID = list(itertools.product(range(2, 13), range(1, 121), DOMAIN_TEMPLATES))
STAGES = ("screening", "optimization", "confirmation")


def _allocate(k: int, runs: int, domain: str, screening: bool, optimization: bool) -> dict:
    template = DOMAIN_TEMPLATES[domain]
    return allocate_budget(
        runs,
        k,
        needs_screening=screening,
        needs_rsm=optimization,
        screening_design=template["screening_preference"] or "plackett_burman",
        rsm_design=template["rsm_preference"] or "box_behnken",
        domain_weights=template["budget_weights"],
        min_confirmation=template["min_confirmation"],
        n_center_points=template["min_center_points"],
    )


class TestTheSmallestPlanHoldsItsModels:
    """EX7B-08: nine runs were the "minimum" for the ten coefficients of a quadratic model in three factors."""

    @pytest.mark.parametrize(("screening", "optimization"), [(True, True), (True, False), (False, True)])
    def test_every_stage_has_a_run_for_each_coefficient_and_the_total_is_kept_or_flagged(
        self, screening: bool, optimization: bool
    ) -> None:
        for k, runs, domain in GRID:
            result = _allocate(k, runs, domain, screening, optimization)
            where = (k, runs, domain, result)
            kept = _factors(min(k, 3) if screening else k)
            if optimization:
                assert result["optimization"] >= _n_parameters(kept, "quadratic") + 1, where
            if screening:
                assert result["screening"] >= _n_parameters(_factors(k), "main_effects"), where
            assert result["confirmation"] >= 3, where
            assert result["total"] == sum(result[stage] for stage in STAGES), where
            assert result["over_budget"] == (result["total"] > runs), where
            assert result["over_budget"] or result["total"] == runs, where
            if result["over_budget"]:
                assert result["is_tight"], where
                (warning,) = result["warnings"]
                assert f"needs {result['total']} runs" in warning, where
                assert f"{result['total'] - runs} more than the budget" in warning, where

    @pytest.mark.parametrize("k", [3, 7, 8, 11, 12])
    def test_the_smallest_screening_is_the_smallest_design_generate_design_builds_for_main_effects(
        self, k: int
    ) -> None:
        built = generate_design(_factors(k), design_type="plackett_burman", n_center_points=0)
        assert _allocate(k, 1, "general", True, False)["screening"] == built.n_runs

    def test_the_smallest_optimization_can_be_built(self) -> None:
        runs = _allocate(3, 1, "general", False, True)["optimization"]
        built = generate_design(_factors(3), design_type="d_optimal", model_type="quadratic", budget=runs)
        assert (runs, built.n_runs) == (11, 11)  # ten coefficients and one run more

    def test_a_supersaturated_screening_keeps_its_own_size(self) -> None:
        result = allocate_budget(9, 10, needs_screening=True, needs_rsm=False, screening_design="supersaturated")
        assert (result["screening"], result["confirmation"], result["over_budget"]) == (6, 3, False)

    def test_a_tight_budget_cuts_the_confirmation_before_a_stage_loses_its_model(self) -> None:
        # Pharma asks for 5 confirmation runs: 4 + 11 + 5 = 20 runs, and 18 hold the two models and 3.
        result = _allocate(3, 18, "pharma_formulation", True, True)
        assert [result[stage] for stage in STAGES] == [4, 11, 3]

    def test_no_budget_is_never_over_budget(self) -> None:
        assert allocate_budget(None, 5, needs_screening=True, needs_rsm=True)["over_budget"] is False


def _documented_fractions(text: str) -> dict[str, tuple[int, int, int]]:
    """Return ``(default, lowest, highest)`` in percent for each stage a text lists."""
    pattern = r"- \**(Screening|Optimization|Confirmation)\**:\s+(\d+) ?%[^(]*\((\d+) to (\d+) ?%"
    return {m[1].lower(): (int(m[2]), int(m[3]), int(m[4])) for m in re.finditer(pattern, text)}


@pytest.mark.parametrize("source", ["module docstring", "user guide"])
def test_the_documented_fractions_are_the_ones_the_code_gives(source: str) -> None:
    """The docstring gave 25 to 40, 40 to 55 and 5 to 15 percent, and the default split gave 33, 57 and 10."""
    page = Path(__file__).parents[1] / "docs" / "user_guide" / "doe_strategy.rst"
    text = budget_module.__doc__ if source == "module docstring" else page.read_text(encoding="utf-8")
    documented = _documented_fractions(text or "")
    default = _stage_fractions()
    domains = [_stage_fractions(template["budget_weights"]) for template in DOMAIN_TEMPLATES.values()]
    assert documented == {
        stage: (
            round(100 * default[stage]),
            round(100 * min(d[stage] for d in domains)),
            round(100 * max(d[stage] for d in domains)),
        )
        for stage in STAGES
    }


@pytest.mark.parametrize("domain", DOMAIN_TEMPLATES)
def test_a_large_budget_is_split_in_those_fractions(domain: str) -> None:
    result = _allocate(5, 10_000, domain, True, True)
    fractions = _stage_fractions(DOMAIN_TEMPLATES[domain]["budget_weights"])
    assert sum(fractions.values()) == pytest.approx(1)
    for stage in STAGES:
        assert result[stage] / 10_000 == pytest.approx(fractions[stage], abs=2e-4)
