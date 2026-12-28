"""Tests for Tool 8: recommend_strategy - multi-stage DOE strategy recommender."""

from __future__ import annotations

import json
import warnings

import pytest

from process_improve.experiments.factor import (
    Constraint,
    Factor,
    Response,
    ResponseGoal,
)
from process_improve.experiments.strategy.budget import (
    allocate_budget,
    estimate_confirmation_runs,
    estimate_rsm_runs,
    estimate_screening_runs,
)
from process_improve.experiments.strategy.domain_templates import (
    DOMAIN_TEMPLATES,
    get_domain_template,
)
from process_improve.experiments.strategy.engine import (
    _parse_prior_knowledge,
    _screening_design_params,
    _spend_spare_runs,
    recommend_strategy,
)
from process_improve.experiments.strategy.models import (
    DOEProblemSpec,
    DomainType,
    ExperimentalStage,
    ExperimentalStrategy,
    TransitionRule,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def two_factors():
    return [Factor(name="A", low=0, high=100), Factor(name="B", low=0, high=100)]


@pytest.fixture
def three_factors():
    return [Factor(name="A", low=0, high=100), Factor(name="B", low=0, high=100), Factor(name="C", low=0, high=100)]


@pytest.fixture
def seven_factors():
    return [Factor(name=chr(65 + i), low=0, high=100) for i in range(7)]


@pytest.fixture
def twelve_factors():
    return [Factor(name=f"X{i + 1}", low=0, high=100) for i in range(12)]


@pytest.fixture
def basic_responses():
    return [Response(name="Yield", goal="maximize"), Response(name="Purity", goal="maximize")]


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


class TestInputValidation:
    """Test input validation and error handling."""

    def test_empty_factors_raises(self):
        with pytest.raises(ValueError, match="At least one factor"):
            recommend_strategy(factors=[])

    def test_invalid_domain_raises(self, two_factors):
        with pytest.raises(ValueError, match="Unknown domain"):
            recommend_strategy(factors=two_factors, domain="nonexistent_domain")

    def test_invalid_detail_level_raises(self, two_factors):
        with pytest.raises(ValueError, match="detail_level"):
            recommend_strategy(factors=two_factors, detail_level="expert")

    def test_zero_budget_raises(self, two_factors):
        with pytest.raises(ValueError, match="positive integer"):
            recommend_strategy(factors=two_factors, budget=0)

    def test_negative_budget_raises(self, two_factors):
        with pytest.raises(ValueError, match="positive integer"):
            recommend_strategy(factors=two_factors, budget=-10)

    def test_single_factor_accepted(self):
        result = recommend_strategy(factors=[Factor(name="A", low=0, high=100)])
        assert "stages" in result
        assert result["total_estimated_runs"] > 0


# ---------------------------------------------------------------------------
# Response model validation
# ---------------------------------------------------------------------------


class TestResponseModel:
    """Test the Response Pydantic model."""

    def test_basic_response(self):
        r = Response(name="Yield", goal="maximize")
        assert r.name == "Yield"
        assert r.goal == ResponseGoal.maximize

    def test_target_requires_value(self):
        with pytest.raises(ValueError, match="target"):
            Response(name="pH", goal="target")

    def test_target_with_value(self):
        r = Response(name="pH", goal="target", target=7.0)
        assert r.target == 7.0

    def test_importance_default(self):
        r = Response(name="Yield", goal="maximize")
        assert r.importance == 1.0


# ---------------------------------------------------------------------------
# Prior knowledge parsing
# ---------------------------------------------------------------------------


class TestPriorKnowledgeParsing:
    """Test prior knowledge text → confidence mapping."""

    def test_high_confidence_keywords(self):
        pk = _parse_prior_knowledge("Temperature is confirmed to be significant", ["Temperature"])
        assert pk.confidence >= 0.8

    def test_medium_confidence_keywords(self):
        pk = _parse_prior_knowledge("Literature suggests pH matters", ["pH"])
        assert 0.5 <= pk.confidence <= 0.8

    def test_low_confidence_keywords(self):
        pk = _parse_prior_knowledge("We suspect temperature is important", ["Temperature"])
        assert 0.2 <= pk.confidence <= 0.6

    def test_no_knowledge(self):
        pk = _parse_prior_knowledge(None, [])
        assert pk.confidence == 0.0

    def test_empty_string(self):
        pk = _parse_prior_knowledge("", [])
        assert pk.confidence == 0.0

    def test_no_prior_data(self):
        pk = _parse_prior_knowledge("No prior data available", [])
        assert pk.confidence < 0.3

    def test_factor_extraction(self):
        pk = _parse_prior_knowledge(
            "Temperature is known to be significant and pH is important",
            ["Temperature", "pH", "Pressure"],
        )
        assert "Temperature" in pk.known_significant_factors

    def test_unknown_text_moderate_confidence(self):
        pk = _parse_prior_knowledge("Some random text without keywords", [])
        assert 0.1 <= pk.confidence <= 0.5

    @pytest.mark.parametrize(
        "text",
        [
            "Published studies confirmed Temperature and pH are significant, as expected.",
            "Temperature was confirmed significant in a validated study; the role of Salt is unknown.",
        ],
    )
    def test_strongest_evidence_sets_the_confidence(self, text):
        """A weak cue ('expected', 'unknown') used to cap the confidence although the text reports confirmed results."""
        pk = _parse_prior_knowledge(text, ["Temperature", "pH", "Salt"])
        assert pk.confidence == 0.9
        assert pk.has_supporting_data

    def test_significant_factor_regex_runs_in_linear_time(self):
        r"""SEC-29 (#278) regression guard.

        The previous ``_SIGNIFICANT_FACTOR_PATTERN`` used ``[\\w\\s]*?`` which is
        O(n^2) on whitespace-heavy input. Combined with the ``max_string``
        ceiling, a ~50KB whitespace payload burned significant CPU. The fix
        bounded the capture to ``\\w+(?:\\s\\w+){0,4}`` (linear time). This
        test sends a 50KB whitespace-heavy payload and asserts the parse
        completes well under a second.
        """
        import time

        # 50KB of mostly whitespace with one trigger phrase at the end.
        payload = (" " * 49_900) + "Temperature is significant"
        start = time.perf_counter()
        pk = _parse_prior_knowledge(payload, ["Temperature"])
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0, (
            f"_SIGNIFICANT_FACTOR_PATTERN took {elapsed:.3f}s on a 50KB "
            "whitespace payload; the bounded regex should be linear in size."
        )
        # Sanity: still extracts the legitimate trigger.
        assert "Temperature" in pk.known_significant_factors


# ---------------------------------------------------------------------------
# Budget allocation
# ---------------------------------------------------------------------------


class TestBudgetAllocation:
    """Test budget allocation across stages."""

    def test_standard_allocation(self):
        result = allocate_budget(40, 7, needs_screening=True, needs_rsm=True)
        assert result["screening"] > 0
        assert result["optimization"] > 0
        assert result["confirmation"] >= 3
        assert result["total"] <= 40

    def test_no_budget_ideal(self):
        result = allocate_budget(None, 7, needs_screening=True, needs_rsm=True)
        assert result["is_tight"] is False
        assert result["total"] > 0

    def test_confirmation_minimum(self):
        result = allocate_budget(10, 3, needs_screening=True, needs_rsm=True)
        assert result["confirmation"] >= 3

    def test_tight_budget_warning(self):
        result = allocate_budget(10, 7, needs_screening=True, needs_rsm=True)
        assert result["is_tight"] is True

    def test_screening_only(self):
        result = allocate_budget(20, 7, needs_screening=True, needs_rsm=False)
        assert result["optimization"] == 0
        assert result["screening"] > 0

    def test_rsm_only(self):
        result = allocate_budget(20, 3, needs_screening=False, needs_rsm=True)
        assert result["screening"] == 0
        assert result["optimization"] > 0


# ---------------------------------------------------------------------------
# Run estimation
# ---------------------------------------------------------------------------


class TestRunEstimation:
    """Test run count estimation functions."""

    def test_pb_12_runs_for_7_factors(self):
        runs = estimate_screening_runs(7, "plackett_burman")
        assert runs == 8  # next mult of 4 >= 8

    def test_pb_12_runs_for_11_factors(self):
        runs = estimate_screening_runs(11, "plackett_burman")
        assert runs == 12  # next mult of 4 >= 12

    def test_dsd_runs(self):
        # An odd count uses the conference matrix of the next even order: 2*7 + 3.
        assert estimate_screening_runs(7, "definitive_screening") == 17
        assert estimate_screening_runs(8, "dsd") == 17
        # No conference matrix of order 22 exists, so 21 and 22 factors use order 24.
        assert estimate_screening_runs(22, "dsd") == 49

    def test_pb_runs_match_generated_design(self):
        # 24 factors need 28 runs, which pyDOE3 cannot build; 89 factors take 92 (issue #967), and
        # 233 factors step past 236, which no construction here reaches, to 240.
        assert estimate_screening_runs(24, "plackett_burman") == 28
        assert estimate_screening_runs(89, "plackett_burman") == 92
        assert estimate_screening_runs(233, "plackett_burman") == 240

    def test_full_factorial_runs(self):
        runs = estimate_screening_runs(3, "full_factorial")
        assert runs == 8  # 2^3

    def test_bbd_runs_3_factors(self):
        runs = estimate_rsm_runs(3, "box_behnken", n_center_points=3)
        assert runs == 15  # 12 + 3

    def test_ccd_runs_3_factors(self):
        runs = estimate_rsm_runs(3, "ccd", n_center_points=3)
        assert runs == 17  # 8 + 6 + 3

    def test_confirmation_minimum(self):
        assert estimate_confirmation_runs(3) == 3
        assert estimate_confirmation_runs(5) == 5
        assert estimate_confirmation_runs(1) == 3  # Clamped to 3


# ---------------------------------------------------------------------------
# Domain templates
# ---------------------------------------------------------------------------


class TestDomainTemplates:
    """Test domain-specific strategy adjustments."""

    def test_all_domains_present(self):
        for domain in DomainType:
            assert domain.value in DOMAIN_TEMPLATES

    def test_pharma_prefers_dsd(self):
        template = get_domain_template("pharma_formulation")
        assert template["screening_preference"] == "dsd"

    def test_fermentation_prefers_pb(self):
        template = get_domain_template("fermentation")
        assert template["screening_preference"] == "plackett_burman"

    def test_cell_culture_prefers_dsd(self):
        template = get_domain_template("cell_culture")
        assert template["screening_preference"] == "dsd"

    def test_general_no_preference(self):
        template = get_domain_template("general")
        assert template["screening_preference"] is None

    def test_unknown_domain_falls_back(self):
        template = get_domain_template("made_up_domain")
        assert template == DOMAIN_TEMPLATES["general"]

    def test_templates_have_notes(self):
        for name, template in DOMAIN_TEMPLATES.items():
            assert "notes" in template, f"Template {name} missing 'notes'"
            assert "novice" in template["notes"] or "intermediate" in template["notes"]


# ---------------------------------------------------------------------------
# Screening strategy selection
# ---------------------------------------------------------------------------


class TestScreeningStrategy:
    """Test screening design selection for different factor counts."""

    def test_two_factors_no_screening(self, two_factors):
        result = recommend_strategy(factors=two_factors)
        stage_names = [s["stage_name"] for s in result["stages"]]
        assert "Screening" not in stage_names

    def test_three_factors_factorial(self, three_factors):
        result = recommend_strategy(factors=three_factors, budget=30)
        screening = [s for s in result["stages"] if s["stage_name"] == "Screening"]
        assert len(screening) == 1
        assert screening[0]["design_type"] in ("full_factorial", "fractional_factorial")

    def test_seven_factors_screening(self, seven_factors):
        result = recommend_strategy(factors=seven_factors, budget=40)
        screening = [s for s in result["stages"] if s["stage_name"] == "Screening"]
        assert len(screening) == 1
        assert screening[0]["design_type"] in ("plackett_burman", "dsd", "fractional_factorial")

    def test_mixture_factors(self):
        factors = [Factor(name=f"x{i}", type="mixture", low=0, high=1) for i in range(4)]
        result = recommend_strategy(factors=factors)
        screening = [s for s in result["stages"] if s["stage_name"] == "Screening"]
        if screening:
            assert "mixture" in screening[0]["design_type"] or "simplex" in screening[0]["design_type"]

    def test_hard_to_change_split_plot(self, seven_factors):
        result = recommend_strategy(factors=seven_factors, hard_to_change_factors=["A", "B"])
        for stage in result["stages"]:
            if stage["stage_name"] in ("Screening", "Optimization"):
                assert stage["design_type"] == "d_optimal"
                assert stage["design_params"]["hard_to_change"] == ["A", "B"]


# ---------------------------------------------------------------------------
# Multi-stage strategy assembly
# ---------------------------------------------------------------------------


class TestMultiStageStrategy:
    """Test complete multi-stage strategy assembly."""

    def test_classic_three_stage(self, seven_factors, basic_responses):
        result = recommend_strategy(factors=seven_factors, responses=basic_responses, budget=40)
        stage_names = [s["stage_name"] for s in result["stages"]]
        assert "Screening" in stage_names
        assert "Confirmation" in stage_names
        assert len(result["stages"]) >= 2

    def test_two_factor_no_screening(self, two_factors, basic_responses):
        result = recommend_strategy(factors=two_factors, responses=basic_responses, budget=20)
        stage_names = [s["stage_name"] for s in result["stages"]]
        assert "Screening" not in stage_names
        assert "Confirmation" in stage_names

    def test_skip_screening_high_confidence(self, seven_factors, basic_responses):
        result = recommend_strategy(
            factors=seven_factors,
            responses=basic_responses,
            prior_knowledge="Published and validated results confirm Temperature and pH are significant.",
        )
        stage_names = [s["stage_name"] for s in result["stages"]]
        assert "Screening" not in stage_names

    def test_confirmation_always_present(self, three_factors):
        result = recommend_strategy(factors=three_factors)
        stage_names = [s["stage_name"] for s in result["stages"]]
        assert "Confirmation" in stage_names

    def test_stages_numbered_sequentially(self, seven_factors):
        result = recommend_strategy(factors=seven_factors, budget=40)
        for i, stage in enumerate(result["stages"]):
            assert stage["stage_number"] == i + 1


# ---------------------------------------------------------------------------
# Transition rules
# ---------------------------------------------------------------------------


class TestTransitionRules:
    """Test transition rules between stages."""

    def test_screening_has_transition_rules(self, seven_factors):
        result = recommend_strategy(factors=seven_factors, budget=40)
        screening = [s for s in result["stages"] if s["stage_name"] == "Screening"]
        if screening:
            assert len(screening[0]["transition_rules"]) > 0

    def test_confirmation_has_transition_rules(self, three_factors):
        result = recommend_strategy(factors=three_factors)
        confirmation = [s for s in result["stages"] if s["stage_name"] == "Confirmation"]
        assert len(confirmation) == 1
        assert len(confirmation[0]["transition_rules"]) > 0


# ---------------------------------------------------------------------------
# Output structure
# ---------------------------------------------------------------------------


class TestOutputStructure:
    """Test output dict has expected shape."""

    def test_output_keys(self, seven_factors):
        result = recommend_strategy(factors=seven_factors, budget=40)
        expected_keys = {
            "strategy_id",
            "stages",
            "total_estimated_runs",
            "budget_allocation",
            "assumptions",
            "risks",
            "alternative_strategies",
            "domain",
            "detail_level",
            "reasoning",
        }
        assert expected_keys.issubset(set(result.keys()))

    def test_stages_non_empty(self, two_factors):
        result = recommend_strategy(factors=two_factors)
        assert len(result["stages"]) >= 1

    def test_strategy_id_deterministic(self, seven_factors):
        r1 = recommend_strategy(factors=seven_factors, budget=40)
        r2 = recommend_strategy(factors=seven_factors, budget=40)
        assert r1["strategy_id"] == r2["strategy_id"]

    def test_strategy_id_changes_with_every_input_that_changes_the_strategy(self, seven_factors, basic_responses):
        """The id hashed only names, budget, domain and hard-to-change factors, so different plans shared it."""
        base = {"factors": seven_factors, "responses": basic_responses}
        variants = [
            {},
            {"prior_knowledge": "Published: A and B are significant."},
            {"constraints": [Constraint(expression="A + B <= 150")]},
            {"detail_level": "novice"},
            {"factors": [*seven_factors[:-1], Factor(name="G", low=0, high=50)]},
            {"responses": [Response(name="Yield", goal="minimize"), Response(name="Purity", goal="maximize")]},
        ]
        ids = [recommend_strategy(**{**base, **variant})["strategy_id"] for variant in variants]
        assert len(set(ids)) == len(ids)

    def test_json_serializable(self, seven_factors, basic_responses):
        result = recommend_strategy(factors=seven_factors, responses=basic_responses, budget=40)
        serialized = json.dumps(result)
        assert isinstance(serialized, str)

    def test_total_runs_matches_stages(self, seven_factors):
        result = recommend_strategy(factors=seven_factors, budget=60)
        total = sum(s["estimated_runs"] for s in result["stages"])
        assert result["total_estimated_runs"] == total

    def test_reasoning_non_empty(self, seven_factors):
        result = recommend_strategy(factors=seven_factors, budget=40)
        assert len(result["reasoning"]) >= 1

    def test_assumptions_non_empty(self, seven_factors):
        result = recommend_strategy(factors=seven_factors, budget=40)
        assert len(result["assumptions"]) >= 1


# ---------------------------------------------------------------------------
# Real-world scenarios from the question bank
# ---------------------------------------------------------------------------


class TestRealWorldScenarios:
    """Integration tests matching specific questions from the 162-question bank."""

    def test_q1_seven_factors_how_to_start(self):
        """Q1: I have 7 factors, how do I even start planning a DOE."""
        factors = [Factor(name=f"Factor_{i + 1}", low=0, high=100) for i in range(7)]
        result = recommend_strategy(factors=factors, budget=40)
        assert len(result["stages"]) >= 2
        assert result["total_estimated_runs"] <= 40

    def test_q63_eight_factors_screening(self):
        """Q63: 8 factors - screening to narrow to 2-3 in 16 runs."""
        factors = [Factor(name=chr(65 + i), low=0, high=100) for i in range(8)]
        result = recommend_strategy(factors=factors, budget=40)
        screening = [s for s in result["stages"] if s["stage_name"] == "Screening"]
        assert len(screening) == 1

    def test_q64_chemical_engineer_maximize_yield(self):
        """Q64: T, P, catalyst% in ~20 runs - propose full strategy."""
        factors = [
            Factor(name="Temperature", low=150, high=200, units="degC"),
            Factor(name="Pressure", low=1, high=5, units="bar"),
            Factor(name="Catalyst", low=1, high=5, units="%"),
        ]
        responses = [Response(name="Yield", goal="maximize")]
        result = recommend_strategy(factors=factors, responses=responses, budget=20)
        assert result["total_estimated_runs"] <= 20

    def test_q65_expensive_experiments(self):
        """Q65: $5000/run, budget for 25 runs."""
        factors = [Factor(name=f"X{i + 1}", low=0, high=100) for i in range(6)]
        responses = [Response(name="Output", goal="maximize")]
        result = recommend_strategy(factors=factors, responses=responses, budget=25)
        assert result["total_estimated_runs"] <= 25
        assert len(result["stages"]) >= 2

    def test_q104_fermentation_7_factors(self):
        """Q104: Optimize fermentation medium, 7 factors."""
        factors = [
            Factor(name="pH", low=5.0, high=8.0),
            Factor(name="Temperature", low=25, high=40, units="degC"),
            Factor(name="Glucose", low=5, high=30, units="g/L"),
            Factor(name="Yeast_extract", low=1, high=10, units="g/L"),
            Factor(name="Agitation", low=100, high=300, units="rpm"),
            Factor(name="Aeration", low=0.5, high=2.0, units="vvm"),
            Factor(name="Inoculum", low=1, high=10, units="%"),
        ]
        responses = [Response(name="Yield", goal="maximize")]
        result = recommend_strategy(factors=factors, responses=responses, budget=40, domain="fermentation")
        assert result["domain"] == "fermentation"
        screening = [s for s in result["stages"] if s["stage_name"] == "Screening"]
        assert len(screening) == 1

    def test_q117_brewing_parameters(self):
        """Q117: Screen and optimize brewing parameters."""
        factors = [
            Factor(name="pH", low=4.0, high=6.0),
            Factor(name="Brix", low=10, high=20),
            Factor(name="Time", low=24, high=72, units="h"),
            Factor(name="Inoculum", low=1, high=5, units="%"),
            Factor(name="Temperature", low=20, high=35, units="degC"),
        ]
        responses = [Response(name="Alcohol", goal="maximize")]
        result = recommend_strategy(factors=factors, responses=responses, budget=30)
        assert len(result["stages"]) >= 2

    def test_q131_ipsc_differentiation(self):
        """Q131: iPSC differentiation, 6 conditions, 21-day runs."""
        factors = [Factor(name=f"Condition_{i + 1}", low=0, high=100) for i in range(6)]
        responses = [Response(name="Differentiation_efficiency", goal="maximize")]
        result = recommend_strategy(factors=factors, responses=responses, domain="cell_culture")
        assert result["domain"] == "cell_culture"

    def test_q134_stem_cell_minimal_runs(self):
        """Q134: Expensive/slow experiments, minimal runs."""
        factors = [Factor(name=f"Factor_{i + 1}", low=0, high=100) for i in range(6)]
        responses = [Response(name="Viability", goal="maximize")]
        result = recommend_strategy(factors=factors, responses=responses, domain="cell_culture", budget=20)
        assert result["total_estimated_runs"] <= 20

    def test_q149_two_stage_pb_then_rsm(self):
        """Q149: PB screening then RSM for significant factors."""
        factors = [Factor(name=chr(65 + i), low=0, high=100) for i in range(8)]
        responses = [Response(name="Response", goal="maximize")]
        result = recommend_strategy(factors=factors, responses=responses, budget=40)
        stage_names = [s["stage_name"] for s in result["stages"]]
        assert "Screening" in stage_names
        assert "Confirmation" in stage_names


# ---------------------------------------------------------------------------
# Tool spec integration
# ---------------------------------------------------------------------------


class TestToolSpecIntegration:
    """Test tool registration and execution."""

    def test_tool_registered(self):
        from process_improve.tool_spec import get_tool_specs

        specs = get_tool_specs()
        names = [s["name"] for s in specs]
        assert "recommend_strategy" in names

    def test_execute_tool_call(self):
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "recommend_strategy",
            {
                "factors": [
                    {"name": "A", "low": 0, "high": 100},
                    {"name": "B", "low": 0, "high": 100},
                    {"name": "C", "low": 0, "high": 100},
                ],
                "budget": 20,
            },
        )
        assert "error" not in result
        assert "stages" in result

    def test_error_handling(self):
        """Empty factors list is rejected by pydantic min_length=1."""
        import pytest

        from process_improve.tool_safety import ToolInputInvalidError
        from process_improve.tool_spec import execute_tool_call

        with pytest.raises(ToolInputInvalidError):
            execute_tool_call("recommend_strategy", {"factors": []})


# ---------------------------------------------------------------------------
# Pydantic model tests
# ---------------------------------------------------------------------------


class TestModels:
    """Test Pydantic model construction and properties."""

    def test_doe_problem_spec_properties(self, seven_factors):
        spec = DOEProblemSpec(factors=seven_factors)
        assert spec.n_factors == 7
        assert spec.n_continuous == 7
        assert spec.n_categorical == 0
        assert spec.n_mixture == 0
        assert spec.has_mixture is False
        assert spec.has_hard_to_change is False

    def test_experimental_stage_construction(self):
        stage = ExperimentalStage(
            stage_number=1,
            stage_name="Screening",
            design_type="plackett_burman",
            estimated_runs=12,
        )
        assert stage.stage_number == 1
        assert stage.design_type == "plackett_burman"

    def test_transition_rule_construction(self):
        rule = TransitionRule(
            condition="2-5 significant factors",
            action="proceed_to_rsm",
            fallback="run_additional_screening",
        )
        assert rule.condition == "2-5 significant factors"

    def test_strategy_model_dump(self):
        strategy = ExperimentalStrategy(strategy_id="abc123", total_estimated_runs=40)
        d = strategy.model_dump()
        assert d["strategy_id"] == "abc123"
        assert d["total_estimated_runs"] == 40

    def test_domain_type_enum(self):
        assert DomainType("fermentation") == DomainType.fermentation
        with pytest.raises(ValueError, match="nonexistent"):
            DomainType("nonexistent")


class TestScreeningDesignParams:
    """Each screening design type carries its own parameter dict."""

    def test_fractional_factorial_asks_for_resolution_iv_and_centre_points(self):
        assert _screening_design_params("fractional_factorial", 6) == {
            "resolution": 4,
            "n_center_points": 3,
        }

    def test_plackett_burman_has_centre_runs_to_test_for_curvature(self):
        assert _screening_design_params("plackett_burman", 6) == {"n_center_points": 3}

    def test_plackett_burman_with_a_categorical_factor_has_no_centre_runs(self):
        assert _screening_design_params("plackett_burman", 6, all_continuous=False) == {"n_center_points": 0}

    def test_definitive_screening_needs_no_parameters(self):
        """``fake_factor`` is not a generate_design argument; the DSD handles an even count itself (#638)."""
        assert _screening_design_params("dsd", 16) == {}

    def test_a_dsd_gets_the_centre_runs_that_leave_four_degrees_of_freedom_for_error(self):
        assert _screening_design_params("dsd", 17, n_factors=8) == {"n_center_points": 5}
        assert _screening_design_params("dsd", 17, n_factors=7) == {"n_center_points": 4}

    def test_supersaturated_carries_its_run_count(self):
        assert _screening_design_params("supersaturated", 6) == {"budget": 6}

    def test_unknown_design_type_carries_no_parameters(self):
        assert _screening_design_params("d_optimal", 6) == {}


# ---------------------------------------------------------------------------
# Every recommended stage can be generated (#638)
# ---------------------------------------------------------------------------


def _continuous(k: int) -> list[Factor]:
    return [Factor(name=f"X{i}", low=0, high=10) for i in range(k)]


_SCENARIOS = {
    "3 factors": {"factors": _continuous(3)},
    "5 factors": {"factors": _continuous(5)},
    "8 factors, roomy budget": {"factors": _continuous(8), "budget": 80},
    "8 factors, very tight budget": {"factors": _continuous(8), "budget": 18},
    "10 factors in 6 runs": {"factors": _continuous(10), "budget": 6},
    "12 factors, curvature prior": {"factors": _continuous(12), "prior_knowledge": "we know the ranges well"},
    "bounded mixture": {
        "factors": [Factor(name=f"m{i}", type="mixture", low=0.1, high=0.8) for i in range(3)],
    },
    "constrained": {
        "factors": _continuous(3),
        "constraints": [Constraint(expression="X0 + X1 <= 15")],
    },
}


@pytest.mark.parametrize("domain", [d.value for d in DomainType])
@pytest.mark.parametrize("scenario", list(_SCENARIOS))
def test_every_stage_but_confirmation_is_a_generate_design_call(scenario: str, domain: str) -> None:
    """The agent flow is recommend_strategy, then generate_design with each stage's type and parameters."""
    from process_improve.experiments import generate_design

    inputs = _SCENARIOS[scenario]
    strategy = recommend_strategy(**inputs, domain=domain)
    for stage in strategy["stages"]:
        if stage["stage_name"] == "Confirmation":
            assert stage["design_type"] == "replicates_at_optimum"
            continue
        factors = [f for f in inputs["factors"] if f.name in stage["factors"]]
        params = {"constraints": inputs.get("constraints"), **stage["design_params"]}
        result = generate_design(factors, design_type=stage["design_type"], **params)
        assert result.n_runs > 0


def test_a_budget_below_k_plus_1_recommends_a_supersaturated_design() -> None:
    strategy = recommend_strategy(factors=_continuous(10), budget=6)
    screening = next(s for s in strategy["stages"] if s["stage_name"] == "Screening")
    assert screening["design_type"] == "supersaturated"
    assert screening["design_params"] == {"budget": 6}


def test_an_all_mixture_problem_optimises_with_a_mixture_design() -> None:
    """The optimization stage was a CCD on the components, which gave coded +/-alpha rows, not proportions."""
    inputs = _SCENARIOS["bounded mixture"]
    strategy = recommend_strategy(**inputs)
    stage = next(s for s in strategy["stages"] if s["stage_name"] == "Optimization")
    assert stage["design_type"] == "mixture"
    assert stage["factors"] == [f.name for f in inputs["factors"]]


# ---------------------------------------------------------------------------
# The recommended stages build what the plan says (#138, #139, #141-#145, #149)
# ---------------------------------------------------------------------------


def _stage_factors(factors: list[Factor], stage: dict) -> list[Factor]:
    return [f for f in factors if f.name in stage["factors"]]


def _build(factors: list[Factor], stage: dict):
    from process_improve.experiments import generate_design

    return generate_design(_stage_factors(factors, stage), design_type=stage["design_type"], **stage["design_params"])


def _maximise() -> list[Response]:
    return [Response(name="y", goal="maximize")]


_OPTIMAL = {"d_optimal", "i_optimal", "a_optimal", "e_optimal"}


@pytest.mark.parametrize("domain", [d.value for d in DomainType])
@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 8, 12])
def test_estimated_runs_are_the_runs_the_stage_builds(k: int, domain: str) -> None:
    """A budget lowered estimated_runs without changing the design, which then needed 2-5 times more runs."""
    factors = _continuous(k)
    for budget in (None, 8, 15, 25, 40, 100):
        strategy = recommend_strategy(factors=factors, responses=_maximise(), budget=budget, domain=domain)
        for stage in strategy["stages"]:
            if stage["design_type"] == "replicates_at_optimum":
                assert stage["estimated_runs"] == stage["design_params"]["n_replicates"]
            elif stage["design_type"] in _OPTIMAL:
                # The budget sets an optimal design's size; building one per case would take minutes.
                assert stage["estimated_runs"] == stage["design_params"]["budget"]
            else:
                assert _build(factors, stage).n_runs == stage["estimated_runs"], (budget, stage)
        total = sum(s["estimated_runs"] for s in strategy["stages"])
        assert strategy["total_estimated_runs"] == total
        if budget is not None and total > budget:
            assert any(f"Budget of {budget} runs is below the smallest plan" in r for r in strategy["risks"])


@pytest.mark.parametrize(("k", "budget"), [(5, 25), (6, 20)])
def test_a_tight_budget_changes_the_design_not_just_its_run_count(k: int, budget: int) -> None:
    """Five factors in 25 runs: smaller designs, not the ideal ones with a lower estimate; six in 20: a single DSD."""
    factors = _continuous(k)
    strategy = recommend_strategy(factors=factors, responses=_maximise(), budget=budget)
    assert strategy["total_estimated_runs"] <= budget
    for stage in strategy["stages"]:
        if stage["design_type"] != "replicates_at_optimum":
            assert _build(factors, stage).n_runs == stage["estimated_runs"]
    assert any(f"Budget of {budget} runs" in r for r in strategy["risks"])


def test_a_budget_below_every_plan_says_so() -> None:
    """The reproducer: five factors in 15 runs used to report 15 runs for designs that build 39."""
    strategy = recommend_strategy(factors=_continuous(5), responses=_maximise(), budget=15)
    assert strategy["total_estimated_runs"] == 16  # a 13-run DSD and 3 confirmation runs
    assert any("Budget of 15 runs is below the smallest plan" in r for r in strategy["risks"])


def test_an_infeasible_budget_is_reported_not_hidden() -> None:
    strategy = recommend_strategy(factors=_continuous(3), responses=_maximise(), budget=8)
    assert strategy["total_estimated_runs"] > 8
    assert any("Budget of 8 runs is below the smallest plan" in r for r in strategy["risks"])


def test_the_constrained_optimisation_stage_builds_a_feasible_quadratic_design() -> None:
    factors = [Factor(name=n, low=0, high=1) for n in "ABC"]
    constraints = [Constraint(expression="A + B <= 1.5")]
    strategy = recommend_strategy(factors=factors, responses=_maximise(), constraints=constraints)
    stage = next(s for s in strategy["stages"] if s["stage_name"] == "Optimization")
    assert stage["design_type"] == "d_optimal"
    assert stage["design_params"]["model_type"] == "quadratic"
    result = _build(factors, stage)
    assert result.n_runs == stage["estimated_runs"]
    actual = result.design_actual
    assert (actual["A"] + actual["B"]).max() <= 1.5 + 1e-9
    assert all(actual[name].round(6).nunique() >= 3 for name in "ABC")  # three levels: a quadratic is estimable


def test_hard_to_change_factors_give_a_split_plot_generate_design_call() -> None:
    factors = [Factor(name=n, low=0, high=1) for n in "ABCD"]
    strategy = recommend_strategy(factors=factors, responses=_maximise(), hard_to_change_factors=["A"])
    split = [s for s in strategy["stages"] if "hard_to_change" in s["design_params"]]
    assert split
    for stage in split:
        assert stage["design_params"]["hard_to_change"] == ["A"]
        assert stage["design_type"] == "d_optimal"
        assert _build(factors, stage).n_runs == stage["estimated_runs"]


def test_an_unknown_hard_to_change_factor_is_refused() -> None:
    with pytest.raises(ValueError, match="Zebra"):
        recommend_strategy(factors=_continuous(4), hard_to_change_factors=["Zebra"])


@pytest.mark.parametrize("domain", ["food_science", "cell_culture"])
def test_two_factors_never_get_a_box_behnken_design(domain: str) -> None:
    """A Box-Behnken design does not exist for two factors."""
    factors = [Factor(name=n, low=0, high=1) for n in "AB"]
    stage = recommend_strategy(factors=factors, responses=_maximise(), domain=domain)["stages"][0]
    assert stage["design_type"] == "ccd"
    assert stage["design_params"]["alpha"] == "face_centered"
    assert _build(factors, stage).n_runs == stage["estimated_runs"]


def test_a_three_level_categorical_factor_gets_designs_that_build() -> None:
    factors = [Factor(name="A", type="categorical", levels=["x", "y", "z"]), *_continuous(3)]
    strategy = recommend_strategy(factors=factors, responses=_maximise())
    for stage in strategy["stages"]:
        if stage["design_type"] != "replicates_at_optimum":
            assert _build(factors, stage).n_runs == stage["estimated_runs"]


def test_mixture_components_with_process_factors_are_refused() -> None:
    factors = [Factor(name=n, type="mixture", low=0, high=1) for n in "ABC"] + [Factor(name="T", low=0, high=1)]
    with pytest.raises(ValueError, match="Mixture-process"):
        recommend_strategy(factors=factors, responses=_maximise())


def test_known_significant_factors_are_the_ones_optimised() -> None:
    names = ["Temperature", "pH", "Stirring", "Time", "Feed", "Salt"]
    factors = [Factor(name=n, low=0, high=1) for n in names]
    text = "Published literature confirms Temperature and pH are significant."
    strategy = recommend_strategy(factors=factors, responses=_maximise(), prior_knowledge=text)
    stage = strategy["stages"][0]
    assert stage["stage_name"] == "Optimization"
    assert stage["factors"] == ["Temperature", "pH"]
    assert _build(factors, stage).n_runs == stage["estimated_runs"]


def test_after_screening_the_optimisation_factors_are_marked_as_placeholders() -> None:
    strategy = recommend_strategy(factors=_continuous(6), responses=_maximise())
    stage = next(s for s in strategy["stages"] if s["stage_name"] == "Optimization")
    assert "screening finds" in stage["purpose"]


def test_one_factor_with_a_goal_gets_an_optimisation_stage() -> None:
    factors = [Factor(name="T", low=0, high=1)]
    strategy = recommend_strategy(factors=factors, responses=_maximise())
    stage = next(s for s in strategy["stages"] if s["stage_name"] == "Optimization")
    design = _build(factors, stage)
    assert design.n_runs == stage["estimated_runs"]
    assert design.design["T"].round(6).nunique() == 3


@pytest.mark.parametrize("q", [3, 4, 5])
@pytest.mark.parametrize("bounds", [(0.0, 1.0), (0.05, 0.8)])
def test_mixture_stages_build_their_estimated_runs(q: int, bounds: tuple[float, float]) -> None:
    factors = [Factor(name=f"M{i}", type="mixture", low=bounds[0], high=bounds[1]) for i in range(q)]
    strategy = recommend_strategy(factors=factors, responses=_maximise())
    for stage in strategy["stages"]:
        if stage["design_type"] in ("mixture", "mixture_screening"):
            assert _build(factors, stage).n_runs == stage["estimated_runs"]


@pytest.mark.parametrize(
    ("bounds", "constraints", "design_type", "runs"),
    [
        ({}, None, "mixture_screening", 13),
        ({"low": 0.1, "high": 0.8}, None, "mixture_screening", 13),  # 0.8 does not cut the simplex of the lower bounds
        ({"low": 0.05, "high": 0.8}, None, "mixture_screening", 13),  # 0.8 cuts it: 12 vertices and their centroid
        ({}, [Constraint(expression="M0 + M1 <= 0.6")], "mixture_screening", 7),  # 6 vertices and their centroid
        ({"min_when_used": 0.1}, None, "mixture", 6),  # a region in pieces, which the screening design refuses
    ],
)
def test_mixture_components_are_screened_with_the_screening_design(
    bounds: dict, constraints: list | None, design_type: str, runs: int
) -> None:
    """Snee and Marquardt's design gives each component's effect with its standard error, in a cut region too."""
    from process_improve.experiments import generate_design

    factors = [Factor(name=f"M{i}", type="mixture", **bounds) for i in range(4)]
    strategy = recommend_strategy(factors=factors, constraints=constraints)
    screening = next(s for s in strategy["stages"] if s["stage_name"] == "Screening")
    assert screening["design_type"] == design_type
    params = {"constraints": constraints, **screening["design_params"]}
    built = generate_design(factors, design_type=screening["design_type"], **params)
    assert built.n_runs == screening["estimated_runs"] == runs
    assert "analysis_type='effects'" in screening["purpose"]


def test_three_mixture_components_keep_the_linear_blends() -> None:
    """Ten screening blends of three components hold all seven blends of the optimization stage: no new run."""
    factors = [Factor(name=f"M{i}", type="mixture") for i in range(3)]
    strategy = recommend_strategy(factors=factors, responses=_maximise())
    assert [(s["design_type"], s["estimated_runs"]) for s in strategy["stages"]] == [
        ("mixture", 4),
        ("mixture", 7),
        ("replicates_at_optimum", 3),
    ]


def test_a_tight_budget_screens_mixture_components_with_fewer_blends() -> None:
    """The 19 blends of the screening design for six components do not fit 20 runs with a confirmation stage."""
    factors = [Factor(name=f"M{i}", type="mixture") for i in range(6)]
    roomy = recommend_strategy(factors=factors, budget=30)
    tight = recommend_strategy(factors=factors, budget=12)
    assert (roomy["stages"][0]["design_type"], roomy["stages"][0]["estimated_runs"]) == ("mixture_screening", 19)
    assert (tight["stages"][0]["design_type"], tight["stages"][0]["estimated_runs"]) == ("mixture", 7)
    assert sum(s["estimated_runs"] for s in tight["stages"]) <= 12


@pytest.mark.parametrize(
    ("bounds", "budget", "design_type", "runs", "distinct"),
    [
        ({}, 20, "mixture", 14, 7),  # the vertices and the centroid, each run twice
        ({"high": 0.5}, 18, "mixture_screening", 15, 15),  # the 15 blends the budget holds beside 3 replicates
    ],
)
def test_a_budget_between_the_two_keeps_a_design_with_a_blend_inside(
    bounds: dict, budget: int, design_type: str, runs: int, distinct: int
) -> None:
    """Six components and a budget the screening design does not fit: not 7 blends with ten runs unspent."""
    factors = [Factor(name=f"M{i}", type="mixture", **bounds) for i in range(6)]
    screening = recommend_strategy(factors=factors, budget=budget)["stages"][0]
    assert (screening["design_type"], screening["estimated_runs"]) == (design_type, runs)
    blends = _build(factors, screening).design[[f.name for f in factors]].round(6)
    assert (len(blends), len(blends.drop_duplicates())) == (runs, distinct)
    assert (blends.min(axis=1) > 1e-6).any(), "a blend inside the region, to judge the linear model by"


@pytest.mark.parametrize(("budget", "screening_runs"), [(20, 17), (16, 13), (15, 12)])
def test_a_cut_region_s_screening_design_takes_the_runs_the_budget_holds(budget: int, screening_runs: int) -> None:
    """Eight components under an upper bound: the 18 blends do not fit, and 12 would leave runs unspent (#1945)."""
    factors = [Factor(name=f"M{i}", type="mixture", high=0.6) for i in range(8)]
    plan = recommend_strategy(factors=factors, budget=budget)
    screening = plan["stages"][0]
    assert (screening["design_type"], screening["estimated_runs"]) == ("mixture_screening", screening_runs)
    assert plan["total_estimated_runs"] == budget
    blends = _build(factors, screening).design[[f.name for f in factors]].round(6)
    assert (len(blends), len(blends.drop_duplicates())) == (screening_runs, screening_runs)
    assert (blends.max(axis=1) <= 0.6 + 1e-9).all()


@pytest.mark.parametrize(
    ("spare", "levels", "runs", "why"),
    [
        (0, [1, 1, 1], [12, 39, 18], "no run is left over"),
        (4, [1, 1, 1], [12, 43, 18], "the stage that lost the most runs takes them"),
        (17, [1, 0, 1], [14, 54, 18], "it has its first design back, and the next stage takes the rest"),
        (22, [0, 0, 1], [18, 54, 18], "one run is left, and a design of a fixed size cannot take it"),
        (24, [0, 0, 0], [18, 54, 20], "every stage has its first design back"),
    ],
)
def test_spare_runs_go_back_to_the_stages_a_budget_shrank(
    spare: int, levels: list[int], runs: list[int], why: str
) -> None:
    cut = [Factor(name=f"M{i}", type="mixture", high=0.6) for i in range(8)]
    options = [
        [("mixture_screening", {}, 18), ("mixture_screening", {"budget": 12}, 12)],
        [("mixture", {"budget": 54}, 54), ("mixture", {"budget": 39}, 39)],
        [("ccd", {}, 20), ("ccd", {"n_center_points": 2}, 18)],
    ]
    level = [1, 1, 1]
    _spend_spare_runs(options, level, spare, [cut, cut, _continuous(3)])
    chosen = [options[i][level[i]] for i in range(3)]
    assert (level, [size for _, _, size in chosen]) == (levels, runs), why
    assert all(params.get("budget", size) == size for _, params, size in chosen)


def test_a_design_of_the_full_simplex_does_not_take_spare_runs() -> None:
    """Its size is its own, whatever the budget: 6 components give 7 linear blends, and a budget of 12 leaves 2."""
    factors = [Factor(name=f"M{i}", type="mixture") for i in range(6)]
    screening = recommend_strategy(factors=factors, budget=12)["stages"][0]
    assert (screening["estimated_runs"], _build(factors, screening).n_runs) == (7, 7)


def test_a_cut_region_keeps_its_constraints_when_a_budget_shrinks_the_screening() -> None:
    """The smaller blends are chosen inside the region the constraint leaves, not on the whole simplex."""
    constraints = [Constraint(expression="M0 + M1 <= 0.6")]
    factors = [Factor(name=f"M{i}", type="mixture", high=0.7) for i in range(6)]
    roomy = recommend_strategy(factors=factors, constraints=constraints)["stages"][0]
    tight = recommend_strategy(factors=factors, constraints=constraints, budget=11)["stages"][0]
    assert roomy["design_type"] == "mixture_screening"
    assert tight["design_type"] == "mixture"
    assert tight["estimated_runs"] < roomy["estimated_runs"]
    assert tight["design_params"]["constraints"] == roomy["design_params"]["constraints"]
    from process_improve.experiments import generate_design

    built = generate_design(factors, design_type="mixture", **tight["design_params"]).design
    assert built.shape[0] == tight["estimated_runs"]
    assert ((built["M0"] + built["M1"]) <= 0.6 + 1e-9).all()


@pytest.mark.parametrize(
    ("bounds", "message"),
    [
        ({"low": 0.3}, "No mixture satisfies the component bounds"),
        ({"high": 0.2}, "No mixture satisfies the component bounds"),
        ({"low": 0.25}, "leave one blend only"),
        ({"high": 0.25}, "leave one blend only"),
    ],
)
def test_component_bounds_that_no_blend_or_one_blend_meets_are_refused(bounds: dict, message: str) -> None:
    """The plan's first stage could not be built: generate_design refuses these bounds."""
    factors = [Factor(name=f"M{i}", type="mixture", **bounds) for i in range(4)]
    with pytest.raises(ValueError, match=message):
        recommend_strategy(factors=factors)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("M0 + M1 >= 1.5", "no blend, or one blend only"),  # an empty region
        ("M0 >= 1", "no blend, or one blend only"),  # the one blend that is all M0
        ("M0 / M1 <= 2", "divides by 'M1'"),  # M1 falls to 0 inside the bounds
        ("Z9 + M1 <= 0.5", "Z9"),  # not a component
    ],
)
def test_constraints_that_no_mixture_design_can_meet_are_refused(expression: str, message: str) -> None:
    """generate_design refuses each of these for every stage, so the strategy gives the reason and no plan."""
    factors = [Factor(name=f"M{i}", type="mixture") for i in range(4)]
    with pytest.raises(ValueError, match=message):
        recommend_strategy(factors=factors, constraints=[Constraint(expression=expression)])


@pytest.mark.parametrize(
    ("low", "constraints"),
    [
        (0.249, []),  # the bounds leave the blend 0.004 of room
        (0.2499, []),
        (0.0, ["M0 + M1 <= 0.5", "M0 + M1 >= 0.499"]),  # a sliver between two constraints
    ],
)
def test_every_stage_of_a_narrow_mixture_region_builds(low: float, constraints: list[str]) -> None:
    """generate_design refused the optimization stage of these plans for 'too few distinct blends' (#1945)."""
    factors = [Factor(name=f"M{i}", type="mixture", low=low) for i in range(4)]
    limits = [Constraint(expression=expression) for expression in constraints]
    strategy = recommend_strategy(factors=factors, responses=_maximise(), constraints=limits)
    for stage in strategy["stages"][:2]:
        built = _build(factors, stage)
        assert built.n_runs == stage["estimated_runs"]
        assert not built.metadata.get("inestimable_columns")


def test_a_region_that_constraints_make_flat_is_screened_without_the_promise_of_standard_errors() -> None:
    """``M0 + M1`` held at 0.5: the blends estimate three of the four linear terms, and no effect has an error."""
    factors = [Factor(name=f"M{i}", type="mixture") for i in range(4)]
    limits = [Constraint(expression="M0 + M1 <= 0.5"), Constraint(expression="M0 + M1 >= 0.5")]
    screening = recommend_strategy(factors=factors, responses=_maximise(), constraints=limits)["stages"][0]
    assert screening["design_type"] == "mixture"
    assert "cannot estimate M3 beside the others" in screening["purpose"]
    assert "has no standard error" in screening["purpose"]
    assert "Factor(group=...)" in screening["purpose"]
    assert _build(factors, screening).metadata["inestimable_columns"] == ["M3"]


def test_one_component_that_constraints_hold_fixed_is_named_as_a_factor_to_leave_out() -> None:
    factors = [Factor(name=f"M{i}", type="mixture") for i in range(3)]
    limits = [Constraint(expression="M0 <= 0.3"), Constraint(expression="M0 >= 0.3")]
    screening = recommend_strategy(factors=factors, responses=_maximise(), constraints=limits)["stages"][0]
    assert "cannot estimate M0 beside the others" in screening["purpose"]
    assert "held fixed is not a factor of this study: leave it out" in screening["purpose"]


@pytest.mark.parametrize("bounds", [{}, {"low": 0.1}, {"min_when_used": 0.1}])
def test_three_components_in_a_region_that_is_not_flat_keep_the_effects_with_their_standard_errors(
    bounds: dict,
) -> None:
    """The linear blends lose a column in a flat region alone: the whole simplex, bounds and pieces lose none."""
    factors = [Factor(name=f"M{i}", type="mixture", **bounds) for i in range(3)]
    screening = recommend_strategy(factors=factors, responses=_maximise())["stages"][0]
    assert screening["design_type"] == "mixture"
    assert "with its standard error" in screening["purpose"]


def test_a_min_when_used_plan_shrinks_its_optimization_stage_to_a_budget() -> None:
    """A region in pieces is not the full simplex: its quadratic design takes a budget, so 6 + 14 + 3 fit 23."""
    factors = [Factor(name=f"M{i}", type="mixture", min_when_used=0.1) for i in range(4)]
    strategy = recommend_strategy(factors=factors, responses=_maximise(), budget=23)
    assert [s["estimated_runs"] for s in strategy["stages"]] == [6, 14, 3]
    for stage in strategy["stages"][:2]:
        assert _build(factors, stage).n_runs == stage["estimated_runs"]


@pytest.mark.parametrize("q", [3, 4, 6, 8])
def test_the_text_of_a_mixture_plan_fits_mixtures(q: int) -> None:
    """No composite design, factorial or dropped factor: every component stays, and blends are not factor levels."""
    factors = [Factor(name=f"M{i}", type="mixture") for i in range(q)]
    strategy = recommend_strategy(factors=factors, responses=_maximise())
    screening = strategy["stages"][0]
    rules = " ".join(f"{r['condition']} {r['action']} {r['fallback']}" for r in screening["transition_rules"])
    said = " ".join([rules, *strategy["assumptions"], *strategy["alternative_strategies"], *strategy["risks"]])
    wrong_words = ("ccd", "center points", "factorial", "2-4 significant factors", "simplex lattice", "I-optimal")
    for wrong in (*wrong_words, "Definitive Screening", "resolution III"):
        assert wrong not in said
    assert any("Every component stays" in line for line in strategy["assumptions"])


@pytest.mark.parametrize(("budget", "runs"), [(30, [13, 14, 3]), (29, [13, 13, 3]), (20, [6, 13, 3])])
def test_the_last_cut_to_a_budget_keeps_the_most_runs(budget: int, runs: list[int]) -> None:
    """13 + 15 + 3 runs fit 29 when the optimization stage gives up two runs, not the screening design seven.

    A budget of 30 gives the optimization stage one of the two back.
    """
    factors = [Factor(name=f"M{i}", type="mixture", low=0.05) for i in range(4)]
    strategy = recommend_strategy(factors=factors, responses=_maximise(), budget=budget)
    assert [s["estimated_runs"] for s in strategy["stages"]] == runs
    for stage in strategy["stages"][:2]:
        assert _build(factors, stage).n_runs == stage["estimated_runs"]


def test_domain_considerations_and_extra_stages_reach_the_output() -> None:
    """The pharma note promised a design-space stage that never appeared, and the considerations were unused."""
    strategy = recommend_strategy(
        factors=_continuous(6), responses=_maximise(), domain="pharma_formulation", detail_level="novice"
    )
    template = get_domain_template("pharma_formulation")
    for consideration in template["special_considerations"]:
        assert consideration in strategy["risks"]
    assert any("design space" in line and "not scheduled" in line for line in strategy["reasoning"])
    assert not any("strategy includes a design space" in line for line in strategy["reasoning"])


# ---------------------------------------------------------------------------
# Screening that can decide whether the optimization stage is needed
# ---------------------------------------------------------------------------


def _stage(strategy: dict, name: str) -> dict:
    return next(s for s in strategy["stages"] if s["stage_name"] == name)


def test_eight_continuous_factors_screen_with_a_dsd_that_leaves_error_degrees_of_freedom() -> None:
    """A 12-run Plackett-Burman design hid an active factor behind an interaction; a DSD keeps them apart."""
    factors = _continuous(8)
    screening = _stage(recommend_strategy(factors=factors, responses=_maximise()), "Screening")
    assert screening["design_type"] == "dsd"
    assert screening["design_params"] == {"n_center_points": 5}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "leaves no degrees of freedom for error" warning
        assert _build(factors, screening).n_runs == screening["estimated_runs"] == 21


def test_an_odd_number_of_factors_needs_one_centre_run_fewer_in_its_dsd() -> None:
    """The odd DSD leaves one more degree of freedom for error per center run than the even one."""
    screening = _stage(recommend_strategy(factors=_continuous(7), responses=_maximise()), "Screening")
    expected = ("dsd", {"n_center_points": 4}, 20)
    assert (screening["design_type"], screening["design_params"], screening["estimated_runs"]) == expected


def test_the_optimisation_stage_after_a_dsd_is_conditional_on_its_analysis() -> None:
    strategy = recommend_strategy(factors=_continuous(8), responses=_maximise())
    optimisation = _stage(strategy, "Optimization")
    assert optimisation["conditional"] is True
    assert "analyze_omars" in optimisation["run_if"]
    assert strategy["minimum_total_runs"] == 21 + 3
    assert strategy["total_estimated_runs"] == 21 + optimisation["estimated_runs"] + 3
    assert any("Conditional: run this stage only if" in line for line in strategy["reasoning"])


def test_the_optimisation_stage_after_a_factorial_with_centre_runs_waits_for_the_curvature_test() -> None:
    strategy = recommend_strategy(factors=_continuous(5), responses=_maximise())
    assert _stage(strategy, "Screening")["design_params"]["n_center_points"] == 3
    optimisation = _stage(strategy, "Optimization")
    assert optimisation["conditional"] is True
    assert "curvature_test" in optimisation["run_if"]


def test_a_domain_preferring_plackett_burman_gets_centre_runs_and_a_conditional_optimisation() -> None:
    strategy = recommend_strategy(factors=_continuous(8), responses=_maximise(), domain="fermentation")
    screening = _stage(strategy, "Screening")
    assert (screening["design_type"], screening["design_params"]) == ("plackett_burman", {"n_center_points": 3})
    assert _stage(strategy, "Optimization")["conditional"] is True


def test_without_a_test_for_curvature_the_optimisation_stage_is_unconditional() -> None:
    """A categorical factor has no center, so a Plackett-Burman screen cannot test for curvature."""
    factors = [Factor(name="Supplier", type="categorical", levels=["a", "b"]), *_continuous(7)]
    strategy = recommend_strategy(factors=factors, responses=_maximise())
    assert _stage(strategy, "Screening")["design_params"] == {"n_center_points": 0}
    optimisation = _stage(strategy, "Optimization")
    assert (optimisation["conditional"], optimisation["run_if"]) == (False, "")
    assert strategy["minimum_total_runs"] == strategy["total_estimated_runs"]


@pytest.mark.parametrize("k", [3, 5, 6, 8])
@pytest.mark.parametrize("domain", [None, "fermentation", "pharma_formulation", "analytical_method"])
def test_every_ccd_the_plan_recommends_stays_inside_the_factor_ranges(k: int, domain: str | None) -> None:
    """A rotatable CCD asked for settings beyond the ranges, such as a negative concentration."""
    factors = _continuous(k)
    for stage in recommend_strategy(factors=factors, responses=_maximise(), domain=domain)["stages"]:
        if stage["design_type"] != "ccd":
            continue
        assert stage["design_params"]["alpha"] == "face_centered"
        actual = _build(factors, stage).design_actual
        assert actual[stage["factors"]].min().min() >= 0 - 1e-9
        assert actual[stage["factors"]].max().max() <= 10 + 1e-9


def test_hard_limits_are_named_and_every_stage_stays_inside_them() -> None:
    """The extraction domain suggested a rotatable CCD, whose axial runs pass a range that is a limit."""
    factors = [Factor(name="X0", low=0, high=10, hard_limits=True), *_continuous(5)[1:]]
    strategy = recommend_strategy(factors=factors, responses=_maximise(), domain="extraction")
    assert "The ranges of X0 are hard limits" in " ".join(strategy["assumptions"])
    assert not any("rotatable" in risk for risk in strategy["risks"])
    built = [s for s in strategy["stages"] if s["design_type"] not in {"replicates_at_optimum", *_OPTIMAL}]
    assert any("X0" in stage["factors"] for stage in built)
    for stage in built:
        if "X0" in stage["factors"]:
            assert _build(factors, stage).design_actual["X0"].between(0, 10).all()
    soft = recommend_strategy(factors=_continuous(5), responses=_maximise(), domain="extraction")
    assert any("rotatable" in risk for risk in soft["risks"])
    assert not any("hard limits" in line for line in soft["assumptions"])


def test_a_budget_that_would_strip_the_curvature_test_gets_one_dsd_instead() -> None:
    """Reducing the plan to fit 30 runs gave a 12-run Plackett-Burman design and an optimization always run."""
    strategy = recommend_strategy(factors=_continuous(8), responses=_maximise(), budget=30)
    assert [s["design_type"] for s in strategy["stages"]] == ["dsd", "replicates_at_optimum"]
    assert strategy["total_estimated_runs"] == 24
    assert any("cannot test for curvature" in risk for risk in strategy["risks"])


def test_a_small_problem_keeps_its_factorial_when_the_budget_is_tight() -> None:
    """A DSD of fewer than six factors cannot fit the full quadratic, so it replaces nothing here."""
    strategy = recommend_strategy(factors=_continuous(3), responses=_maximise(), budget=30)
    assert _stage(strategy, "Screening")["design_type"] == "full_factorial"


def test_the_plan_raises_no_warning_about_designs_it_only_tried() -> None:
    """Counting the runs of a smaller variant the planner then rejects warned about a design never proposed."""
    from process_improve.tool_spec import execute_tool_call

    factors = [{"name": f"X{i}", "low": 0, "high": 10} for i in range(8)]
    result = execute_tool_call("recommend_strategy", {"factors": factors, "budget": 15})
    assert "library_warnings" not in result


def test_a_dsd_plan_is_offered_plackett_burman_as_the_alternative() -> None:
    strategy = recommend_strategy(factors=_continuous(8), responses=_maximise())
    assert not any(alt.startswith("Definitive Screening Design") for alt in strategy["alternative_strategies"])
    assert any(
        alt.startswith("Plackett-Burman design with 3 center runs") for alt in strategy["alternative_strategies"]
    )


def test_a_budget_too_small_for_the_extra_centre_runs_gets_the_dsd_without_them() -> None:
    strategy = recommend_strategy(factors=_continuous(8), responses=_maximise(), budget=20)
    screening = strategy["stages"][0]
    assert (screening["design_type"], screening["design_params"], screening["estimated_runs"]) == ("dsd", {}, 17)
    assert any("0 degree(s) of freedom for error" in risk for risk in strategy["risks"])


def test_more_factors_than_one_ccd_can_be_built_for_are_refused() -> None:
    """A CCD of 25 factors has 2^24 cube runs: counting it ended in a MemoryError, over MCP too."""
    from process_improve.tool_spec import execute_tool_call

    factors = [{"name": f"X{i}", "low": 0, "high": 1} for i in range(25)]
    call = {"factors": factors, "prior_knowledge": "The effects are validated."}
    assert (
        "leaves 25 factors for one response surface design; at most 18"
        in execute_tool_call("recommend_strategy", call)["error"]
    )
    with pytest.raises(ValueError, match="leaves 19 factors"):
        recommend_strategy(factors=[Factor(**f) for f in factors[:19]], prior_knowledge="validated")
    named = recommend_strategy(factors=[Factor(**f) for f in factors], prior_knowledge="Confirmed: X7 is significant.")
    assert named["stages"][0]["factors"] == ["X7"]
