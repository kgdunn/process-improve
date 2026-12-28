"""What a plan of ``recommend_strategy`` says of its stages, against the designs the stages build."""

from __future__ import annotations

import functools
import itertools
import json
import re
from typing import Any

import numpy as np
import pytest

from process_improve.experiments import generate_design
from process_improve.experiments.factor import Factor, Response
from process_improve.experiments.strategy.domain_templates import DOMAIN_TEMPLATES
from process_improve.experiments.strategy.engine import recommend_strategy

#: One text for each level of confidence the engine reads, and one that names a factor.
PRIOR = {
    "none": None,
    "validated": "The effects are confirmed and validated.",
    "names a factor": "A is known to be significant.",
    "pilot": "A pilot study gave preliminary data.",
    "theory": "We suspect that A matters, based on theory.",
    "no prior": "There is no prior knowledge.",
    "no cue": "The mill runs on Mondays.",
}

GOALS = {
    "no response": None,
    "maximize": [Response(name="y", goal="maximize")],
    "target and minimize": [Response(name="y", goal="target", target=5.0), Response(name="z", goal="minimize")],
}


def _factors(k: int) -> list[Factor]:
    return [Factor(name=n, low=10, high=30) for n in "ABCDEFGHIJKL"[:k]]


def _plan(k: int, prior: str = "none", goal: str = "maximize", **options: Any) -> dict[str, Any]:  # noqa: ANN401
    return recommend_strategy(factors=_factors(k), responses=GOALS[goal], prior_knowledge=PRIOR[prior], **options)


@functools.cache
def _fits(k: int, design_type: str, params: str, model: str) -> bool:
    """Say whether the design a stage builds has a run for each coefficient of ``model``, all independent."""
    names = list("ABCDEFGHIJKL"[:k])
    design = generate_design(_factors(k), design_type=design_type, **json.loads(params))
    x = (design.design_actual[names].to_numpy(dtype=float) - 20) / 10
    columns = [np.ones(len(x)), *x.T]
    if model == "quadratic":
        columns += [x[:, i] * x[:, j] for i, j in itertools.combinations_with_replacement(range(k), 2)]
    matrix = np.column_stack(columns)
    return int(np.linalg.matrix_rank(matrix)) == matrix.shape[1]


class TestAPlanConfirmsAModelItFits:
    """EX7B-04: eight factors, no response and prior knowledge called confirmed gave three confirmation runs alone."""

    @pytest.mark.parametrize("prior", PRIOR)
    @pytest.mark.parametrize("goal", GOALS)
    def test_a_stage_before_the_confirmation_fits_the_model_it_names(self, prior: str, goal: str) -> None:
        for k in range(2, 13):
            *before, confirmation = _plan(k, prior, goal)["stages"]
            assert confirmation["stage_name"] == "Confirmation"
            assert before, f"{k} factors: nothing is run before the confirmation"
            if "at the predicted optimum" in confirmation["purpose"]:
                named, model = "Optimization", "quadratic"
            else:
                assert "the model of the screening runs" in confirmation["purpose"]
                named, model = "Screening", "main_effects"
            stage = next(s for s in before if s["stage_name"] == named)
            params = json.dumps(stage["design_params"], sort_keys=True)
            assert _fits(len(stage["factors"]), stage["design_type"], params, model), f"{k} factors: {stage}"

    @pytest.mark.slow
    @pytest.mark.parametrize("budget", [20, 60])
    def test_a_budget_leaves_a_stage_before_the_confirmation(self, budget: int) -> None:
        for k, prior, goal in itertools.product(range(2, 13), PRIOR, GOALS):
            plan = _plan(k, prior, goal, budget=budget)
            assert [s["stage_name"] for s in plan["stages"]][:1] != ["Confirmation"], (k, prior, goal)

    def test_knowledge_that_skips_the_screening_plans_the_optimization_without_a_response_too(self) -> None:
        plan = _plan(8, "validated", "no response")
        assert [s["stage_name"] for s in plan["stages"]] == ["Optimization", "Confirmation"]
        assert plan["stages"] == _plan(8, "validated", "maximize")["stages"]

    def test_a_screening_alone_says_why_no_optimization_is_planned(self) -> None:
        plan = _plan(8, "none", "no response")
        assert [s["stage_name"] for s in plan["stages"]] == ["Screening", "Confirmation"]
        assert plan["stages"][1]["purpose"].startswith("No response is given, so no optimization stage is planned")


class TestTheReasonForABoxBehnkenDesign:
    """EX7B-09: "fewer runs" was the reason also at four factors (as many) and at six (four more)."""

    @pytest.mark.parametrize("domain", ["general", "fermentation", "food_science"])
    @pytest.mark.parametrize("k", [3, 4, 5, 6, 7])
    def test_the_count_it_gives_is_that_of_the_designs_built(self, k: int, domain: str) -> None:
        """Counted on the designs ``generate_design`` builds, with the plan's center runs in both."""
        stage = _plan(k, "validated", domain=domain)["stages"][0]
        assert stage["design_type"] == "box_behnken"
        centers = stage["design_params"]["n_center_points"]
        cube = "fractional" if "on a half fraction of the 2^" in stage["purpose"] else "full"
        assert cube == "fractional" or f"on the full 2^{k} factorial" in stage["purpose"]
        composite = generate_design(
            _factors(k), design_type="ccd", n_center_points=centers, alpha="face_centered", cube=cube
        )
        difference = stage["estimated_runs"] - composite.n_runs
        words = (
            "as many runs as" if not difference else f"{abs(difference)} {'more' if difference > 0 else 'fewer'} runs"
        )
        assert f"It takes {words}" in stage["purpose"]

    def test_no_run_is_at_a_corner(self) -> None:
        stage = _plan(3, "validated")["stages"][0]
        design = generate_design(_factors(3), design_type="box_behnken", **stage["design_params"])
        coded = (design.design_actual[list("ABC")].to_numpy(dtype=float) - 20) / 10
        assert "no run with every factor at an end of its range" in stage["purpose"]
        assert np.abs(coded).sum(axis=1).max() == pytest.approx(2)  # one factor of three is at its middle in every run


class TestTheOptimizationAfterAScreeningIsANewDesign:
    """EX7B-13: the stage was said to add runs to the screening's two-level base, and counted as a complete design."""

    @pytest.mark.parametrize("domain", ["general", "fermentation"])
    @pytest.mark.parametrize("k", [3, 4, 5, 8])
    def test_the_words_and_the_run_count_agree(self, k: int, domain: str) -> None:
        screening, stage, _ = _plan(k, domain=domain)["stages"]
        assert stage["design_type"] == "ccd"
        kept = [f for f in _factors(k) if f.name in stage["factors"]]
        built = generate_design(kept, design_type="ccd", **stage["design_params"])
        coded = (built.design_actual[stage["factors"]].to_numpy(dtype=float) - 20) / 10
        corners = int((np.abs(coded) == 1).all(axis=1).sum())
        assert corners == 2 ** len(kept)  # its own two-level runs are among those it is built and counted with
        assert stage["estimated_runs"] == built.n_runs
        assert "is a new design, complete with its own two-level runs" in stage["purpose"]
        assert "no screening run is counted in it" in stage["purpose"]
        actions = {rule["condition"]: rule["action"] for rule in screening["transition_rules"]}
        assert actions["Curvature detected via center points"] == "proceed_to_optimization"

    def test_the_fermentation_note_says_how_the_plan_counts_the_design(self) -> None:
        reasoning = " ".join(_plan(7, domain="fermentation")["reasoning"])
        assert "reuses screening runs" not in reasoning
        assert "a plan counts every CCD as a new design" in reasoning


#: What a plan's texts call a design, by the design type of the stage they speak of.
DESIGN_WORDS = {
    "ccd": r"CCD",
    "box_behnken": r"Box-Behnken",
    "d_optimal": r"D-optimal",
    "dsd": r"[Dd]efinitive [Ss]creening",
    "plackett_burman": r"Plackett-Burman",
    "fractional_factorial": r"fractional factorial",
    "supersaturated": r"supersaturated",
}


def _significant_factors(plan: dict[str, Any]) -> dict[str, set[tuple[int, int]]]:
    """Read, from each place a plan states it, how many significant factors its screening is to find."""
    screening = plan["stages"][0]
    found: dict[str, set[tuple[int, int]]] = {}
    criteria = screening["success_criteria"]
    found["criteria"] = {(criteria["min_significant_factors"], criteria["max_significant_factors"])}
    conditions = [rule["condition"] for rule in screening["transition_rules"]]
    ranges = [re.fullmatch(r"(\d+)-(\d+) significant factors identified", c) for c in conditions]
    (none_low, none_high), proceed = [(int(m[1]), int(m[2])) for m in ranges if m]
    found["rules"] = {proceed}
    found["rule before"] = {(none_high + 1, proceed[1])} if none_low == 0 else set()
    above = [re.fullmatch(r"(\d+)\+ significant factors identified", c) for c in conditions]
    found["rule after"] = {(proceed[0], int(m[1]) - 1) for m in above if m}
    text = " ".join(plan["assumptions"])
    found["assumption"] = {
        (int(low), int(high)) for low, high in re.findall(r"identify (\d+)-(\d+) significant factors", text)
    }
    return found


def _contradictions(plan: dict[str, Any], k: int) -> list[str]:
    """Every fact that two texts of a plan give two ways."""
    found = []
    stages = plan["stages"]
    screens = stages[0]["stage_name"].startswith("Screening")
    if screens:
        counts = _significant_factors(plan)
        if len(set().union(*counts.values())) > 1 or not counts["assumption"]:
            found.append(f"significant factors: {counts}")
    for stage in stages:
        # The first design a reason names is the stage's own; a Box-Behnken design is then compared with a CCD.
        named = {t: m.start() for t, words in DESIGN_WORDS.items() if (m := re.search(words, stage["purpose"]))}
        if named and min(named, key=named.__getitem__) != stage["design_type"]:
            found.append(f"{stage['design_type']} is described as {named}")
        sizes = re.findall(r": (\d+) runs for the (\d+) coefficients", stage["purpose"])
        n_terms = (len(stage["factors"]) + 1) * (len(stage["factors"]) + 2) // 2
        if any((int(runs), int(terms)) != (stage["estimated_runs"], n_terms) for runs, terms in sizes):
            found.append(f"{stage['estimated_runs']} runs, {n_terms} coefficients: {sizes}")
    risks = [risk for risk in plan["risks"] if "may miss important interactions" in risk]
    expected = k >= 8 and screens
    if len(risks) != expected or any(not re.search(DESIGN_WORDS[stages[0]["design_type"]], r) for r in risks):
        found.append(f"risks {risks} of a plan whose first stage is {stages[0]['design_type']}")
    planned = {stage["design_type"] for stage in stages}
    for alternative in plan["alternative_strategies"]:
        same = alternative.startswith(("Definitive", "Full")) and (
            "dsd" if alternative.startswith("Definitive") else "full_factorial"
        )
        if same in planned:
            found.append(f"{same} is planned, and is an alternative: {alternative}")
    return found


class TestAPlanGivesOneNumberForOneFact:
    """EX7B-14: one plan asked for 1 significant factor, called 0-1 a failure and expected 2-4."""

    @pytest.mark.slow
    @pytest.mark.parametrize("domain", DOMAIN_TEMPLATES)
    @pytest.mark.parametrize("goal", ["no response", "maximize"])
    def test_no_plan_contradicts_itself(self, domain: str, goal: str) -> None:
        wrong = {
            (k, budget): faults
            for k in range(2, 13)
            for budget in (None, *range(8, 121, 4))
            if (faults := _contradictions(_plan(k, goal=goal, budget=budget, domain=domain), k))
        }
        assert not wrong

    @pytest.mark.parametrize("prior", ["none", "validated"])
    @pytest.mark.parametrize("budget", [16, 24, 40])
    def test_nor_does_one_with_a_hard_to_change_factor(self, prior: str, budget: int) -> None:
        for k in (3, 5, 8):
            plan = _plan(k, prior, budget=budget, hard_to_change_factors=["A"])
            assert _contradictions(plan, k) == []

    def test_a_stage_a_budget_makes_d_optimal_gives_its_own_reason(self) -> None:
        """The stage kept the run comparison of the Box-Behnken design it no longer was."""
        before, stage = (_plan(3, "validated", budget=budget)["stages"][0] for budget in (None, 16))
        assert (before["design_type"], stage["design_type"], stage["estimated_runs"]) == (
            "box_behnken",
            "d_optimal",
            13,
        )
        assert "Box-Behnken" in before["purpose"]
        assert "A D-optimal design takes the size the plan has room for: 13 runs for the 10 coef" in stage["purpose"]
        assert "all 3 factors" in stage["purpose"]

    @pytest.mark.parametrize("k", [6, 8, 9, 12])
    def test_the_screening_alternative_has_the_runs_of_the_stage_it_would_be(self, k: int) -> None:
        """Eight factors were offered a 17-run definitive screening design, and the stage the engine plans has 21."""
        (alternative,) = [
            text
            for text in _plan(k, domain="fermentation")["alternative_strategies"]
            if text.startswith("Definitive Screening Design")
        ]
        stage = _plan(k)["stages"][0]
        assert stage["design_type"] == "dsd"
        assert f"({stage['estimated_runs']} runs)" in alternative

    def test_a_factor_of_three_labels_is_offered_no_design_that_cannot_take_it(self) -> None:
        label = Factor(name="Supplier", type="categorical", levels=["a", "b", "c"])
        for k in (4, 7):
            plan = recommend_strategy(factors=[label, *_factors(k)], responses=GOALS["maximize"])
            assert not [t for t in plan["alternative_strategies"] if t.startswith(("Definitive", "Full factorial"))]
            two = recommend_strategy(
                factors=[Factor(name="Supplier", type="categorical", levels=["a", "b"]), *_factors(k)],
                responses=GOALS["maximize"],
                domain="fermentation",
            )
            assert [t for t in two["alternative_strategies"] if t.startswith(("Definitive", "Full factorial"))]
