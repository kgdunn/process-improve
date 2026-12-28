"""The knowledge base's choice of a design against the plan of ``recommend_strategy`` for the same study (EX7B-12)."""

from __future__ import annotations

import itertools
import re
from typing import Any

import pytest

from process_improve.experiments import generate_design
from process_improve.experiments.factor import Factor, Response
from process_improve.experiments.knowledge import doe_knowledge
from process_improve.experiments.strategy.engine import recommend_strategy


def _factors(k: int) -> list[Factor]:
    return [Factor(name=n, low=10, high=30) for n in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:k]]


def _ask(**context: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    return doe_knowledge(topic="design_selection", context=context)["results"]


def _stage(k: int, goal: str, **options: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the stage of the strategy adviser's plan that answers the goal."""
    responses = [Response(name="y", goal="maximize")] if goal == "optimization" else None
    # The last stage is the confirmation runs, which answer neither goal.
    before = recommend_strategy(factors=_factors(k), responses=responses, **options)["stages"][:-1]
    return before[-1] if goal == "optimization" else before[0]


def _built(k: int, stage: dict[str, Any]) -> int:
    return generate_design(_factors(k), design_type=stage["design_type"], **stage["design_params"]).n_runs


def _disagreement(k: int, budget: int | None, goal: str) -> str:
    """Say how the two advisers differ for one study, or "" when they do not."""
    context: dict[str, Any] = {"n_factors": k, "goal": goal}
    results = _ask(**context, **({"budget": budget} if budget else {}))
    stage = _stage(k, goal, budget=budget)
    fits = budget is None or stage["estimated_runs"] <= budget
    expected = stage["design_type"] if fits else None
    primaries = {r["recommendation"]["primary"] for r in results}
    if results[-1]["id"] != "recommend_strategy":  # a rule that fits the budget answers in place of the plan
        runs = {design: _smallest(design, k) for design in primaries}
        return "" if primaries != {expected} and max(runs.values()) <= (budget or 1000) else f"{runs}, {expected}"
    if primaries != {expected}:
        return f"{primaries} against {expected}"
    planned = results[-1]["recommendation"]
    if fits and (planned["runs"], planned["design_params"]) != (stage["estimated_runs"], stage["design_params"]):
        return f"{planned} against {stage}"
    return ""


class TestTheTwoAdvisersAgree:
    """The rules gave a Plackett-Burman design for 25 factors in 20 runs, and nothing for most studies."""

    @pytest.mark.slow
    @pytest.mark.parametrize("goal", ["screening", "optimization"])
    def test_over_the_grid(self, goal: str) -> None:
        budgets = (None, *range(8, 121, 4))
        wrong = {(k, b): d for k in range(2, 13) for b in budgets if (d := _disagreement(k, b, goal))}
        assert not wrong

    @pytest.mark.parametrize(
        ("k", "budget", "goal"),
        [
            (25, 20, "screening"),
            (7, 8, "screening"),
            (12, 30, "screening"),
            (3, None, "screening"),
            (5, None, "optimization"),
            (1, None, "optimization"),
        ],
    )
    def test_on_the_contexts_of_the_audit(self, k: int, budget: int | None, goal: str) -> None:
        assert _disagreement(k, budget, goal) == ""

    @pytest.mark.slow
    @pytest.mark.parametrize("goal", ["screening", "optimization"])
    def test_no_alternative_needs_more_runs_than_the_budget(self, goal: str) -> None:
        """Counted on the designs built; the plan's own design is counted in the grid above."""
        checked = 0
        for k, budget in itertools.product(range(2, 13), (8, 12, 16, 20, 24, 28, 40, 60)):
            for key in ("sequential", "curvature_important"):
                for result in _ask(n_factors=k, budget=budget, goal=goal, **{key: True}):
                    recommendation = result["recommendation"]
                    named = [option["design"] for option in recommendation["alternatives"]]
                    if result["id"] == "many_factors_curvature_needed":
                        named.append(recommendation["primary"])
                    for design in named:
                        checked += 1
                        assert _smallest(design, k) <= budget, (k, budget, result)
        assert checked > 10


def _smallest(design: str, k: int) -> int:
    """Return the runs of a rule's design for ``k`` factors, without extra center runs in a two-level design."""
    options: dict[str, Any] = {} if design in ("dsd", "ccd", "box_behnken") else {"n_center_points": 0}
    if design == "fractional_factorial":
        options["resolution"] = min(k, 4)
    return generate_design(_factors(k), design_type=design, **options).n_runs


def test_a_study_of_one_design_gets_the_plan_without_a_screening() -> None:
    for k in range(3, 8):
        rule, planned = _ask(n_factors=k, goal="optimization", sequential=False)
        assert (rule["id"], rule["recommendation"]["primary"]) == ("rsm_few_factors_fresh", "box_behnken")
        stage = _stage(k, "optimization", prior_knowledge="The effects are confirmed.")
        assert planned["recommendation"]["runs"] == stage["estimated_runs"] == _built(k, stage)


def test_an_optimization_after_a_screening_says_how_many_factors_it_is_for() -> None:
    planned = _ask(n_factors=8, goal="optimization")[-1]["recommendation"]
    assert "for the 3 factors it assumes the screening finds" in planned["rationale"]
    assert "assumes the screening" not in _ask(n_factors=8, goal="screening")[-1]["recommendation"]["rationale"]


def test_curvature_the_planner_is_not_asked_for_brings_the_design_that_shows_it() -> None:
    (rule,) = _ask(n_factors=8, goal="screening", budget=20, curvature_important=True)
    assert rule["recommendation"]["primary"] == "dsd"
    # A definitive screening design for eight factors has 17 runs, so with 16 the plan answers instead.
    results = _ask(n_factors=8, goal="screening", budget=16, curvature_important=True)
    assert {r["recommendation"]["primary"] for r in results} == {_stage(8, "screening", budget=16)["design_type"]}


def test_a_hard_to_change_factor_reaches_the_plan() -> None:
    rule, planned = _ask(n_factors=6, goal="screening", has_hard_to_change=True, curvature_important=True)
    assert rule["id"] == "hard_to_change_factors"
    assert planned["recommendation"]["design_params"]["hard_to_change"] == ["X1"]


@pytest.mark.parametrize(
    ("k", "budget", "design"),
    [
        (2, None, "full_factorial"),
        (2, 8, "full_factorial"),
        (4, None, "fractional_factorial"),
        (4, 8, "fractional_factorial"),
        (5, 16, "fractional_factorial"),
        (6, None, "fractional_factorial"),
    ],
)
def test_a_rule_whose_design_fits_the_budget_answers_a_screening(k: int, budget: int | None, design: str) -> None:
    """The plan has a CCD for two factors, and a DSD or a full factorial for the others."""
    assert _ask(n_factors=k, goal="screening", budget=budget)[0]["recommendation"]["primary"] == design


def test_two_factors_to_optimize_get_a_design_that_fits_the_quadratic_model() -> None:
    assert [r["recommendation"]["primary"] for r in _ask(n_factors=2, goal="optimization")] == ["ccd", "ccd"]


@pytest.mark.parametrize(("k", "budget"), [(9, 8), (9, 12), (12, 8), (3, 8), (7, 16)])
def test_the_budget_named_when_nothing_fits_holds_a_design(k: int, budget: int) -> None:
    """The plan for 8 runs has a 13-run stage for nine factors, and the plan for 13 runs a 21-run one."""
    (none,) = _ask(n_factors=k, goal="optimization", budget=budget)
    named = re.search(r"a budget of (\d+) runs holds one", none["recommendation"]["rationale"])
    assert named is not None
    assert _ask(n_factors=k, goal="optimization", budget=int(named[1]))[-1]["recommendation"]["primary"]


def test_a_budget_that_holds_no_planned_design_says_so_and_names_what_does_fit() -> None:
    (none,) = _ask(n_factors=5, goal="screening", budget=8)
    assert none["recommendation"]["primary"] is None
    assert "runs" not in none["recommendation"]
    assert "a budget of 13 runs holds one" in none["recommendation"]["rationale"]
    assert none["recommendation"]["alternatives"] == []
    (none,) = _ask(n_factors=8, goal="optimization", budget=8, sequential=True)
    assert (none["recommendation"]["primary"], none["recommendation"]["alternatives"]) == (None, [])


def test_a_box_behnken_design_is_not_an_alternative_for_two_factors() -> None:
    rule = next(
        r
        for r in _ask(n_factors=2, goal="optimization", sequential=True, budget=40)
        if r["id"] == "rsm_few_factors_sequential"
    )
    assert rule["recommendation"]["alternatives"] == []


@pytest.mark.parametrize("value", [0, -3, 2.5, float("nan"), float("inf"), True, "7"])
@pytest.mark.parametrize("key", ["n_factors", "budget"])
def test_a_count_that_is_not_one_is_refused(key: str, value: object) -> None:
    context = {"n_factors": 5, "budget": 20, "goal": "screening", key: value}
    with pytest.raises(ValueError, match=rf"context\['{key}'\] must be a positive whole number"):
        _ask(**context)


def test_a_count_as_json_gives_it_is_read() -> None:
    assert _ask(n_factors=7.0, budget=15.0, goal="screening") == _ask(n_factors=7, budget=15, goal="screening")
    assert _ask(n_factors=7, budget=None, goal="screening") == _ask(n_factors=7, goal="screening")


def test_more_factors_than_it_plans_for_get_no_plan() -> None:
    assert _ask(n_factors=47, goal="screening", budget=48)[-1]["recommendation"]["runs"] == 48
    assert _ask(n_factors=48, goal="screening", budget=20) == []  # the rule's Plackett-Burman design has 52 runs
    context = {"n_factors": 60, "goal": "screening"}
    found = doe_knowledge(query="supersaturated", topic="design_selection", context=context)
    assert [r["id"] for r in found["results"]] == ["supersaturated"]
