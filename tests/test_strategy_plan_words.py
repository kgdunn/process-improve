"""What a plan of ``recommend_strategy`` says of its stages, against the designs the stages build."""

from __future__ import annotations

import functools
import itertools
import json
from typing import Any

import numpy as np
import pytest

from process_improve.experiments import generate_design
from process_improve.experiments.factor import Factor, Response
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
