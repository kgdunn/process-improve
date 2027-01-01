"""Tests for scripts/doe_penicillin.py: the laboratory that ferments penicillin in someone else's simulator.

The fast tests put a stand-in in place of the fermenter, so they need neither the simulator nor a minute of
compute; one test at the end ferments a real batch where the simulator is installed.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(scope="module")
def pen() -> ModuleType:
    """Return the script, loaded as a module."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "doe_penicillin.py"
    spec = importlib.util.spec_from_file_location("doe_penicillin", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def best(pen: ModuleType, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Put a stand-in in place of the best settings the search found, so a test needs no search."""
    found = {"yield": 1400.0, "settings": middle(pen, sugar=1.4)}
    monkeypatch.setattr(pen, "reference", lambda: found)
    return found


@pytest.fixture
def lab(pen: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Return a laboratory whose batches are a stand-in: the yield counts the sugar, and pH 6.7 fails."""
    seen: list[tuple[int, dict[str, float]]] = []

    def stand_in(seed: int, settings: dict[str, float]) -> float:
        seen.append((seed, dict(settings)))
        return math.nan if settings["pH"] > 6.65 else 1000 * settings["sugar"]

    monkeypatch.setattr(pen, "ferment", stand_in)
    made = pen.Lab(pen.Case(), seed=3, budget=5, log=tmp_path / "lab.jsonl")
    made.seen = seen  # type: ignore[attr-defined]
    return made


def middle(pen: ModuleType, **changed: float) -> dict[str, float]:
    """Return the middle of every range, with the changes given."""
    return {f.name: changed.get(f.name, (f.low + f.high) / 2) for f in pen.Case.factors}


def test_the_problem_names_every_factor_with_its_range_and_says_what_can_go_wrong(pen: ModuleType, lab) -> None:
    problem = lab.problem()
    assert [f["name"] for f in problem["factors"]] == list(pen.FACTORS)
    assert [(f["low"], f["high"]) for f in problem["factors"]] == [
        (low, high) for _w, low, high, _u in pen.FACTORS.values()
    ]
    assert problem["goal"] == "maximize"
    assert "kg" in problem["response"]
    assert "fails" in problem["note"], "a batch can fail, and is charged all the same"
    assert "budget" in problem
    assert problem["runs_used"] == 0
    assert "IndPenSim" in pen.Case.name


def test_each_batch_is_fermented_once_with_a_seed_of_its_own_and_charged(pen: ModuleType, lab) -> None:
    made = lab.make([middle(pen, sugar=1.0), middle(pen, sugar=1.2)])
    assert [run["y"] for run in made["runs"]] == [1000.0, 1200.0]
    assert (made["runs_used"], made["runs_left"]) == (2, 3)
    lab.make([middle(pen, sugar=0.9)])
    assert len({seed for seed, _ in lab.seen}) == 3, "no two batches share a seed"
    kept = [json.loads(line) for line in (lab.log).read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in kept] == ["start", "runs", "runs"]
    assert sum(len(r["runs"]) for r in kept if r["event"] == "runs") == 3


def test_a_batch_that_fails_has_no_result_and_is_charged(pen: ModuleType, lab) -> None:
    made = lab.make([middle(pen, pH=6.7)])
    assert made["runs"][0]["y"] is None
    assert made["runs_used"] == 1


@pytest.mark.parametrize(
    ("runs", "says"),
    [
        ([{"sugar": 1.0}], "a number for every factor"),
        ([{"sugar": 2.0}], "inside its range"),
        ([{"temperature": math.nan}], "inside its range"),
        ([{}] * 6, "budget"),
    ],
    ids=["a factor missing", "outside a range", "not a number", "past the budget"],
)
def test_a_round_that_cannot_be_made_is_refused_and_charges_nothing(pen: ModuleType, lab, runs, says: str) -> None:
    # A run given here as one changed factor is the middle of every range with that change; the first is as given.
    asked = [run if run == {"sugar": 1.0} else {**middle(pen), **run} for run in runs]
    assert says in lab.make(asked)["error"]
    assert lab.runs == []
    assert lab.seen == []


def test_the_score_is_the_answer_s_own_yield_against_the_best_settings_found(pen: ModuleType, lab, best: dict) -> None:
    lab.make([middle(pen, sugar=1.0), middle(pen, pH=6.7)])
    lab.answer({"settings": middle(pen, sugar=1.2), "predicted": 1150.0, "summary": "sugar high"})
    score = pen.score(lab.log)
    assert (score["runs_used"], score["failed_batches"], score["answered"]) == (2, 1, True)
    assert (score["true_value"], score["true_best"]) == (1200.0, 1400.0)
    assert score["shortfall"] == 200.0
    assert score["judged_batches"] == pen.JUDGING_BATCHES
    assert score["inside_ranges"] is True
    assert math.isnan(score["shortfall_in_sigma"]), "every judging batch gave the same yield here"


def test_an_answer_outside_the_ranges_is_judged_and_said_to_be_outside(pen: ModuleType, lab, best: dict) -> None:
    lab.answer({"settings": middle(pen, sugar=9.0), "predicted": 1.0, "summary": ""})
    assert pen.score(lab.log)["inside_ranges"] is False


def test_a_log_with_no_answer_has_no_shortfall(pen: ModuleType, lab, best: dict) -> None:
    lab.make([middle(pen)])
    score = pen.score(lab.log)
    assert score["answered"] is False
    assert math.isnan(score["shortfall_in_sigma"])


def test_the_reference_settings_are_inside_the_ranges_and_hold_every_factor(pen: ModuleType) -> None:
    best = pen.reference()
    assert set(best["settings"]) == set(pen.FACTORS)
    assert all(low <= best["settings"][name] <= high for name, (_w, low, high, _u) in pen.FACTORS.items())
    assert best["yield"] > 0


@pytest.mark.slow
def test_a_real_batch_ferments_and_gives_a_yield_in_kilograms(pen: ModuleType) -> None:
    """The simulator itself, where it is installed: one batch of the default recipe."""
    pytest.importorskip("penicillium")
    harvested = pen.ferment(1, middle(pen))
    assert 0 < harvested < 20_000
