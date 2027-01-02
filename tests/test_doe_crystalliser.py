"""Tests for scripts/doe_crystalliser.py: the laboratory that crystallises in someone else's process model.

The fast tests put a stand-in in place of the crystalliser, so they need neither PC-Gym nor a solver; the tests at
the end run real batches where PC-Gym is installed, and check that the process behaves as a crystalliser does.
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
def cry() -> ModuleType:
    """Return the script, loaded as a module."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "doe_crystalliser.py"
    spec = importlib.util.spec_from_file_location("doe_crystalliser", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def best(cry: ModuleType, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Put a stand-in in place of the best settings the search found, so a test needs no search."""
    found = {"rate": 140.0, "settings": middle(cry, seed_mass=30.0)}
    monkeypatch.setattr(cry, "reference", lambda: found)
    return found


@pytest.fixture
def lab(cry: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Return a laboratory whose batches are a stand-in: the rate counts the seed, and 300 minutes fails."""
    seen: list[tuple[int, dict[str, float]]] = []

    def stand_in(seed: int, settings: dict[str, float]) -> float:
        seen.append((seed, dict(settings)))
        return math.nan if settings["batch_minutes"] > 299 else 4.0 * settings["seed_mass"]

    monkeypatch.setattr(cry, "crystallise", stand_in)
    made = cry.Lab(cry.Case(), seed=3, budget=5, log=tmp_path / "lab.jsonl")
    made.seen = seen  # type: ignore[attr-defined]
    return made


def middle(cry: ModuleType, **changed: float) -> dict[str, float]:
    """Return the middle of every range, with the changes given."""
    return {f.name: changed.get(f.name, (f.low + f.high) / 2) for f in cry.Case.factors}


def test_the_problem_names_every_factor_with_its_range_and_says_what_can_go_wrong(cry: ModuleType, lab) -> None:
    problem = lab.problem()
    assert [f["name"] for f in problem["factors"]] == list(cry.FACTORS)
    assert [(f["low"], f["high"]) for f in problem["factors"]] == [
        (low, high) for _w, low, high, _u in cry.FACTORS.values()
    ]
    assert problem["goal"] == "maximize"
    assert "kg/h" in problem["response"]
    assert "fails" in problem["note"], "a batch can fail, and is charged all the same"
    assert "filter" in problem["note"], "the experimenter is told that fines are what costs them"
    assert problem["runs_used"] == 0
    assert "PC-Gym" in cry.Case.name


def test_every_factor_carries_its_unit_so_a_setting_is_never_a_bare_number(cry: ModuleType) -> None:
    units = {f.name: f.units for f in cry.Case.factors}
    assert units["seed_mass"] == "g/L"
    assert units["start_temperature"] == units["end_temperature"] == "C"
    assert units["batch_minutes"] == "min"
    assert units["cooling_shape"] == "", "a shape is a ratio and has no unit"


def test_each_batch_is_run_once_with_a_seed_of_its_own_and_charged(cry: ModuleType, lab) -> None:
    made = lab.make([middle(cry, seed_mass=10.0), middle(cry, seed_mass=20.0)])
    assert [run["y"] for run in made["runs"]] == [40.0, 80.0]
    assert (made["runs_used"], made["runs_left"]) == (2, 3)
    lab.make([middle(cry, seed_mass=5.0)])
    assert len({seed for seed, _ in lab.seen}) == 3, "no two batches share a seed"
    kept = [json.loads(line) for line in (lab.log).read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in kept] == ["start", "runs", "runs"]
    assert sum(len(r["runs"]) for r in kept if r["event"] == "runs") == 3


def test_a_batch_that_fails_has_no_result_and_is_charged(cry: ModuleType, lab) -> None:
    made = lab.make([middle(cry, batch_minutes=300.0)])
    assert made["runs"][0]["y"] is None
    assert made["runs_used"] == 1


#: Larger than the high end of every factor, so a test of the range check does not break when a range is widened.
OUTSIDE_ANY_RANGE = 1e6


@pytest.mark.parametrize(
    ("runs", "says"),
    [
        ([{"seed_mass": 10.0}], "a number for every factor"),
        ([{"seed_mass": OUTSIDE_ANY_RANGE}], "inside its range"),
        ([{"cooling_shape": math.nan}], "inside its range"),
        ([{}] * 6, "budget"),
    ],
    ids=["a factor missing", "outside a range", "not a number", "past the budget"],
)
def test_a_round_that_cannot_be_made_is_refused_and_charges_nothing(cry: ModuleType, lab, runs, says: str) -> None:
    # A run given here as one changed factor is the middle of every range with that change; the first is as given.
    asked = [run if run == {"seed_mass": 10.0} else {**middle(cry), **run} for run in runs]
    assert says in lab.make(asked)["error"]
    assert lab.runs == []
    assert lab.seen == []


def test_the_score_is_the_answer_s_own_rate_against_the_best_settings_found(cry: ModuleType, lab, best: dict) -> None:
    lab.make([middle(cry, seed_mass=10.0), middle(cry, batch_minutes=300.0)])
    lab.answer({"settings": middle(cry, seed_mass=25.0), "predicted": 95.0, "summary": "seed high"})
    score = cry.score(lab.log)
    assert (score["runs_used"], score["failed_batches"], score["answered"]) == (2, 1, True)
    assert (score["true_value"], score["true_best"]) == (100.0, 140.0)
    assert score["shortfall"] == 40.0
    assert score["judged_batches"] == cry.JUDGING_BATCHES
    assert score["inside_ranges"] is True
    assert math.isnan(score["shortfall_in_sigma"]), "every judging batch gave the same rate here"


def test_an_answer_outside_the_ranges_is_judged_and_said_to_be_outside(cry: ModuleType, lab, best: dict) -> None:
    assert all(high < OUTSIDE_ANY_RANGE for _w, _low, high, _u in cry.FACTORS.values())
    lab.answer({"settings": middle(cry, seed_mass=OUTSIDE_ANY_RANGE), "predicted": 1.0, "summary": ""})
    assert cry.score(lab.log)["inside_ranges"] is False


def test_a_log_with_no_answer_has_no_shortfall(cry: ModuleType, lab, best: dict) -> None:
    lab.make([middle(cry)])
    score = cry.score(lab.log)
    assert score["answered"] is False
    assert math.isnan(score["shortfall_in_sigma"])


def test_the_reference_settings_are_inside_the_ranges_and_hold_every_factor(cry: ModuleType) -> None:
    best = cry.reference()
    assert set(best["settings"]) == set(cry.FACTORS)
    assert all(low <= best["settings"][name] <= high for name, (_w, low, high, _u) in cry.FACTORS.items())
    assert best["rate"] > 0


def test_the_solubility_rises_with_temperature_as_potassium_sulphate_does(cry: ModuleType) -> None:
    curve = [cry._solubility(t) for t in (10, 20, 30, 40, 50)]
    assert curve == sorted(curve), "a hotter solution holds more salt, which is what makes cooling crystallise it"
    assert 80 < curve[0] < 110, "about 92 g/L at 10 C"
    assert 150 < curve[-1] < 180, "about 165 g/L at 50 C"


def test_a_batch_that_does_not_cool_makes_nothing(cry: ModuleType) -> None:
    """No pair inside the ranges can fail this way, so the guard is tested from outside them, and needs no solver."""
    assert math.isnan(cry.crystallise(1, middle(cry, start_temperature=30.0, end_temperature=30.0)))
    lowest = {name: low for name, (_w, low, _h, _u) in cry.FACTORS.items()}
    assert lowest["start_temperature"] > cry.FACTORS["end_temperature"][2], "every batch inside the ranges cools"


def test_the_vessel_cools_no_faster_than_its_jacket_can(cry: ModuleType) -> None:
    """A recipe may ask for a crash cool; it will not get one, and it is charged for the time the vessel took."""
    asked, drop = 20.0, 55.0 - 10.0
    clock, curve = cry._profile(55.0, 10.0, asked, 0.0, 1.0)
    assert curve[-1] == pytest.approx(10.0), "the batch still reaches the temperature it was asked to reach"
    assert clock[-1] == pytest.approx(drop / cry.MAX_COOLING, rel=0.02), "but it takes the jacket's own time"
    assert clock[-1] > asked, "which is longer than the recipe asked for"
    steps = [(curve[i] - curve[i + 1]) / (clock[i + 1] - clock[i]) for i in range(len(clock) - 1)]
    assert max(steps) <= cry.MAX_COOLING + 1e-6, "and never faster than the jacket, anywhere in the batch"


def test_a_recipe_the_jacket_can_keep_up_with_runs_in_the_time_it_asks_for(cry: ModuleType) -> None:
    clock, curve = cry._profile(55.0, 10.0, 300.0, 0.0, 1.0)
    assert clock[-1] == pytest.approx(300.0)
    assert curve[-1] == pytest.approx(10.0)


def test_the_hold_keeps_the_batch_at_its_start_temperature_before_any_cooling(cry: ModuleType) -> None:
    clock, curve = cry._profile(50.0, 20.0, 200.0, 0.5, 1.0)
    held = [c for t, c in zip(clock, curve, strict=True) if t < 100.0]
    assert all(c == pytest.approx(50.0) for c in held), "nothing happens for the first half"
    assert curve[-1] == pytest.approx(20.0)


@pytest.mark.slow
@pytest.mark.dataset
def test_a_real_batch_runs_and_gives_a_rate_in_kilograms_an_hour(cry: ModuleType) -> None:
    """The process model itself, where it is installed: one batch in the middle of every range."""
    pytest.importorskip("pcgym")
    pytest.importorskip("scipy")
    rate = cry.crystallise(1, middle(cry))
    assert 0 < rate < 1000


@pytest.mark.slow
@pytest.mark.dataset
def test_cooling_the_same_charge_faster_makes_finer_crystals_and_so_a_lower_rate(cry: ModuleType) -> None:
    """The tradeoff the case is built on: a crash-cooled batch nucleates fines, which filter slowly."""
    pytest.importorskip("pcgym")
    pytest.importorskip("scipy")
    settings = middle(cry, start_temperature=52.0, end_temperature=13.0, cooling_shape=2.0, seed_mass=6.0)
    gentle = [cry.crystallise(s, {**settings, "batch_minutes": 90.0, "hold_fraction": 0.4}) for s in range(40, 48)]
    crashed = [cry.crystallise(s, {**settings, "batch_minutes": 300.0, "cooling_shape": 0.4}) for s in range(40, 48)]
    assert min(gentle) > max(crashed), "every gentle batch beat every crashed one"


@pytest.mark.slow
@pytest.mark.dataset
def test_two_batches_at_one_setting_differ_because_the_kinetics_do(cry: ModuleType) -> None:
    """The run-to-run noise the study measures its shortfall in: a few percent, and never nothing."""
    pytest.importorskip("pcgym")
    pytest.importorskip("scipy")
    rates = [cry.crystallise(s, middle(cry)) for s in range(60, 72)]
    assert len(set(rates)) == len(rates), "no two batches are the same"
    mean = sum(rates) / len(rates)
    spread = (sum((r - mean) ** 2 for r in rates) / (len(rates) - 1)) ** 0.5
    assert 0.01 < spread / mean < 0.30, f"a few percent, and not nothing: {spread / mean:.3f}"
