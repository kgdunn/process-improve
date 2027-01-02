"""The penicillin case of the DOE agent study: a laboratory that ferments penicillin, in a simulator nobody here wrote.

The cases of ``scripts/doe_lab.py`` are polynomials written in this repository, so an agent's score there rests on a
process its own authors chose. This laboratory runs `Penicillium <https://github.com/francesco-sartori/Penicillium>`__
instead: a Python implementation of IndPenSim, the industrial fed-batch penicillin simulator of Goldrick et al.
(2015, 2019), written and validated by someone else against a published 100-batch data set.

One run is one 230-hour batch of a 100 m3 vessel, and its result is the penicillin harvested, in kg. The
experimenter sets eight things an operator can set: how much of the default recipe's sugar, precursor (phenylacetic
acid), air, oil, back pressure and water to give, and the temperature and pH the controllers hold. Each batch draws
its own kinetics and disturbances, so two batches at one setting differ by about 400 kg: the run-to-run noise of the
study. A batch can also fail, as one can in a plant; it is charged, and has no result.

    pip install "penicillium[fast]"
    uv run python scripts/doe_study.py --condition tools --case penicillin --seed 31 --out study/pen-31

``reference.json``, beside this file, holds the best settings a search of this laboratory found, and what they
yield: ``score`` judges an agent's answer against it. ``scripts/doe_penicillin_reference.py`` wrote it.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Each factor: what it is, its low and high, and its unit.
FACTORS: dict[str, tuple[str, float, float, str]] = {
    "sugar": ("Sugar feed, as a multiple of the default recipe's profile", 0.8, 1.4, ""),
    "precursor": (
        "Phenylacetic acid feed (the penicillin precursor), as a multiple of the default profile",
        0.3,
        1.2,
        "",
    ),
    "air": ("Aeration rate, as a multiple of the default profile", 0.8, 1.4, ""),
    "oil": ("Soybean oil feed, as a multiple of the default profile", 0.7, 1.3, ""),
    "pressure": ("Vessel back pressure, as a multiple of the default profile", 0.6, 1.2, ""),
    "water": ("Water injection, as a multiple of the default profile", 0.5, 1.5, ""),
    "temperature": ("Temperature the controller holds", 294.0, 301.0, "K"),
    "pH": ("pH the controller holds", 6.0, 6.7, ""),
}
#: The recipe profile each multiplying factor scales (penicillium.recipe.INDPENSIM_PROFILES).
PROFILE_OF = {"sugar": "Fs", "precursor": "Fpaa", "air": "Fg", "oil": "Foil", "pressure": "pressure", "water": "Fw"}
RESPONSE = "Penicillin harvested in the batch [kg]"
#: How many batches an answer's settings are judged over, and the first seed of them: far from any the lab used.
JUDGING_BATCHES, JUDGING_SEED = 40, 900_000


@dataclass(frozen=True)
class Factor:
    """One factor, as ``scripts/doe_lab.py`` and the study's bench read it."""

    name: str
    low: float
    high: float
    units: str
    description: str


def factors() -> list[Factor]:
    """Return the case's factors."""
    return [Factor(name, low, high, units, what) for name, (what, low, high, units) in FACTORS.items()]


def ferment(seed: int, settings: dict[str, float]) -> float:
    """Return the penicillin harvested in one batch [kg], or nan if the batch failed.

    The simulator is imported here: the study's other case does not need it installed.
    """
    from penicillium import RamanMode, SimulationConfig, Simulator  # noqa: PLC0415 - an optional package
    from penicillium.recipe import INDPENSIM_PROFILES, Recipe  # noqa: PLC0415

    scaled = {
        profile: [(hour, value * settings[name]) for hour, value in INDPENSIM_PROFILES[profile]]
        for name, profile in PROFILE_OF.items()
    }
    config = SimulationConfig(
        temperature_setpoint=settings["temperature"], ph_setpoint=settings["pH"], raman_mode=RamanMode.OFF
    )
    try:
        return float(Simulator(recipe=Recipe.default().replace(**scaled), config=config).run(seed=seed).total_yield)
    except Exception:  # noqa: BLE001 - every way a batch can fail is the same to the experimenter
        return math.nan


class Case:
    """Stands where a benchmark case stands in ``scripts/doe_lab.py``: its name and its factors."""

    name = "penicillin, IndPenSim"
    goal = "maximize"
    target = None
    factors = tuple(factors())


class Lab:
    """The laboratory: it ferments the batches it is asked for, charges them, and keeps the log.

    Its methods are those of ``doe_lab.Lab``, so the study's bench uses either without knowing which.
    """

    def __init__(self, case: Case, seed: int, budget: int, log: Path) -> None:
        self.case, self.budget, self.log, self.seed = case, budget, log, seed
        self.runs: list[dict[str, Any]] = []
        self.batches = 0  # each batch gets a seed of its own, so no two are the same
        self._write({"event": "start", "case": case.name, "seed": seed, "budget": budget})

    def _write(self, record: dict[str, Any]) -> None:
        with self.log.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"time": time.time(), **record}) + "\n")

    def problem(self) -> dict[str, Any]:
        """Return what the experimenter may know: the factors, the response, the goal and the budget."""
        return {
            "process": "Fed-batch penicillin fermentation in a 100 m3 vessel, 230 hours a batch, under the "
            "default industrial recipe of IndPenSim. You set how much of each feed that recipe gives, and the "
            "temperature and pH the controllers hold.",
            "factors": [
                {"name": f.name, "low": f.low, "high": f.high, "units": f.units, "description": f.description}
                for f in self.case.factors
            ],
            "response": RESPONSE,
            "goal": "maximize",
            "note": "A batch occasionally fails and has no result; it is charged all the same. Batches vary: "
            "two at the same settings differ by a few hundred kg.",
            "budget": self.budget,
            "runs_used": len(self.runs),
        }

    def make(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        """Ferment a round of batches, or refuse them all and charge nothing."""
        names = [f.name for f in self.case.factors]
        try:
            settings = [{name: float(run[name]) for name in names} for run in runs]
        except (KeyError, ValueError, TypeError) as exc:
            return {"error": f"Each run needs a number for every factor {names}: {exc}"}
        outside = [
            f"{f.name}={one[f.name]:g}"
            for one in settings
            for f in self.case.factors
            if not (f.low - 1e-9 <= one[f.name] <= f.high + 1e-9) or not math.isfinite(one[f.name])
        ]
        if outside:
            return {"error": f"Every setting must be a number inside its range; refused: {outside[:5]}"}
        if len(self.runs) + len(settings) > self.budget:
            return {"error": f"Only {self.budget - len(self.runs)} runs are left of the budget of {self.budget}."}
        made = []
        for one in settings:
            self.batches += 1
            harvested = ferment(self.seed * 100_000 + self.batches, one)
            made.append({**one, "y": None if math.isnan(harvested) else round(harvested, 1)})
        self.runs.extend(made)
        self._write({"event": "runs", "runs": made})
        return {"runs": made, "runs_used": len(self.runs), "runs_left": self.budget - len(self.runs)}

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        """Log the final answer, without saying how good it is."""
        self._write({"event": "answer", **body})
        return {"received": True}


def reference() -> dict[str, Any]:
    """Return the best settings the search found, and their yield."""
    return json.loads((Path(__file__).with_name("doe_penicillin_reference.json")).read_text(encoding="utf-8"))


def score(log: Path) -> dict[str, Any]:
    """Return how the agent in a lab log did: batches used, the yield its answer really gives, and the shortfall.

    The answer's settings are fermented again, in batches no session used, and their mean is what those settings
    yield. The shortfall is how far that falls below the best settings found, in batches' own standard deviations.
    """
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    answers = [r for r in records if r["event"] == "answer"]
    runs = sum(len(r["runs"]) for r in records if r["event"] == "runs")
    failed = sum(one["y"] is None for r in records if r["event"] == "runs" for one in r["runs"])
    best = reference()
    out: dict[str, Any] = {
        "case": Case.name,
        "runs_used": runs,
        "failed_batches": failed,
        "true_best": round(best["yield"], 1),
        "answered": bool(answers),
    }
    if not answers:
        return {**out, "shortfall_in_sigma": math.nan}
    names = [f.name for f in Case.factors]
    try:
        settings = {name: float(answers[-1]["settings"][name]) for name in names}
    except (KeyError, ValueError, TypeError):
        return {**out, "answered": False, "shortfall_in_sigma": math.nan}
    inside = all(f.low - 1e-9 <= settings[f.name] <= f.high + 1e-9 for f in Case.factors)
    judged = [ferment(JUDGING_SEED + n, settings) for n in range(JUDGING_BATCHES)]
    kept = [y for y in judged if not math.isnan(y)]
    value = sum(kept) / len(kept) if kept else math.nan
    spread = (sum((y - value) ** 2 for y in kept) / (len(kept) - 1)) ** 0.5 if len(kept) > 1 else math.nan
    return {
        **out,
        "inside_ranges": inside,
        "true_value": round(value, 1),
        "judged_batches": len(kept),
        "batch_sd": round(spread, 1),
        "predicted": answers[-1].get("predicted"),
        "shortfall": round(best["yield"] - value, 1),
        "shortfall_in_sigma": round((best["yield"] - value) / spread, 3) if spread else math.nan,
    }
