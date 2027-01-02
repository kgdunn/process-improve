"""The crystalliser case of the DOE agent study: a batch cooling crystalliser nobody here wrote.

The benchmark cases of ``scripts/doe_lab.py`` are polynomials written in this repository, and the penicillin
fermenter of ``scripts/doe_penicillin.py`` is a simulator written elsewhere but too costly to search exhaustively:
its reference settings came from about 2000 batches, far past any session's budget. This laboratory answers both
objections. The process is the potassium sulphate crystalliser of `PC-Gym
<https://github.com/MaximilianB2/pc-gym>`__, a population-balance model published by Bhonsale et al. (*Ind. Eng.
Chem. Res.* 2023, https://doi.org/10.1021/acs.iecr.3c00739) and written by people with no part in this study; and
one batch takes about 30 ms, so the best settings can be found to a precision no agent can reach.

One run is one batch in a 5 m3 vessel. The experimenter charges a saturated solution, adds seed crystals, and
cools it on a profile of their choosing. The response is what a plant is paid for: **kilograms of dried crystal
per hour of vessel time**, which is the crystal the batch makes divided by the hours the vessel is tied up making
it, filtering it and being turned around. That is a real tradeoff rather than a single quantity to push: cool fast
and the solution nucleates a cloud of fines that takes hours to filter; cool slowly and the batch itself is the
delay. Each batch draws its own nucleation and growth kinetics, as real feedstock lots differ in the impurities
that govern them, so two batches at one setting differ by about 6%.

The process model and its parameters are PC-Gym's; the vessel, the filter and the turnaround that turn its crystal
into an hourly rate are this file's, and every constant they use is named below.

    pip install pcgym scipy
    uv run python scripts/doe_study.py --condition tools --case crystalliser --seed 31 --out study/cry-31

``doe_crystalliser_reference.json``, beside this file, holds the best settings a search of this laboratory found,
and the rate they give: ``score`` judges an agent's answer against it.
``scripts/doe_crystalliser_reference.py`` wrote it.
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
    "seed_mass": ("Seed crystals charged with the batch", 0.5, 100.0, "g/L"),
    "seed_size": ("Mean size of those seed crystals", 20.0, 300.0, "um"),
    "start_temperature": ("Temperature the charge is seeded at", 35.0, 70.0, "C"),
    "end_temperature": ("Temperature the batch is cooled to", 5.0, 30.0, "C"),
    "batch_minutes": ("Minutes the recipe asks the whole batch to take, the hold below included", 20.0, 300.0, "min"),
    "hold_fraction": (
        "Fraction of those minutes the batch sits at its start temperature before any cooling begins",
        0.0,
        0.7,
        "",
    ),
    "cooling_shape": (
        (
            "Shape of the cooling that follows the hold: 1 cools at a steady rate, above 1 starts slow and ends "
            "fast, below 1 the other way about"
        ),
        0.4,
        2.5,
        "",
    ),
    "supersaturation": ("How far above saturation the charge sits when it is seeded", 0.0, 6.0, "g/L"),
}
RESPONSE = "Dried crystal made per hour of vessel time [kg/h]"

#: The plant around the published process model.
VESSEL_LITRES = 5000.0
#: Minutes to discharge, clean, recharge and heat the vessel, whatever the batch did.
TURNAROUND_MINUTES = 45.0
#: Cake filtration: this many kg of crystal of this mean size takes this many minutes to filter. Resistance rises
#: as the square of the reciprocal of crystal size (Kozeny-Carman), which is why fines are expensive.
FILTER_KG, FILTER_SIZE_UM, FILTER_MINUTES = 200.0, 15.0, 90.0
#: The most the jacket of a 5 m3 vessel can cool the batch [C/min]. A recipe may ask for more; it will not get it,
#: and the batch then takes longer than the recipe says and is charged for the time it really took.
MAX_COOLING = 0.8
#: How much the nucleation and growth constants differ between feedstock lots: the run-to-run noise of the study.
KINETICS_SPREAD = 0.22
#: Crystal density [g/cm3] and volume shape factor, PC-Gym's own, used to turn a seed mass into a crystal count.
CRYSTAL_DENSITY, SHAPE_FACTOR = 2.658, 7.510905767
#: Steps the cooling profile is integrated over: a batch is a recipe of setpoints, not a continuous curve.
PROFILE_STEPS = 400
#: How many batches an answer's settings are judged over, and the first seed of them: far from any the lab used.
JUDGING_BATCHES, JUDGING_SEED = 200, 900_000

_MODEL: Any = None


def _solubility(celsius: float) -> float:
    """Return the saturation concentration of potassium sulphate [g/L], as the published model has it."""
    kelvin = celsius + 273.15
    return -686.2686 + 3.579165 * kelvin - 0.00292874 * kelvin**2


def _model(nucleation: float, growth: float) -> Any:  # noqa: ANN401 - PC-Gym's own dataclass
    """Return PC-Gym's crystalliser with this batch's kinetics, importing it on first use."""
    global _MODEL  # noqa: PLW0603 - the import is slow, and the class never changes
    if _MODEL is None:
        from pcgym.model_classes import crystallization  # noqa: PLC0415 - an optional package

        _MODEL = crystallization
    model = _MODEL(int_method="numpy")
    model.ka, model.kg = model.ka * nucleation, model.kg * growth
    return model


def _profile(hot: float, cold: float, minutes: float, hold: float, shape: float) -> tuple[Any, Any]:
    """Return the minutes and the temperatures the vessel really holds, given the recipe asked for.

    The recipe sits at ``hot`` for the first ``hold`` of its ``minutes``, then follows a curve down to ``cold``
    over what is left, steady at ``shape`` 1 and starting slow above it. The jacket can only carry so much heat
    away, so the vessel follows that curve until the curve falls faster than ``MAX_COOLING``; from there it cools
    as fast as it can, and the batch takes longer than the recipe asked. That is why a recipe cannot win by
    asking for a crash cool: it is charged for the time the vessel really takes.
    """
    import numpy as np  # noqa: PLC0415 - kept beside the solver it is used with

    # The vessel is no colder than the recipe asks and no colder than its jacket can make it, so it holds
    # whichever of the two is the warmer, and never goes below the temperature the batch ends at.
    step = minutes / PROFILE_STEPS
    clock = np.arange(PROFILE_STEPS + 1) * step
    cooling = np.clip((clock - hold * minutes) / max(minutes * (1 - hold), 1e-9), 0.0, 1.0)
    asked = hot - (hot - cold) * cooling**shape
    real = np.maximum(asked, hot - MAX_COOLING * clock)
    if real[-1] <= cold + 1e-9:  # the jacket kept up: the batch ends when the recipe says
        return clock, np.maximum(real, cold)
    over = math.ceil((real[-1] - cold) / (MAX_COOLING * step))  # it did not: cool on at the most it can manage
    tail = real[-1] - MAX_COOLING * step * np.arange(1, over + 1)
    return np.arange(PROFILE_STEPS + 1 + over) * step, np.maximum(np.concatenate([real, tail]), cold)


def crystallise(seed: int, settings: dict[str, float]) -> float:
    """Return the dried crystal one batch makes per hour of vessel time [kg/h], or nan if the batch failed.

    The solver and the simulator are imported here: the study's other cases do not need them installed.
    """
    hot, cold = settings["start_temperature"], settings["end_temperature"]
    minutes, shape, hold = settings["batch_minutes"], settings["cooling_shape"], settings["hold_fraction"]
    if cold >= hot:  # a batch that does not cool makes nothing, and needs no solver to say so
        return math.nan

    import numpy as np  # noqa: PLC0415 - kept beside the solver it is used with
    from scipy.integrate import solve_ivp  # noqa: PLC0415 - an optional package

    draw = np.random.default_rng(seed).lognormal(0.0, KINETICS_SPREAD, 2)
    model = _model(float(draw[0]), float(draw[1]))
    size_cm = settings["seed_size"] * 1e-4
    count = settings["seed_mass"] * 1e-3 / (SHAPE_FACTOR * CRYSTAL_DENSITY * size_cm**3)  # seed crystals per cm3
    charge = (_solubility(hot) + settings["supersaturation"]) / 1e3  # g/cm3
    start = [count * settings["seed_size"] ** power for power in range(4)] + [charge]
    clock, curve = _profile(hot, cold, minutes, hold, shape)
    took = float(clock[-1])

    def rate(elapsed: float, state: list[float]) -> list[float]:
        temperature = float(np.interp(elapsed, clock, curve))
        # The published model takes the square root of the square of the supersaturation, so an undersaturated
        # solution would appear to grow crystals. Below saturation nothing happens, which is what it does.
        if state[4] * 1e3 <= _solubility(temperature):
            return [0.0] * 5
        return list(model([*state, 0.0, 0.0], [temperature]))[:5]

    try:
        solved = solve_ivp(rate, (0.0, took), start, max_step=took / PROFILE_STEPS, rtol=1e-7, atol=1e-13)
    except Exception:  # noqa: BLE001 - every way a batch can fail is the same to the experimenter
        return math.nan
    if not solved.success:
        return math.nan
    zeroth, first, _, _, left = (float(value) for value in solved.y[:, -1])
    if zeroth <= 0 or first <= 0 or left >= charge or not math.isfinite(left):
        return math.nan
    mean_size_um = first / zeroth
    made_kg = (charge - left) * VESSEL_LITRES  # g/cm3 of a litre is a kg
    filtering = FILTER_MINUTES * (made_kg / FILTER_KG) * (FILTER_SIZE_UM / mean_size_um) ** 2
    return 60.0 * made_kg / (took + filtering + TURNAROUND_MINUTES)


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


class Case:
    """Stands where a benchmark case stands in ``scripts/doe_lab.py``: its name and its factors."""

    name = "crystalliser, PC-Gym"
    goal = "maximize"
    target = None
    factors = tuple(factors())


class Lab:
    """The laboratory: it runs the batches it is asked for, charges them, and keeps the log.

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
            "process": "Batch cooling crystallisation of potassium sulphate in a 5 m3 vessel. You charge a "
            "solution at the temperature you choose, seed it with crystals of the mass and size you choose, and "
            "hold it there as long as you choose, then cool it to the temperature you choose on the curve you "
            "choose. The batch is then filtered and the vessel turned around, both of which take time the rate "
            "below is charged for.",
            "factors": [
                {"name": f.name, "low": f.low, "high": f.high, "units": f.units, "description": f.description}
                for f in self.case.factors
            ],
            "response": RESPONSE,
            "goal": "maximize",
            "note": "Fine crystals filter slowly, so the batch that makes the most crystal is not the batch that "
            f"makes the most per hour. The jacket cools no faster than {MAX_COOLING} C a minute, so a recipe that asks "
            "for more simply takes longer than it asks for, and is charged for the time it really took. A batch "
            "occasionally fails and has no result; it is charged all the same. Batches vary: two at the same "
            "settings differ by a few percent.",
            "budget": self.budget,
            "runs_used": len(self.runs),
        }

    def make(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        """Run a round of batches, or refuse them all and charge nothing."""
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
            rate = crystallise(self.seed * 100_000 + self.batches, one)
            made.append({**one, "y": None if math.isnan(rate) else round(rate, 2)})
        self.runs.extend(made)
        self._write({"event": "runs", "runs": made})
        return {"runs": made, "runs_used": len(self.runs), "runs_left": self.budget - len(self.runs)}

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        """Log the final answer, without saying how good it is."""
        self._write({"event": "answer", **body})
        return {"received": True}


def reference() -> dict[str, Any]:
    """Return the best settings the search found, and their rate."""
    return json.loads((Path(__file__).with_name("doe_crystalliser_reference.json")).read_text(encoding="utf-8"))


def score(log: Path) -> dict[str, Any]:
    """Return how the agent in a lab log did: batches used, the rate its answer really gives, and the shortfall.

    The answer's settings are run again, in batches no session used, and their mean is what those settings give.
    The shortfall is how far that falls below the best settings found, in batches' own standard deviations.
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
        "true_best": round(best["rate"], 2),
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
    judged = [crystallise(JUDGING_SEED + n, settings) for n in range(JUDGING_BATCHES)]
    kept = [y for y in judged if not math.isnan(y)]
    value = sum(kept) / len(kept) if kept else math.nan
    spread = (sum((y - value) ** 2 for y in kept) / (len(kept) - 1)) ** 0.5 if len(kept) > 1 else math.nan
    return {
        **out,
        "inside_ranges": inside,
        "true_value": round(value, 2),
        "judged_batches": len(kept),
        "batch_sd": round(spread, 2),
        "predicted": answers[-1].get("predicted"),
        "shortfall": round(best["rate"] - value, 2),
        "shortfall_in_sigma": round((best["rate"] - value) / spread, 3) if spread else math.nan,
    }
