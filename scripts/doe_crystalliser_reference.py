"""Find the best settings of the crystalliser case, to judge the agents against: a space-filling search, then
local searches from its best points.

No design-of-experiments tool takes part, so the reference favours no condition of the study. A batch here takes
about 30 ms, so this search affords some 100,000 of them against a session's budget of 150: the shortfall it
measures is against settings an agent could not have found, not against a budget it was never given. That was the
standing caveat on the penicillin case, whose simulator is a thousand times slower.

It writes ``doe_crystalliser_reference.json`` beside itself, which ``scripts/doe_crystalliser.py`` judges an
answer against::

    pip install pcgym scipy
    uv run python scripts/doe_crystalliser_reference.py
"""

import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

_spec = importlib.util.spec_from_file_location("doe_crystalliser", Path(__file__).with_name("doe_crystalliser.py"))
_case = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _case  # a dataclass looks its own module up here as the class is built
_spec.loader.exec_module(_case)
RANGES = {name: (low, high) for name, (_, low, high, _u) in _case.FACTORS.items()}
#: The batches an answer is judged over (``scripts/doe_crystalliser.py``): the winner is judged over the same ones,
#: so the shortfall of a session's answer is a paired comparison and the reference's own shortfall is zero.
JUDGING_SEEDS = range(_case.JUDGING_SEED, _case.JUDGING_SEED + _case.JUDGING_BATCHES)
#: Batches every candidate of a stage is measured over: the same seeds throughout, so the comparison is paired.
SPREAD_SEEDS = tuple(range(101, 109))
REFINE_SEEDS = tuple(range(111, 123))
SPREAD_POINTS, REFINE_STARTS, REFINE_CALLS = 4096, 16, 500

NAMES = list(RANGES)
LO = np.array([RANGES[n][0] for n in NAMES])
HI = np.array([RANGES[n][1] for n in NAMES])


def mean_rate(point, seeds):
    """Return the mean rate [kg/h] these settings give over these batches, or a very bad value if all failed."""
    out = [_case.crystallise(s, dict(zip(NAMES, np.clip(point, LO, HI), strict=True))) for s in seeds]
    return float(np.nanmean(out)) if not np.all(np.isnan(out)) else -1e6


def refine(start):
    """Walk downhill from one point, then measure where it stopped over the judging batches."""
    out = minimize(
        lambda p: -mean_rate(p, REFINE_SEEDS),
        start,
        method="Nelder-Mead",
        options={"maxfev": REFINE_CALLS, "xatol": 1e-3, "fatol": 0.02},
    )
    found = np.clip(out.x, LO, HI)
    return mean_rate(found, JUDGING_SEEDS), found.tolist()


if __name__ == "__main__":
    t0 = time.time()
    spread = LO + qmc.Sobol(len(NAMES), seed=7).random(SPREAD_POINTS) * (HI - LO)
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(mean_rate, spread, [SPREAD_SEEDS] * len(spread), chunksize=16))
    order = np.argsort(got)[::-1]
    print(f"{SPREAD_POINTS} points searched in {time.time() - t0:.0f} s, best {got[order[0]]:.1f} kg/h", flush=True)
    with ProcessPoolExecutor(4) as pool:
        best = sorted(pool.map(refine, [spread[i] for i in order[:REFINE_STARTS]]), reverse=True)
    print(f"refined in {time.time() - t0:.0f} s: " + ", ".join(f"{y:.1f}" for y, _ in best[:5]), flush=True)
    batches = SPREAD_POINTS * len(SPREAD_SEEDS) + REFINE_STARTS * (
        REFINE_CALLS * len(REFINE_SEEDS) + len(JUDGING_SEEDS)
    )
    top = {
        "rate": round(best[0][0], 2),
        "settings": {n: round(v, 4) for n, v in zip(NAMES, best[0][1], strict=True)},
        "how": f"{SPREAD_POINTS}-point Sobol search, {len(SPREAD_SEEDS)} batches each, then Nelder-Mead from its "
        f"{REFINE_STARTS} best points, {len(REFINE_SEEDS)} batches each; the winner judged over the "
        f"{_case.JUDGING_BATCHES} batches a session's answer is judged over. this script",
        "batches_at_most": batches,
        "searched_seconds": round(time.time() - t0),
    }
    Path(__file__).with_name("doe_crystalliser_reference.json").write_text(
        json.dumps(top, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(top, indent=1), flush=True)
