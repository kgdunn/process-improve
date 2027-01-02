"""Find the best settings of the penicillin case, to judge the agents against: a space-filling search, then local
searches from its best points.

No design-of-experiments tool takes part, so the reference favours no condition of the study. It writes
``doe_penicillin_reference.json`` beside itself, which ``scripts/doe_penicillin.py`` judges an answer against::

    pip install "penicillium[fast]"
    uv run python scripts/doe_penicillin_reference.py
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

_spec = importlib.util.spec_from_file_location("doe_penicillin", Path(__file__).with_name("doe_penicillin.py"))
_case = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _case  # a dataclass looks its own module up here as the class is built
_spec.loader.exec_module(_case)
RANGES = {name: (low, high) for name, (_, low, high, _u) in _case.FACTORS.items()}
#: The batches an answer is judged over (``scripts/doe_penicillin.py``): the winner is judged over the same ones, so
#: the shortfall of a session's answer is a paired comparison and the reference's own shortfall is zero.
JUDGING_SEEDS = range(_case.JUDGING_SEED, _case.JUDGING_SEED + _case.JUDGING_BATCHES)


def run(seed: int, **settings: float) -> float:
    """Ferment one batch at these settings."""
    return _case.ferment(seed, settings)


NAMES = list(RANGES)
LO = np.array([RANGES[n][0] for n in NAMES])
HI = np.array([RANGES[n][1] for n in NAMES])


def mean_yield(point, seeds):
    out = [run(s, **dict(zip(NAMES, np.clip(point, LO, HI), strict=True))) for s in seeds]
    return float(np.nanmean(out)) if not np.all(np.isnan(out)) else -1e6


def refine(start):
    out = minimize(
        lambda p: -mean_yield(p, (111, 112, 113, 114)),
        start,
        method="Nelder-Mead",
        options={"maxfev": 110, "xatol": 2e-3, "fatol": 10},
    )
    found = np.clip(out.x, LO, HI)
    return mean_yield(found, JUDGING_SEEDS), found.tolist()


if __name__ == "__main__":
    t0 = time.time()
    spread = LO + qmc.Sobol(len(NAMES), seed=7).random(512) * (HI - LO)
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(mean_yield, spread, [(101, 102, 103)] * len(spread), chunksize=8))
    order = np.argsort(got)[::-1]
    print(f"512 points searched in {time.time() - t0:.0f} s, best {got[order[0]]:.0f} kg", flush=True)
    with ProcessPoolExecutor(4) as pool:
        best = sorted(pool.map(refine, [spread[i] for i in order[:4]]), reverse=True)
    print(f"refined in {time.time() - t0:.0f} s: " + ", ".join(f"{y:.0f}" for y, _ in best), flush=True)
    top = {
        "yield": round(best[0][0], 1),
        "settings": {n: round(v, 4) for n, v in zip(NAMES, best[0][1], strict=True)},
        "how": "512-point Sobol search, 3 batches each, then Nelder-Mead from its 4 best points, 4 batches each; "
        f"the winner judged over the {_case.JUDGING_BATCHES} batches a session's answer is judged over. this script",
        "searched_seconds": round(time.time() - t0),
    }
    Path(__file__).with_name("doe_penicillin_reference.json").write_text(
        json.dumps(top, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(top, indent=1), flush=True)
