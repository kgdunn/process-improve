"""Check every compare_cv_criteria rule on data whose latent structure is known.

Each scenario is a :class:`~process_improve.simulation.LatentStructure`. For every
simulated data set the script records what each selection rule recommends, and checks it
against two kinds of truth:

* structural: the number of latent variables that drive Y (``n_relevant``);
* oracle: 4000 fresh rows from the same process, which give the component count that
  predicts new rows best and the SPE alarm rate of each limit on new rows.

A second study places a weak but real second component in the band ``0 < s_a < 1/2``
and counts how often the held-out score correlation beats its permutation null there.
A third counts how often the normal approximation of that correlation's null fires on a
Y that is noise. These are the numbers quoted in the user guide (``cross_validation.rst``);
``tests/test_docs_stored_results.py`` holds the page to the stored file.

Usage
-----
    python scripts/cv_criteria_recovery.py

writes ``docs/user_guide/data/cv_criteria_recovery.csv``, a column for each study: 30 data sets per scenario, 40 per
setting of the band study and 1000 of the noise study, with the seeds 0, 1, 2, ... in each.
It takes about six minutes in one process.
"""

from __future__ import annotations

import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from process_improve.multivariate import PLS, compare_cv_criteria
from process_improve.simulation import LatentStructure

RESULTS = Path(__file__).resolve().parent.parent / "docs" / "user_guide" / "data" / "cv_criteria_recovery.csv"
A_MAX = 5
N_FRESH = 4000
RULES = ["q2_max", "q2_1se", "van_der_voet", "score_correlation", "covariance_permutation", "subspace_stability"]
TWO_LATENT = LatentStructure(x_sd=[3.0, 1.0], y_coefficients=[1.0, 1.0])

#: name -> (process, training rows, fraction of cells missing)
SCENARIOS: dict[str, tuple[LatentStructure, int, float]] = {
    "S1: 2 LVs drive y": (TWO_LATENT, 60, 0.0),
    "S2: y is noise": (LatentStructure(x_sd=[3.0, 1.0], y_coefficients=[0.0, 0.0]), 60, 0.0),
    "S3: 1 LV drives y, stronger LV Y-orthogonal": (
        LatentStructure(x_sd=[2.0, 3.0, 1.5], y_coefficients=[1.0, 0.0, 0.0]),
        60,
        0.0,
    ),
    "S5: 2 equal LVs, M = 2 (swap)": (LatentStructure(x_sd=[1.0, 1.0], y_coefficients=np.eye(2)), 60, 0.0),
    "S6: S1, 15% cells missing": (TWO_LATENT, 60, 0.15),
    "S6: S1, 30% cells missing": (TWO_LATENT, 60, 0.30),
    "S7: S1 with N = 30": (TWO_LATENT, 30, 0.0),
}


def one_data_set(process: LatentStructure, n: int, missing: float, seed: int) -> dict:
    """Recommendations for one simulated data set, with the fresh-row truth beside them."""
    train = process.sample(n, missing_fraction=missing, random_state=seed)
    fresh = process.sample(N_FRESH, random_state=100_000 + seed)
    result = compare_cv_criteria(
        train.X, train.Y, max_components=A_MAX, random_state=seed, n_permutations=499, n_cv_permutations=199
    )
    models = [PLS(n_components=a).fit(train.X, train.Y) for a in range(1, A_MAX + 1)]
    mse = np.array([np.mean((m.predict(fresh.X).to_numpy() - fresh.Y.to_numpy()) ** 2) for m in models])
    a_ref = max(process.n_relevant, 1)
    spe_fresh = models[a_ref - 1].diagnose(fresh.X).spe.to_numpy()
    limits = result.spe_limits.loc[a_ref]
    w1 = models[0].x_weights_.to_numpy()[:, 0]
    return {
        **result.recommendations["n_components"].to_dict(),
        "oracle": int(np.argmin(mse)) + 1,
        "two_beats_one": bool(mse[1] < mse[0]),
        "w1_tilt_deg": float(np.degrees(np.arccos(min(1.0, abs(w1 @ process.loadings.iloc[:, 0].to_numpy()))))),
        "alarm_full": float(np.mean(spe_fresh > limits["full_data"])),
        "alarm_refitted": float(np.mean(spe_fresh > limits["pseudo_validation"])),
    }


def recovery(name: str, n_datasets: int) -> dict[str, float]:
    """Summary of one scenario: how often each rule recovers the structural truth, and the fresh-row results."""
    process, n, missing = SCENARIOS[name]
    runs = pd.DataFrame([one_data_set(process, n, missing, seed) for seed in range(n_datasets)])
    oracle = runs["oracle"].mode().iloc[0]
    return {
        "data sets": n_datasets,
        "latent variables that drive Y": process.n_relevant,
        "oracle components (mode)": oracle,
        "fraction with that oracle": np.mean(runs["oracle"] == oracle),
        **{f"fraction recovered by {rule}": np.mean(runs[rule] == process.n_relevant) for rule in RULES},
        **{f"fraction with 2 components from {rule}": np.mean(runs[rule] == 2) for rule in RULES},
        "alarm rate of the model limit": runs["alarm_full"].mean(),
        "alarm rate of the refitted limit": runs["alarm_refitted"].mean(),
        "data sets where 2 components beat 1": runs["two_beats_one"].sum(),
        "median tilt of the first weight vector (deg)": runs["w1_tilt_deg"].median(),
    }


def slope_band_study(n_datasets: int) -> dict[str, float]:
    """How often a component with 0 < s_2 < 1/2 has a held-out correlation beating its null."""
    rows = []
    for n, k, b2, y_noise in [(50, 16, 0.25, 0.5), (50, 16, 0.4, 1.0), (50, 32, 0.25, 0.5), (200, 64, 0.25, 1.0)]:
        process = LatentStructure(
            x_sd=[2.0, 1.0], y_coefficients=[1.0, b2], n_features=k, noise_sd=0.5, y_noise_sd=y_noise
        )
        for seed in range(n_datasets):
            train = process.sample(n, random_state=seed)
            table = compare_cv_criteria(
                train.X, train.Y, max_components=2, random_state=seed, n_permutations=19, n_cv_permutations=199
            ).table
            rows.append({"s": table.loc[2, "slope_ratio"], "p": table.loc[2, "r_cv_p"]})
    runs = pd.DataFrame(rows)
    band = runs[(runs["s"] > 0) & (runs["s"] < 0.5)]
    above = runs[runs["s"] >= 0.5]
    return {
        "components with 0 < s < 1/2": len(band),
        "of those with 0 < s < 1/2, p < 0.05": (band["p"] < 0.05).sum(),
        "components with s >= 1/2": len(above),
        "of those with s >= 1/2, p < 0.05": (above["p"] < 0.05).sum(),
    }


def normal_approximation_study(n_datasets: int) -> dict[str, float]:
    """How often the normal approximation calls the first held-out correlation significant when Y is noise."""
    process, n, _ = SCENARIOS["S2: y is noise"]
    fired = 0
    for seed in range(n_datasets):
        train = process.sample(n, random_state=seed)
        result = compare_cv_criteria(
            train.X, train.Y, max_components=1, random_state=seed, n_permutations=19, n_cv_permutations=0
        )
        fired += int(result.table.loc[1, "r_cv_p"] < 0.05)
    return {"data sets": n_datasets, "alarm rate at a nominal 5%": fired / n_datasets}


def main() -> None:
    """Run the three studies and store their results."""
    warnings.simplefilter("ignore")  # NIPALS convergence notes on noise components
    studies = {
        "normal approximation with a noise y": normal_approximation_study(1000),
        **{name: recovery(name, 30) for name in SCENARIOS},
        "slope band": slope_band_study(40),
    }
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("w", encoding="utf-8", newline="\n") as file:
        file.write(f"# scripts/cv_criteria_recovery.py, process-improve {version('process-improve')}\n")
        file.write("# seeds 0, 1, 2, ... in each study\n")
        pd.DataFrame(studies).to_csv(file, index_label="quantity", float_format="%.4g", lineterminator="\n")


if __name__ == "__main__":
    main()
