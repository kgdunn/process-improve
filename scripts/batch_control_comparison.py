"""Run the policy comparison and the decision-point sweep of the user guide's page on mid-course correction.

The page is ``docs/user_guide/batch_control.rst``; ``tests/test_docs_stored_results.py`` holds its numbers to the
two files this script writes under ``docs/user_guide/data/``:

* ``batch_control_batches.csv``: the titer of each of the 40 test batches under the four policies;
* ``batch_control_sweep.csv``: a row for each decision point, and one for a single global model at sample 8.

Usage
-----
    python scripts/batch_control_comparison.py

It takes about ten minutes in one process.
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import pandas as pd
from sklearn.utils import Bunch

from process_improve.batch.control import evaluate_control_policies
from process_improve.simulation import BioreactorSimulator

DATA = Path(__file__).resolve().parent.parent / "docs" / "user_guide" / "data"
SEED = 0
DECISION_POINT = 8  # the one of the four-policy comparison
SWEEP = (4, 6, 8, 10, 12, 14)


def compare(decision_point: int = DECISION_POINT, **options: object) -> Bunch:
    """Compare the policies as the page does, with one decision point."""
    return evaluate_control_policies(
        BioreactorSimulator(), y_target=8.0, decision_points=(decision_point,), random_state=SEED, **options
    )


def sweep_row(result: Bunch) -> dict[str, float]:
    """Mean gains over the batches that a comparison corrected: as predicted, as executed and for the oracle."""
    corrected = result.batches[result.batches["corrected"]]
    return {
        "corrected": len(corrected),
        "harmed": result.n_harmed,
        "predicted_gain": (corrected["y_hat_predicted"] - corrected["y_hat_no_change"]).mean(),
        "executed_gain": (corrected["midcourse"] - corrected["replay"]).mean(),
        "oracle_gain": (corrected["oracle_from_k"] - corrected["replay"]).mean(),
    }


def store(name: str, table: pd.DataFrame) -> None:
    """Write a table under a header that says what made it."""
    DATA.mkdir(exist_ok=True)
    with (DATA / name).open("w", encoding="utf-8", newline="\n") as file:
        file.write(f"# scripts/batch_control_comparison.py, process-improve {version('process-improve')}\n")
        file.write(f"# seed {SEED}\n")
        table.to_csv(file, float_format="%.6f", lineterminator="\n")


def main() -> None:
    """Run the comparison, the sweep and the global model, and store their results."""
    main_run = compare()
    store("batch_control_batches.csv", main_run.batches)
    rows = {
        ("per class", k): sweep_row(main_run if k == DECISION_POINT else compare(k, include_adapted=False))
        for k in SWEEP
    }
    rows["global", DECISION_POINT] = sweep_row(compare(per_class=False, include_adapted=False))
    store("batch_control_sweep.csv", pd.DataFrame(rows).T.rename_axis(["model", "sample"]))


if __name__ == "__main__":
    main()
