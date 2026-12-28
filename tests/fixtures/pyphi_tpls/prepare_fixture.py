"""Fit the T-shaped PLS of the open-source package pyphi on its own example data, and store what it gives.

The data are the copy of pyphi's example in ``src/process_improve/datasets/multivariate/tpls-pyphi``. pyphi is
not a dependency of this repository; run this in an environment of its own, from the repository root::

    uv venv /tmp/pyphi-env
    uv pip install -p /tmp/pyphi-env/bin/python pyphi-mvda==6.0.9
    /tmp/pyphi-env/bin/python tests/fixtures/pyphi_tpls/prepare_fixture.py

It writes ``reference.json`` next to itself. See ``README.md`` for the two fits it holds.
"""

from __future__ import annotations

import importlib.metadata
import json
import pathlib
import re

import numpy as np
import pandas as pd
import pyphi.calc as phi

HERE = pathlib.Path(__file__).parent
DATA = HERE.parents[2] / "src" / "process_improve" / "datasets" / "multivariate" / "tpls-pyphi"
GROUPS = [f"Group {number}" for number in range(1, 6)]
N_COMPONENTS = 3


def load(name: str) -> pd.DataFrame:
    """Return one file as pyphi takes it: the names of the rows as the first column."""
    frame = pd.read_csv(DATA / name, index_col=0).astype(float)
    return pd.concat([pd.Series(frame.index, index=frame.index, name="id"), frame], axis=1)


def explained(sums_of_squares: list[float], r2: list[np.ndarray]) -> np.ndarray:
    """Return each component's R2 of a whole block, from its groups' sums of squares and R2."""
    weights = np.array(sums_of_squares) / np.sum(sums_of_squares)
    return weights @ np.array(r2)


def vip(loadings: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Return ``sqrt(K sum_a r2_a w_ka^2 / sum_a r2_a)``, on the loadings as pyphi gives them.

    pyphi has no such function for a TPLS model. Its loadings S of the properties have length 1 in each
    component, as a VIP takes them; its loadings P of the formulas do not.
    """
    return np.sqrt(len(loadings) * (loadings**2 @ r2) / r2.sum())


def fit(count_the_lots: bool) -> dict:
    """Fit pyphi's TPLS as shipped, or with each property block also divided by the square root of its lots."""
    properties = {group: load(f"properties_{group.replace(' ', '')}.csv") for group in GROUPS}
    formulas = {group: load(f"formulas_{group.replace(' ', '')}.csv") for group in GROUPS}
    shapes = {(len(frame), frame.shape[1] - 1) for frame in properties.values()}
    as_shipped = phi.meancenterscale

    def also_by_lots(block: np.ndarray, **options: object) -> tuple:
        scaled, center, spread = as_shipped(block, **options)
        return (scaled / np.sqrt(len(block)) if block.shape in shapes else scaled), center, spread

    phi.meancenterscale = also_by_lots if count_the_lots else as_shipped
    try:
        model = phi.tpls(
            properties, formulas, load("process_conditions.csv"), load("quality_indicators.csv"), N_COMPONENTS
        )
    finally:
        phi.meancenterscale = as_shipped

    # The sum of squares of an autoscaled column is one less than the cells observed in it.
    cells = [float((frame.iloc[:, 1:].notna().sum() - 1).sum()) for frame in properties.values()]
    ssq_d = [
        total / (frame.shape[1] - 1) / (len(frame) if count_the_lots else 1)
        for total, frame in zip(cells, properties.values(), strict=True)
    ]
    ssq_f = [float((len(frame) - 1) * (frame.shape[1] - 1)) for frame in formulas.values()]
    r2_d, r2_f = explained(ssq_d, model["r2xi"]), explained(ssq_f, model["r2ri"])
    vip_d = vip(np.vstack(model["S"]), r2_d)
    vip_f = vip(np.vstack(model["P"]), r2_f)
    ends = np.cumsum([frame.shape[1] - 1 for frame in formulas.values()])
    stored = {
        "scores": model["T"],
        "y_loadings": model["Q"],
        "super_weights": model["Wt"],
        "property_loadings": np.vstack(model["S"]),
        "r2_y": model["r2y"],
        "r2_z": model["r2z"],
        "r2_d_per_group": np.array(model["r2xi"]),
        "r2_f_per_group": np.array(model["r2ri"]),
        "vip_d": vip_d,
        "vip_f_group_2": vip_f[ends[0] : ends[1]],
    }
    return {name: [[float(f"{v:.9g}") for v in row] for row in np.atleast_2d(value)] for name, value in stored.items()}


if __name__ == "__main__":
    reference = {
        "source": f"pyphi-mvda {importlib.metadata.version('pyphi-mvda')} from PyPI, pyphi.calc.tpls",
        "numpy": np.__version__,
        "as_shipped": fit(count_the_lots=False),
        "property_blocks_also_by_lots": fit(count_the_lots=True),
    }
    text = re.sub(
        r"\[\s+([-\d.e+,\s]+?)\s+\]", lambda row: "[" + " ".join(row[1].split()) + "]", json.dumps(reference, indent=1)
    )
    (HERE / "reference.json").write_text(text + "\n", encoding="utf-8")
