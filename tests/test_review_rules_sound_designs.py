"""The review rules on sound experiments: no finding that the design or its analysis did not earn.

Each table here comes from a design a textbook recommends, with results drawn from a model its runs can fit. What
the rules say is held against something the package did not compute: a closed form, scipy, or a fit by statsmodels.
"""

from __future__ import annotations

from itertools import combinations, product
from typing import Any

import numpy as np
import pytest

from process_improve.review import rules, schema

LETTERS = "ABCDEFGHJK"


def factorial(factors: int, *generators: tuple[int, ...]) -> list[list[float]]:
    """Return a two-level full factorial in standard order, with a further factor for each product of its columns."""
    corners = product((-1.0, 1.0), repeat=factors)
    return [[*corner, *(float(np.prod([corner[at] for at in word])) for word in generators)] for corner in corners]


def centred(runs: list[list[float]], centres: int) -> list[list[float]]:
    return runs + [[0.0] * len(runs[0])] * centres


def table_of(runs: list[list[Any]], results: Any = None, names: str = LETTERS) -> dict[str, Any]:  # noqa: ANN401
    """Return a design, with a result for each run when there are any, as the page's form leaves a table."""
    factors = [{"name": name, "role": "factor"} for name, _ in zip(names, runs[0], strict=False)]
    if results is None:
        return {"columns": factors, "rows": [list(run) for run in runs]}
    rows = [[*run, float(result)] for run, result in zip(runs, results, strict=True)]
    return {"columns": [*factors, {"name": "y", "role": "response"}], "rows": rows, "in_run_order": True}


def reviewed(table: dict[str, Any], report: str = "") -> dict[str, Any]:
    """Return the review the rules write, once the checker has taken it, with its checks by their id."""
    review, records = rules.by_rule(table, report)
    passed, said = schema.checked(review, {each["id"]: each for each in records}, rules.document_of(table, report))
    assert passed, said
    return review | {"by_id": {check["id"]: check for check in review["checks"]}, "trace": records, "said": said}


def titles(review: dict[str, Any]) -> set[str]:
    return {finding["title"] for finding in review["findings"]}


def drawn(runs: list[list[float]], rng: np.random.Generator, curve: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return the runs in a random order, and results from main effects, two-factor interactions and unit noise."""
    settings = np.array(runs)[rng.permutation(len(runs))]
    pairs = [settings[:, a] * settings[:, b] for a, b in combinations(range(settings.shape[1]), 2)]
    terms = np.column_stack([settings, *pairs])
    results = 50 + terms @ rng.normal(0, 2, terms.shape[1]) + curve * settings[:, 0] ** 2
    return settings, results + rng.standard_normal(len(settings))


# --------------------------------------------------------------------------- the model the runs can fit
AXIAL = [[way if at == axis else 0.0 for at in range(3)] for axis in range(3) for way in (-1.5, 1.5)]
BOX_BEHNKEN = [
    [0.0 if at == rest else pair[at - (at > rest)] for at in range(3)]
    for rest in range(3)
    for pair in product((-1.0, 1.0), repeat=2)
]


@pytest.mark.parametrize(
    ("runs", "model"),
    [
        *((centred(factorial(k), centres), "interactions") for k in (2, 3, 4, 5, 6) for centres in (0, 1, 3)),
        (centred(factorial(4, (0, 1, 2, 3)), 3), "interactions"),  # 2^(5-1), resolution V
        (centred(factorial(3, (0, 1, 2)), 3), "main_effects"),  # 2^(4-1), resolution IV: 9 settings, 11 terms
        (factorial(5, (0, 1, 2, 3), (0, 1, 4)), "main_effects"),  # 2^(7-2), resolution IV: 32 settings, 29 terms
        (centred(factorial(5, (0, 1, 2, 3), (0, 1, 4)), 4), "main_effects"),
        (centred(factorial(3) + AXIAL, 3), "quadratic"),
        (centred(BOX_BEHNKEN, 3), "quadratic"),
        ([list(run) for run in product((-1.0, 0.0, 1.0), repeat=3)], "quadratic"),
    ],
)
def test_the_model_is_the_richest_one_whose_terms_the_runs_can_estimate(runs: list[list[float]], model: str) -> None:
    """The centre runs gave a 2^4 a third setting of each factor, and four squares on one degree of freedom."""
    assert rules.model_for(rules.read(table_of(runs))) == model


def test_the_labels_of_a_factor_count_as_the_columns_they_take() -> None:
    every = [[label, heat] for label in "PQR" for heat in (150, 170)]
    assert rules.model_for(rules.read(table_of(every))) == "interactions"
    assert rules.model_for(rules.read(table_of(every[:-1]))) == "main_effects", "R was run at 150 alone"


@pytest.mark.slow
@pytest.mark.parametrize(
    "runs",
    [centred(factorial(4), 3), centred(factorial(5), 3), factorial(5, (0, 1, 2, 3), (0, 1, 4))],
    ids=["2^4 and 3 centre runs", "2^5 and 3 centre runs", "2^(7-2)"],
)
def test_a_textbook_two_level_design_is_not_told_that_its_model_does_not_fit(runs: list[list[float]]) -> None:
    """Each was told so, whatever its results, and lost its answers on balance and power."""
    rng = np.random.default_rng(1974)
    settings = np.array(runs)[rng.permutation(len(runs))]
    review = reviewed(table_of(settings.tolist(), 50 + 4 * settings[:, 0] + rng.standard_normal(len(settings))))
    assert not titles(review) & {"The model does not fit", "The response is curved"}
    assert {check: review["by_id"][check]["status"] for check in ("model", "balance", "power")} == dict.fromkeys(
        ("model", "balance", "power"), "ok"
    )
