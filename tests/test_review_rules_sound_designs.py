"""The review rules on sound experiments: no finding that the design or its analysis did not earn.

Each table here comes from a design a textbook recommends, with results drawn from a model its runs can fit. What
the rules say is held against something the package did not compute: a closed form, scipy, or a fit by statsmodels.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import combinations, product
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from process_improve.experiments import analyze_experiment
from process_improve.review import calls, link, readings, rules, schema
from tests._rates import assert_rate

LETTERS = "ABCDEFGHJKLMNOP"


def factorial(factors: int, *generators: tuple[int, ...]) -> list[list[float]]:
    """Return a two-level full factorial in standard order, with a further factor for each product of its columns."""
    corners = product((-1.0, 1.0), repeat=factors)
    return [[*corner, *(float(np.prod([corner[at] for at in word])) for word in generators)] for corner in corners]


def axial(factors: int) -> list[list[float]]:
    """Return the axial runs of a central composite design, two for each factor."""
    return [[size * (at == factor) for at in range(factors)] for factor in range(factors) for size in (-1.5, 1.5)]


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


def drawn(settings: list[list[float]], rng: np.random.Generator, curve: float = 0.0) -> np.ndarray:
    """Return results from main effects, two-factor interactions and unit noise, and ``curve`` times A squared."""
    at = np.array(settings)
    terms = np.column_stack([at, *(at[:, a] * at[:, b] for a, b in combinations(range(at.shape[1]), 2))])
    return 50 + terms @ rng.normal(0, 2, terms.shape[1]) + curve * at[:, 0] ** 2 + rng.standard_normal(len(at))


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
    settings = rng.permutation(np.array(runs))
    review = reviewed(table_of(settings.tolist(), 50 + 4 * settings[:, 0] + rng.standard_normal(len(settings))))
    assert not titles(review) & {"The model does not fit", "The response is curved"}
    assert {check: review["by_id"][check]["status"] for check in ("model", "balance", "power")} == dict.fromkeys(
        ("model", "balance", "power"), "ok"
    )


# --------------------------------------------------------------------------- centre runs, and the curvature they show
def by_hand(settings: np.ndarray, results: np.ndarray) -> tuple[float, float]:
    """Return the corners' mean less the centre's, and its p-value: by pure error, or by the residual with none.

    The closed form: the difference over s * sqrt(1/nF + 1/nC), with s from the replicated centre runs. With one
    centre run, s is what main effects and two-factor interactions leave of the corners alone, for the centre run
    then has a term of its own.
    """
    centre = ~settings.any(axis=1)
    corners, middle = results[~centre], results[centre]
    if len(middle) > 1:
        squares, freedom = float(np.sum((middle - middle.mean()) ** 2)), len(middle) - 1
    else:
        at = settings[~centre]
        terms = [np.ones(len(at)), *at.T, *(at[:, a] * at[:, b] for a, b in combinations(range(at.shape[1]), 2))]
        matrix = np.column_stack(terms)
        left = corners - matrix @ np.linalg.lstsq(matrix, corners, rcond=None)[0]
        squares, freedom = float(left @ left), len(at) - matrix.shape[1]
    difference = float(corners.mean() - middle.mean())
    error = np.sqrt(squares / freedom * (1 / len(corners) + 1 / len(middle)))
    return difference, float(2 * stats.t.sf(abs(difference) / error, freedom))


def reviews(
    runs: list[list[float]], curve: float, tables: int, seed: int
) -> Iterator[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
    """Yield the settings, the results and the review of each of many tables of one design, in one random order.

    The calls on the design do not depend on the results, so they are made once.
    """
    rng = np.random.default_rng(seed)
    settings = rng.permutation(np.array(runs)).tolist()
    design: dict[str, Any] = {}
    for _ in range(tables):
        results = drawn(settings, rng, curve)
        table = table_of(settings, results)
        runs_read, trace = rules.read(table), dict(design)
        while new := [each for each in rules.plan(runs_read, trace) if each["id"] not in trace]:
            trace |= {each["id"]: calls.run(each["tool"], each["input"], each["id"]) for each in new}
        design = {each: record for each, record in trace.items() if record["tool"] == "evaluate_design"}
        yield np.array(settings), results, rules.write(table, trace)


def status(review: dict[str, Any], check: str) -> tuple[str, str]:
    return next((each["status"], each["reason"]) for each in review["checks"] if each["id"] == check)


def centre_run_accused(settings: np.ndarray, review: dict[str, Any]) -> bool:
    """Whether the check on outliers calls a centre run out of line."""
    found, reason = status(review, "outliers")
    row = re.search(r"Row (\d+) of the table is out of line", reason)
    return found == "problem" and row is not None and not settings[int(row[1]) - 1].any()


HALF = factorial(4, (0, 1, 2, 3))  # 2^(5-1), resolution V: main effects and interactions use every corner


@pytest.mark.slow
@pytest.mark.parametrize("runs", [centred(factorial(4), 1), centred(HALF, 3)], ids=["2^4 and 1", "2^(5-1) and 3"])
def test_a_factorial_with_centre_runs_and_no_curvature_is_told_of_one_at_the_rate_of_its_test(
    runs: list[list[float]],
) -> None:
    """The rule tests curvature at the 5% level, and calls a centre run out of line at 5% over all the runs at most.

    All reviews of this 2^4 said that the model does not fit, and 57% of those of the 2^(5-1) called a centre run out
    of line, many for the Cook's distance of a corner.
    """
    seen = reviews(runs, 0.0, 200, seed=5)
    accused = []

    def curved(_: np.random.Generator) -> bool:
        settings, results, review = next(seen)
        accused.append(centre_run_accused(settings, review))
        found, _reason = status(review, "curvature")
        assert (found == "problem") == (by_hand(settings, results)[1] < 0.05), "the closed form says the same"
        assert found in ("ok", "problem")
        return "The response is curved" in titles(review)

    assert_rate(curved, 0.05, draws=200)
    assert len(accused) == 200
    assert sum(accused) <= 17, "5% of 200, and three standard errors"


@pytest.mark.slow
def test_a_curve_that_one_centre_run_shows_is_found_as_often_as_its_t_test_can_and_is_no_fault_of_the_run() -> None:
    """A square of 3 standard deviations beside 16 corners, on 5 degrees of freedom: the noncentral t says how often.

    In a 2^3, the run that showed the curve was called out of line in 56% of the reviews.
    """
    shift, limit = 3 / np.sqrt(1 / 16 + 1), stats.t.isf(0.025, 5)
    power = float(stats.nct.sf(limit, 5, shift) + stats.nct.cdf(-limit, 5, shift))
    seen = reviews(centred(factorial(4), 1), 3.0, 200, seed=6)

    def found(_: np.random.Generator) -> bool:
        settings, results, review = next(seen)
        assert not centre_run_accused(settings, review)
        difference, p_value = by_hand(settings, results)
        assert (status(review, "curvature")[0] == "problem") == (p_value < 0.05)
        cited = next(check["evidence"] for check in review["checks"] if check["id"] == "curvature")
        assert schema.same(difference, cited[0]["value"]), "the mean of the corners less the centre run"
        assert schema.same(p_value, cited[1]["value"])
        return "The response is curved" in titles(review)

    assert_rate(found, power, draws=200)


@pytest.mark.slow
def test_one_centre_run_far_above_the_corners_is_curvature_and_not_a_run_to_leave_out() -> None:
    rng = np.random.default_rng(3)
    settings = rng.permutation(np.array(centred(factorial(4), 1))).tolist()
    review = reviewed(table_of(settings, [10 + 6 * (not any(run)) + 0.2 * rng.standard_normal() for run in settings]))
    assert titles(review) == {"The response is curved"}
    curvature, model = review["by_id"]["curvature"], review["by_id"]["model"]
    assert "the centre run is 5.9 more than the average of the other runs" in curvature["reason"]
    assert curvature["reason"].endswith("One centre run cannot tell a curve from a fault of that run: repeat it.")
    assert model["reason"] == "y: the model has no term for the curvature that the runs show."


@pytest.mark.slow
def test_one_centre_run_beside_a_model_that_uses_every_corner_is_said_to_show_a_difference_it_cannot_test() -> None:
    corners = [[-1, -1], [1, -1], [-1, 1], [1, 1], [0, 0]]
    review = reviewed(table_of(corners, [10.1, 14.0, 11.9, 16.1, 13.0]))
    curvature = review["by_id"]["curvature"]
    assert curvature["status"] == "cannot_tell"
    assert "the centre run is 0.025 less than the average of the other runs" in curvature["reason"]
    assert curvature["evidence"][0]["value"] == pytest.approx(0.025)
    outliers = review["by_id"]["outliers"]
    assert outliers["status"] == "cannot_tell"
    assert "too little to judge one run against the others" in outliers["reason"]


@pytest.mark.slow
def test_a_faulty_run_is_still_found_beside_centre_runs_at_the_centre_or_at_a_corner() -> None:
    rng = np.random.default_rng(11)
    for centres, faulty in ((1, 3), (5, 18)):  # a corner, and the third centre run
        runs = centred(factorial(4), centres)
        results = 50 + 3 * np.array(runs)[:, 0] + rng.standard_normal(len(runs))
        results[faulty] += 25
        review = reviewed(table_of(runs, results))
        assert review["by_id"]["outliers"]["status"] == "problem"
        assert f"Row {faulty + 1} of the table is out of line" in review["by_id"]["outliers"]["reason"]


@pytest.mark.slow
def test_the_term_for_curvature_is_not_named_as_the_largest_effect() -> None:
    """The fit without a run is compared by its largest effect: a factor's, not that of the square for them all."""
    runs, rng = centred(factorial(4), 1), np.random.default_rng(12)
    results = 50 + 0.5 * np.array(runs)[:, 1] + rng.standard_normal(len(runs))
    results[2] += 30
    reason = reviewed(table_of(runs, results, "IBCD"))["by_id"]["outliers"]["reason"]
    assert "Without row 3 the largest effect, of " in reason
    assert "I(" not in reason, "and a factor named I is no function of the formula"


# --------------------------------------------------------------------------- the parts of a mixture
def lattice(parts: int, degree: int) -> list[list[float]]:
    """Return a simplex-lattice design: every blend whose parts are whole multiples of 1/degree."""
    return [[at / degree for at in run] for run in product(range(degree + 1), repeat=parts) if sum(run) == degree]


def centroid(parts: int) -> list[list[float]]:
    """Return a simplex-centroid design: the equal blend of every group of the parts."""
    groups = [group for size in range(1, parts + 1) for group in combinations(range(parts), size)]
    return [[float(at in group) / len(group) for at in range(parts)] for group in groups]


def scheffe(blends: np.ndarray) -> np.ndarray:
    """Return the columns of the quadratic blending model: each part, then each product of two."""
    return np.column_stack([blends, *(blends[:, a] * blends[:, b] for a, b in combinations(range(blends.shape[1]), 2))])


#: What a review of a sound mixture must never say; "A run is out of line" waits for limits that depend on the design.
NOT_OF_A_MIXTURE = {"The factors are correlated", "The runs may miss an effect that matters", "The response is curved"}


@pytest.mark.slow
@pytest.mark.parametrize(("total", "decimals"), [(1, 9), (1, 2), (100, 1), (100, 0)])
@pytest.mark.parametrize(
    "blends",
    [lattice(3, 2), centroid(3), lattice(4, 2), centroid(4)],
    ids=["{3,2}", "centroid 3", "{4,2}", "centroid 4"],
)
def test_a_mixture_is_fitted_as_statsmodels_fits_it_and_its_parts_are_not_called_correlated(
    blends: list[list[float]], total: float, decimals: int
) -> None:
    rng = np.random.default_rng(8)
    parts = len(blends[0])
    runs = rng.permutation(np.array(blends + blends[:parts]))  # the pure blends are run twice
    results = scheffe(runs) @ rng.normal(10, 5, scheffe(runs).shape[1]) + 0.3 * rng.standard_normal(len(runs))
    printed = np.round(runs * total, decimals)
    review = reviewed(table_of(printed.tolist(), results))
    checks = review["by_id"]
    assert not titles(review) & NOT_OF_A_MIXTURE
    assert {check: checks[check]["status"] for check in ("runs_complete", "balance", "power", "aliasing")} == {
        "runs_complete": "cannot_tell",
        "balance": "not_applicable",
        "power": "cannot_tell",
        "aliasing": "ok",
    }
    assert checks["curvature"]["status"] == "ok"
    said = " ".join([check["reason"] for check in checks.values()] + [step["action"] for step in review["next_steps"]])
    assert "break the correlation" not in said
    assert "mistyped" not in said
    fractions = printed / printed.sum(axis=1, keepdims=True)
    given = sm.OLS(results, scheffe(fractions)).fit()
    fit = next(record["output"] for record in review["trace"] if record["tool"] == "analyze_experiment")
    assert [row["coefficient"] for row in fit["coefficients"]] == pytest.approx(given.params.tolist())
    assert [row["std_error"] for row in fit["coefficients"]] == pytest.approx(given.bse.tolist())
    centred_r_squared = 1 - given.ssr / np.sum((results - results.mean()) ** 2)
    assert fit["model_summary"]["r_squared"] == pytest.approx(centred_r_squared)


@pytest.mark.slow
@pytest.mark.parametrize("settings", [(150.0, 170.0), (0.0, 1.0), ("P", "Q", "R")])
@pytest.mark.parametrize("total", [1, 100])
def test_a_process_factor_beside_a_mixture_is_fitted_as_one(settings: tuple, total: float) -> None:
    """The library takes a process factor at 0 and 1 for a part of the mixture; as the rules code it, it does not."""
    rng = np.random.default_rng(9)
    blends = np.array([*centroid(3), *lattice(3, 1)])
    runs = [[*blend, setting] for setting in settings for blend in blends]
    order = rng.permutation(len(runs))
    runs = [runs[at] for at in order]
    at = np.array([run[:3] for run in runs])
    shift = np.array([settings.index(run[3]) for run in runs], dtype=float)
    results = scheffe(at) @ np.array([10, 12, 8, 9, -6, 4]) + 2 * shift + 0.3 * rng.standard_normal(len(runs))
    printed = [[*np.round(blend * total, 6).tolist(), run[3]] for blend, run in zip(at, runs, strict=True)]
    review = reviewed(table_of(printed, results, ["x1", "x2", "x3", "Heat"]))
    assert not titles(review) & (NOT_OF_A_MIXTURE | {"The model does not fit"})
    assert review["reading"]["design_found"].startswith("A mixture of 3 parts and 1 other factor(s) at ")
    levels = [np.where(shift == level, 1.0, 0.0) for level in range(len(settings))]
    changed = [at[:, [part]] * np.column_stack(levels[1:]) for part in range(3)]  # the linear blending, at each level
    given = sm.OLS(results, np.column_stack([scheffe(at), *changed])).fit()
    fit = next(record["output"] for record in review["trace"] if record["tool"] == "analyze_experiment")
    assert fit["model_summary"]["mse_residual"] == pytest.approx(given.mse_resid)
    assert fit["model_summary"]["df_residual"] == int(given.df_resid)


@pytest.mark.slow
def test_a_run_out_of_line_beside_process_factors_is_named_with_no_effect_to_compare() -> None:
    """A blending coefficient is the response of a pure part, not an effect, so no second fit is asked for."""
    rng = np.random.default_rng(13)
    runs = rng.permutation(np.array([[*blend, way] for way in (-1, 1) for blend in centroid(3) * 2]))
    results = 10 + 5 * runs[:, 0] + 0.3 * rng.standard_normal(len(runs))
    results[6] += 6
    table = table_of(runs.tolist(), results)
    asked = rules.plan(rules.read(table), {each["id"]: each for each in rules.by_rule(table)[1]})
    assert [each["tool"] for each in asked] == ["evaluate_design", "evaluate_design", "analyze_experiment"]


@pytest.mark.slow
def test_the_blocks_of_a_mixture_are_in_its_fit() -> None:
    rng = np.random.default_rng(10)
    runs = [[*blend, day] for day in (1, 2) for blend in rng.permutation(np.array(centroid(3))).tolist()]
    at, day = np.array(runs)[:, :3], np.array(runs)[:, 3]
    results = 5 * at[:, 0] + 30 * day + 0.3 * rng.standard_normal(len(runs))
    table = table_of(runs, results, ["x1", "x2", "x3", "Day"])
    table["columns"][3]["role"] = "block"
    review = reviewed(table)
    fit = next(record["output"] for record in review["trace"] if record["tool"] == "analyze_experiment")
    given = sm.OLS(results, np.column_stack([scheffe(at), day - 1.5])).fit()
    assert fit["model_summary"]["mse_residual"] == pytest.approx(given.mse_resid)


@pytest.mark.slow
def test_too_few_blends_for_a_quadratic_model_get_the_linear_one_and_are_told_what_it_cannot_follow() -> None:
    runs = [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6], [0.4, 0.3, 0.3], [0.3, 0.4, 0.3]]
    review = reviewed(table_of(runs, [10.2, 11.9, 14.1, 11.4, 12.0]))
    checks = review["by_id"]
    assert (checks["aliasing"]["status"], checks["curvature"]["status"]) == ("cannot_tell", "concern")
    assert "a linear blending model only" in checks["aliasing"]["reason"]
    assert "does better or worse than its parts alone give" in checks["curvature"]["reason"]


@pytest.mark.slow
def test_a_mixture_of_two_mixtures_is_left_to_a_reader() -> None:
    """Two groups of parts, each with a total of its own: no blending model these rules know can be estimated."""
    runs = [[a, 1 - a, b, 1 - b] for a in (0.2, 0.5, 0.8) for b in (0.2, 0.5, 0.8)]
    review = reviewed(table_of(runs, np.random.default_rng(1).normal(10, 1, len(runs))))
    assert {review["by_id"][check]["status"] for check in ("aliasing", "model")} == {"cannot_tell"}
    assert not titles(review) & (NOT_OF_A_MIXTURE | {"The model does not fit"})


@pytest.mark.parametrize(
    "runs",
    [
        [[50 + 10 * a, 50 - 10 * a, b] for a, b in factorial(2)],  # two of the three add up to 100
        [[50 + 10 * a, 50 - 10 * a] for a, _ in factorial(2)],
        [[500 + a, 300 + b, 200 + c] for a, b, c in factorial(3)],  # near 1000 in every run, and moved one by one
        [[0.5 + a / 1000, 0.3 + b / 1000, 0.2 + c / 1000] for a, b, c in factorial(3)],  # within 0.003 of 1
        factorial(3, (0, 1)),
        [[a, -a, b] for a, b in factorial(2)],
    ],
)
def test_independent_factors_are_no_mixture_for_adding_up_to_nearly_one_sum(runs: list[list[float]]) -> None:
    assert rules.read(table_of(runs)).parts == []


def test_the_parts_of_a_mixture_are_found_beside_the_settings_of_a_process_and_a_part_that_never_moved() -> None:
    parts = rules.read(
        table_of([[*blend, heat] for heat in (150, 170) for blend in (100 * np.array(centroid(3)))])
    ).parts
    assert parts == ["A", "B", "C"]
    held = [[60.0, 20.0, 10.0, 10.0], [20.0, 60.0, 10.0, 10.0], [20.0, 20.0, 50.0, 10.0], [40.0, 30.0, 20.0, 10.0]]
    read = rules.read(table_of(held))
    assert (read.parts, read.total) == (["A", "B", "C"], pytest.approx(90)), "the fourth is 10 in every run"


# --------------------------------------------------------------------------- factors of labels
@pytest.mark.slow
@pytest.mark.parametrize("labels", ["PQR", "PQRS"])
@pytest.mark.parametrize("numbers", [0, 2], ids=["alone", "beside two numbers"])
def test_a_factor_of_labels_is_analyzed_as_statsmodels_analyzes_it(labels: str, numbers: int) -> None:
    """The fit was refused for want of one effect of the labels, and the review took the table for a plan."""
    rng = np.random.default_rng(23)
    settings = [[label, *corner] for label in labels for corner in product((-1.0, 1.0), repeat=numbers)]
    runs = [settings[at] for at in rng.permutation(len(settings) * 3) % len(settings)]
    results = [50 + 4 * labels.index(run[0]) + 2 * sum(run[1:]) + rng.standard_normal() for run in runs]
    review = reviewed(table_of(runs, results, ["Catalyst", "Heat", "Time"]))
    assert review["reading"]["state"] == "data_no_analysis"
    for check in ("model", "residuals", "outliers"):
        assert review["by_id"][check]["status"] not in ("not_applicable", "cannot_tell"), check
    data = pd.DataFrame(runs, columns=["Catalyst", "Heat", "Time"][: 1 + numbers]).assign(y=results)
    given = smf.ols(
        "y ~ " + ("C(Catalyst, Sum) * (Heat + Time) + Heat:Time" if numbers else "C(Catalyst, Sum)"), data
    ).fit()
    fit = next(record["output"] for record in review["trace"] if record["tool"] == "analyze_experiment")
    assert sorted(row["coefficient"] for row in fit["coefficients"]) == pytest.approx(sorted(given.params))
    assert sorted(row["std_error"] for row in fit["coefficients"]) == pytest.approx(sorted(given.bse))
    assert f"It explains {100 * given.rsquared:.2g}% of the variation" in review["by_id"]["model"]["reason"]
    largest = max(given.get_influence().resid_studentized_external, key=abs)
    assert schema.same(largest, review["by_id"]["outliers"]["evidence"][0]["value"])


@pytest.mark.slow
def test_a_run_out_of_line_beside_labels_is_compared_by_the_coefficient_of_a_label_and_not_by_an_effect() -> None:
    rng = np.random.default_rng(21)
    results = [10 + 6 * (label == "P: old") + rng.standard_normal() for label in ("P: old", "Q", "R") * 5]
    results[4] += 14
    runs = [[label] for label in ("P: old", "Q", "R") * 5]
    review = reviewed(table_of(runs, results, ["Catalyst"]))
    assert "Without row 5 the largest coefficient, of Catalyst at P: old, is " in review["by_id"]["outliers"]["reason"]
    assert review["by_id"]["curvature"]["status"] == "not_applicable", "nothing lies between two labels"
    both = [[label, heat] for heat in (150, 170) for label in "PQR"]
    curvature = reviewed(table_of(both * 2, rng.normal(10, 1, 12)))["by_id"]["curvature"]
    assert curvature["status"] == "concern", "three labels show no curve of the heat"
    assert curvature["reason"].startswith("Each factor that is a number has two settings")


def test_a_fit_that_the_tool_refuses_is_said_to_be_refused_and_not_to_be_missing() -> None:
    table = table_of(factorial(2) * 2, np.arange(8.0))
    made = {
        each["id"]: each | {"outcome": "refused", "output": {"error": "No."}} for each in rules.plan(rules.read(table))
    }
    review = rules.write(table, made)
    assert review["reading"]["state"] == "data_no_analysis", "the table holds results"
    for check in ("curvature", "model", "residuals", "outliers"):
        assert status(review, check) == ("cannot_tell", "The tool did not fit y: No."), check
    assert status(review, "balance")[0] == "cannot_tell", "the design was not evaluated either"
    assert review["not_checked"][-1] == "The tool did not fit y: No."
    crashed = {name: each | {"output": None} for name, each in made.items()}
    after_a_crash, with_no_call = rules.write(table, crashed), rules.write(table, {})
    assert after_a_crash["not_checked"][-1] == "The tool did not fit y: it gave nothing"
    assert with_no_call["reading"]["state"] == "plan_only", "no call was made"


# --------------------------------------------------------------------------- a report of a reduced model
FACE_CENTRED = factorial(3) + [[float(way) * (at == axis) for at in range(3)] for axis in range(3) for way in (-1, 1)]
#: Each design, the terms its report keeps, and the size of each: of the noise, whose standard deviation is 1.
REPORTS = {
    "a 2^3 run twice, main effects": (factorial(3) * 2, {"A": 3.0, "B": -2.0}),
    "a 2^4 with centre runs, one interaction": (centred(factorial(4), 3), {"A": 3.0, "C": 2.0, "A:C": 0.9}),
    "a 2^(5-1) with centre runs": (centred(HALF, 3), {"A": 4.0, "B": -3.0, "E": 1.1}),
    "a face-centred design, one square": (centred(FACE_CENTRED, 4), {"A": 3.0, "B": 1.2, "I(A ** 2)": -4.0}),
    "an interaction with neither of its factors": (factorial(3) * 2, {"A": 3.0, "B:C": 2.5}),
}


def report_of(name: str, seed: int, wrong: tuple[int, int] | None = None, decimals: int = 3) -> tuple[dict, str]:
    """Return a table of runs, and the report of a reduced model as statsmodels fits it; ``wrong`` changes one number.

    The table prints the coefficient, its standard error, t ratio and p-value of each term, in that order.
    """
    runs, sizes = REPORTS[name]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(runs))
    at = pd.DataFrame(np.array(runs)[order], columns=list(LETTERS[: len(runs[0])]))
    columns = pd.DataFrame({term: at.eval(term.replace(":", "*").strip("I")) for term in sizes})
    results = 50 + columns @ np.array(list(sizes.values())) + rng.standard_normal(len(runs))
    given = sm.OLS(results, sm.add_constant(columns)).fit()
    rows = [[given.params[t], given.bse[t], given.tvalues[t], given.pvalues[t]] for t in sizes]
    if wrong:
        rows[wrong[0]][wrong[1]] = 0.5 if wrong[1] == 3 else 1.3 * rows[wrong[0]][wrong[1]]
    said = {term: term.replace(":", " x ").replace("I(A ** 2)", "A²") for term in sizes}
    lines = [
        f"| {said[term]} | " + " | ".join(f"{number:.{decimals}f}" for number in row) + " |"
        for term, row in zip(sizes, rows, strict=True)
    ]
    head = ["| Term | Coefficient | Std. error | t | p-value |", "|---|---|---|---|---|"]
    r_squared = f"The R-squared of the model is {given.rsquared:.3f}."
    return table_of(at.to_numpy().tolist(), results), "\n".join([*head, *lines, "", r_squared])


@pytest.mark.slow
@pytest.mark.parametrize("name", REPORTS)
def test_a_correct_report_of_a_reduced_model_has_no_error_to_fix(name: str) -> None:
    """The rules compared it with the richest model the runs can fit, whose standard errors are others."""
    table, report = report_of(name, seed=30)
    review = reviewed(table, report)
    assert "A printed number is not the one the table gives" not in titles(review)
    assert {claim["status"] for claim in review["claims"]} == {"reproduced"}, "the p-values printed 0.000 too"
    assert review["by_id"]["data_as_analyzed"]["status"] == "ok"
    kinds = [claim["kind"] for claim in review["claims"]]
    assert len(kinds) == 4 * len(REPORTS[name][1]) + 1
    assert kinds[-1] == "r_squared", "the sentence is of the same reduced model"


@pytest.mark.slow
@pytest.mark.parametrize("name", REPORTS)
@pytest.mark.parametrize("column", range(4), ids=["coefficient", "standard error", "t", "p-value"])
def test_one_wrong_number_in_the_report_of_a_reduced_model_is_found(name: str, column: int) -> None:
    table, report = report_of(name, seed=30, wrong=(1, column))
    review = reviewed(table, report)
    wrong = [claim for claim in review["claims"] if claim["status"] == "differs"]
    assert [claim["kind"] for claim in wrong] == [["coefficient", "standard_error", "t_ratio", "p_value"][column]]
    finding = review["findings"][-1]
    assert finding["title"] == "A printed number is not the one the table gives"
    assert finding["evidence"] == [wrong[0]["id"]]
    assert review["by_id"]["data_as_analyzed"]["status"] == "concern"


@pytest.mark.slow
def test_a_report_of_a_model_that_no_fit_here_is_of_is_not_told_that_its_numbers_are_wrong() -> None:
    """The report fitted A, B and C, and its table shows A and B: the standard errors are those of three terms."""
    rng = np.random.default_rng(31)
    runs = np.array(factorial(3) * 2)
    results = 50 + runs @ np.array([3.0, -2.0, 1.5]) + rng.standard_normal(16)
    given = sm.OLS(results, sm.add_constant(runs)).fit()
    lines = [
        f"{name}\t{given.params[at]:.4f}\t{given.bse[at]:.4f}\t{given.tvalues[at]:.3f}"
        for at, name in ((1, "A"), (2, "B"))
    ]
    review = reviewed(table_of(runs.tolist(), results), "\n".join(["Term\tCoefficient\tStd error\tt value", *lines]))
    assert [claim["status"] for claim in review["claims"]] == ["reproduced", "differs", "differs"] * 2
    assert "A printed number is not the one the table gives" not in titles(review)
    compared = review["by_id"]["data_as_analyzed"]
    assert compared["status"] == "cannot_tell"
    assert compared["reason"].endswith(readings.ANOTHER)


def test_a_fit_of_a_report_s_terms_is_asked_for_once_and_not_when_they_are_the_model_s_own() -> None:
    runs = rules.read(table_of(factorial(2) * 2, np.arange(8.0)))
    lines = ["Term | Effect", "A | 1", "B | 2", "A x B | 3"]
    alone = [call["input"].get("model") for call in rules.plan(runs)]
    models = [call["input"].get("model") for call in rules.plan(runs, {}, "\n".join(lines))]
    assert models == alone, "the rules fit these terms already"
    twice = "\n".join([*lines[:3], "", *lines[:3]])
    assert [call["input"].get("model") for call in rules.plan(runs, {}, twice)] == [*alone, "A + B"]


def test_a_fit_that_gives_no_term_for_the_curvature_leaves_the_tool_s_own_reason() -> None:
    table = table_of(centred(factorial(2), 1), np.arange(5.0))
    first = {"curvature_test": {"error": "No pure error."}}
    made = {
        each["id"]: each | {"outcome": "ok", "output": {"model_summary": {"rank_deficient": False}} | first}
        for each in rules.plan(rules.read(table))
    }
    found = status(rules.write(table, made), "curvature")
    assert found == ("cannot_tell", "y: the centre runs cannot show curvature. No pure error.")


@pytest.mark.parametrize(
    ("cell", "term"),
    [("B x A", "A:B"), ("A*B", "A:B"), ("B", "B"), ("A²", "I(A ** 2)"), ("B^2", "I(B ** 2)"), ("A x A", "I(A ** 2)")],
)
def test_a_term_is_known_by_the_ways_a_report_writes_it(cell: str, term: str) -> None:
    runs = rules.read(table_of(factorial(2)))
    assert rules._term(cell, runs) == term
    assert rules._term(f"{cell} and more", runs) is None


# --------------------------------------------------------------------------- the headline
@pytest.mark.slow
def test_a_review_by_rule_does_not_say_that_conclusions_it_never_read_hold() -> None:
    """The numbers of this report are right and its conclusion is the opposite of them."""
    table, report = report_of("a 2^4 with centre runs, one interaction", seed=30)
    review = reviewed(table, f"{report}\n\nWe conclude that D has the largest effect, and A has none.")
    assert review["findings"] == []
    assert review["said"] == "OK: No check found a problem; no conclusion was judged"
    alone = reviewed(table)
    assert alone["findings"] == []
    assert alone["said"] == "OK: No check found a problem; some could not be answered", "the design as stated, for one"


# --------------------------------------------------------------------------- the runs that are fitted, and their blocks
def in_blocks(factors: int, *words: tuple[int, ...]) -> tuple[list[list[float]], list[str]]:
    """Return a full factorial, block by block, with the products of ``words`` confounded with the blocks."""
    runs = np.random.default_rng(40).permutation(np.array(factorial(factors)))
    days = ["".join("+-"[int(np.prod(run[list(word)]) < 0)] for word in words) for run in runs]
    order = sorted(range(len(runs)), key=days.__getitem__)
    return runs[order].tolist(), [days[at] for at in order]


def with_blocks(table: dict[str, Any], blocks: list[str]) -> dict[str, Any]:
    table["columns"].append({"name": "Day", "role": "block"})
    table["rows"] = [[*row, block] for row, block in zip(table["rows"], blocks, strict=True)]
    return table


@pytest.mark.slow
@pytest.mark.parametrize(
    ("factors", "words", "hidden"),
    [(4, ((0, 1, 2), (1, 2, 3)), "A x D"), (3, ((0, 1), (0, 2)), "A x B, A x C, B x C"), (2, ((0,),), "A, A x B")],
)
def test_a_term_confounded_with_the_blocks_is_named_and_left_out_of_a_model_that_fits(
    factors: int, words: tuple, hidden: str
) -> None:
    """The review chose a model with the term, and then said that the model does not fit."""
    runs, days = in_blocks(factors, *words)
    results = 50 + 3 * np.array(runs)[:, 1] + 0.3 * np.random.default_rng(41).standard_normal(len(runs))
    review = reviewed(with_blocks(table_of(runs, results), days))
    assert not titles(review) & {"The model does not fit", "The factors are correlated"}
    blocking = review["by_id"]["blocking"]
    assert blocking["status"] == "concern"
    assert f"Confounded with the blocks, and left out of the fits: {hidden}. " in blocking["reason"]
    fit = next(record["output"] for record in review["trace"] if record["tool"] == "analyze_experiment")
    assert not fit["model_summary"]["rank_deficient"]
    assert (
        next(each["output"] for each in review["trace"])["degrees_of_freedom"]["residual"]
        == (fit["model_summary"]["df_residual"])
    ), "the design is evaluated for the model that is fitted"


@pytest.mark.slow
def test_blocks_that_hide_every_factor_are_named_and_no_model_is_blamed() -> None:
    days = ["1"] * 4 + ["2"] * 4
    runs = [[-1.0] if day == "1" else [1.0] for day in days]
    review = reviewed(with_blocks(table_of(runs, [5.1, 4.8, 5.3, 4.9, 7.2, 6.8, 7.1, 7.0]), days))
    assert "Confounded with the blocks: A. " in review["by_id"]["blocking"]["reason"]
    assert review["by_id"]["model"]["status"] == "cannot_tell"
    assert "every factor is confounded with the blocks" in review["by_id"]["model"]["reason"]
    assert not titles(review) & {"The model does not fit", "The results are too few for the factors"}


@pytest.mark.slow
def test_a_blank_result_is_reviewed_as_its_run_left_out_of_the_table_would_be() -> None:
    settings = np.random.default_rng(42).permutation(np.array(HALF)).tolist()
    results: list[Any] = drawn(settings, np.random.default_rng(43)).tolist()
    table = table_of(settings, results)
    table["rows"][6][-1] = None
    review = reviewed(table)
    assert "The model does not fit" not in titles(review)
    assert review["by_id"]["model"]["reason"].endswith(
        " Its 15 results can estimate main effects only, where the 16 runs could estimate more."
    )
    del table["rows"][6]
    fits = [
        next(each["output"]["coefficients"] for each in made["trace"] if each["tool"] == "analyze_experiment")
        for made in (review, reviewed(table))
    ]
    assert fits[0] == fits[1]


@pytest.mark.slow
@pytest.mark.parametrize("spoiled", ["the blocks", "blank results"])
def test_a_blending_term_that_the_blocks_or_a_blank_cost_is_named_once_and_the_rest_is_fitted(spoiled: str) -> None:
    """One review said that the runs can estimate every term, and that they can estimate no blending model."""
    pure, pairs = lattice(3, 1), [run for run in lattice(3, 2) if max(run) < 1]
    runs = [*pure, *pairs, *pure, *pairs] if spoiled == "blank results" else [*pure, *pairs, *pure]
    results = scheffe(np.array(runs)) @ np.array([10, 12, 14, 3, 4, -2])
    results = results + 0.3 * np.random.default_rng(44).standard_normal(len(runs))
    table = table_of(runs, results)
    if spoiled == "blank results":
        table["rows"][3][-1] = table["rows"][9][-1] = None
    else:
        with_blocks(table, ["1"] * 3 + ["2"] * 3 + ["1"] * 3)
    review = reviewed(table)
    assert not titles(review) & (NOT_OF_A_MIXTURE | {"The model does not fit"})
    said = " ".join(check["reason"] for check in review["checks"])
    assert re.search(r"The runs can estimate a quadratic blending model without \w x \w[.,]", said)
    assert "every term of a quadratic" not in said
    assert "cannot estimate any" not in said
    if spoiled == "blank results":
        assert "Its blank results leave " in review["by_id"]["model"]["reason"]


@pytest.mark.slow
def test_a_model_that_holds_the_square_is_not_told_that_it_lacks_one() -> None:
    """One factor at three levels: its middle level was taken for the centre runs of a two-level design."""
    rng = np.random.default_rng(45)
    level = rng.permutation([-1.0, 0.0, 1.0] * 4)
    review = reviewed(table_of([[at] for at in level], 50 + 2 * level - 6 * level**2 + rng.standard_normal(12)))
    assert not titles(review) & {"The model does not fit", "The response is curved"}
    assert (review["by_id"]["model"]["status"], review["by_id"]["curvature"]["status"]) == ("ok", "ok")
    said = str(review["checks"]) + str(review["next_steps"])
    assert "no term for" not in said
    assert "axial" not in said
    assert review["reading"]["design_found"].startswith("A design in 1 factors at 3 settings")


@pytest.mark.parametrize("factors", [3, 4])
def test_the_scatter_of_measured_settings_is_not_taken_for_a_square_of_each_factor(factors: int) -> None:
    rng = np.random.default_rng(46)
    runs = np.array(centred(factorial(factors), 3))
    typed = np.round(160 + 10 * runs + rng.normal(0, 0.2, runs.shape), 1)
    assert rules.model_for(rules.read(table_of(typed.tolist()))) == "interactions"
    axial = np.vstack([runs, 1.5 * np.vstack([np.eye(factors), -np.eye(factors)])])
    typed = np.round(160 + 10 * axial + rng.normal(0, 0.2, axial.shape), 1)
    assert rules.model_for(rules.read(table_of(typed.tolist()))) == "quadratic", "axial runs do give each one a square"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("runs", "said"),
    [
        ([[at, 100 - at] for at in (0, 25, 50, 75, 100)] * 2, "B moves with A in every run"),
        ([[a, b, a + b] for a in (10, 20) for b in (5, 9)] * 2, "C moves with A and B in every run"),
    ],
)
def test_settings_that_move_together_are_said_to_and_no_model_is_blamed(runs: list[list[float]], said: str) -> None:
    results = np.array(runs)[:, 0] / 10 + np.random.default_rng(47).standard_normal(len(runs))
    review = reviewed(table_of(runs, results))
    assert "Some settings move together" in titles(review)
    assert not titles(review) & {"The model does not fit", "The factors are correlated", "Effects are aliased"}
    assert review["by_id"]["balance"]["reason"].startswith(said)


@pytest.mark.slow
def test_blank_results_that_leave_settings_moving_together_are_said_to_be_the_cause() -> None:
    """In a 2^(5-2) with two blanks, D follows from other factors in the runs that are left, and not in all."""
    runs = factorial(3, (0, 1), (0, 2))
    table = table_of(runs, 50 + np.arange(8.0))
    for blank in combinations(range(8), 2):
        for at in range(8):
            table["rows"][at][-1] = None if at in blank else 50.0 + at
        if rules._model_of(rules.read(table)).together:
            break
    review = reviewed(table)
    balance = review["by_id"]["balance"]["reason"]
    assert " in every run with a result, so the runs cannot tell their effects apart." in balance
    assert balance.endswith("The runs with a blank result would tell them apart.")
    assert "Some settings move together" in titles(review)


@pytest.mark.slow
def test_one_of_three_blending_terms_that_do_as_well_is_not_named_as_the_confounded_one() -> None:
    """Pure blends in one block and mid-points in the other: the blocks hide the three products together."""
    pure, pairs = lattice(3, 1), [run for run in lattice(3, 2) if max(run) < 1]
    results = 10 + np.random.default_rng(63).standard_normal(9)
    review = reviewed(with_blocks(table_of([*pure, *pairs, *pure], results), ["1"] * 3 + ["2"] * 3 + ["1"] * 3))
    assert review["by_id"]["blocking"]["reason"].endswith(
        "One blending term cannot be told from the blocks: the fits leave out B x C, and leaving out another would do "
        "as well."
    )
    assert "without B x C, or without another blending term in its place" in review["by_id"]["aliasing"]["reason"]


def test_a_blend_rounded_to_one_decimal_is_a_mixture_and_factors_moved_by_one_are_not() -> None:
    water = [(97.5, 2, 0.5), (96, 3.1, 1), (97, 2, 1), (96.5, 3, 0.5), (96.7, 2.5, 0.7), (97, 2.5, 0.6)]
    read = rules.read(table_of([list(map(float, run)) for run in water]))
    assert (read.parts, read.total) == (["A", "B", "C"], pytest.approx(100))
    one_at_a_time = [[500, 300, 200], [501, 300, 200], [500, 301, 200], [500, 300, 201]]
    assert rules.read(table_of(one_at_a_time)).parts == []


def test_a_centre_run_far_off_is_named_by_its_row_at_the_grade_its_chance_gives() -> None:
    """Three degrees of freedom are left, so 6 standard deviations are not told from chance, and 30 are."""
    noise = [0.3, -0.8, 0.5, 1.1, -0.4, -1.2, 0.9, 0.2, -0.6, 0.4, 0.1]
    runs = centred(factorial(3), 3)
    results = [50 + 3 * run[0] + off for run, off in zip(runs, noise, strict=True)]
    results[9] += 6
    near = reviewed(table_of(runs, results))["by_id"]["outliers"]
    assert near["status"] == "cannot_tell"
    assert "too few to tell one run from the others" in near["reason"]
    results[9] += 24
    far = reviewed(table_of(runs, results))["by_id"]["outliers"]
    assert far["status"] in ("concern", "problem")
    assert "Row 10 of the table " in far["reason"]


# --------------------------------------------------------------------------- lines drawn for the size of the design
PAIRS = [
    [pair[0] * (at == one) + pair[1] * (at == two) for at in range(3)]
    for one, two in ((0, 1), (0, 2), (1, 2))
    for pair in product((-1.0, 1.0), repeat=2)
]  # a Box-Behnken design of three factors, without its centre runs
SMALL = {
    "2^3": factorial(3),
    "2^2 twice": factorial(2) * 2,
    "central composite of 2": centred(factorial(2) + axial(2), 3),
    "Box-Behnken of 3": centred(PAIRS, 3),
    "2^(4-1)": factorial(3, (0, 1, 2)),
    "2^(7-4)": factorial(3, (0, 1), (0, 2), (1, 2), (0, 1, 2)),
    "2^4": factorial(4),
    "2^3 + 3": centred(factorial(3), 3),
}


@pytest.mark.parametrize(
    "name",
    [pytest.param(name, marks=pytest.mark.slow) if name == "central composite of 2" else name for name in SMALL],
)
def test_a_random_order_is_called_one_at_least_19_times_in_20(name: str) -> None:
    """Of random orders of a 2^3, a fixed line on the correlation called 53% not random, and of a 2^(7-4) 97%."""
    runs, rng, draws = np.array(SMALL[name]), np.random.default_rng(3), 400
    found = [rules._by_chance(rules.read(table_of(rng.permutation(runs).tolist())))[0] for _ in range(draws)]
    concern, problem = rules.LIMITS["run_order"]
    assert stats.binomtest(sum(p <= concern for p in found), draws, 0.05, alternative="greater").pvalue > 1e-3
    assert stats.binomtest(sum(p <= problem for p in found), draws, 0.01, alternative="greater").pvalue > 1e-3


@pytest.mark.parametrize(
    ("runs", "status"),
    [
        (factorial(2), "cannot_tell"),  # 8 of the 24 orders of 4 runs are listed
        (factorial(3), "problem"),  # 48 of 40,320
        (factorial(3)[::-1], "problem"),
        (centred(factorial(3), 3), "problem"),
        (SMALL["2^(4-1)"], "problem"),
        (SMALL["2^(7-4)"], "concern"),  # 1,344 of 40,320: three of seven columns in any order, each way
        (factorial(4), "problem"),
        # A half of the runs at one level of C and then the other half: the largest correlation there is, and by chance
        # so for one of the factors in 1 random order of 12. It was called in order.
        (np.array(factorial(3))[[0, 6, 2, 4, 7, 1, 3, 5]].tolist(), "cannot_tell"),
        # 11 two-factor interactions of 15 factors: more terms than the tool lists the correlations of
        (factorial(4, *(word for size in (2, 3, 4) for word in combinations(range(4), size))), "problem"),
        # Axial runs listed last, or first, hide the order of the others
        (centred(factorial(3) + axial(3), 3), "problem"),
        ([[0.0] * 3] * 3 + axial(3) + factorial(3), "problem"),
        # Plans of several parts, each listed: no factor follows the order of all the runs, and they passed as random
        (SMALL["central composite of 2"], "problem"),
        (SMALL["Box-Behnken of 3"], "problem"),
        (factorial(4) * 2, "problem"),
        (factorial(3) * 2, "problem"),
        (SMALL["2^2 twice"], "problem"),
        (sorted(map(list, product((-1.0, 0.0, 1.0), repeat=2))) * 2, "problem"),
        (factorial(4)[:8] + factorial(4)[:7:-1] + factorial(4)[1::2] + factorial(4)[::2], "ok"),
    ],
)
def test_runs_listed_in_standard_order_are_found_wherever_chance_does_not_list_them(runs: list, status: str) -> None:
    """In 8 runs the largest correlation alone, 0.87, comes up in 1 random order in 12."""
    order = reviewed(table_of(runs, np.random.default_rng(0).standard_normal(len(runs))))["by_id"]["randomization"]
    assert order["status"] == status


def test_the_chance_of_a_listed_order_is_the_count_of_listed_orders() -> None:
    chance, factor, one_way, _ = rules._by_chance(rules.read(table_of(factorial(2))))
    assert (factor, one_way) == ("A", True)
    assert chance == pytest.approx(8 / 24, abs=0.03)


def test_a_plan_of_several_parts_is_found_as_often_as_its_orders_are_counted() -> None:
    """Of the 8! orders of a 2^2 and four axial runs: three parts in any order, and 8 of 24 orders of the corners."""
    runs = np.array(factorial(2) + axial(2))
    orders = np.random.default_rng(5).random((60_000, 8)).argsort(axis=1)
    one_day = np.zeros(8, dtype=int)
    listed = rules._listed_in_parts(runs, one_day, orders)
    assert listed.mean() == pytest.approx(6 * 8 * 2 * 2 / 40320, rel=0.15)
    twice = np.array(factorial(1) * 2)  # -1, 1, -1, 1 or its mirror image: 8 of the 24 orders
    both = rules._listed_in_parts(twice, one_day[:4], orders[:, :4].argsort(axis=1))
    assert both.mean() == pytest.approx(8 / 24, abs=0.01)
    plain = rules._listed_in_parts(np.array(factorial(3)), one_day, np.arange(8)[None])
    assert not plain.any(), "a plan of one part is no such"


def test_pairs_of_runs_in_a_random_order_are_not_called_listed() -> None:
    """Two runs are always in order one way or the other; ten pairs, each by the toss of a coin, were called listed."""
    rng = np.random.default_rng(10)
    runs = [[level] for _ in range(10) for level in rng.permutation([-1.0, 1.0])]
    assert not rules._by_chance(rules.read(table_of(runs)))[3]
    chance, _, _, in_parts = rules._by_chance(rules.read(table_of([[-1.0], [1.0]] * 10)))
    assert in_parts
    assert chance < 0.01


def test_a_central_composite_design_listed_in_its_two_blocks_is_found() -> None:
    first, second = factorial(3)[:4] + [[0.0] * 3] * 2, factorial(3)[4:] + axial(3) + [[0.0] * 3] * 2
    columns = [{"name": "Day", "role": "block"}, *({"name": name, "role": "factor"} for name in "ABC")]
    rows = [[day, *run] for day, runs in (("1", first), ("2", second)) for run in runs]
    chance, _, _, in_parts = rules._by_chance(rules.read({"columns": columns, "rows": rows, "in_run_order": True}))
    assert in_parts
    assert chance < 0.01


def in_pairs(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    """Return a table of one factor, with two runs on each day, in the order made."""
    columns = [{"name": "Day", "role": "block"}, {"name": "A", "role": "factor"}]
    rows = [[str(day), level] for day, pair in enumerate(pairs, 1) for level in pair]
    return {"columns": columns, "rows": rows, "in_run_order": True}


def test_blocks_of_two_runs_are_listed_only_when_every_block_goes_the_same_way() -> None:
    """Two runs are in order one way or the other, so each block by itself was always called listed."""
    rng = np.random.default_rng(4)
    made = in_pairs([(-1.0, 1.0) if rng.random() < 0.5 else (1.0, -1.0) for _ in range(40)])
    chance, _, one_way, _ = rules._by_chance(rules.read(made))
    assert not one_way
    assert chance > 0.05
    chance, _, one_way, _ = rules._by_chance(rules.read(in_pairs([(-1.0, 1.0)] * 40)))
    assert one_way
    assert chance < 0.01


def test_either_of_two_factors_that_go_one_way_can_be_taken_for_the_slower() -> None:
    """Each was tried in turn, which took the factorial of the number of factors: 10 of them did not end."""

    def by_every_choice(groups: list[np.ndarray]) -> bool:
        if not any(np.ptp(group, axis=0).any() for group in groups):
            return True
        return any(
            by_every_choice([group[group[:, at] == level] for group in groups for level in np.unique(group[:, at])])
            for at in rules._one_way(groups)
        )

    rng, answers = np.random.default_rng(7), []
    for _ in range(1500):
        factors = int(rng.integers(1, 4))
        sizes = rng.integers(1, 6, size=rng.integers(1, 3))
        groups = [rng.integers(0, 3, size=(size, factors)).astype(float) for size in sizes]
        if rng.random() < 0.5:
            groups = [group[np.lexsort(group.T[rng.permutation(factors)])] for group in groups]
        answers.append(rules._listed(groups))
        assert answers[-1] == by_every_choice(groups)
    assert 0.2 < np.mean(answers) < 0.9
    raised = np.tril(np.ones((13, 12)), -1)  # 12 factors, raised one after another and left up
    assert rules._listed([np.vstack([raised, raised[-1:]])])


@pytest.mark.slow
@pytest.mark.parametrize(
    ("runs", "model"),
    [(factorial(4), "interactions"), (factorial(3) * 2, "interactions"), (factorial(3), "main_effects")],
)
def test_a_sound_table_has_a_run_called_out_of_line_once_in_20(runs: list[list[float]], model: str) -> None:
    """Fixed lines on the residual and on Cook's distance called one in a quarter of sound 2^4 tables."""

    def called(rng: np.random.Generator) -> bool:
        table = pd.DataFrame(runs, columns=list(LETTERS[: len(runs[0])])).assign(y=rng.standard_normal(len(runs)))
        fit = analyze_experiment(table, response_column="y", model=model, analysis_type="residual_diagnostics")
        return rules._furthest(fit).status == "problem"

    assert_rate(called, 0.05, draws=400)


def test_the_chance_of_a_residual_is_bonferroni_s_for_the_largest_of_the_runs() -> None:
    """On one degree of freedom fewer than the model leaves, and with the runs the fit goes through not counted."""
    residuals = {"externally_studentized_residuals": [0.5, -4.0, 1.0, None], "leverage": [0.5, 0.5, 0.5, 1.0]}
    found = rules._furthest({"residual_diagnostics": residuals, "model_summary": {"df_residual": 7}})
    assert (found.at, found.status) == (1, "problem")
    assert found.chance == pytest.approx(3 * 2 * stats.t.sf(4.0, 6))
    assert rules._furthest({"residual_diagnostics": residuals, "model_summary": {"df_residual": 1}}) is None
    of_four = rules._furthest({"residual_diagnostics": residuals, "model_summary": {"df_residual": 7}}, 4)
    assert of_four.chance == pytest.approx(4 * found.chance)  # a run of any of four responses can be the one


def test_two_runs_that_the_model_cannot_tell_apart_are_both_named() -> None:
    """In a 2^(4-1) fitted by its main effects a run and its mirror image have one residual; one of them was named."""
    runs = np.array(factorial(3, (0, 1, 2)))[[3, 0, 5, 7, 1, 6, 2, 4]]
    results = 20 + runs @ [3.0, 2.0, 0.0, 1.0] + 0.5 * np.random.default_rng(3).standard_normal(8)
    results[1] += 40
    table = pd.DataFrame(runs, columns=list("ABCD")).assign(y=results)
    fit = analyze_experiment(
        table, response_column="y", model="main_effects", analysis_type=["effects", "residual_diagnostics"]
    )
    found = rules._furthest(fit)
    assert found.tied == (1, 3)  # the second run and the fourth, its mirror image
    answer = rules._outliers(rules.read(table_of(runs.tolist(), results)), "y", ("T2", fit), ("T3", fit, 2), None)
    assert answer is not None
    assert answer.status == "problem"
    assert "Row 2 or row 4 of the table is out of line with the others, and the model cannot say" in answer.reason


def test_the_runs_suspected_are_weighed_by_what_is_left_without_each() -> None:
    """Box and Tiao's odds that a run is the one wrong, from a fit without it: the largest residual need not be its."""
    rng = np.random.default_rng(6)
    runs = np.array(centred(factorial(3, (0, 1, 2)), 3))
    results = runs @ [3.0, 2.0, 0.0, 1.0] + rng.standard_normal(11)
    results[2] += 6
    x = np.column_stack([np.ones(11), runs])
    table = pd.DataFrame(runs, columns=list("ABCD")).assign(y=results)
    fit = analyze_experiment(table, response_column="y", model="main_effects", analysis_type="residual_diagnostics")
    leverage = np.diag(x @ np.linalg.pinv(x))
    left = np.array([sm.OLS(np.delete(results, at), np.delete(x, at, axis=0)).fit().ssr for at in range(11)])
    odds = (1 - leverage) ** -0.5 * left ** (-5 / 2)
    odds /= odds.sum()
    suspected = rules._furthest(fit | {"model_summary": {"df_residual": 6}})
    assert not suspected.clear
    found = suspected.tied
    assert found[:2] == (2, 5)  # a run and its mirror image, which the model cannot tell apart
    np.testing.assert_allclose(odds[list(found)], np.sort(odds)[::-1][: len(found)])
    assert odds[list(found)].sum() >= 0.95 > odds[list(found[:-2])].sum()


def test_at_most_three_rows_are_named_of_the_many_that_may_be_wrong() -> None:
    assert rules._which_row([4], True) == ("Row 4", "")
    assert rules._which_row([4, 7, 1], True) == ("Row 4", ", though row 7 or row 1 may be the wrong one")
    assert rules._which_row([4, 7, 1, 9, 2], True) == ("Row 4", ", though one of 4 more may be the wrong one")
    assert rules._which_row([4, 7, 1], False)[0] == "Row 4 or row 7 or row 1"
    which, unsure = rules._which_row([4, 7, 1, 9, 2], False)
    assert which == "One row"
    assert unsure == ", and the model cannot say which: rows 4, 7 and 1 are the likeliest of 5"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("runs", "model", "told_apart"),
    [
        # A run and its mirror image have one residual: another was named in 2 of 10 tables.
        (centred(factorial(3, (0, 1, 2)), 3), "main_effects", False),
        (factorial(4), "interactions", True),
    ],
)
def test_a_run_that_is_wrong_is_among_the_rows_suspected(runs: list, model: str, told_apart: bool) -> None:
    """For an error of ten times the noise the rows named hold the wrong one, and a row named alone is nearly always it."""
    rng, runs, draws = np.random.default_rng(8), np.array(runs), 200
    called = missed = clear = another = 0
    for _ in range(draws):
        wrong = int(rng.integers(8))
        results = runs @ rng.normal(0, 2, 4) + rng.standard_normal(len(runs))
        results[wrong] += 10
        table = pd.DataFrame(runs, columns=list("ABCD")).assign(y=results)
        fit = analyze_experiment(table, response_column="y", model=model, analysis_type="residual_diagnostics")
        found = rules._furthest(fit)
        if found.status != "ok":
            called += 1
            missed += wrong not in found.tied
            clear += found.clear
            another += found.clear and found.at != wrong
    assert called > draws / 3
    assert missed <= 0.05 * called + 3 * np.sqrt(0.05 * 0.95 * called)
    assert (clear > called / 2) == told_apart
    assert another <= 0.1 * clear


@pytest.mark.slow
def test_the_residuals_of_a_sound_table_raise_a_doubt_about_once_in_20() -> None:
    """Of an unreplicated 2^3 every table had one: its residuals are all of one size, and were called not normal."""
    rng, doubts, draws = np.random.default_rng(12), 0, 120
    runs = np.array(factorial(3) * 2)
    for _ in range(draws):
        made = rng.permutation(runs)
        doubts += (
            reviewed(table_of(made.tolist(), drawn(made.tolist(), rng)))["by_id"]["residuals"]["status"] == "concern"
        )
    assert stats.binomtest(doubts, draws, 0.08, alternative="greater").pvalue > 1e-3
    once = reviewed(table_of(factorial(3), rng.standard_normal(8)))["by_id"]["residuals"]
    assert once["status"] == "cannot_tell"
    assert "1 degree of freedom for the noise, too few" in once["reason"]


@pytest.mark.slow
def test_a_saturated_screening_design_is_judged_by_lenth_s_method_and_has_no_finding_for_it() -> None:
    """A 2^(7-4): it was told that no effect can be tested, which Lenth's method does."""
    runs = np.array(SMALL["2^(7-4)"])
    results = 50 + 8 * runs[:, 1] + 0.3 * np.random.default_rng(2).standard_normal(8)
    review = reviewed(table_of(runs.tolist(), results))
    error = review["by_id"]["error_estimate"]
    assert error["status"] == "concern"
    assert "y: B stands out; the least p-value of an effect, for all of them at once, is " in error["reason"]
    assert error["evidence"][-1]["key"] == ["lenth_method", "effects", 1, "p_value_simultaneous"]
    assert "No estimate of the noise" not in titles(review)


def test_lenth_s_method_is_not_asked_about_three_effects() -> None:
    """Of three effects none can stand out from the others, so nothing estimates the noise of a 2^2: a finding."""
    review = reviewed(table_of(factorial(2), [0.3, 40.1, 29.6, 70.4]))
    assert review["by_id"]["error_estimate"]["status"] == "problem"
    assert "No estimate of the noise" in titles(review)
    assert "Lenth" not in str(review["checks"])


def test_effects_of_zero_leave_lenth_s_method_no_noise_so_the_finding_stays() -> None:
    """Results typed without noise: every effect but one is zero, and the method has nothing to judge that one by."""
    runs = np.array(SMALL["2^(7-4)"])
    review = reviewed(table_of(runs.tolist(), 50 + 8 * runs[:, 1]))
    error = review["by_id"]["error_estimate"]
    assert error["status"] == "problem"
    assert "Lenth" not in error["reason"]
    assert "No estimate of the noise" in titles(review)


@pytest.mark.slow
def test_pure_noise_in_a_saturated_design_has_an_effect_that_stands_out_once_in_20() -> None:
    """By the margin for one effect, one stood out in a quarter of the tables of a 2^(5-1)."""
    runs = pd.DataFrame(factorial(4, (0, 1, 2, 3)), columns=list("ABCDE"))

    def named(rng: np.random.Generator) -> bool:
        table = runs.assign(y=rng.standard_normal(16))
        fit = analyze_experiment(table, response_column="y", model="interactions", analysis_type="lenth_method")
        judged = [("y", "T3", fit)]
        answer = rules._by_lenth(rules.read(table_of(runs.to_numpy().tolist(), table["y"])), rules.UNKNOWN, judged)
        return "no effect stands out" not in answer.reason

    assert_rate(named, 0.05, draws=300)


def test_a_response_with_no_run_to_spare_is_named_where_the_design_has_some() -> None:
    """The design's own sentence said that the noise is estimated from repeated runs, and the next that it is not."""
    runs, rng = np.array(factorial(3) * 2), np.random.default_rng(6)
    table = table_of(runs.tolist(), 10 + 3 * runs[:, 0] + rng.standard_normal(16))
    table["columns"].append({"name": "z", "role": "response"})
    for at, row in enumerate(table["rows"]):  # as many results as the model of a 2^3 has terms
        row.append(float(rng.standard_normal()) if at < 7 else None)
    reason = reviewed(table)["by_id"]["error_estimate"]["reason"]
    assert reason.startswith("Repeated runs give 8 degree(s) of freedom of pure error.")
    assert "For z the model uses every run with a result, and leaves nothing to estimate it from." in reason


# --------------------------------------------------------------------------- a report that is wrong whatever the model
def printed_report(rows: dict[str, list[float]], heading: str = "Coefficient") -> str:
    head = f"| Term | {heading} | Std. error | t | p-value |\n|---|---|---|---|---|\n"
    return head + "\n".join(
        f"| {term} | {b:.3f} | {s:.3f} | {t:.2f} | {p:.3f} |" for term, (b, s, t, p) in rows.items()
    )


def fitted_rows(seed: int = 50) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Return a duplicated 2^3, and the rows that statsmodels gives for A, B and A x B."""
    rng = np.random.default_rng(seed)
    runs = rng.permutation(np.array(factorial(3) * 2))
    columns = np.column_stack([runs[:, 0], runs[:, 1], runs[:, 0] * runs[:, 1]])
    results = 60 + columns @ np.array([4, -2.5, 1.5]) + rng.standard_normal(16)
    given = sm.OLS(results, sm.add_constant(columns)).fit()
    statistics = np.column_stack([given.params, given.bse, given.tvalues, given.pvalues])[1:]
    return table_of(runs.tolist(), results), dict(zip(["A", "B", "A x B"], statistics.tolist(), strict=True))


WRONG_REPORTS = {
    "every number times 1.2": lambda rows: {term: [1.2 * x for x in row] for term, row in rows.items()},
    "invented": lambda rows: dict(
        zip(rows, [[1.7, 0.4, -2.9, 0.61], [-0.9, 1.3, 3.3, 0.02], [2.2, 0.8, 0.4, 0.33]], strict=True)
    ),
    "one term, its coefficient times 1.5": lambda rows: {"A": [1.5 * rows["A"][0], *rows["A"][1:]]},
    "two coefficients of three": lambda rows: (
        rows | {term: [1.3 * rows[term][0], *rows[term][1:]] for term in ("A", "B")}
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("wrong", WRONG_REPORTS)
def test_a_report_that_is_wrong_whatever_its_model_has_a_finding(wrong: str) -> None:
    table, rows = fitted_rows()
    review = reviewed(table, printed_report(WRONG_REPORTS[wrong](rows)))
    assert "A printed number is not the one the table gives" in titles(review)
    assert review["said"] == "OK: The document has errors to fix; no conclusion was judged"
    assert "A model with other terms" not in review["by_id"]["data_as_analyzed"]["reason"]


@pytest.mark.slow
def test_a_report_in_other_units_is_no_error_and_its_headline_says_what_was_not_reproduced() -> None:
    table, rows = fitted_rows()
    in_units = {term: [b / 7, s / 7, t, p] for term, (b, s, t, p) in rows.items()}
    review = reviewed(table, printed_report(in_units))
    assert review["findings"] == []
    assert review["said"] == "OK: Not all of the document's numbers were reproduced"


@pytest.mark.slow
@pytest.mark.parametrize("way", ["error of the effect", "size of t", "error of the coefficient"])
def test_the_ways_an_effect_and_its_statistics_are_printed_are_no_errors(way: str) -> None:
    table, rows = fitted_rows()
    printed = {
        term: [2 * b, (2 if way == "error of the effect" else 1) * s, abs(t) if way == "size of t" else t, p]
        for term, (b, s, t, p) in rows.items()
    }
    review = reviewed(table, printed_report(printed, "Effect"))
    assert review["findings"] == []
    assert review["by_id"]["data_as_analyzed"]["status"] == ("cannot_tell" if way == "size of t" else "ok")


@pytest.mark.slow
@pytest.mark.parametrize(("times", "right"), [(1, True), (2, True), (3, False)])
def test_the_effect_of_a_square_is_printed_as_its_coefficient_or_as_twice_that(times: float, right: bool) -> None:
    rng = np.random.default_rng(51)
    runs = rng.permutation(np.array(centred(FACE_CENTRED, 4)))
    columns = np.column_stack([runs[:, 0], runs[:, 1], runs[:, 0] ** 2])
    results = 60 + columns @ np.array([4, -2.5, 3]) + rng.standard_normal(len(runs))
    given = sm.OLS(results, sm.add_constant(columns)).fit()
    rows = {
        term: [by * given.params[at], given.bse[at], given.tvalues[at], given.pvalues[at]]
        for at, (term, by) in enumerate({"A": 2, "B": 2, "A²": times}.items(), 1)
    }
    review = reviewed(table_of(runs.tolist(), results), printed_report(rows, "Effect"))
    assert ("A printed number is not the one the table gives" in titles(review)) != right


@pytest.mark.slow
def test_a_p_value_alone_in_its_row_is_an_error() -> None:
    table, rows = fitted_rows(seed=52)
    p = rows["A x B"][3]
    assert 0.0002 < p < 0.05, "the case needs a p-value of some size"
    head = "Term | Coefficient | Std. error | t | p\n"
    given = [f"{term} | {b:.4f} | {s:.4f} | {t:.3f} | " for term, (b, s, t, _) in rows.items()]
    chances = [f"{row[3]:.5f}" for row in rows.values()]
    found = [
        "A printed number is not the one the table gives"
        in titles(reviewed(table, head + "\n".join(map(str.__add__, given, [*chances[:2], f"{said:.5f}"]))))
        for said in (3 * p, p)
    ]
    assert found == [True, False]


def test_the_odd_number_of_a_row_is_an_error_also_where_the_other_rows_are_of_another_model() -> None:
    runs = rules.read(table_of(factorial(2) * 3, np.arange(12.0)))
    held = {"coefficient": 1.5, "std_error": 0.25, "t_value": 6.0, "p_value": 0.0002}
    fit = {"coefficients": [{"term": term} | held for term in ("A", "B", "A:B")]}
    head = "Term | Coefficient | Std. error | t | p\nA | 1.50 | 0.25 | 6.00 | 0.0300\n"
    made = rules.claims(
        f"{head}B | 1.50 | 0.30 | 5.00 | 0.0005\nA x B | 1.50 | 0.30 | 5.00 | 0.0005", {"y": [("T3", fit)]}, runs
    )
    notes = {claim["quantity"]: claim["note"] for claim in made if claim["status"] == "differs"}
    said = "The fit that gives the coefficient, standard error and t ratio of this row gives another number here."
    of_the_first_row = notes.pop("P value of A on y")
    assert of_the_first_row == said
    assert set(notes.values()) == {readings.ANOTHER}, "the other rows agree with themselves"


# --------------------------------------------------------------------------- curvature, with settings as measured
def as_measured(runs: list[list[float]], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return the runs in a random order, and their settings as an operator reads them: 160 +/- 10, off by about 0.2."""
    nominal = rng.permutation(np.array(runs))
    return nominal, np.round(160 + 10 * nominal + rng.normal(0, 0.2, nominal.shape), 1)


def summed_squares(typed: np.ndarray, results: np.ndarray) -> tuple[float, float]:
    """Return the t ratio and p-value of the sum of the squared settings, from -1 to +1, beside the interactions."""
    low, high = typed.min(axis=0), typed.max(axis=0)
    at = 2 * (typed - low) / (high - low) - 1
    pairs = [at[:, a] * at[:, b] for a, b in combinations(range(at.shape[1]), 2)]
    given = sm.OLS(results, sm.add_constant(np.column_stack([at, *pairs, (at**2).sum(axis=1)]))).fit()
    return float(given.tvalues[-1]), float(given.pvalues[-1])


@pytest.mark.parametrize("factors", [3, 4])
def test_the_sum_of_the_squares_is_the_centre_runs_test_at_the_nominal_settings(factors: int) -> None:
    """The closed form: the centre's mean less the corners', over the residual's error of that difference."""
    rng = np.random.default_rng(60)
    runs = np.array(centred(factorial(factors), 3))
    results = drawn(runs.tolist(), rng, curve=2.0)
    centre = ~runs.any(axis=1)
    pairs = [runs[:, a] * runs[:, b] for a, b in combinations(range(factors), 2)]
    model = np.column_stack([np.ones(len(runs)), runs, *pairs, centre])
    left = results - model @ np.linalg.lstsq(model, results, rcond=None)[0]
    error = np.sqrt(left @ left / (len(runs) - model.shape[1]) * (1 / 3 + 1 / 2**factors))
    t = (results[~centre].mean() - results[centre].mean()) / error
    assert summed_squares(runs, results)[0] == pytest.approx(t)


@pytest.mark.parametrize("factors", [3, 4])
def test_the_sum_of_the_squares_finds_a_curve_that_is_not_there_at_the_level_of_its_test(factors: int) -> None:
    runs = centred(factorial(factors), 3)

    def found(rng: np.random.Generator) -> bool:
        nominal, typed = as_measured(runs, rng)
        return summed_squares(typed, 3 * nominal[:, 0] + rng.standard_normal(len(nominal)))[1] < 0.05

    assert_rate(found, 0.05, draws=2000)


@pytest.mark.slow
@pytest.mark.parametrize("factors", [3, 4])
@pytest.mark.parametrize("curve", [0, 5, 8])
def test_a_curve_is_tested_with_settings_typed_as_they_were_measured(factors: int, curve: float) -> None:
    """The review counted the settings, and said that nothing was wrong with a curve of 8 standard deviations."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        nominal, typed = as_measured(centred(factorial(factors), 3), rng)
        results = 50 + 3 * nominal[:, 0] - curve * nominal[:, 0] ** 2 + rng.standard_normal(len(nominal))
        review = reviewed(table_of(typed.tolist(), results))
        t, p_value = summed_squares(typed, results)
        curvature = review["by_id"]["curvature"]
        assert (curvature["status"] == "problem") == (p_value < 0.05)
        assert schema.same(p_value, curvature["evidence"][1]["value"])
        assert ("the result falls" in curvature["reason"]) == (t < 0)
        assert ("The response is curved" in titles(review)) == (p_value < 0.05)
        assert ("no sign that the model lacks a term" in review["by_id"]["model"]["reason"]) == (p_value >= 0.05)
        assert p_value < 0.05 or curve == 0, "each of these curves is found"
        fit = link.main_fit(review, review["trace"])
        assert fit is not None
        assert [row["A"] for row in fit["input"]["design_matrix"]] == typed[:, 0].tolist(), "a link opens the table's"


@pytest.mark.slow
def test_a_curve_beside_a_factor_of_labels_is_tested_too() -> None:
    rng = np.random.default_rng(61)
    runs = [[heat, label] for heat in (150.0, 160.0, 170.0) for label in "PQR"] * 2
    results = [50 - 6 * ((heat - 160) / 10) ** 2 + rng.standard_normal() for heat, _ in runs]
    review = reviewed(table_of(runs, results, ["Heat", "Catalyst"]))
    assert "The response is curved" in titles(review)


def answered(runs: list[list[Any]]) -> tuple[tuple[str, str], list[dict[str, Any]]]:
    """Return what the rules say of curvature with no call made, and the calls they ask for."""
    table = table_of(runs, np.arange(float(len(runs))))
    fit = {"model_summary": {"r_squared": 0.9}}
    asked = rules.plan(rules.read(table))
    review = rules.write(table, {each["id"]: each | {"outcome": "ok", "output": fit} for each in asked})
    return status(review, "curvature"), [*asked, {"said": status(review, "model")[1]}]


def test_settings_that_cannot_show_a_curve_are_not_said_to_show_none() -> None:
    corners = np.round(160 + 10 * np.array(factorial(3) * 2) + np.random.default_rng(62).normal(0, 0.2, (16, 3)), 1)
    said, _ = answered(corners.tolist())
    assert (said[0], said[1][:42]) == ("concern", "The settings lie near the two ends of each")
    # Nine runs of a 3^4: the squares go with the products of the factors, which main effects leave out.
    ninths = [[a, b, (a + b) % 3, (a + 2 * b) % 3] for a in range(3) for b in range(3)]
    said, asked = answered(ninths * 2)
    assert said[0] == "cannot_tell"
    assert said[1].endswith("no test of curvature was made.")
    assert "nothing tested whether the model lacks a curved term" in asked[-1]["said"]
    said, _ = answered(centred(factorial(3), 3))
    assert said == ("cannot_tell", rules.UNKNOWN.reason), "a test was asked for, and gave nothing"


def test_products_that_only_the_scatter_of_the_settings_tells_apart_are_no_terms() -> None:
    """A 2^(4-1): A x B is C x D at the nominal settings, and was given an effect in the thousands at the typed ones."""
    quarter = centred(factorial(3, (0, 1, 2)), 3)
    for seed in range(5):
        _, typed = as_measured(quarter, np.random.default_rng(seed))
        assert rules.model_for(rules.read(table_of(typed.tolist()))) == "main_effects"
        _, typed = as_measured(centred(HALF, 3), np.random.default_rng(seed))
        assert rules.model_for(rules.read(table_of(typed.tolist()))) == "interactions", "a 2^(5-1) has them all"


@pytest.mark.parametrize(
    ("factors", "words", "hidden"),
    [(4, ((0, 1, 2), (1, 2, 3)), ("A:D",)), (4, ((0, 1),), ("A:B",)), (3, ((0, 1), (0, 2)), ("A:B", "A:C", "B:C"))],
)
def test_a_product_that_only_the_scatter_of_the_settings_tells_from_the_blocks_is_no_term(
    factors: int, words: tuple, hidden: tuple[str, ...]
) -> None:
    """It was given an effect of -70, where the truth was none and the noise 1."""
    runs, days = in_blocks(factors, *words)
    for seed in range(5):
        typed = np.round(160 + 10 * np.array(runs) + np.random.default_rng(seed).normal(0, 0.2, np.shape(runs)), 1)
        for settings in (typed.tolist(), runs):
            model = rules._model_of(rules.read(with_blocks(table_of(settings), days)))
            assert model.confounded == hidden
            assert len(model.terms) == factors + factors * (factors - 1) // 2 - len(hidden)


def test_the_check_says_how_many_runs_the_fit_goes_through_and_so_cannot_judge() -> None:
    results = 50 + 3 * np.array(centred(HALF, 3))[:, 0] + np.random.default_rng(3).standard_normal(19)
    review = reviewed(table_of(centred(HALF, 3), results))
    said = "16 of the 19 runs could not be judged: the fit goes through each whatever its result."
    assert said in review["by_id"]["outliers"]["reason"]
    whole = reviewed(table_of(factorial(3) * 2, drawn(factorial(3) * 2, np.random.default_rng(3))))
    assert "could not be judged" not in whole["by_id"]["outliers"]["reason"]


@pytest.mark.slow
def test_a_corner_that_the_fit_goes_through_is_not_called_out_of_line() -> None:
    """Main effects and interactions use every corner of a 2^(5-1): a Cook's distance of 131430 was that of rounding."""
    accused = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        nominal, typed = as_measured(centred(HALF, 3), rng)
        review = reviewed(table_of(typed.tolist(), 50 + 3 * nominal[:, 0] + rng.standard_normal(19)))
        accused += "A run is out of line" in titles(review)
        measured = re.search(r"largest Cook's distance (\d+\.?\d*)", review["by_id"]["outliers"]["reason"])
        assert measured is None or float(measured[1]) < 10
    assert accused <= 1


@pytest.mark.parametrize(
    ("printed", "counted"),
    [("5.9", True), ("5.91", True), ("5.90", False)],  # the effect is 5.914: 5.90 is not it, and the checker says so
)
def test_a_number_of_a_sentence_counts_to_the_decimals_it_is_printed_with(printed: str, counted: bool) -> None:
    runs = np.array(factorial(3) * 2)
    results = 20 + runs @ [2.957, 1.0, 0.0] + 0.1 * np.tile([1, -1, -1, 1, -1, 1, 1, -1], 2) * np.repeat([1, -1], 8)
    report = f"The effect of A was {printed} N."
    claims = reviewed(table_of(runs.tolist(), results), report)["claims"]
    assert [claim["printed"] for claim in claims] == ([printed] if counted else [])
