"""A review written by fixed rules: no language model reads anything, and the checker takes it as any other.

The three stored examples are the test: their printed tables, with the roles a reader would name, give the calls
the rules ask for, and the review they write. What a rule finds is compared with what the stored review, which a
language model wrote, found in the same table.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from process_improve.review import rules, schema

EXAMPLES = Path(__file__).parents[1] / "skills" / "doe-reviewer" / "examples"
#: The column of each example's table that names its blocks, as a reader would say in the form.
BLOCKS = {"moulded-cover": "Day"}


def table_of(example: str) -> dict[str, Any]:
    """Return an example's printed table as the form leaves it: each column with the role a reader gives it."""
    stored = json.loads((EXAMPLES / example / "review.json").read_text(encoding="utf-8"))
    data, reading = stored["reading"]["datasets"][0], stored["reading"]
    roles = dict.fromkeys((f["name"] for f in reading["factors"]), "factor")
    roles |= dict.fromkeys((r["name"] for r in reading["responses"]), "response")
    roles |= {BLOCKS[example]: "block"} if example in BLOCKS else {}
    columns = [{"name": name, "role": roles.get(name, "ignore")} for name in data["columns"]]
    return {"title": stored["title"], "columns": columns, "rows": data["rows"], "in_run_order": True}


def made(example: str, document: str = "") -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    """Return the review the rules write of an example, the records of its calls by id, and the text it quotes."""
    table = table_of(example)
    review, records = rules.by_rule(table, document)
    whole = rules.document_of(table, document)
    return review, {record["id"]: record for record in records}, whole


def answer(review: dict[str, Any], check: str) -> dict[str, Any]:
    return next(each for each in review["checks"] if each["id"] == check)


@pytest.fixture(scope="module")
def seal() -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    return made("seal-strength", (EXAMPLES / "seal-strength" / "report.md").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cover() -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    return made("moulded-cover")


# --------------------------------------------------------------------------- the checker takes it
@pytest.mark.slow
@pytest.mark.parametrize("example", ["seal-strength", "milk-powder", "moulded-cover"])
def test_the_checker_takes_a_review_written_by_rules_as_any_other(example: str) -> None:
    review, trace, document = made(example)
    passed, said = schema.checked(review, trace, document)
    assert passed, said
    assert review["summary"].startswith("Written by fixed rules"), "nobody takes it for a language model's review"
    assert all(record["outcome"] == "ok" for record in trace.values())


@pytest.mark.slow
def test_a_document_s_numbers_are_checked_and_the_review_still_passes(seal: tuple) -> None:
    review, trace, document = seal
    passed, said = schema.checked(review, trace, document)
    assert passed, said


# --------------------------------------------------------------------------- what the rules find
@pytest.mark.slow
def test_a_table_in_standard_order_is_found_with_its_centre_runs_listed_last(seal: tuple) -> None:
    """The stored review found this by reading. The rule finds it in the numbers: the slowest factor."""
    found = answer(seal[0], "randomization")
    assert found["status"] == "problem"
    assert "Dwell" in found["reason"]
    assert found["evidence"][0] == {
        "value": 0.87,
        "call": "T2",
        "key": ["column_correlation", "matrix", 2, 3],
        "data": "D1",
    }


@pytest.mark.slow
def test_a_curved_response_is_one_finding_and_its_residuals_judge_no_run(seal: tuple) -> None:
    review = seal[0]
    assert (answer(review, "curvature")["status"], answer(review, "model")["status"]) == ("problem", "problem")
    titles = [finding["title"] for finding in review["findings"]]
    assert "The response is curved" in titles
    assert "The model does not fit" not in titles, "one cause, one finding"
    assert answer(review, "outliers")["status"] == "cannot_tell", "a model that does not fit says nothing of one run"


@pytest.mark.slow
def test_a_misprinted_effect_is_found_in_the_document_s_table_of_effects(seal: tuple) -> None:
    review = seal[0]
    effects = {claim["quantity"]: claim for claim in review["claims"] if claim["kind"] == "effect"}
    printed = effects["Effect of Temperature on Strength"]
    assert (printed["status"], printed["cause"], printed["recomputed"]["value"]) == ("differs", "unexplained", 6.0)
    assert printed["stated"]["text"] == "Temperature | 6.60"
    rest = [claim["status"] for name, claim in effects.items() if "Temperature on" not in name]
    assert rest == ["reproduced"] * 3, "Pressure, Dwell, and Temperature x Dwell"
    last = review["findings"][-1]
    assert (last["severity"], last["evidence"]) == ("presentation", [printed["id"]])
    assert answer(review, "data_as_analyzed")["status"] == "concern"


@pytest.mark.slow
def test_a_run_far_out_of_line_is_fitted_again_without_it(cover: tuple) -> None:
    """The rules ask for a fourth call that the first three did not hold: what a reviewer would ask next."""
    review, trace, _ = cover
    assert list(trace) == ["T1", "T2", "T3", "T4"]
    assert len(trace["T4"]["input"]["design_matrix"]) == len(trace["T3"]["input"]["design_matrix"]) - 1
    found = answer(review, "outliers")
    assert found["status"] == "problem"
    assert "Row 7 of the table is out of line" in found["reason"]
    assert "Without row 7 the largest effect, of Holding pressure, is -0.36; with it, -0.29." in found["reason"]
    assert {each["call"] for each in found["evidence"]} == {"T3", "T4"}


@pytest.mark.slow
def test_a_setting_run_once_too_often_is_named_and_a_fixed_order_in_each_block_is_found(cover: tuple) -> None:
    review = cover[0]
    complete = answer(review, "runs_complete")
    assert complete["status"] == "concern"
    assert "60, 500, 20 (1 time); 60, 700, 20 (3 times)" in complete["reason"]
    assert answer(review, "blocking")["status"] == "ok"
    order = answer(review, "randomization")
    assert (order["status"], order["evidence"][0]["value"]) == ("problem", 0.87), "the order inside each day"


@pytest.mark.slow
def test_a_plan_is_reviewed_with_no_fit_and_its_aliases_are_in_the_table_s_words() -> None:
    review, trace, _ = made("milk-powder")
    assert [record["tool"] for record in trace.values()] == ["evaluate_design", "evaluate_design"]
    assert review["reading"]["state"] == "plan_only"
    aliased = answer(review, "aliasing")
    assert aliased["status"] == "problem"
    assert "resolution III" in aliased["reason"]
    assert "Inlet air temperature = Feed rate x Feed solids" in aliased["reason"], "headings, not the tools' names"
    assert answer(review, "outliers")["status"] == "not_applicable"


# --------------------------------------------------------------------------- the table
def columns(**roles: str) -> list[dict[str, str]]:
    """Return a table's columns from the role of each, by its name."""
    return [{"name": name, "role": role} for name, role in roles.items()]


def small(**change: Any) -> dict[str, Any]:  # noqa: ANN401 - a part of the table
    """Return a table of four runs in two factors, with what a test changes in it."""
    columns = [{"name": "Temp (C)", "role": "factor"}, {"name": "2nd factor", "role": "factor"}]
    columns += [{"name": "Yield %", "role": "response"}]
    rows = [[10, "a", 1.0], [20, "a", 2.0], [10, "b", 3.0], [20, "b", 5.0]]
    return {"columns": columns, "rows": rows} | change


def test_a_heading_is_kept_for_the_reader_and_given_a_name_a_formula_can_hold() -> None:
    runs = rules.read(small())
    assert runs.names == ["Temp_C", "x_2nd_factor"]
    assert [runs.heading(name) for name in runs.names] == ["Temp (C)", "2nd factor"]
    assert runs.responses[0]["name"] == "Yield"
    assert runs.headed("Temp_C:x_2nd_factor") == "Temp (C) x 2nd factor"
    assert not runs.ordered, "nobody said the rows are in run order"


def test_two_headings_that_would_share_a_name_and_the_tools_own_names_are_told_apart() -> None:
    columns = [{"name": name, "role": "factor"} for name in ("A b", "A-b", "Block", "RunOrder")]
    runs = rules.read({"columns": columns, "rows": [[1, 1, 1, 1], [2, 2, 2, 2], [3, 1, 2, 1]]})
    assert runs.names == ["A_b", "A_b_2", "Block_2", "RunOrder_2"]


def test_a_row_with_no_setting_is_left_out_and_the_runs_keep_their_rows_of_the_table() -> None:
    rows = [[10, "a", 1.0], [None, "a", 2.0], [20, "a", 2.0], [10, "b", ""], [20, "b", 5.0]]
    runs = rules.read(small(rows=rows))
    assert (runs.left_out, runs.numbers) == (1, [1, 3, 4, 5])
    assert [run["Yield"] for run in runs.rows] == [1.0, 2.0, None, 5.0], "a response that was not measured"


def test_a_column_of_the_run_order_takes_the_runs_in_that_order_and_they_keep_their_rows_of_the_table() -> None:
    order = [{"name": "Run order", "role": "order"}]
    rows = [[10, "a", 1.0, 3], [None, "a", 2.0, None], [20, "a", 2.0, 1], [10, "b", "", 4.0], [20, "b", 5.0, 2]]
    runs = rules.read(small(columns=small()["columns"] + order, rows=rows))
    assert (runs.ordered, runs.left_out, runs.numbers) == (True, 1, [3, 5, 1, 4]), "with no tick: the column says it"
    assert [run["Yield"] for run in runs.rows] == [2.0, 5.0, 1.0, None]
    assert "Run_order" not in runs.rows[0], "the order is no factor and no response"


def test_a_run_order_that_starts_again_in_each_block_takes_the_blocks_in_the_order_the_table_gives_them() -> None:
    table = {
        "columns": columns(A="factor", Day="block", Order="order", y="response"),
        "rows": [[-1, "Mon", 2, 1.0], [1, "Mon", 1, 2.0], [-1, "Tue", 2, 3.0], [1, "Tue", 1, 4.0], [0, "Tue", 3, 5.0]],
    }
    assert rules.read(table).numbers == [2, 1, 4, 3, 5], "Monday's runs first, each day in its own order"
    table["rows"][3][2] = 2
    with pytest.raises(ValueError, match="Rows 3 and 4 of the table have the same place in the run order, 2"):
        rules.read(table)
    table["rows"] = [[-1, "Mon", 3, 1.0], [1, "Tue", 1, 2.0], [-1, "Mon", 2, 3.0], [1, "Tue", 4, 4.0]]
    assert rules.read(table).numbers == [2, 3, 1, 4], "a place for each run: the order over the blocks"


def test_the_table_a_review_quotes_keeps_the_digits_that_tell_two_runs_apart() -> None:
    table = {
        "columns": columns(Block="block", A="factor", y="response"),
        "rows": [
            [20261201.0, 1.0, 1234.5678],
            [20261202.0, 0.1 + 0.2, 1.1 * 3],
            [20261202, "a", None],
            [1e300, -0.0, 1e-7],
        ],
    }
    assert rules.text_of(table).splitlines() == [
        "Block\tA\ty",
        "20261201\t1\t1234.5678",
        "20261202\t0.3\t3.3",
        "20261202\ta\t",
        "1e+300\t0\t1e-07",
    ]


def test_a_whole_number_past_what_a_float_holds_is_quoted_with_no_digit_nobody_typed() -> None:
    cells = [
        float(text) for text in ("12345678901234567", "12345678901234568", "9007199254740992", "-9007199254740992")
    ]
    cells.append(12345678901234568)  # as the page's JSON writes the first two
    table = {"columns": columns(Block="block"), "rows": [[cell] for cell in cells]}
    quoted = rules.text_of(table).splitlines()[1:]
    assert quoted == [
        "1.23456789012346e+16",
        "1.23456789012346e+16",
        "9007199254740992",
        "-9007199254740992",
        "1.23456789012346e+16",
    ]


def test_a_factor_s_range_is_read_without_the_noise_of_a_computed_setting() -> None:
    table = {"columns": columns(A="factor", y="response"), "rows": [[0.1 + 0.2, 1.0], [1.1 * 3, 2.0], [1.8, 3.0]]}
    factor = rules._reading(rules.read(table), table, {}, "reviewed")["factors"][0]
    assert (factor["low"], factor["high"]) == ("0.3", "3.3")


def test_a_categorical_factor_is_read_from_its_first_value_to_its_last_in_the_table_not_in_the_run_order() -> None:
    table = {
        "columns": columns(A="factor", Colour="factor", y="response", Order="order"),
        "rows": [[-1, "red", 1.0, 1], [1, "red", 2.0, 4], [-1, "blue", 3.0, 2], [1, "blue", 4.0, 3]],
    }
    colour = rules._reading(rules.read(table), table, {}, "reviewed")["factors"][1]
    assert (colour["kind"], colour["low"], colour["high"]) == ("categorical", "red", "blue")


@pytest.mark.parametrize(
    ("places", "said"),
    [
        ([1, 2, None, 4], "Row 3 of the table has no number in its run order"),
        ([1, "second", 3, 4], "Row 2 of the table has no number in its run order"),
        ([1, 2, True, 4], "Row 3 of the table has no number in its run order"),
        ([1, 2, float("nan"), 4], "Row 3 of the table has no number in its run order"),
        ([1, 2, 2.0, 4], "Rows 2 and 3 of the table have the same place in the run order, 2"),
        ([1, 2, float("inf"), 4], "Row 3 of the table has no number in its run order"),
        ([20261201.0, 2, 20261201.0, 4], "Rows 1 and 3 of the table have the same place in the run order, 20261201: "),
    ],
    ids=["empty", "words", "a tick", "not a number", "one place twice", "no end", "a long place twice"],
)
def test_a_run_order_that_is_no_order_is_refused_in_words(places: list[Any], said: str) -> None:
    rows = [[*row, place] for row, place in zip(small()["rows"], places, strict=True)]
    with pytest.raises(ValueError, match=said):
        rules.read(small(columns=[*small()["columns"], {"name": "Order", "role": "order"}], rows=rows))


@pytest.mark.parametrize(
    ("table", "error"),
    [
        ({"columns": "no", "rows": []}, TypeError),
        (small(rows=[[1, 2]]), ValueError),
        (small(columns=[{"name": "y", "role": "response"}], rows=[[1], [2], [3]]), ValueError),
        (small(rows=[[10, "a", 1.0], [20, "a", 2.0]]), ValueError),
        (small(rows=[[10, "a", 1.0]] * 4), ValueError),
        (small(columns=columns(A="factor", Day="block", Shift="block")), ValueError),
        (small(columns=columns(A="factor", Run="order", Order="order")), ValueError),
    ],
    ids=[
        *("no columns", "a ragged row", "no factor", "two runs", "no factor that changes", "two block columns"),
        "two run orders",
    ],
)
def test_a_table_that_is_none_is_refused_in_words(table: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error, match="table"):
        rules.read(table)


def test_the_richest_model_the_settings_can_fit_is_chosen() -> None:
    corners = [[a, b] for a in (-1, 1) for b in (-1, 1)]
    columns = [{"name": "A", "role": "factor"}, {"name": "B", "role": "factor"}]
    assert rules.model_for(rules.read({"columns": columns, "rows": corners})) == "interactions"
    assert rules.model_for(rules.read({"columns": columns, "rows": corners[:3]})) == "main_effects"
    grid = [[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)]
    assert rules.model_for(rules.read({"columns": columns, "rows": grid})) == "quadratic"


# --------------------------------------------------------------------------- the calls
def test_the_first_calls_are_asked_with_a_reason_and_the_second_only_once_the_first_are_made() -> None:
    table = table_of("moulded-cover")
    runs = rules.read(table)
    first = rules.plan(runs)
    assert [(call["id"], call["tool"]) for call in first] == [
        ("T1", "evaluate_design"),
        ("T2", "evaluate_design"),
        ("T3", "analyze_experiment"),
    ]
    assert all(call["why"].endswith(".") and set(call) == {"id", "tool", "input", "why"} for call in first)
    assert first[2]["why"].startswith("The fit of Shrinkage:"), "the heading of the table, as the reader wrote it"
    left = {"model_summary": {"df_residual": 9}}
    far = left | {"residual_diagnostics": {"externally_studentized_residuals": [0.1] * 6 + [9.0] + [0.2] * 9}}
    again = rules.plan(runs, {"T3": {"outcome": "ok", "output": far}})
    assert [call["id"] for call in again] == ["T1", "T2", "T3", "T4"]
    assert "without row 7 of the table" in again[3]["why"]
    near = left | {"residual_diagnostics": {"externally_studentized_residuals": [2.9] * 16}}
    assert len(rules.plan(runs, {"T3": {"outcome": "ok", "output": near}})) == len(first), "no run is far enough out"
    assert len(rules.plan(runs, {"T3": {"outcome": "error", "output": None}})) == len(first), "a call that failed"


# --------------------------------------------------------------------------- tables at the edges
CORNERS = [[-1, -1, 10.1], [1, -1, 14.0], [-1, 1, 11.9], [1, 1, 16.1]]
CENTRED = {
    "columns": columns(A="factor", B="factor", y="response"),
    "rows": [*CORNERS, *([0, 0, y] for y in (13.0, 13.2, 12.9))],
}


NOISE = (0.3, -0.8, 0.5, 1.1, -0.4, -1.2, 0.9, 0.2)


def reviewed(table: dict[str, Any], report: str = "") -> dict[str, dict[str, Any]]:
    """Return each check of the review the rules write of a table, by its id, once the checker has taken the review."""
    review, records = rules.by_rule(table, report)
    passed, said = schema.checked(
        review, {record["id"]: record for record in records}, rules.document_of(table, report)
    )
    assert passed, said
    cited = [each for check in review["checks"] for each in check.get("evidence", [])]
    cited += [claim["recomputed"] for claim in review.get("claims", []) if "recomputed" in claim]
    assert all(each.get("key") for each in cited), "every number names its place in the output of its call"
    return {check["id"]: check for check in review["checks"]}


@pytest.mark.slow
def test_a_factor_that_is_no_number_a_response_hardly_measured_and_a_row_with_no_setting_are_reviewed() -> None:
    settings = list(product("AB", (150, 170))) * 2
    rows = [
        [catalyst, heat, made, None]
        for (catalyst, heat), made in zip(settings, (50, 61, 55, 70, 51, 60, 56, 71), strict=True)
    ]
    rows[0][3], rows[1][3] = 9, 8  # Purity was measured in two runs: too few to fit
    rows.insert(3, ["A", None, 58, None])
    roles = columns(Catalyst="factor", Temperature="factor", Yield="response", Purity="response")
    checks = reviewed({"columns": roles, "rows": rows, "in_run_order": True})
    assert checks["runs_complete"]["status"] == "concern"
    assert "1 row(s) with no setting for some factor were left out" in checks["runs_complete"]["reason"]
    assert checks["randomization"]["status"] == "cannot_tell"
    assert checks["randomization"]["reason"].startswith("With a factor that is not a number")
    assert checks["model"]["reason"].startswith("Yield:")
    assert "Purity" not in checks["model"]["reason"], "a response measured twice is not fitted"


@pytest.mark.slow
def test_a_model_that_uses_every_run_leaves_nothing_to_test_an_effect_against() -> None:
    plan = reviewed({"columns": columns(A="factor", B="factor"), "rows": [row[:2] for row in CORNERS]})
    error = plan["error_estimate"]
    cited = {"value": 0, "call": "T1", "key": ["degrees_of_freedom", "residual"], "data": "D1"}
    assert (error["status"], error["evidence"]) == ("problem", [cited])
    assert error["reason"].startswith("The model uses every run")


@pytest.mark.slow
def test_settings_that_fall_as_the_runs_go_on_are_cited_with_the_sign_the_tool_gave() -> None:
    cube = [[a, b, c, 10.0 + a + noise] for (a, b, c), noise in zip(product((1, -1), repeat=3), NOISE, strict=True)]
    falling = {"columns": columns(A="factor", B="factor", C="factor", y="response"), "rows": cube, "in_run_order": True}
    order = reviewed(falling)["randomization"]
    assert (order["status"], order["evidence"][0]["value"]) == ("problem", -0.87)
    assert order["reason"].endswith(
        "The largest correlation of a factor with the run order is -0.87. "
        "A random order of these runs follows their settings as closely less than once in 100."
    )


@pytest.mark.slow
def test_a_table_sorted_by_its_factors_is_checked_for_a_drift_in_the_order_its_column_gives() -> None:
    ordered = {"columns": [*CENTRED["columns"], {"name": "Run order", "role": "order"}]}
    order = reviewed(ordered | {"rows": [[*row, 5 - at] for at, row in enumerate(CORNERS, 1)]})["randomization"]
    assert (order["status"], order["evidence"][0]["value"]) == ("cannot_tell", -0.89), "as the rows in falling order"
    assert "too few to tell that from a random order" in order["reason"], "one random order of 4 runs in 3 is listed"


@pytest.mark.slow
def test_a_fit_that_uses_every_run_is_not_told_that_it_fits_well_or_that_its_residuals_raise_no_doubt() -> None:
    exact = reviewed({"columns": columns(A="factor", B="factor", y="response"), "rows": CORNERS})
    assert {exact[check]["status"] for check in ("model", "residuals")} == {"cannot_tell"}
    assert exact["model"]["reason"] == (
        "y: the model uses every run, so it fits the results exactly. Nothing is left to show whether it lacks a term."
    )
    assert exact["residuals"]["reason"].endswith("Every residual is zero, and says nothing of the noise.")


@pytest.mark.slow
def test_a_response_the_same_in_every_run_leaves_no_residual_to_judge() -> None:
    """Degrees of freedom are left, and the residuals are rounding: they were called close to normal."""
    rows = [[a, b, 5.0] for a, b, _ in CORNERS * 2]
    residuals = reviewed({"columns": columns(A="factor", B="factor", y="response"), "rows": rows})["residuals"]
    assert residuals["status"] == "cannot_tell"
    assert residuals["reason"].endswith("The model fits every run exactly, so its residuals say nothing of the noise.")


@pytest.mark.slow
def test_residuals_with_few_degrees_of_freedom_are_not_called_sound() -> None:
    """A 2^2 in duplicate leaves 4, and a spread that tests as the same whatever the responses."""
    corners = product((-1, 1), repeat=3)
    halves = (0.3, 0.9, 0.5, 1.2, 0.2, 0.7, 1.0, 0.4)
    twice = [[a, b, 10 + 2 * a + b + c * way] for (a, b, c), way in zip(corners, halves, strict=True)]
    residuals = reviewed({"columns": columns(A="factor", B="factor", y="response"), "rows": twice})["residuals"]
    assert residuals["status"] == "cannot_tell"
    assert "the model leaves 4 degrees of freedom for the noise, too few" in residuals["reason"]


@pytest.mark.slow
def test_runs_in_duplicate_raise_no_doubt_of_the_spread_by_themselves() -> None:
    """Pure noise about one effect: chi-squared gave p = 0.024 here, and a doubt in a quarter of such tables."""
    noise = np.random.default_rng(14).standard_normal(16)
    twice = list(product((-1, 1), repeat=3)) * 2
    rows = [[*run, round(float(10 + 2 * run[0] + noise[at]), 2)] for at, run in enumerate(twice)]
    residuals = reviewed({"columns": columns(**dict.fromkeys("ABC", "factor"), y="response"), "rows": rows})[
        "residuals"
    ]
    assert residuals["reason"] == "y: the residuals raise no doubt in the tests for normal noise and an even spread."


@pytest.mark.slow
def test_a_full_factorial_is_called_one_with_centre_runs_or_without() -> None:
    plain = {"columns": columns(A="factor", B="factor", y="response"), "rows": CORNERS * 2}
    for table in (plain, CENTRED):
        aliasing = reviewed(table)["aliasing"]
        assert (aliasing["status"], aliasing["reason"]) == (
            "ok",
            "The runs are a full two-level factorial: no effect is aliased with another.",
        )


@pytest.mark.slow
def test_runs_that_are_no_regular_fraction_and_cannot_fit_the_interactions_are_left_to_a_reader() -> None:
    first = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]  # Plackett and Burman's twelve runs, in five of their columns
    twelve = [[first[(column - row) % 11] for column in range(5)] for row in range(11)] + [[-1] * 5]
    aliasing = reviewed({"columns": columns(**dict.fromkeys("ABCDE", "factor")), "rows": twelve})["aliasing"]
    assert aliasing["status"] == "cannot_tell"
    assert "They cannot fit every two-factor interaction" in aliasing["reason"]


@pytest.mark.slow
def test_results_too_few_for_the_factors_are_said_to_be_too_few_and_not_a_model_that_does_not_fit() -> None:
    rows = [*CORNERS[:3], [1, 1, None]]
    checks = reviewed({"columns": CENTRED["columns"], "rows": rows})
    assert checks["model"]["status"] == "cannot_tell", "three results fit main effects exactly"
    assert checks["model"]["reason"].endswith(
        " Its 3 results can estimate main effects only, where the 4 runs could estimate more."
    )
    assert checks["outliers"]["status"] == "cannot_tell", "no run can be judged against the others"
    few = {"columns": columns(**dict.fromkeys("ABCDE", "factor"), y="response"), "rows": [[1, 1, 1, 1, 1, 5.0]]}
    few["rows"] += [[-1, 1, 1, -1, 1, 4.0], [1, -1, 1, -1, -1, 3.0], [1, 1, -1, 1, -1, 6.0]]
    checks = reviewed(few)
    assert checks["model"]["reason"] == "y: the runs with a result are too few to estimate an effect for each factor."
    review, _ = rules.by_rule(few)
    assert "The results are too few for the factors" in [finding["title"] for finding in review["findings"]]


@pytest.mark.slow
def test_centre_runs_in_line_with_the_others_are_no_sign_of_curvature() -> None:
    curvature = reviewed(CENTRED)["curvature"]
    assert curvature["status"] == "ok"
    assert curvature["reason"].endswith("which the noise explains: no sign of curvature.")
    assert [cited["call"] for cited in curvature["evidence"]] == ["T2", "T2"], "the difference, and its p-value"


@pytest.mark.slow
def test_centre_runs_are_compared_within_the_blocks_or_said_to_show_nothing() -> None:
    """Centre runs in a block of their own differ from the corners by the shift between the blocks as well."""
    blocked = columns(Block="block", A="factor", B="factor", y="response")
    centres = [13.0, 13.2, 12.9]
    apart = [*([1, *row] for row in CORNERS), *([2, 0, 0, y] for y in centres)]
    curvature = reviewed({"columns": blocked, "rows": apart})["curvature"]
    assert curvature["status"] == "cannot_tell"
    assert "No block holds both center points and factorial points" in curvature["reason"]
    later = [*([1, *row] for row in [*CORNERS, *([0, 0, y] for y in centres)]), *([2, 0, 0, y + 5] for y in centres)]
    curvature = reviewed({"columns": blocked, "rows": later})["curvature"]
    assert curvature["status"] == "ok", "a shift of 5 between the blocks is not curvature"
    assert "with the blocks and the factors' own effects allowed for" in curvature["reason"]


@pytest.mark.parametrize("figures", [2, 6])
def test_the_checker_takes_every_number_as_the_rules_round_it(figures: int) -> None:
    """2194.29 went out as 2200, which the checker reads as exact to the unit, so the review did not pass."""
    mantissas = (1.0, 1.04, 2.19429, 4.5, 9.949, 9.951, 9.99999)
    values = [sign * m * 10.0**power for sign in (1, -1) for m in mantissas for power in range(-9, 16)]
    refused = [v for v in [*values, 0.0] if not schema.same(v, rules._figures(v, figures))]
    assert refused == []
    assert rules._figures(0.123456789, figures) == float(f"{0.123456789:.{figures}g}"), "a small number as before"
    assert math.isinf(rules._figures(math.inf, figures))


@pytest.mark.slow
def test_a_review_by_rule_passes_the_checker_with_numbers_of_a_hundred_and_more() -> None:
    """Two factors set almost alike: a variance inflation in the millions."""
    alike = [[-1, -1.0002, 10.1], [1, 0.9997, 14.0], [-1, -0.9995, 11.9], [1, 1.0004, 16.1]]
    alike += [[0, 0.0003, 13.0], [0, -0.0004, 13.2], [-0.5, -0.4997, 12.2], [0.5, 0.5005, 13.9]]
    checks = reviewed({"columns": CENTRED["columns"], "rows": alike})
    cited = [abs(item["value"]) for check in checks.values() for item in check["evidence"]]
    assert max(cited) > 1e6, "the variance inflation of A and of B"
    assert not [check["reason"] for check in checks.values() if "e+" in check["reason"]], "2330952, not 2.33095e+06"


@pytest.mark.slow
def test_a_factor_at_three_settings_lets_the_runs_see_curvature_with_no_centre_run() -> None:
    noise = (0.1, -0.2, 0.05, 0.15, -0.1, 0.2, -0.05, 0.1, -0.15)
    grid = [[a, b, 10 + 2 * a + b + noise[at]] for at, (a, b) in enumerate(product((-1, 0, 1), repeat=2))]
    curvature = reviewed({"columns": CENTRED["columns"], "rows": grid})["curvature"]
    assert (curvature["status"], curvature["evidence"]) == ("ok", [])
    assert curvature["reason"].startswith("Some factor has three settings or more")


def test_a_fit_that_gave_part_of_what_was_asked_leaves_its_other_checks_to_a_reader() -> None:
    """A tool of a later release may give less: each rule takes what is there, and says when nothing is."""
    calls = rules.plan(rules.read(CENTRED))
    trace = {call["id"]: call | {"outcome": "ok", "output": {"effects": {"A": 4.05}}} for call in calls}
    checks = {check["id"]: check for check in rules.write(CENTRED, trace)["checks"]}
    for check in ("model", "residuals", "outliers", "balance"):
        assert (checks[check]["status"], checks[check]["evidence"]) == ("cannot_tell", []), check


def test_an_effect_is_cited_where_the_fit_holds_it_among_its_effects_or_as_a_coefficient() -> None:
    rows = [{"term": "Intercept", "coefficient": 10.0}, {"term": "A", "coefficient": 2.0}]
    assert rules._effect_key({"effects": {"A": 4.0}, "coefficients": rows}, "A") == ["effects", "A"]
    assert rules._effect_key({"coefficients": rows}, "A") == ["coefficients", 1, "coefficient"]


@pytest.mark.slow
def test_a_document_with_no_number_of_the_fits_is_told_that_none_was_placed() -> None:
    compared = reviewed(CENTRED, "The trial went well, and nobody was late.")["data_as_analyzed"]
    assert compared["status"] == "cannot_tell"
    assert compared["reason"] == "No number of the document was placed among the numbers of these fits."


# --------------------------------------------------------------------------- a document's tables
def test_a_table_of_a_document_is_read_from_markdown_from_a_word_file_and_from_a_sheet() -> None:
    document = "| Term | Effect |\n|---|---:|\n| A | 1.5 |\n\nTerm | Effect\nA | 1.5\nB | 2\n\nx\ty\n1\t2"
    tables = rules._tables(document)
    assert [header for header, _, _ in tables] == [["Term", "Effect"], ["Term", "Effect"], ["x", "y"]]
    assert tables[0][1] == [("A | 1.5", ["A", "1.5"])], "a row as the review quotes it, and its cells"
    assert [cells for _, cells in tables[1][1]] == [["A", "1.5"], ["B", "2"]]
    assert rules._tables("One line | with a bar\n\nNo table.") == []


def fitted(document: str) -> list[dict[str, Any]]:
    """Return the claims the rules make of a document about one fit: effects of 3 and -1, and their coefficients."""
    runs = rules.read(
        small(columns=[{"name": n, "role": r} for n, r in (("A", "factor"), ("B", "factor"), ("y", "response"))])
    )
    rows = [{"term": "A", "coefficient": 1.5, "std_error": 0.25}, {"term": "B", "coefficient": -0.5, "std_error": 0.25}]
    fit = {"effects": {"A": 3.0, "B": -1.0}, "coefficients": rows, "model_summary": {"r_squared": 0.9}}
    return rules.claims(document, {"y": [("T3", fit)]}, runs)


def test_a_coefficient_printed_as_an_effect_is_explained_and_is_no_error() -> None:
    claims = fitted("Term | Effect\nA | 1.5\nB | -0.5\nC | 7\nA | n/a")
    assert [(c["id"], c["status"], c.get("cause")) for c in claims] == [
        (at, "differs", "method") for at in ("C1", "C2")
    ]
    assert {c["note"] for c in claims} == {"Each of the 2 effects is half the fit's. Check that the report says so."}
    mixed = fitted("Term | Effect\nA | 1.5\nB | -1.0")
    assert (mixed[0]["cause"], mixed[1]["status"]) == ("unexplained", "reproduced"), "one of two is no column of halves"
    assert claims[0]["recomputed"] == {"value": 3.0, "call": "T3", "key": ["effects", "A"], "data": "D1"}


def test_a_number_in_a_sentence_is_a_claim_only_when_the_sentence_names_what_it_is() -> None:
    claims = fitted("The R-squared is 0.90. We made 3 runs a day. The effect of A is 3.0, in 0.9 hours.")
    assert [(c["quantity"], c["recomputed"]["value"]) for c in claims] == [
        ("r squared of y", 0.9),
        ("Effect of A on y", 3.0),
    ]
    assert all(c["status"] == "reproduced" for c in claims)


def test_the_name_of_a_factor_is_a_word_of_the_sentence_that_gives_its_effect() -> None:
    assert [c["quantity"] for c in fitted("The effect of A was 3.0.")] == ["Effect of A on y"]
    assert fitted("The effect of Agitation was 3.0.") == []


def test_a_power_is_not_read_as_its_base_or_its_exponent() -> None:
    assert rules.NUMBER.findall("10^4 mm^2, 1.5 x 10^-3 and 3.0, not 2^5") == ["1.5", "3.0"]
    assert rules.NUMBER.findall("p = 0.03^*, 0.04^† and 7.2^b") == ["0.03", "0.04"], "a mark on a number is no power"
    claims = fitted("The effect of A is 3^4 at most. The effect of B is 10^-1. R^2 is 0.90.")
    assert [(c["quantity"], c["recomputed"]["value"]) for c in claims] == [("r squared of y", 0.9)]


def test_a_column_of_coefficients_is_compared_and_a_term_the_fit_lacks_is_no_claim() -> None:
    claims = fitted("Term | Estimate | Std. error\nA | 1.5 | 0.25\nB | -0.5 | 0.4\nA x B | 2.0 | 0.25")
    assert [(c["quantity"], c["status"]) for c in claims] == [
        ("Coefficient of A on y", "reproduced"),
        ("Std error of A on y", "reproduced"),
        ("Coefficient of B on y", "reproduced"),
        ("Std error of B on y", "differs"),
    ], "the fit has no term A x B: nothing to compare its row with"
    assert (claims[3]["cause"], claims[3]["recomputed"]["value"]) == ("unexplained", 0.25)


def test_a_table_of_effects_is_compared_only_when_it_says_which_response_it_is_of() -> None:
    runs = rules.read(small(columns=columns(A="factor", y="response", z="response"), rows=[[-1, 1, 5], [1, 4, 5]] * 2))
    fits = {name: [(call, {"effects": {"A": size}})] for name, call, size in (("y", "T2", 3.0), ("z", "T3", 0.0))}
    assert rules.claims("Term | Effect\nA | 3.0", fits, runs) == [], "two responses, and the table names neither"
    named = rules.claims("Term | Effect on z\nA | 0.0", fits, runs)
    assert [(c["quantity"], c["recomputed"]["call"]) for c in named] == [("Effect of A on z", "T3")]


def test_a_long_sentence_is_quoted_around_its_number() -> None:
    sentence = "After " + "many words " * 40 + "the R-squared is 0.90."
    (claim,) = fitted(sentence)
    quoted = claim["stated"]["text"]
    assert len(quoted) <= rules.QUOTED_MOST
    assert quoted in sentence, "the checker holds a quotation to the document's own words"
    assert quoted.endswith("the R-squared is 0.90.")


# --------------------------------------------------------------------------- the command
@pytest.mark.slow
def test_the_command_says_how_it_is_used_and_writes_the_review_and_its_trace(tmp_path: Path, capsys) -> None:
    assert rules.main([]) == 1
    assert "python -m process_improve.review rules TABLE REVIEW TRACE [DOCUMENT]" in capsys.readouterr().out
    table, review, trace, report = (
        tmp_path / name for name in ("table.json", "review.json", "trace.jsonl", "report.md")
    )
    table.write_text(json.dumps(CENTRED), encoding="utf-8")
    report.write_text("The trial went well.", encoding="utf-8")
    assert rules.main([str(table), str(review), str(trace), str(report)]) == 0
    assert capsys.readouterr().out == f"Wrote {review} and {trace}: 3 calls.\n"
    document = rules.document_of(CENTRED, "The trial went well.")
    passed, said = schema.checked(review.read_text(encoding="utf-8"), schema.load_trace(trace), document)
    assert passed, said


@pytest.mark.slow
def test_the_command_writes_a_review_and_a_trace_that_check_passes(tmp_path: Path) -> None:
    table, review, trace = (tmp_path / name for name in ("table.json", "review.json", "trace.jsonl"))
    table.write_text(json.dumps(table_of("milk-powder")), encoding="utf-8")
    run = [sys.executable, "-m", "process_improve.review"]
    wrote = subprocess.run(  # noqa: S603 - this interpreter, and files of the test's own
        [*run, "rules", str(table), str(review), str(trace)], capture_output=True, encoding="locale", check=False
    )
    assert wrote.returncode == 0, wrote.stderr
    assert "2 calls" in wrote.stdout
    document = tmp_path / "table.txt"
    document.write_text(rules.text_of(table_of("milk-powder")), encoding="utf-8")
    checked = subprocess.run(  # noqa: S603
        [*run, "check", str(review), str(trace), str(document)], capture_output=True, encoding="locale", check=False
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert checked.stdout.startswith("OK")
