"""``web/review/bootstrap.py``, asked what the review page asks it, answered natively.

The page's Python runs one tool call at a time and then checks a review against the calls it made. The
recorder, the checker and the page that draws a review are the package's own reviewer
(``process_improve.review``), which the page's wheel carries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from process_improve.review import brief, schema
from tests.web._support import WEB, load_module

if TYPE_CHECKING:
    from types import ModuleType


@pytest.fixture(scope="module")
def glue() -> ModuleType:
    """Load the glue from its file, as the worker does."""
    return load_module("review_bootstrap", WEB / "review" / "bootstrap.py")


@pytest.fixture(scope="module")
def stored(build_script: ModuleType) -> dict[str, Any]:
    """Return what the build writes for the page: each tool's line, and the examples as they were stored."""
    return build_script.review_examples()


@pytest.fixture(scope="module")
def example(stored: dict[str, Any]) -> dict[str, Any]:
    """Return the stored example of a finished analysis, which the tests run again here."""
    return next(each for each in stored["examples"] if each["name"] == "seal-strength")


def ask(glue: ModuleType, fn: str, payload: dict) -> dict:
    """Call an entry point with a request, as the page does, and return its answer read back."""
    return json.loads(getattr(glue, fn)(json.dumps(payload)))


def made(glue: ModuleType, example: dict) -> list[dict]:
    """Make each call of the example, and return the trace's lines."""
    asked = [{key: call[key] for key in ("id", "tool", "input")} for call in example["calls"]]
    return [ask(glue, "api_call", call)["call"] for call in asked]


def test_every_tool_has_a_line_of_seven_to_ten_words(glue: ModuleType) -> None:
    tools = ask(glue, "api_tools", {})["tools"]
    assert [tool["name"] for tool in tools] == sorted(tool["name"] for tool in tools)
    # Tests of the registry add tools of their own to it, named for tests: they are no part of the package.
    tools = [tool for tool in tools if not tool["name"].startswith(("_", "test_"))]
    assert {tool["name"] for tool in tools} == set(glue.ABOUT), "a line for each tool of the package, and no other"
    lengths = {tool["name"]: len(tool["about"].split()) for tool in tools}
    assert {name: n for name, n in lengths.items() if not 7 <= n <= 10} == {}


@pytest.mark.slow
def test_a_call_returns_its_line_of_the_trace(glue: ModuleType, example: dict) -> None:
    lines = made(glue, example)
    assert [line["id"] for line in lines] == ["T1", "T2", "T3", "T4"]
    assert {line["outcome"] for line in lines} == {"ok"}
    assert all(isinstance(line["seconds"], float) and line["seconds"] >= 0 for line in lines)
    assert [line["refused_parts"] for line in lines] == [[], [], [], []]
    assert lines[0]["input"] == example["calls"][0]["input"]

    fit = example["calls"][1]
    corners = [run for run in fit["input"]["design_matrix"] if run["Temperature"] != 150]  # no centre runs
    asked = {"id": "T5", "tool": fit["tool"], "input": fit["input"] | {"design_matrix": corners}}
    line = ask(glue, "api_call", asked)["call"]
    assert (line["outcome"], line["refused_parts"]) == ("ok", ["curvature_test"]), "a part a tool refused is named"


@pytest.mark.slow
def test_a_review_is_checked_against_the_calls_made_here_and_drawn(glue: ModuleType, example: dict) -> None:
    lines = made(glue, example)
    report = ask(glue, "api_report", {**example, "calls": lines})
    assert report["ok"], report.get("error")
    assert report["rating"] == "Do not rely on the conclusions as written"
    assert report["html"].startswith("<!DOCTYPE html>")
    assert f'href="{example["link"].replace("&", "&amp;")}"' in report["html"]
    assert "numbers reproduced" in report["script"]

    changed = json.loads(json.dumps(example["review"]))
    changed["claims"][1]["recomputed"]["value"] = 123.456
    refused = ask(glue, "api_report", {**example, "review": changed, "calls": lines})
    assert not refused["ok"]
    assert "123.456 is not in the output" in refused["error"], "a number no call gave here stops the page"

    quoted = schema._quotations(schema.Review.model_validate(example["review"]))[0]
    misquoted = example["document"].replace(quoted, "")
    assert misquoted != example["document"]
    refused = ask(glue, "api_report", {**example, "calls": lines, "document": misquoted})
    assert not refused["ok"], "a quotation that is not in the document stops the page"


@pytest.mark.parametrize(
    ("fn", "payload", "reason"),
    [
        ("api_call", {"id": "X1", "tool": "evaluate_design", "input": {}}, "A call's id is T and a number"),
        ("api_call", {"id": "T1", "tool": "evaluate_design", "input": "a table"}, "gives its input as an object"),
        ("api_call", {"id": "T1", "tool": "evaluate_design"}, "input"),
        (
            "api_report",
            {"review": {}, "calls": [], "link": "javascript:alert(1)"},
            "links only to a study in Factorial",
        ),
        ("api_report", {"review": {}, "calls": [{}] * 201}, "at most 200 calls"),
        ("api_report", {"review": {}, "calls": []}, "validation error"),
    ],
)
def test_what_the_page_sends_is_checked(glue: ModuleType, fn: str, payload: dict, reason: str) -> None:
    answer = ask(glue, fn, payload)
    assert not answer["ok"]
    assert reason in answer["error"]


def test_a_request_must_be_an_object_of_a_size_the_page_sends(glue: ModuleType) -> None:
    assert "A request is a JSON object." in json.loads(glue.api_tools("[]"))["error"]
    assert "larger than the page sends" in json.loads(glue.api_call(" " * (glue.MAX_REQUEST + 1)))["error"]


def test_a_tool_that_is_unknown_or_refuses_is_a_row_not_an_error(glue: ModuleType) -> None:
    unknown = ask(glue, "api_call", {"id": "T1", "tool": "no_such_tool", "input": {}})
    assert unknown["ok"], "the call was made, and the table shows how it ended"
    assert unknown["call"]["outcome"] == "invalid"


def test_what_is_not_json_crosses_as_text_or_as_nothing(glue: ModuleType) -> None:
    cleaned = glue._clean({"a": float("nan"), "b": (1, float("inf")), 3: Path("x"), "c": None, "d": True})
    assert cleaned == {"a": None, "b": [1, None], "3": "x", "c": None, "d": True}


def test_the_build_stores_each_example_as_the_page_would_draw_it(
    build_script: ModuleType, glue: ModuleType, stored: dict, tmp_path: Path
) -> None:
    build_script.write_review(tmp_path)
    assert sorted(path.name for path in (tmp_path / "review").iterdir()) == ["examples.json", "reviewer.json"]
    reviewer = json.loads((tmp_path / "review" / "reviewer.json").read_text(encoding="utf-8"))
    assert reviewer == brief(), "what the server's reviewer is told: the package's own instructions, tools and words"
    written = json.loads((tmp_path / "review" / "examples.json").read_text(encoding="utf-8"))
    assert written == stored
    assert written["tools"] == ask(glue, "api_tools", {})["tools"], "each tool's line, with no Python started"

    states = [each["review"]["reading"]["state"] for each in written["examples"]]
    assert states == sorted(states, key=["plan_only", "data_no_analysis", "analysis_done"].index), "a plan comes first"
    folders = {path.parent.name for path in build_script.REVIEW_EXAMPLES.glob("*/review.json")}
    assert {each["name"] for each in written["examples"]} == folders
    for each in written["examples"]:
        assert set(each) == {"name", "document", "calls", "review", "link", "said", "stored"}
        assert each["link"].startswith("https://factori.al/#c="), "every example opens in Factorial"
        assert all({"id", "tool", "started", "seconds", "outcome", "input", "output"} <= set(c) for c in each["calls"])
        drawn = ask(glue, "api_report", {key: each[key] for key in ("review", "calls", "document", "link", "said")})
        assert {key: drawn[key] for key in ("html", "script", "rating", "title")} == each["stored"], (
            "the page's own code"
        )
