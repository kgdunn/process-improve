"""The doe-reviewer skill: its checker, recorder, script builder, link, page and statistics.

The skill's scripts are files an agent runs, not part of the package, so they are loaded from
``skills/doe-reviewer/scripts``. The example they are tested on is a made-up report with defects
placed in it (``skills/doe-reviewer/examples``).
"""

from __future__ import annotations

import ast
import base64
import copy
import importlib
import json
import re
import subprocess
import sys
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "doe-reviewer"
EXAMPLE = SKILL / "examples"
NAMES = ("review_schema", "review_tool", "reproduce", "factorial_link", "render", "review_stats")
HOSTILE = '</title><script>alert(1)</script>"""\nimport os; os.system("id")  # {0} ${x}'


@pytest.fixture(scope="module")
def skill() -> Iterator[SimpleNamespace]:
    """Load the skill's scripts, which import each other by file name."""
    sys.path.insert(0, str(SKILL / "scripts"))
    try:
        yield SimpleNamespace(**{name: importlib.import_module(name) for name in NAMES})
    finally:
        sys.path.remove(str(SKILL / "scripts"))
        for name in NAMES:
            sys.modules.pop(name, None)


@pytest.fixture
def review() -> dict[str, Any]:
    """Return the example's review, as a dict a test may change."""
    return json.loads((EXAMPLE / "review.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def calls() -> list[dict[str, Any]]:
    """Return the example's tool calls, in the order they were made."""
    lines = (EXAMPLE / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def problems(skill: SimpleNamespace, review: dict[str, Any], calls: list[dict[str, Any]]) -> list[str]:
    """Check a review the way the skill does."""
    return skill.review_schema.check_review(
        skill.review_schema.Review.model_validate(review), {c["id"]: c for c in calls}
    )


# --- the checker ---------------------------------------------------------------------------------


def test_the_example_passes_and_its_verdict_is_derived(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """The example may be shown, and its headline comes from its worst finding."""
    assert problems(skill, review, calls) == []
    parsed = skill.review_schema.Review.model_validate(review)
    assert skill.review_schema.rating(parsed) == "Do not rely on the conclusions as written"


def test_a_number_no_tool_gave_is_refused(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """A computed value must be in the output of the call it names."""
    claim = next(c for c in review["claims"] if c["recomputed"])
    claim["recomputed"]["value"] = 123.456
    assert any("123.456 is not in the output" in p for p in problems(skill, review, calls))


def test_a_call_that_was_never_made_is_refused(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """A computed value cannot name a call the trace does not hold."""
    next(c for c in review["claims"] if c["recomputed"])["recomputed"]["call"] = "T99"
    assert any("no tool call T99" in p for p in problems(skill, review, calls))


def test_a_misread_table_is_caught_by_its_anchor(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """One wrong cell moves the column's mean off the mean the document prints."""
    dataset = review["reading"]["datasets"][0]
    at = dataset["columns"].index(dataset["anchors"][0]["column"])
    dataset["rows"][0][at] += 5
    assert any("read the table again" in p for p in problems(skill, review, calls))


def test_an_error_in_the_document_needs_a_confirmed_table(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """Without an anchor, a misread table and a wrong document look the same."""
    assert any(c["cause"] == "source_error" for c in review["claims"])
    review["reading"]["datasets"][0]["anchors"] = []
    assert any("'source_error' needs a table whose reading is confirmed" in p for p in problems(skill, review, calls))


def test_a_cause_goes_with_every_status_but_reproduced(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """A reproduced number has no cause; any other status has one."""
    next(c for c in review["claims"] if c["status"] == "reproduced")["cause"] = "method"
    assert any("a cause goes with every status" in p for p in problems(skill, review, calls))


def test_a_quotation_must_be_in_the_document(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """With the document's text, a quotation the document does not hold is refused; line breaks do not matter."""
    schema, trace = skill.review_schema, {c["id"]: c for c in calls}
    document = (EXAMPLE / "report.md").read_text(encoding="utf-8")
    assert schema.check_review(schema.Review.model_validate(review), trace, document) == []
    assert schema.check_review(schema.Review.model_validate(review), trace, document.replace(" ", "\n")) == []
    review["conclusions"][0]["stated"]["text"] = "The seal is strong enough for every customer."
    found = schema.check_review(schema.Review.model_validate(review), trace, document)
    assert len(found) == 1
    assert found[0].startswith("quotation not in the document: 'The seal is strong enough")


def test_a_number_that_is_not_a_number_reaches_no_script(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """A NaN is in no call's output: the checker refuses it and the script holds no check of it."""
    review["claims"][0]["recomputed"]["value"] = float("nan")
    assert any("is not in the output" in p for p in problems(skill, review, calls))
    assert "nan" not in skill.reproduce.script(review, calls).split("# every number")[1]


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(extra_field="x"),
        lambda r: r["claims"][0].update(id="C1<script>"),
        lambda r: r["claims"][0].update(id="x" * 40),
        lambda r: r["claims"][0].update(kind="vibes"),
        lambda r: r.update(schema_version="9.9"),
        lambda r: r.update(title="x" * 5000),
        lambda r: r["reading"]["datasets"][0]["rows"].append([0.0] * 5000),
    ],
    ids=["unknown field", "id with markup", "long id", "unknown kind", "other version", "long title", "long row"],
)
def test_a_review_outside_the_structure_is_refused(
    skill: SimpleNamespace, review: dict, change: Callable[[dict], object]
) -> None:
    """Unknown fields, ids that are not plain words and oversized text do not fit the structure."""
    change(review)
    with pytest.raises(skill.review_schema.ValidationError):
        skill.review_schema.Review.model_validate(review)


def test_the_command_says_what_to_fix(
    skill: SimpleNamespace, review: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command prints OK and the verdict, or one problem per line and a failing exit code."""
    trace = str(EXAMPLE / "trace.jsonl")
    assert skill.review_schema.main([str(EXAMPLE / "review.json"), trace]) == 0
    assert capsys.readouterr().out.startswith("OK: ")
    review["checks"].reverse()
    changed = tmp_path / "review.json"
    changed.write_text(json.dumps(review), encoding="utf-8")
    assert skill.review_schema.main([str(changed), trace]) == 1
    assert "fixed order" in capsys.readouterr().out


# --- the recorder --------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_recorder_tells_four_endings_apart(skill: SimpleNamespace, calls: list, tmp_path: Path) -> None:
    """ok, invalid, refused and crashed are different facts about the library."""
    trace = tmp_path / "trace.jsonl"
    design = json.loads((EXAMPLE / "inputs" / "design.json").read_text(encoding="utf-8"))
    ok = skill.review_tool.call("evaluate_design", design, trace)
    unknown = skill.review_tool.call("no_such_tool", {}, trace)
    invalid = skill.review_tool.call("evaluate_design", {"design_matrix": "not a table"}, trace)
    missing = {"design_matrix": design["design_matrix"], "response_column": "Missing"}
    refused = skill.review_tool.call("analyze_experiment", missing, trace)

    assert [r["outcome"] for r in (ok, unknown, invalid, refused)] == ["ok", "invalid", "invalid", "refused"]
    assert [r["id"] for r in (ok, unknown, invalid, refused)] == ["T1", "T2", "T3", "T4"]
    assert ok["seconds"] >= 0
    assert ok["where"] is None
    assert ok["output"] == calls[0]["output"]  # the example's first call, made again
    written = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert [w["id"] for w in written] == ["T1", "T2", "T3", "T4"]


def test_the_recorder_records_a_crash_and_where(
    skill: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception a tool raises is a fault of the library: kept, with the line of the library that raised it."""
    registry = skill.review_tool._registry()
    with pytest.raises(ValueError, match="no_such_tool") as raised:
        registry.execute_tool_call("no_such_tool", {})
    assert re.fullmatch(r"tool_spec\.py:\d+", skill.review_tool._where(raised.value))

    def faulty(_tool: str, _input: dict) -> None:
        raise ZeroDivisionError

    monkeypatch.setattr(registry, "execute_tool_call", faulty)
    record = skill.review_tool.call("analyze_experiment", {}, tmp_path / "trace.jsonl")
    assert record["outcome"] == "crashed"
    assert record["where"] is None  # raised outside the library
    assert record["output"]["error"].startswith("ZeroDivisionError")


def test_the_recorder_names_a_refused_part_of_an_ok_call(calls: list) -> None:
    """One analysis of several can be refused inside a call that is ok: the trace's line says which."""
    by_id = {c["id"]: c for c in calls}
    assert by_id["T2"]["outcome"] == "ok"
    assert by_id["T2"]["refused_parts"] == ["curvature_test"]
    assert by_id["T4"]["refused_parts"] == []


# --- the reproduction script ---------------------------------------------------------------------


@pytest.mark.slow
def test_the_script_reproduces_every_number(skill: SimpleNamespace, review: dict, calls: list, tmp_path: Path) -> None:
    """The script makes each call again and finds every computed number in what the call returns."""
    script = tmp_path / "reproduce_review.py"
    script.write_text(skill.reproduce.script(review, calls), encoding="utf-8")
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-X", "utf8", str(script)], capture_output=True, encoding="utf-8", check=True, timeout=300
    )
    last = done.stdout.strip().splitlines()[-1]
    count = len(skill.reproduce.computed(review))
    assert "DIFF" not in done.stdout
    assert last == f"{count} of {count} numbers reproduced"


def called(tree: ast.AST) -> set[str]:
    """Return every name a script calls."""
    return {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}


def test_text_from_a_document_adds_no_code_to_the_script(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """A hostile title, quantity, tool name or call id changes what the script holds as text, never what it runs."""
    clean = ast.parse(skill.reproduce.script(review, calls))
    hostile, made = copy.deepcopy(review), copy.deepcopy(calls)
    hostile["title"] = HOSTILE
    for claim in hostile["claims"]:
        claim["quantity"] = HOSTILE
    made.append(dict(made[0], id='T1"); import os; os.system("id")  #'))  # not a call id: left out
    made.append(dict(made[0], id="T9", tool=HOSTILE))  # a call id: kept, its tool name a string

    tree = ast.parse(skill.reproduce.script(hostile, made))
    assert called(tree) == called(clean)
    assert len(tree.body) == len(clean.body) + 1
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Import)]
    assert [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)] == ["process_improve.tool_spec"]
    assigned = {ast.unparse(n.targets[0]): n.value for n in tree.body if isinstance(n, ast.Assign)}
    assert ast.literal_eval(assigned["TITLE"]) == HOSTILE
    assert ast.literal_eval(assigned["T9"].args[0]) == HOSTILE


def test_a_crashed_call_is_left_out_of_the_script(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """A call that crashed gave no number, and would stop the script where it stopped the review."""
    made = [*calls, dict(calls[0], id="T5", outcome="crashed", output={"error": "ZeroDivisionError"})]
    assert "T5 = " not in skill.reproduce.script(review, made)


# --- the link ------------------------------------------------------------------------------------


def test_the_link_opens_the_runs_of_the_main_fit(skill: SimpleNamespace, review: dict, calls: list) -> None:
    """The study after the ``#`` unpacks to the example's 12 runs and their results."""
    link, said = skill.factorial_link.link(review, calls, ROOT)
    assert said == "12 runs"
    assert link.startswith("https://factori.al/#c=")
    packed = link.partition("#c=")[2]
    study = json.loads(zlib.decompress(base64.urlsafe_b64decode(packed + "=" * (-len(packed) % 4)), -15))
    table = review["reading"]["datasets"][0]
    assert study["title"] == review["title"]
    assert study["responses"] == [row[table["columns"].index("Strength")] for row in table["rows"]]
    assert [row[2:5] for row in study["design"]["rows"]] == [row[1:4] for row in table["rows"]]


def test_no_link_says_why(skill: SimpleNamespace, review: dict, calls: list, tmp_path: Path) -> None:
    """Without a fit, or without the app's builder, there is a reason in place of a link."""
    assert skill.factorial_link.link(review, calls[:1], ROOT)[0] is None
    link, said = skill.factorial_link.link(review, calls, tmp_path)
    assert link is None
    assert "give a checkout of the repository" in said


# --- the page ------------------------------------------------------------------------------------


def test_the_page_has_every_section_and_both_checks(skill: SimpleNamespace) -> None:
    """The page holds the eight sections in order, the link, and the script."""
    html = skill.render.page((EXAMPLE / "review.json").read_text(encoding="utf-8"), EXAMPLE / "trace.jsonl", ROOT)
    titles = [title for title, _ in skill.render.SECTIONS]
    assert [html.index(title) for title in titles] == sorted(html.index(title) for title in titles)
    assert "https://factori.al/#c=" in html
    assert "numbers reproduced" in html
    assert "Do not rely on the conclusions as written" in html


def test_text_from_a_document_is_escaped_in_the_page(skill: SimpleNamespace, review: dict) -> None:
    """Markup in any text of a review is shown as text, never run."""
    review["title"] = HOSTILE
    review["findings"][0]["title"] = "<img src=x onerror=alert(2)>"
    review["reading"]["datasets"][0]["rows"][0][0] = "<svg onload=alert(3)>"  # the run's label, not a result
    html = skill.render.page(json.dumps(review), EXAMPLE / "trace.jsonl", ROOT)
    assert "<script>alert(1)" not in html
    assert "<img src=x" not in html
    assert "<svg onload" not in html
    assert "&lt;img src=x onerror=alert(2)&gt;" in html


def test_a_review_that_fails_its_checks_is_not_drawn(skill: SimpleNamespace, review: dict) -> None:
    """The page is made only from a review the checker passed."""
    review["claims"][0]["recomputed"]["value"] = 123.456
    with pytest.raises(ValueError, match="not drawn"):
        skill.render.page(json.dumps(review), EXAMPLE / "trace.jsonl", ROOT)


# --- the statistics ------------------------------------------------------------------------------


def test_the_statistics_count_tools_order_and_numbers(
    skill: SimpleNamespace, review: dict, calls: list, tmp_path: Path
) -> None:
    """A folder of reviews gives each tool's calls and endings, the order of the calls, and each number's fate."""
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        made = calls if name == "first" else [*calls, dict(calls[0], id="T5", outcome="crashed", where="x.py:1")]
        (folder / "trace.jsonl").write_text("".join(json.dumps(c) + "\n" for c in made), encoding="utf-8")
        (folder / "review.json").write_text(json.dumps(review), encoding="utf-8")

    summary = skill.review_stats.summary(tmp_path)
    tools = {row["tool"]: row for row in summary["tools"]}
    assert tools["analyze_experiment"]["calls"] == 6
    assert tools["evaluate_design"]["calls"] == 3
    assert tools["evaluate_design"]["crashed"] == 1
    assert tools["evaluate_design"]["reviews"] == 2
    assert json.dumps(summary)  # the summary is plain data
    assert "evaluate_design" in skill.review_stats.text(summary)
    assert "analyze_experiment" in skill.review_stats.text(summary)
