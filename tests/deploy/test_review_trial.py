"""``scripts/review_trial.py``: a review made in one process, as the site makes one, and counted.

The script joins the review relay and the review page's Python, and asks a real language model. Here the model is
the stand-in of ``_relay.py``, which answers with the calls and the review of a stored example: so the tools run,
the checker checks, the relay counts, and nothing costs anything.
"""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING

import pytest

from tests.deploy._relay import Model, says, use
from tests.web._support import ROOT, load_module

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

trial = load_module("review_trial", ROOT / "scripts" / "review_trial.py")

#: What the stand-in says each answer cost: 100 tokens read and 50 written, at the relay's prices.
ANSWER_DOLLARS = (100 * trial.relay.PRICE["input_tokens"] + 50 * trial.relay.PRICE["output_tokens"]) / 1e6


@pytest.fixture
def model() -> Iterator[Model]:
    with Model() as running:
        threading.Thread(target=running.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        yield running
        running.shutdown()


def asks(folder: Path) -> list[dict]:
    """Return a reviewer's answers that make a stored example's review: each of its calls, then the check."""
    calls = [json.loads(line) for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines() if line]
    review = json.loads((folder / "review.json").read_text(encoding="utf-8"))
    return [
        *(says(use("call", tool=call["tool"], input=call["input"])) for call in calls),
        says(use("check", review=review)),
    ]


@pytest.mark.slow
def test_the_stored_examples_are_reviewed_kept_and_counted(model, tmp_path, capsys) -> None:
    folders = trial.examples()
    assert [folder.name for folder in folders] == ["milk-powder", "moulded-cover", "seal-strength"]
    for folder in folders:
        model.script += asks(folder)
    asked = len(model.script)

    assert trial.main(["--out", str(tmp_path)], model=model.client()) == 0
    counted = json.loads((tmp_path / "trial.json").read_text(encoding="utf-8"))
    assert [(each["report"], each["ended"]) for each in counted] == [(folder.name, "passed") for folder in folders]
    assert sum(each["turns"] for each in counted) == asked, "every answer of the model is a turn"
    assert sum(each["dollars"] for each in counted) == pytest.approx(asked * ANSWER_DOLLARS, abs=1e-3)
    for each, folder in zip(counted, folders, strict=True):
        stored = [
            json.loads(line) for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines() if line
        ]
        steps = [(step["name"], step.get("tool"), step["outcome"]) for step in each["steps"]]
        assert steps == [*(("call", call["tool"], "ok") for call in stored), ("check", None, "passed")]
        assert each["characters"] == len((folder / "report.md").read_text(encoding="utf-8"))
        assert each["wall_seconds"] >= 0

        kept = tmp_path / folder.name
        assert not (kept / "refused.txt").exists(), "the checker refused no review"
        assert (kept / "sent.txt").read_text(encoding="utf-8") == (folder / "report.md").read_text(encoding="utf-8")
        assert len((kept / "calls.jsonl").read_text(encoding="utf-8").splitlines()) == len(stored)
        assert json.loads((kept / "review.json").read_text(encoding="utf-8"))["title"]
        page = (kept / "review.html").read_text(encoding="utf-8")
        assert page.startswith("<!DOCTYPE html>")
        assert "https://factori.al/#c=" in page, "the review's link to its runs"

    # The counts hold no word of a report: the model's first message is the only place its text went.
    assert "pouch" in (tmp_path / "seal-strength" / "sent.txt").read_text(encoding="utf-8")
    assert "pouch" not in (tmp_path / "trial.json").read_text(encoding="utf-8")
    said = capsys.readouterr().out
    assert f"total: {asked * ANSWER_DOLLARS:.2f} dollars for 3 reviews" in said
    assert "analyze_experiment" in said, "each tool's calls, time and outcomes"


def test_a_turn_the_model_did_not_answer_is_asked_again_and_a_review_that_stops_is_said(
    model, tmp_path, capsys
) -> None:
    report = tmp_path / "My report.md"
    report.write_text((trial.examples()[2] / "report.md").read_text(encoding="utf-8"), encoding="utf-8")
    model.script += [500, says({"type": "text", "text": "I cannot review this."}, stop="end_turn")]
    waited: list[float] = []

    code = trial.main([str(report), "--out", str(tmp_path / "out")], model=model.client(), pause=waited.append)
    assert code == 1, "a review that did not pass"
    assert waited == [trial.AGAIN[0]]
    [counted] = json.loads((tmp_path / "out" / "trial.json").read_text(encoding="utf-8"))
    assert (counted["report"], counted["ended"], counted["turns"], counted["steps"]) == ("My report", "stopped", 1, [])
    assert sorted(path.name for path in (tmp_path / "out" / "My report").iterdir()) == ["calls.jsonl", "sent.txt"]
    assert "The reviewer stopped before its review passed the checker." in capsys.readouterr().out


def test_what_the_checker_refused_is_said_and_kept(model, tmp_path, capsys) -> None:
    """Each refused review costs the whole review again, so a trial says why the checker refused it."""
    folder = trial.examples()[0]
    *calls, passes = asks(folder)
    review = json.loads((folder / "review.json").read_text(encoding="utf-8"))
    unfit = {key: value for key, value in review.items() if key not in ("title", "summary", "findings", "checks")}
    model.script += [*calls, says(use("check", review=unfit)), passes]

    assert trial.main([str(folder / "report.md"), "--out", str(tmp_path)], model=model.client()) == 0
    [counted] = json.loads((tmp_path / "trial.json").read_text(encoding="utf-8"))
    assert [step["outcome"] for step in counted["steps"] if step["name"] == "check"] == ["failed", "passed"]
    kept = (tmp_path / folder.name / "refused.txt").read_text(encoding="utf-8").splitlines()
    assert kept[:2] == ["--- refused review 1", "the review does not fit the structure:"]
    assert sorted(kept[2:]) == [f"{name}: Field required" for name in ("checks", "findings", "summary", "title")]
    said = capsys.readouterr().out
    shown = [line.strip() for line in said.splitlines() if line.startswith(" " * 8)]
    assert shown == [*kept[1:4], "... and 2 more lines"], "the first lines of the refusal, under its row"


def test_a_model_that_never_answers_leaves_the_report_unreviewed(model, tmp_path, capsys) -> None:
    model.script += [500] * (len(trial.AGAIN) + 1)
    code = trial.main(
        ["--out", str(tmp_path), str(trial.examples()[0] / "report.md")], model=model.client(), pause=lambda _: None
    )
    assert code == 1
    assert json.loads((tmp_path / "trial.json").read_text(encoding="utf-8")) == []
    assert "not reviewed: the language model did not answer" in capsys.readouterr().out


def test_a_file_that_is_not_a_report_is_not_sent(model, tmp_path, capsys) -> None:
    short = tmp_path / "notes.txt"
    short.write_text("Too short to be one.", encoding="utf-8")
    assert trial.main([str(short), "--out", str(tmp_path / "out")], model=model.client()) == 1
    assert model.requests == []
    assert "notes.txt: not reviewed." in capsys.readouterr().out


def test_a_run_stops_taking_reports_once_it_has_spent_its_dollars(model, tmp_path, capsys) -> None:
    first, second = trial.examples()[:2]
    model.script += [says(stop="end_turn")]
    paths = [str(first / "report.md"), str(second / "report.md")]
    assert trial.main([*paths, "--out", str(tmp_path), "--dollars", str(ANSWER_DOLLARS / 2)], model=model.client()) == 1
    assert len(model.requests) == 1
    assert f"{second.name}: not reviewed. The run has spent its 0.00 dollars." in capsys.readouterr().out
