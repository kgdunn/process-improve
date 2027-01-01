"""Tests for scripts/doe_study.py: one agent session of the study of AI agents that design experiments."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from process_improve.experiments.benchmark import CASES

pytest.importorskip("anthropic")
ADHESION = next(case for case in CASES if case.name == "adhesion, DSD")
CENTRE = dict.fromkeys("ABCDEFGH", 0.0)


@pytest.fixture(scope="module")
def study() -> ModuleType:
    """Return the script, loaded as a module."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "doe_study.py"
    spec = importlib.util.spec_from_file_location("doe_study", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bench(study: ModuleType, tmp_path: Path, request: pytest.FixtureRequest):
    """Return a bench on the adhesion case, for the condition a test asks for, or general Python."""
    (tmp_path / "work").mkdir()
    lab = study.doe_lab.Lab(ADHESION, seed=0, budget=12, log=tmp_path / "lab.jsonl")
    return study.Bench(lab, tmp_path / "work", getattr(request, "param", "python"))


def _write(bench, rows: list[dict[str, float]], name: str = "round.csv") -> str:
    pd.DataFrame(rows).to_csv(bench.work / name, index=False)
    return name


def test_a_round_is_read_from_a_file_measured_and_kept_with_the_ones_before(bench) -> None:
    said = bench.make_runs(_write(bench, [CENTRE, {**CENTRE, "A": 1.0, "B": -1.0}]))
    assert "2 runs used, 10 left" in said
    bench.make_runs("/work/" + _write(bench, [CENTRE]))
    assert bench.rounds == [2, 1]
    every = pd.read_csv(bench.work / "runs.csv")
    assert list(every.columns) == [*"ABCDEFGH", "y"]
    assert len(every) == 3


@pytest.mark.parametrize("bench", ["one-factor"], indirect=True)
def test_one_factor_at_a_time_is_held_to(bench) -> None:
    both = bench.make_runs(_write(bench, [CENTRE, {**CENTRE, "A": 1.0, "B": 1.0}]))
    assert both.startswith("Refused, and not charged: A, B vary")
    assert bench.lab.runs == []
    bench.make_runs(_write(bench, [{**CENTRE, "A": level} for level in (-1.0, 0.0, 1.0)]))
    assert bench.rounds == [3]


def test_a_file_outside_the_work_folder_is_not_read_even_through_a_link(bench, tmp_path: Path) -> None:
    (tmp_path / "secret.csv").write_text("A\n1\n", encoding="utf-8")
    (bench.work / "link.csv").symlink_to(tmp_path / "secret.csv")
    for name in ("../secret.csv", "link.csv", str(tmp_path / "secret.csv"), "missing.csv"):
        assert "There is no file" in bench.make_runs(name)


def test_the_runs_so_far_are_not_written_through_a_link(bench, tmp_path: Path) -> None:
    (tmp_path / "other.txt").write_text("kept", encoding="utf-8")
    (bench.work / "runs.csv").symlink_to(tmp_path / "other.txt")
    bench.make_runs(_write(bench, [CENTRE]))
    assert (tmp_path / "other.txt").read_text(encoding="utf-8") == "kept"


def test_a_round_the_lab_refuses_is_not_charged(bench) -> None:
    assert "inside its range" in bench.make_runs(_write(bench, [{**CENTRE, "A": 2.0}]))
    assert bench.rounds == []


def test_an_answer_needs_a_number_for_every_factor(bench) -> None:
    assert "a number for every factor" in bench.answer('{"A": 1}', 100.0, "")
    assert not bench.answered
    bench.answer(json.dumps(CENTRE), 100.0, "done")
    assert bench.answered


def test_a_response_costs_what_each_kind_of_its_tokens_does(study: ModuleType) -> None:
    usage = SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=None,
    )
    assert study.dollars("claude-opus-5-6", usage) == pytest.approx(4.0 + 2.0 + 0.2)


@pytest.mark.parametrize(("cached", "times"), [(90_000, 1), (90_001, 5)])
def test_a_prompt_past_the_small_model_s_limit_costs_five_times_as_much(
    study: ModuleType, cached: int, times: int
) -> None:
    """The limit is on the whole prompt, read from the cache or not, and the answer's price goes up with it."""
    usage = SimpleNamespace(input_tokens=10_000, output_tokens=2_000, cache_read_input_tokens=cached)
    assert study.dollars("claude-haiku-5-5", usage) == pytest.approx(times * (0.001 + 0.001 + cached * 1e-8))


def test_the_workflow_offers_every_model_the_script_knows_the_price_of(study: ModuleType) -> None:
    workflow = (Path(study.__file__).parents[1] / ".github" / "workflows" / "doe-study.yml").read_text(encoding="utf-8")
    offered = re.search(r"options: \[(claude-[^\]]+)\]", workflow)
    assert offered is not None
    assert set(offered[1].split(", ")) == set(study.PRICES)


class _Runner:
    """The SDK's tool runner, as far as the session uses it: each message calls one tool before the next comes."""

    def __init__(self, tools: list[Any], script: list[tuple[str, dict[str, Any]]]) -> None:
        self.tools, self.script, self.closed = {tool.name: tool for tool in tools}, script, False

    def __iter__(self):
        usage = SimpleNamespace(input_tokens=0, output_tokens=50_000)  # one dollar
        for name, given in self.script:
            yield SimpleNamespace(usage=usage, stop_reason="tool_use")
            self.tools[name].call(given)
        yield SimpleNamespace(usage=usage, stop_reason="end_turn")

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("cap", "ended", "turns"), [(10.0, "answered", 3), (2.0, "dollars", 2)], ids=["to its answer", "to its limit"]
)
def test_a_session_runs_to_its_answer_or_to_its_limit(
    study: ModuleType, bench, tmp_path: Path, cap: float, ended: str, turns: int
) -> None:
    script = [
        ("make_runs", {"csv_file": _write(bench, [CENTRE])}),
        ("answer", {"settings": json.dumps(CENTRE), "predicted": 100.0, "summary": "the center"}),
    ]
    asked: dict[str, Any] = {}

    def tool_runner(**params) -> _Runner:
        asked.update(params, runner=_Runner(params["tools"], script))
        return asked["runner"]

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(tool_runner=tool_runner)))
    calls = tmp_path / "calls.jsonl"
    went = study.converse(client, bench, calls, model="claude-opus-5-6", effort="medium", cap=cap)
    assert (went["ended"], went["turns"], went["dollars"]) == (ended, turns, float(turns))
    assert asked["runner"].closed == (ended == "dollars")
    assert "150" not in asked["messages"][0]["content"], "the brief gives the lab's own budget"
    assert "sigma" not in asked["messages"][0]["content"]
    made = [json.loads(line)["tool"] for line in calls.read_text(encoding="utf-8").splitlines()]
    assert made == ["make_runs", "answer"][: turns - 1 if ended == "dollars" else 2]


def test_the_session_needs_its_key(study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOE_STUDY_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        study.main(["--condition", "tools", "--seed", "1", "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
