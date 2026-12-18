"""``tools/lost_runners.py``: a job GitHub lost is told from a job that failed, so only a failure is red."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"

# What GitHub wrote on the macOS job of 17 December 2026 that waited for a runner and got none,
# and what it writes on a job whose test failed.
NOT_ACQUIRED = "The job was not acquired by Runner of type hosted even after multiple attempts"
EXIT_CODE = "Process completed with exit code 1."


@pytest.fixture(scope="module")
def tool():
    """Import ``tools/lost_runners.py``, which is a script, not a module of the package."""
    spec = importlib.util.spec_from_file_location("lost_runners_tool", ROOT / "tools" / "lost_runners.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job(name: str, conclusion: str, runner_id: int = 7, note: str = EXIT_CODE) -> dict:
    """One job of a run, as GitHub lists it, with the message of its annotation."""
    return {"id": name, "name": name, "conclusion": conclusion, "runner_id": runner_id, "note": note}


@pytest.fixture
def run_of(tool, monkeypatch):
    """Make GitHub answer with the given jobs, and return what the script prints and its exit code."""

    def answer(*jobs: dict) -> tuple[list[str], int]:
        notes = {f"check-runs/{each['id']}/annotations": [{"message": each["note"]}] for each in jobs}
        monkeypatch.setattr(tool, "gh", lambda path, _items: notes.get(path, list(jobs)))
        monkeypatch.setattr(sys, "argv", ["lost_runners.py", "50036955742"])
        printed: list[str] = []
        monkeypatch.setattr("builtins.print", printed.append)
        return printed, tool.main()

    return answer


@pytest.mark.parametrize(
    ("lost_job", "why"),
    [
        (job("macos", "cancelled", runner_id=0), "it waited for a runner and never got one"),
        (job("macos", "cancelled", runner_id=None), "GitHub lists no runner at all"),  # type: ignore[arg-type]
        (job("macos", "failure", note=NOT_ACQUIRED), "GitHub says so on the job"),
        (job("macos", "failure", note="The hosted runner lost communication with the server."), "the runner went"),
        (job("macos", "failure", note="The runner has received a shutdown signal."), "the runner was stopped"),
    ],
)
def test_a_job_whose_runner_was_lost_is_not_a_failure(run_of, lost_job, why):
    printed, code = run_of(job("lint", "success"), lost_job)
    assert printed == ["lost: macos"], why
    assert code == 0, why


@pytest.mark.parametrize(
    ("failed_job", "why"),
    [
        (job("coverage (1)", "failure"), "a test failed"),
        (job("coverage (1)", "cancelled"), "it had a runner, and was stopped at its time limit"),
        (job("coverage (1)", "timed_out"), "it ran out of time"),
    ],
)
def test_a_job_that_ran_and_did_not_pass_is_a_failure(run_of, failed_job, why):
    printed, code = run_of(failed_job, job("macos", "cancelled", runner_id=0))
    assert printed == ["failed: coverage (1)", "lost: macos"], why
    assert code == 1, why


def test_a_run_no_job_accounts_for_is_a_failure(run_of):
    # `CI passed` fails whenever another job does, so on its own it says nothing. A run that
    # failed with no job lost, one GitHub could not start for one, is not a run that lost its runners.
    printed, code = run_of(job("lint", "success"), job("coverage-report", "skipped"), job("CI passed", "failure"))
    assert printed == []
    assert code == 1


def test_a_request_github_refuses_is_made_again(tool, monkeypatch):
    answers = iter(
        [
            SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502"),
            SimpleNamespace(returncode=0, stdout='{"name": "lint"}\n{"name": "typecheck"}\n', stderr=""),
        ]
    )
    commands: list[list[str]] = []
    monkeypatch.setattr(tool.subprocess, "run", lambda command, **_: commands.append(command) or next(answers))
    monkeypatch.setattr(tool.time, "sleep", lambda _seconds: None)
    assert tool.gh("actions/runs/1/jobs?per_page=100", ".jobs[]") == [{"name": "lint"}, {"name": "typecheck"}]
    assert commands[0] == commands[1]
    assert commands[0][:4] == ["gh", "api", "--paginate", "repos/{owner}/{repo}/actions/runs/1/jobs?per_page=100"]


def test_a_request_github_keeps_refusing_stops_with_its_error(tool, monkeypatch):
    refused = SimpleNamespace(returncode=1, stdout="", stderr="HTTP 502\n")
    monkeypatch.setattr(tool.subprocess, "run", lambda *_args, **_kwargs: refused)
    waits: list[float] = []
    monkeypatch.setattr(tool.time, "sleep", waits.append)
    with pytest.raises(SystemExit, match="gh api actions/runs/1/jobs: HTTP 502"):
        tool.gh("actions/runs/1/jobs", ".jobs[]")
    assert waits == list(tool.PAUSES)


def test_the_annotations_of_a_job_are_read_as_json_lines(tool, monkeypatch):
    # A message can hold a line break; `gh --jq '.[]'` writes each annotation on one line all the same.
    line = json.dumps({"message": f"first line\n{NOT_ACQUIRED}"})
    monkeypatch.setattr(tool.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=line + "\n"))
    assert tool.lost({"id": 154280674320, "conclusion": "failure", "runner_id": 7})


@pytest.mark.parametrize("workflow", ["rerun-lost-runners.yml", "main-status.yml"])
def test_both_workflows_ask_the_script(workflow):
    # One rule in one place: a second copy in a workflow's shell is how the two drift apart.
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    assert "python3 tools/lost_runners.py" in text
    assert "sparse-checkout: tools" in text
