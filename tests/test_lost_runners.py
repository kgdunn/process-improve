"""``tools/lost_runners.py``: a runner GitHub lost is told from a job that failed, so only a failure is red."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
RUNS = "actions/workflows/run-tests.yml/runs"

# What GitHub wrote on the macOS job of 17 December 2026 that waited for a runner and got none,
# and what it writes on a job whose test failed.
NOT_ACQUIRED = "The job was not acquired by Runner of type hosted even after multiple attempts"
EXIT_CODE = "Process completed with exit code 1."
MACOS = "test (3.13, macos-latest, false, 1)"


@pytest.fixture(scope="module")
def tool():
    """Import ``tools/lost_runners.py``, which is a script, not a module of the package."""
    spec = importlib.util.spec_from_file_location("lost_runners_tool", ROOT / "tools" / "lost_runners.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job(name: str, conclusion: str = "failure", *, runner_id: int | None = 7, note: str = EXIT_CODE) -> dict:
    """One job of a run, as GitHub lists it, with the message of its annotation."""
    return {"id": f"id of {name}", "name": name, "conclusion": conclusion, "runner_id": runner_id, "note": note}


def no_runner(name: str = MACOS) -> dict:
    return job(name, "cancelled", runner_id=0, note=NOT_ACQUIRED)


def run(number: int, conclusion: str, *, event: str = "push", branch: str = "main", repository: int = 1) -> dict:
    """One run of the tests, as GitHub lists it; its id is ten times its number."""
    return {
        "id": number * 10,
        "run_number": number,
        "conclusion": conclusion,
        "event": event,
        "head_branch": branch,
        "head_repository": {"id": repository},
        "repository": {"id": 1},
    }


@pytest.fixture
def github(tool, monkeypatch):
    """Answer the script's requests from a dict, by the exact path asked for; return the dict."""
    pages: dict[str, list] = {}
    monkeypatch.setattr(tool, "gh", lambda path, _items, **_: pages[path])
    return pages


def jobs_of(github: dict, a_run: dict, *jobs: dict) -> None:
    """Give a run its jobs, and each job its annotation."""
    github[f"actions/runs/{a_run['id']}/jobs?per_page=100"] = list(jobs)
    for each in jobs:
        github[f"check-runs/{each['id']}/annotations?per_page=100"] = [{"message": each["note"]}]


@pytest.mark.parametrize(
    ("a_job", "how", "why"),
    [
        (no_runner(), "no runner", "it waited for a runner and never got one"),
        (job(MACOS, "cancelled", runner_id=None), "no runner", "GitHub lists no runner at all"),
        (job(MACOS, note=NOT_ACQUIRED), "runner lost", "GitHub says so on the job"),
        (job(MACOS, note="The hosted runner lost communication with the server."), "runner lost", "the runner went"),
        (job(MACOS, "cancelled", note="The runner has received a shutdown signal."), "runner lost", "it was stopped"),
        (job(MACOS), "failed", "a test failed"),
        (job(MACOS, "cancelled", note="The job has exceeded the maximum execution time"), "failed", "its time limit"),
        (job(MACOS, "timed_out"), "failed", "it ran out of time"),
    ],
)
def test_how_a_job_that_did_not_pass_ended(tool, github, a_job, how, why):
    jobs_of(github, run(1, "failure"), a_job)
    assert tool.sort(10) == {MACOS: how}, why


def test_the_gate_and_the_jobs_that_passed_or_were_skipped_are_left_out(tool, github):
    # `CI passed` fails whenever another job does, so beside that job it says nothing.
    jobs_of(github, run(1, "failure"), job("lint", "success"), job("docs", "skipped"), job(MACOS), job("CI passed"))
    assert tool.sort(10) == {MACOS: "failed"}


def test_the_gate_is_judged_when_it_alone_did_not_pass(tool, github):
    lost = job("CI passed", note="The hosted runner lost communication with the server.")
    jobs_of(github, run(1, "failure"), job("lint", "success"), job("coverage-report", "skipped"), lost)
    assert tool.sort(10) == {"CI passed": "runner lost"}


def test_a_job_s_name_is_printed_on_one_line(tool, github):
    # A pull request names its own jobs, and a line that starts with `::` is a command to the runner.
    jobs_of(github, run(1, "failure"), job("test\n::error::not a command"))
    assert list(tool.sort(10)) == ["test ::error::not a command"]


# --- rerun: should the run's failed jobs run again? ---


def test_jobs_that_lost_their_runner_run_again(tool, github):
    this = run(5, "failure", event="schedule")
    jobs_of(
        github, this, no_runner(), job("coverage (1)", note="The hosted runner lost communication with the server.")
    )
    github["actions/runs/50"] = [this]
    github[f"{RUNS}?branch=main&per_page=30"] = [this, run(4, "success")]
    assert tool.rerun("50") == 0


def test_a_gate_that_alone_lost_its_runner_runs_again(tool, github):
    this = run(5, "failure")
    jobs_of(github, this, job("lint", "success"), job("CI passed", note="lost communication with the server"))
    github["actions/runs/50"] = [this]
    github[f"{RUNS}?branch=main&per_page=30"] = [this]
    assert tool.rerun("50") == 0


@pytest.mark.parametrize(
    ("a_job", "repository", "code", "why"),
    [
        (job(MACOS, note="lost communication with the server"), 2, 1, "a step of the fork can write those words"),
        (job(MACOS, note="lost communication with the server"), None, 1, "the fork was deleted since"),
        (no_runner(), 2, 0, "a job with no runner ran no step of the fork"),
        (job(MACOS, note="lost communication with the server"), 1, 0, "a pull request of this repository"),
    ],
)
def test_a_pull_request_from_a_fork_runs_again_only_for_a_job_with_no_runner(
    tool, github, capsys, a_job, repository, code, why
):
    this = run(5, "failure", event="pull_request", branch="patch-1", repository=repository)
    if repository is None:
        this["head_repository"] = None
    jobs_of(github, this, a_job)
    github["actions/runs/50"] = [this]
    github[f"{RUNS}?branch=patch-1&per_page=30"] = [this]
    assert tool.rerun("50") == code, why
    assert ("only for a job with no runner" in capsys.readouterr().out) == bool(code)


@pytest.mark.parametrize(
    "jobs", [(no_runner(), job("lint")), (job("CI passed"),), ()], ids=["a job", "the gate", "none"]
)
def test_a_run_with_a_failure_or_with_no_job_to_account_for_it_is_left_as_it_is(tool, github, jobs):
    jobs_of(github, run(5, "failure"), *jobs)
    assert tool.rerun("50") == 1


@pytest.mark.parametrize(
    ("newer", "code", "why"),
    [
        (run(6, None), 1, "a newer run goes or waits on the branch: the re-run would get in its way"),
        (run(6, "success", event="schedule"), 1, "a push and the nightly run share main's group"),
        (run(6, "cancelled"), 0, "a newer run that was cancelled tests nothing"),
        (run(6, None, event="pull_request"), 0, "a pull request has a group of its own"),
        (run(6, None, repository=2), 0, "a fork's main branch is not this repository's"),
    ],
)
def test_a_run_that_a_newer_run_has_followed_is_left_as_it_is(tool, github, newer, code, why):
    this = run(5, "failure")
    jobs_of(github, this, no_runner())
    github["actions/runs/50"] = [this]
    github[f"{RUNS}?branch=main&per_page=30"] = [newer, this]
    assert tool.rerun("50") == code, why


def test_a_run_of_a_fork_that_was_deleted_since_is_no_newer_run_of_this_repository(tool, github):
    this, gone = run(5, "failure"), run(6, None, event="pull_request")
    gone["head_repository"] = None
    github[f"{RUNS}?branch=main&per_page=30"] = [gone, this]
    assert not tool.superseded(this)


def test_a_branch_s_name_is_quoted_in_the_request(tool, github):
    this = run(5, "failure", event="pull_request", branch="claude/a&b")
    github["actions/runs/50"] = [this]
    github[f"{RUNS}?branch=claude%2Fa%26b&per_page=30"] = [run(6, None, event="pull_request", branch="claude/a&b")]
    assert tool.superseded(this)


# --- badge: does a job fail on main? ---


def on_main(github: dict, *runs: tuple[dict, tuple[dict, ...]]) -> None:
    """Give main its runs of the tests, newest first, each with the jobs that did not pass."""
    github[f"{RUNS}?branch=main&status=completed&per_page=50"] = [a_run for a_run, _jobs in runs]
    for a_run, jobs in runs:
        jobs_of(github, a_run, *jobs)


def test_the_badge_is_green_when_the_latest_run_passed(tool, github):
    on_main(github, (run(9, "success"), ()), (run(8, "failure"), (job("lint"),)))
    assert tool.badge() == 0


def test_the_badge_is_red_when_a_job_of_the_latest_run_failed(tool, github):
    on_main(github, (run(9, "failure"), (no_runner(), job("lint"))), (run(8, "success"), ()))
    assert tool.badge() == 1


def test_a_job_with_no_runner_does_not_turn_the_badge_red(tool, github, capsys):
    # 17 December 2026: one macOS job waited for a runner and got none, and every other job passed.
    on_main(github, (run(9, "failure", event="schedule"), (no_runner(),)), (run(8, "success"), ()))
    assert tool.badge() == 0
    assert capsys.readouterr().out == f"run 90, no runner: {MACOS}\n"


def test_a_job_with_no_runner_does_not_hide_its_failure_in_the_run_before(tool, github, capsys):
    on_main(github, (run(9, "failure"), (no_runner(),)), (run(8, "failure"), (job(MACOS), job("lint"))))
    assert tool.badge() == 1
    # `lint` failed in the run before and passed in the latest run: it is not asked about again.
    assert capsys.readouterr().out == f"run 90, no runner: {MACOS}\nrun 80, failed: {MACOS}\n"


def test_a_job_with_no_runner_is_judged_by_the_latest_run_in_which_it_had_one(tool, github):
    older = (run(7, "failure"), (job(MACOS),))
    on_main(github, (run(9, "failure"), (no_runner(),)), (run(8, "failure"), (no_runner(), job("lint"))), older)
    assert tool.badge() == 1


def test_another_job_s_failure_in_the_run_before_is_not_this_job_s(tool, github):
    on_main(github, (run(9, "failure"), (no_runner(),)), (run(8, "failure"), (job("lint"),)))
    assert tool.badge() == 0


def test_a_runner_lost_in_the_middle_of_a_job_turns_the_badge_red(tool, github):
    # The job's own code can stop a runner, by using up its memory, so only a job that ran no code is let off.
    lost = job("coverage (1)", note="The hosted runner lost communication with the server.")
    on_main(github, (run(9, "failure"), (lost,)), (run(8, "success"), ()))
    assert tool.badge() == 1


@pytest.mark.parametrize(
    ("jobs", "says"),
    [((), "no job accounts for its failure"), ((job("CI passed"),), "run 90, failed: CI passed")],
    ids=["a run GitHub could not start has no job", "the gate alone failed: a job it needs was skipped"],
)
def test_a_run_no_other_job_accounts_for_turns_the_badge_red(tool, github, capsys, jobs, says):
    on_main(github, (run(9, "failure"), jobs), (run(8, "success"), ()))
    assert tool.badge() == 1
    assert says in capsys.readouterr().out


def test_the_badge_skips_cancelled_runs_and_the_runs_of_pull_requests(tool, github):
    cancelled = (run(9, "cancelled"), (job("lint"),))
    of_a_fork = (run(8, "failure", event="pull_request"), (job("lint"),))
    on_main(github, cancelled, of_a_fork, (run(7, "success"), ()))
    assert tool.badge() == 0


@pytest.mark.parametrize("runs", [(), ((run(9, "failure"), (no_runner(),)),)], ids=["no run", "no run with a runner"])
def test_the_badge_is_red_when_no_run_says_whether_the_jobs_pass(tool, github, runs):
    on_main(github, *runs)
    assert tool.badge() == 1


# --- gh: the requests to GitHub ---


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


def test_the_list_of_runs_is_asked_for_one_page_only(tool, monkeypatch):
    # Every page of main's runs is thousands of runs.
    commands: list[list[str]] = []
    done = SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(tool.subprocess, "run", lambda command, **_: commands.append(command) or done)
    assert tool.badge() == 1
    assert commands == [
        [
            "gh",
            "api",
            f"repos/{{owner}}/{{repo}}/{RUNS}?branch=main&status=completed&per_page=50",
            "--jq",
            ".workflow_runs[]",
        ]
    ]


def test_an_answer_is_one_json_value_for_each_line(tool, monkeypatch):
    # gh writes U+0085 as it is inside a text, and `str.splitlines` would split the line there.
    note = {"message": f"first line\n\u0085{NOT_ACQUIRED}"}
    done = SimpleNamespace(returncode=0, stdout=json.dumps(note, ensure_ascii=False) + "\n", stderr="")
    monkeypatch.setattr(tool.subprocess, "run", lambda *_args, **_kwargs: done)
    assert tool.gh("check-runs/1/annotations?per_page=100", ".[]") == [note]


# --- the two workflows ---


def workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("name", "command"),
    [
        (
            "rerun-lost-runners.yml",
            'if python3 tools/lost_runners.py rerun "$RUN"; then\n  gh run rerun "$RUN" --failed\n',
        ),
        ("main-status.yml", "python3 tools/lost_runners.py badge"),
    ],
)
def test_both_workflows_ask_the_default_branch_s_script(name, command):
    (job_,) = workflow(name)["jobs"].values()
    checkout, ask = job_["steps"]
    # No `ref`: a run of a pull request must never choose the script that may start runs.
    assert checkout == {"uses": "actions/checkout@v7", "with": {"sparse-checkout": "tools"}}
    assert command in ask["run"]
    assert "||" not in ask["run"]
    assert ask["env"]["GH_REPO"] == "${{ github.repository }}"


def test_a_run_is_run_again_three_times_at_most_and_only_when_it_failed():
    # Without the limit, a shortage of runners re-runs a run for as long as it lasts.
    (job_,) = workflow("rerun-lost-runners.yml")["jobs"].values()
    assert (
        job_["if"] == "github.event.workflow_run.conclusion == 'failure' && github.event.workflow_run.run_attempt <= 3"
    )


def test_the_gate_s_name_is_the_one_the_tests_workflow_gives_it(tool):
    assert workflow("run-tests.yml")["jobs"]["ci-passed"]["name"] == tool.GATE
