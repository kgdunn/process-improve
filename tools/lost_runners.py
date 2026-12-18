"""Tell a runner GitHub lost from a job that failed, in the runs of the tests.

GitHub's hosted runners are now and then lost, the macOS ones most often. A job waits for a
runner and never gets one: it ran no code, so it says nothing about the code. Or its runner
stops answering in the middle of the job, which the job's own code can also cause, by using
up the memory. No test failed in either case. Two workflows ask this script:

    python tools/lost_runners.py rerun <run id>   # rerun-lost-runners.yml
    python tools/lost_runners.py badge            # main-status.yml, the README's badge

``rerun`` exits 0 when the run's failed jobs should run again: each one lost its runner in one
of the two ways, and no newer run of the tests exists for the branch. On a pull request from a
fork, only a job that got no runner is let off. ``badge`` exits 1 when a
job fails on main. It judges each job by the latest run in which the job had a runner, so a job
that got none neither turns the badge red nor hides a failure of the run before.

Both print a line for each job they judged. Standard library and the ``gh`` command only;
``gh`` reads the repository from ``GH_REPO`` and its token from ``GH_TOKEN``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from urllib.parse import quote

#: What GitHub writes on a job whose runner it lost.
LOST = re.compile("lost communication with the server|runner has received a shutdown signal|was not acquired by Runner")
#: `CI passed` only gathers the other jobs, so it fails whenever one of them does: it is judged
#: only when it alone did not pass.
GATE = "CI passed"
#: Seconds to wait after each try of a request to GitHub; the last try is not followed by another.
PAUSES = (10, 30, 0)
#: How a job that did not pass ended.
NO_RUNNER, RUNNER_LOST, FAILED = "no runner", "runner lost", "failed"
#: The runs of the tests, newest first.
RUNS = "actions/workflows/run-tests.yml/runs"


def gh(path: str, items: str, *, every_page: bool = True) -> list[dict]:
    """Return the objects GitHub lists at a path of the repository; ``items`` is the jq filter that yields them."""
    pages = ["--paginate"] if every_page else []
    command = ["gh", "api", *pages, f"repos/{{owner}}/{{repo}}/{path}", "--jq", items]
    for pause in PAUSES:
        done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603 - no shell, our own arguments
        if done.returncode == 0:
            # Not `splitlines`: that also splits at U+0085, which gh writes as it is inside a text.
            return [json.loads(line) for line in done.stdout.split("\n") if line]
        time.sleep(pause)
    sys.exit(f"gh api {path}: {done.stderr.strip()}")


def kind(job: dict) -> str:
    """Return how a job that did not pass ended: with no runner, with its runner lost, or failed."""
    if job["conclusion"] == "cancelled" and not job.get("runner_id"):
        return NO_RUNNER  # GitHub gave up finding it a runner, so it ran no code
    notes = gh(f"check-runs/{job['id']}/annotations?per_page=100", ".[]")
    return RUNNER_LOST if any(LOST.search(note["message"]) for note in notes) else FAILED


def sort(run: int | str) -> dict[str, str]:
    """Return how each job of a run that did not pass ended, by the job's name."""
    jobs = gh(f"actions/runs/{run}/jobs?per_page=100", ".jobs[]")
    unpassed = [job for job in jobs if job["conclusion"] not in ("success", "skipped")]
    others = [job for job in unpassed if job["name"] != GATE]
    # On one line: a pull request names its own jobs.
    return {" ".join(job["name"].split()): kind(job) for job in others or unpassed}


def show(run: int | str, kinds: dict[str, str]) -> None:
    for job, how in kinds.items():
        print(f"run {run}, {how}: {job}")


def head(run: dict) -> int | None:
    """Return the id of the repository a run's commit is in; none for a fork that was deleted since."""
    return (run["head_repository"] or {}).get("id")


def from_fork(this: dict) -> bool:
    """Whether a run tests a pull request from a fork."""
    return head(this) != this["repository"]["id"]


def superseded(this: dict) -> bool:
    """Whether a newer run of the tests, not cancelled, exists for the run's branch.

    It tests the same jobs on a later commit. A re-run of the older run would wait in the same
    concurrency group: on main it can take the place of a run that waits there, and on a pull
    request it cancels the run of the newer commit.
    """

    def group(one: dict) -> tuple:
        return head(one), one["head_branch"], one["event"] == "pull_request"

    others = gh(
        f"{RUNS}?branch={quote(this['head_branch'], safe='')}&per_page=30", ".workflow_runs[]", every_page=False
    )
    return any(
        other["run_number"] > this["run_number"] and other["conclusion"] != "cancelled" and group(other) == group(this)
        for other in others
    )


def rerun(run: str) -> int:
    """Exit 0 when the run's failed jobs should run again."""
    kinds = sort(run)
    show(run, kinds)
    if not kinds or FAILED in kinds.values():
        print(f"run {run}: not every failure was a lost runner.")
        return 1
    (this,) = gh(f"actions/runs/{run}", ".", every_page=False)
    # A step of the fork's own code can write GitHub's words for a lost runner as an annotation,
    # and so earn three re-runs. A job with no runner ran no step.
    if RUNNER_LOST in kinds.values() and from_fork(this):
        print(f"run {run}: a pull request from a fork is run again only for a job with no runner.")
        return 1
    if superseded(this):
        print(f"run {run}: a newer run of the tests exists for its branch.")
        return 1
    return 0


def badge() -> int:
    """Exit 1 when a job fails on main, each job judged by the latest run in which it had a runner."""
    asked = None  # the jobs still to judge: all of the latest run at first, then those that had no runner
    for run in gh(f"{RUNS}?branch=main&status=completed&per_page=50", ".workflow_runs[]", every_page=False):
        # A pull request from a fork's own main branch also reports a head branch of main. A run
        # that was cancelled, as a merge to main cancels the run that waits, judges nothing.
        if run["event"] == "pull_request" or run["conclusion"] == "cancelled":
            continue
        if run["conclusion"] == "success":
            return 0  # every job of it had a runner and passed
        kinds = sort(run["id"])
        if asked is None and not kinds:
            print(f"run {run['id']}: no job accounts for its failure.")
            return 1
        kinds = {job: how for job, how in kinds.items() if asked is None or job in asked}
        show(run["id"], kinds)
        if not kinds:
            return 0  # every job that was asked about had a runner in this run, and passed
        if set(kinds.values()) != {NO_RUNNER}:
            return 1  # a job ran and did not pass
        asked = set(kinds)  # these had no runner here: what did they say in the run before?
    print("No run of the tests on main says whether these jobs pass.")
    return 1


if __name__ == "__main__":
    mode, *run = sys.argv[1:]
    sys.exit({"rerun": rerun, "badge": badge}[mode](*run))
