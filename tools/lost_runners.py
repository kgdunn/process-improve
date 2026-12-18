"""Say whether a run of the tests failed only because GitHub lost the runners of its jobs.

GitHub's hosted runners are now and then lost, the macOS ones most often: a job waits for a
runner and never gets one, or its runner stops answering in the middle of the job. No test
failed, so such a job says nothing about the code. This prints one line for each job of the
run that did not pass, ``lost: <job>`` or ``failed: <job>``. It exits 0 when every one of them
was lost, and 1 when a job failed or no job accounts for the run's failure.

    python tools/lost_runners.py <run id>

``rerun-lost-runners.yml`` then runs the lost jobs again, and ``main-status.yml`` keeps the
README's badge green. Standard library and the ``gh`` command only; ``gh`` reads the repository
from ``GH_REPO`` and its token from ``GH_TOKEN``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time

#: What GitHub writes on a job whose runner it lost.
LOST = re.compile("lost communication with the server|runner has received a shutdown signal|was not acquired by Runner")
#: `CI passed` only gathers the other jobs, so it fails whenever one of them does.
GATE = "CI passed"
#: Seconds to wait after each try of a request to GitHub; the last try is not followed by another.
PAUSES = (10, 30, 0)


def gh(path: str, items: str) -> list[dict]:
    """Return the objects GitHub lists at a path of the repository; ``items`` is the jq filter that yields them."""
    command = ["gh", "api", "--paginate", f"repos/{{owner}}/{{repo}}/{path}", "--jq", items]
    for pause in PAUSES:
        done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603 - no shell, our own arguments
        if done.returncode == 0:
            return [json.loads(line) for line in done.stdout.splitlines()]
        time.sleep(pause)
    sys.exit(f"gh api {path}: {done.stderr.strip()}")


def lost(job: dict) -> bool:
    """Whether GitHub lost the job's runner: the job never got one, or its runner stopped answering."""
    if job["conclusion"] == "cancelled":
        return not job.get("runner_id")  # it has a runner when it ran and was stopped, at its time limit for one
    return any(LOST.search(note["message"]) for note in gh(f"check-runs/{job['id']}/annotations", ".[]"))


def sort(run: str) -> dict[str, str]:
    """Return ``lost`` or ``failed`` for each job of the run that did not pass, by the job's name."""
    return {
        job["name"]: "lost" if lost(job) else "failed"
        for job in gh(f"actions/runs/{run}/jobs?per_page=100", ".jobs[]")
        if job["name"] != GATE and job["conclusion"] not in ("success", "skipped")
    }


def main() -> int:
    kinds = sort(sys.argv[1])
    for job, kind in kinds.items():
        print(f"{kind}: {job}")
    return int(set(kinds.values()) != {"lost"})


if __name__ == "__main__":
    sys.exit(main())
