"""``deploy/factorial/review-backup-daily.sh``: the daily copy of Second opinion's journal and list of updates.

The job runs as root from cron.daily, with its settings and the relay's folder at fixed places. Its two arguments
move both into a folder of the test's, and a stand-in for ``aws`` on the ``PATH`` writes down what it was asked.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[2] / "deploy" / "factorial"
JOB = FOLDER / "review-backup-daily.sh"
SH = shutil.which("sh")
pytestmark = pytest.mark.skipif(SH is None or sys.platform == "win32", reason="the job is run by sh, on the server")

SETTINGS = "REVIEW_BACKUP=s3://bucket/folder\nAWS_ACCESS_KEY_ID=the-id\nAWS_SECRET_ACCESS_KEY=the-secret\n"


def backed_up(tmp_path: Path, settings: str, files: tuple[str, ...], *, fails: bool = False) -> tuple[int, list[str]]:
    """Run the job on a relay's folder holding these files; return its exit code and each ``aws`` it ran."""
    state, tools = tmp_path / "state", tmp_path / "bin"
    state.mkdir()
    tools.mkdir()
    for name in files:
        (state / name).write_text('{"day": "2026-12-15"}\n', encoding="utf-8")
    (tmp_path / "review-backup.env").write_text(settings, encoding="utf-8")
    asked = tmp_path / "asked"
    aws = tools / "aws"
    aws.write_text(f'#!/bin/sh\necho "$AWS_ACCESS_KEY_ID $*" >> {asked}\nexit {int(fails)}\n', encoding="utf-8")
    aws.chmod(0o755)
    done = subprocess.run(  # noqa: S603
        [SH, str(JOB), str(tmp_path / "review-backup.env"), str(state)],
        env={"PATH": f"{tools}:/usr/bin:/bin"},
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    return done.returncode, asked.read_text(encoding="utf-8").splitlines() if asked.exists() else []


def test_it_copies_the_journal_and_the_list_to_the_folder_its_settings_name(tmp_path):
    code, asked = backed_up(tmp_path, SETTINGS, ("reviews.jsonl", "updates.jsonl", "key", "day.json"))
    state = tmp_path / "state"
    assert code == 0
    assert asked == [
        f"the-id s3 cp --only-show-errors {state}/reviews.jsonl s3://bucket/folder/reviews.jsonl",
        f"the-id s3 cp --only-show-errors {state}/updates.jsonl s3://bucket/folder/updates.jsonl",
    ], "the two files the pages name, with the key of its settings, and not the relay's key or its day's counts"


def test_with_no_settings_it_copies_nothing(tmp_path):
    """setup.sh makes the settings empty: the job is installed long before the bucket is ready."""
    assert backed_up(tmp_path, "", ("reviews.jsonl", "updates.jsonl")) == (0, [])


def test_a_list_nobody_has_asked_for_yet_is_not_copied(tmp_path):
    code, asked = backed_up(tmp_path, SETTINGS, ("reviews.jsonl",))
    assert code == 0
    assert [line.rsplit("/", 1)[1] for line in asked] == ["reviews.jsonl"]


def test_a_copy_that_fails_fails_the_job_so_cron_mails_it(tmp_path):
    code, asked = backed_up(tmp_path, SETTINGS, ("reviews.jsonl", "updates.jsonl"), fails=True)
    assert code != 0
    assert len(asked) == 1, "it stops at the first failure"


def test_setup_installs_it_with_settings_only_root_reads():
    setup = (FOLDER / "setup.sh").read_text(encoding="utf-8")
    assert '"$here/review-backup-daily.sh" /etc/cron.daily/factorial-review-backup' in setup
    made = "install -o root -g root -m 600 /dev/null /etc/factorial/review-backup.env"
    assert f"[ -e /etc/factorial/review-backup.env ] || {made}" in setup, "made once, empty, and never overwritten"
    job = JOB.read_text(encoding="utf-8")
    assert "settings=${1:-/etc/factorial/review-backup.env}" in job
    assert "state=${2:-/var/lib/factorial-review}" in job, "where the relay's unit keeps its files"
