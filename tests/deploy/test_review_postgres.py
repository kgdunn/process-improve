"""``deploy/factorial/review_postgres.py``: the review relay's journal, copied into Postgres.

The SQL is run for real: the tests start a Postgres of their own, on a socket in a folder of their own, with no
port and no password, and skip where there is none to start. A stand-in for Docker runs ``psql`` here in place
of the container, so the program is run whole, as cron runs it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

FOLDER = Path(__file__).resolve().parents[2] / "deploy" / "factorial"
SCRIPT = FOLDER / "review_postgres.py"
DOCKER = """#!/bin/sh
# Stands in for Docker: "inspect" says whether the container runs, and "exec" runs the command here.
case "$1" in
    inspect) echo "${RUNS:-true}" ;;
    exec) shift 3; exec "$@" ;;
esac
"""
A, B, C = "aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"
JOURNAL = [
    {"review": A, "step": 1, "name": "spec", "tool": "evaluate_design", "outcome": "ok", "seconds": 0.001},
    {"review": A, "step": 2, "name": "call", "tool": "evaluate_design", "outcome": "ok", "seconds": 0.2},
    {"review": A, "step": 3, "name": "call", "tool": "analyze_experiment", "outcome": "crashed", "seconds": 0.9},
    {"review": A, "step": 4, "name": "call", "tool": "analyze_experiment", "outcome": "ok", "seconds": 0.5},
    {"review": A, "step": 5, "name": "check", "outcome": "ok", "seconds": 0.03},
    {"review": A, "ended": "passed", "day": "2026-12-01", "model": "a-model", "kind": "pdf", "turns": 6}
    | {"characters": 5120, "calls": 5, "seconds": 91.5, "dollars": 0.4012, "kept": True}
    | {"claims": {"effect/reproduced/-": 3}, "tokens": {"input_tokens": 9000}},
    {"review": B, "step": 1, "name": "call", "tool": "evaluate_design", "outcome": "ok", "seconds": 0.4},
    {"review": B, "step": 2, "name": "call", "tool": "analyze_experiment", "outcome": "ok", "seconds": 0.7},
]


def load():
    spec = importlib.util.spec_from_file_location("factorial_review_postgres", SCRIPT)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


program = load()


def binary(name: str) -> str | None:
    """Find a program of Postgres: Debian and Ubuntu keep the server's own outside PATH."""
    found = sorted(Path("/usr/lib/postgresql").glob(f"*/bin/{name}"), reverse=True)
    return shutil.which(name) or (str(found[0]) if found else None)


def written(lines: list) -> list[str]:
    return [line if isinstance(line, str) else json.dumps(line) for line in lines]


# --------------------------------------------------------------------------- the SQL, with no Postgres


def test_each_line_of_the_journal_travels_as_one_field_of_data():
    odd = {"review": 'a"b', "step": 1, "name": "call", "tool": "x,y\\.", "outcome": "ok", "seconds": 0.1}
    sql = program.script(written([odd, '{"review": "cut sho', "[1, 2]", "", JOURNAL[-1]]))
    rows = sql.split("COPY journal FROM STDIN WITH (FORMAT csv);\n")[1].split("\\.\n")[0].splitlines()
    assert len(rows) == 2, "a line cut short, a line that is no object and an empty line are left out"
    assert rows[0] == '"' + json.dumps(odd).replace('"', '""') + '"', "quoted whole, so nothing in it is SQL"
    assert all(row.startswith('"') for row in rows), "no row can be the line that ends the data"


def test_the_program_says_how_it_is_run_when_asked_for_something_else(capsys):
    assert program.main(["--drop"]) == 2
    assert "factorial-review-postgres --print" in capsys.readouterr().err


def test_every_key_the_sql_reads_is_one_the_relay_writes():
    relay = (FOLDER / "review_relay.py").read_text(encoding="utf-8")
    keys = set(re.findall(r"line->>'(\w+)'", program.LOAD)) | set(re.findall(r"line \? '(\w+)'", program.LOAD))
    assert len(keys) == 18, keys
    older = {"kept"}  # in the lines of the reviews that ended before 12 December 2026, which Postgres still reads
    assert not {key for key in keys - older if f'"{key}"' not in relay}, "a key renamed in the journal is renamed here"


# --------------------------------------------------------------------------- the files that go with it


def test_the_container_has_no_network_and_the_names_the_program_uses():
    compose = (FOLDER / "review-postgres.compose.yml").read_text(encoding="utf-8")
    assert "network_mode: none" in compose, "the one way in is docker exec"
    assert "ports:" not in compose
    assert f"container_name: {program.CONTAINER}\n" in compose
    assert f"POSTGRES_DB: {program.PSQL[program.PSQL.index('--dbname') + 1]}\n" in compose
    assert "POSTGRES_PASSWORD" not in compose.replace("# ", ""), "the password is in a file only root reads"
    setup = (FOLDER / "setup.sh").read_text(encoding="utf-8")
    assert '"$here/review_postgres.py" /usr/local/bin/factorial-review-postgres' in setup
    assert '"$here/review-postgres-daily.sh" /etc/cron.daily/factorial-review-postgres' in setup
    assert '"$here/review-postgres.compose.yml" /etc/factorial/review-postgres.compose.yml' in setup
    assert "env_file: /etc/factorial/review-postgres.env\n" in compose
    assert "> /etc/factorial/review-postgres.env" in setup
    daily = (FOLDER / "review-postgres-daily.sh").read_text(encoding="utf-8")
    assert daily.rstrip().endswith("exec /usr/local/bin/factorial-review-postgres > /dev/null")
    assert Path("/var/lib/factorial-review/reviews.jsonl") == program.JOURNAL, "where the relay's unit keeps it"


# --------------------------------------------------------------------------- the SQL, in a Postgres of the tests


@pytest.fixture(scope="module")
def sockets() -> Iterator[str]:
    """Start a Postgres for the tests and return the folder of its socket; stop it and remove it at the end."""
    initdb, pg_ctl = binary("initdb"), binary("pg_ctl")
    if not (initdb and pg_ctl and shutil.which("psql") and shutil.which("sh")) or sys.platform == "win32":
        pytest.skip("no Postgres to start here")
    if os.geteuid() == 0:
        pytest.skip("Postgres does not start as root")
    folder = tempfile.mkdtemp(prefix="pg")  # a short path: a socket's path has about 100 characters at most
    try:
        made = [initdb, "--pgdata", f"{folder}/data", "--auth", "trust", "--username", "postgres"]
        subprocess.run(made, check=True, capture_output=True)  # noqa: S603
        options = f"-c listen_addresses='' -c unix_socket_directories={folder}"
        started = [pg_ctl, "--pgdata", f"{folder}/data", "--log", f"{folder}/log", "--wait", "--options", options]
        subprocess.run([*started, "start"], check=True, capture_output=True)  # noqa: S603
        try:
            asked = ["psql", "--host", folder, "--username", "postgres", "--dbname", "postgres", "--quiet"]
            subprocess.run([*asked, "--command", "CREATE DATABASE review"], check=True, capture_output=True)  # noqa: S603
            yield folder
        finally:
            subprocess.run([pg_ctl, "--pgdata", f"{folder}/data", "--mode", "immediate", "stop"], check=False)  # noqa: S603
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def server(sockets, tmp_path, monkeypatch) -> Path:
    """Point the program at the tests' Postgres and at a journal of the tests; return the journal."""
    docker = tmp_path / "bin" / "docker"
    docker.parent.mkdir()
    docker.write_text(DOCKER, encoding="utf-8")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{docker.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PGHOST", sockets)
    monkeypatch.setattr(program, "JOURNAL", tmp_path / "reviews.jsonl")
    asked(sockets, "DROP TABLE IF EXISTS review, tool_call CASCADE")
    return program.JOURNAL


def asked(sockets: str, question: str) -> list[list[str]]:
    """Ask the tests' Postgres a question, and return its rows."""
    command = ["psql", "--host", sockets, "--username", "postgres", "--dbname", "review", "--no-psqlrc"]
    command += ["--tuples-only", "--no-align", "--field-separator", "|", "--command", question]
    done = subprocess.run(command, check=True, capture_output=True, encoding="utf-8")  # noqa: S603
    return [row.split("|") for row in done.stdout.splitlines()]


@pytest.mark.integration
@pytest.mark.slow
def test_the_journal_goes_into_two_tables_and_a_second_run_adds_only_what_is_new(server, sockets, capfd):
    server.write_text("\n".join(written([*JOURNAL[:6], '{"review": "cut sho'])) + "\n", encoding="utf-8")
    assert program.main([]) == 0
    assert capfd.readouterr() == ("Postgres holds 1 reviews and 5 tool calls.\n", "")

    kept = asked(sockets, "SELECT review, day, ended, kind, turns, model_seconds, dollars, kept FROM review")
    assert kept == [[A, "2026-12-01", "passed", "pdf", "6", "91.5", "0.4012", "t"]]
    whole = asked(sockets, "SELECT line->'claims'->>'effect/reproduced/-', line->'tokens'->>'input_tokens' FROM review")
    assert whole == [["3", "9000"]], "the whole line is kept, so what has no column of its own can still be asked for"
    last = asked(sockets, "SELECT step, command, tool, outcome FROM tool_call ORDER BY step")[-1]
    assert last == ["5", "check", "", "ok"]

    server.write_text("\n".join(written(JOURNAL)) + "\n", encoding="utf-8")
    assert program.main([]) == 0
    assert capfd.readouterr().out == "Postgres holds 1 reviews and 7 tool calls.\n", "the lines already there are left"

    server.write_text("\n".join(written(JOURNAL[6:])) + "\n", encoding="utf-8")
    assert program.main([]) == 0
    assert capfd.readouterr().out == "Postgres holds 1 reviews and 7 tool calls.\n", "Postgres keeps what the file lost"


@pytest.mark.integration
@pytest.mark.slow
def test_the_views_give_each_tools_calls_and_times_and_which_tool_follows_which(server, sockets):
    server.write_text("\n".join(written(JOURNAL)) + "\n", encoding="utf-8")
    assert program.main([]) == 0
    assert asked(sockets, "SELECT * FROM tool_statistics") == [
        ["analyze_experiment", "3", "66.7", "700.0", "860.0"],
        ["evaluate_design", "2", "100.0", "300.0", "380.0"],
    ], "calls, percent that ended well, median and slowest tenth in milliseconds; a spec and a check are no call"
    assert asked(sockets, "SELECT * FROM tool_order") == [
        ["evaluate_design", "analyze_experiment", "2"],
        ["analyze_experiment", "analyze_experiment", "1"],
    ], "within a review, in the order of its steps"


@pytest.mark.integration
@pytest.mark.slow
def test_the_views_of_the_reviews_give_each_day_each_ending_and_what_a_correction_saves(server, sockets):
    """Three reviews over two days: one passes at its second try, one passes at once, one runs out of budget."""
    ended = [
        {"review": A, "ended": "passed", "day": "2026-12-01", "turns": 6, "calls": 5, "seconds": 90, "dollars": 0.4},
        {"review": B, "ended": "passed", "day": "2026-12-02", "turns": 4, "calls": 3, "seconds": 60, "dollars": 0.3},
        {"review": C, "ended": "budget", "day": "2026-12-02", "turns": 9, "calls": 8, "seconds": 200, "dollars": 0.9},
    ]
    checks = [
        {"review": A, "step": 1, "name": "check", "outcome": "failed", "seconds": 0.03, "asked": 22000},
        {"review": A, "step": 2, "name": "revise", "outcome": "passed", "seconds": 0.03, "asked": 900},
        {"review": B, "step": 1, "name": "check", "outcome": "passed", "seconds": 0.03, "asked": 20000},
        {"review": C, "step": 1, "name": "check", "outcome": "failed", "seconds": 0.03, "asked": 24000},
        {"review": C, "step": 2, "name": "revise", "outcome": "failed", "seconds": 0.03, "asked": 1100},
    ]
    server.write_text("\n".join(written([*checks, *ended])) + "\n", encoding="utf-8")
    assert program.main([]) == 0
    assert asked(sockets, "SELECT * FROM review_days") == [
        ["2026-12-01", "1", "1", "100.0", "0.40", "0.40", "90"],
        ["2026-12-02", "2", "1", "50.0", "1.20", "0.30", "130"],
    ], "reviews, passed, percent passed, dollars, dollars for a review that passed, the model's median seconds"
    assert asked(sockets, "SELECT * FROM review_endings") == [
        ["passed", "2", "66.7", "0.35", "5.0", "4.0"],
        ["budget", "1", "33.3", "0.90", "9.0", "8.0"],
    ], "reviews, percent of all, and the dollars, turns and calls of one review that ended so"
    assert asked(sockets, "SELECT * FROM review_checks") == [
        ["check", "3", "33.3", "22000"],
        ["revise", "2", "50.0", "1000"],
    ], "times, percent that passed, and the characters the model wrote: a correction is a fraction of a review"


@pytest.mark.integration
@pytest.mark.slow
def test_a_line_postgres_refuses_adds_nothing_and_says_why(server, sockets, capfd):
    lines = written([JOURNAL[1], {"review": C, "ended": "passed"}])
    server.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert program.main([]) == 3, "psql's status for a script that stopped at an error"
    assert 'null value in column "day"' in capfd.readouterr().err
    assert asked(sockets, "SELECT count(*) FROM tool_call") == [["0"]], "all of a run is added, or none of it"


@pytest.mark.integration
@pytest.mark.slow
def test_nothing_is_added_while_the_container_does_not_run(server, sockets, monkeypatch, capfd):
    server.write_text("\n".join(written(JOURNAL)) + "\n", encoding="utf-8")
    monkeypatch.setenv("RUNS", "false")
    assert program.main([]) == 0
    assert capfd.readouterr().out == "The container factorial-review-postgres does not run: nothing was added.\n"
    assert asked(sockets, "SELECT to_regclass('review')") == [[""]], "not even the tables"


def test_without_docker_nothing_is_added_and_nothing_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(program, "JOURNAL", tmp_path / "no-journal-yet.jsonl")
    assert program.main([]) == 0
    assert "does not run" in capsys.readouterr().out


def test_the_sql_can_be_printed_for_another_postgres(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(program, "JOURNAL", tmp_path / "reviews.jsonl")
    program.JOURNAL.write_text(json.dumps(JOURNAL[1]) + "\n", encoding="utf-8")
    assert program.main(["--print"]) == 0
    sql = capsys.readouterr().out
    assert sql.startswith("SET client_min_messages = warning;\nCREATE TABLE IF NOT EXISTS review (")
    assert sql.count("evaluate_design") == 1
