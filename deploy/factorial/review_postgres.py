#!/usr/bin/env python3
"""Copy the review relay's journal into Postgres on factori.al's server, to ask it questions in SQL.

The relay (``review_relay.py``) writes ``reviews.jsonl``: a line for each tool call and a line for each review,
with no address and no word of a report. This program adds the lines Postgres does not have yet to two tables,
``review`` and ``tool_call``, and keeps five views over them. Three are of the reviews: ``review_days`` (each
day's reviews, the percent that passed, what they cost), ``review_endings`` (how the reviews ended, and what
each ending costs) and ``review_checks`` (how often a review passes its check, and what a correction saves).
Two are of the tools: ``tool_statistics`` (each tool's calls, how many ended well, its median time) and
``tool_order`` (which tool follows which in a review). Postgres then keeps the lines, whatever becomes of the
file.

It is a job of its own, run once a day by cron as root, so the relay, which answers the network, holds no
password of a database and cannot reach one. Postgres runs in a container with no network
(``review-postgres.compose.yml``), and the one way in is ``docker exec`` on the server, which is how this
program goes in. While that container does not run, the program does nothing.

    factorial-review-postgres            # add the journal's new lines
    factorial-review-postgres --print    # print the SQL instead: read it, or pipe it to another Postgres
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

JOURNAL = Path("/var/lib/factorial-review/reviews.jsonl")
CONTAINER = "factorial-review-postgres"
PSQL = ("psql", "--username", "postgres", "--dbname", "review", "--no-psqlrc", "--quiet", "--tuples-only")

# The tables, made once, and the views, made again at each run so that a new version of them takes effect.
SCHEMA = """\
SET client_min_messages = warning;
CREATE TABLE IF NOT EXISTS review (
    review text PRIMARY KEY,      -- the review's name in the journal
    day date NOT NULL,            -- the day it ended (UTC)
    ended text NOT NULL,          -- passed, or why it stopped
    kind text,                    -- the kind of file the report was
    model text,
    characters integer,           -- the length of the report's text
    turns integer,                -- the model's answers
    calls integer,
    model_seconds real,           -- the time the model took, and not the tools
    dollars numeric(10, 4),
    kept boolean,                 -- whether it was kept as a case: null after 12 December 2026, which kept none
    line jsonb NOT NULL           -- the whole line: tokens, findings, claims, checks, conclusions
);
CREATE TABLE IF NOT EXISTS tool_call (
    review text NOT NULL,         -- no foreign key: a review that still runs has calls and no end yet
    step integer NOT NULL,
    command text NOT NULL,        -- what the model asked for: spec, call, check or revise
    tool text,
    outcome text NOT NULL,        -- ok, invalid, refused or crashed
    seconds real NOT NULL,        -- the tool's time in the reader's browser
    refused_parts integer,
    asked_characters integer,     -- the size of what the model asked
    given_characters integer,     -- the size of what the tool gave
    PRIMARY KEY (review, step)
);
CREATE OR REPLACE VIEW tool_statistics AS
SELECT tool,
       count(*) AS calls,
       round(100.0 * count(*) FILTER (WHERE outcome = 'ok') / count(*), 1) AS percent_ok,
       round((1000 * percentile_cont(0.5) WITHIN GROUP (ORDER BY seconds))::numeric, 1) AS median_milliseconds,
       round((1000 * percentile_cont(0.9) WITHIN GROUP (ORDER BY seconds))::numeric, 1) AS slowest_tenth_milliseconds
FROM tool_call
WHERE command = 'call'
GROUP BY tool
ORDER BY calls DESC, tool;
CREATE OR REPLACE VIEW tool_order AS
SELECT tool, next_tool, count(*) AS times
FROM (
    SELECT tool, lead(tool) OVER (PARTITION BY review ORDER BY step) AS next_tool
    FROM tool_call
    WHERE command = 'call'
) AS pair
WHERE next_tool IS NOT NULL
GROUP BY tool, next_tool
ORDER BY times DESC, tool, next_tool;
CREATE OR REPLACE VIEW review_days AS
SELECT day,
       count(*) AS reviews,
       count(*) FILTER (WHERE ended = 'passed') AS passed,
       round(100.0 * count(*) FILTER (WHERE ended = 'passed') / count(*), 1) AS percent_passed,
       round(sum(dollars), 2) AS dollars,
       round(avg(dollars) FILTER (WHERE ended = 'passed'), 2) AS dollars_a_passed_review,
       round((percentile_cont(0.5) WITHIN GROUP (ORDER BY model_seconds))::numeric) AS median_model_seconds
FROM review
GROUP BY day
ORDER BY day;
CREATE OR REPLACE VIEW review_endings AS
SELECT ended,
       count(*) AS reviews,
       round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS percent,
       round(avg(dollars), 2) AS dollars_each,
       round(avg(turns), 1) AS turns_each,
       round(avg(calls), 1) AS calls_each
FROM review
GROUP BY ended
ORDER BY reviews DESC, ended;
CREATE OR REPLACE VIEW review_checks AS
SELECT command,
       count(*) AS times,
       round(100.0 * count(*) FILTER (WHERE outcome = 'passed') / count(*), 1) AS percent_passed,
       round(avg(asked_characters)) AS characters_written
FROM tool_call
WHERE command IN ('check', 'revise')
GROUP BY command
ORDER BY command;
"""

# The journal's lines go in as they are, one JSON object a row, and SQL sorts them into the two tables. A line
# that is already there is left alone, so the job can run any number of times.
LOAD = """\
BEGIN;
CREATE TEMP TABLE journal (line jsonb NOT NULL) ON COMMIT DROP;
COPY journal FROM STDIN WITH (FORMAT csv);
{rows}\\.
INSERT INTO review
SELECT line->>'review', (line->>'day')::date, line->>'ended', line->>'kind', line->>'model',
       (line->>'characters')::integer, (line->>'turns')::integer, (line->>'calls')::integer,
       (line->>'seconds')::real, (line->>'dollars')::numeric, (line->>'kept')::boolean, line
FROM journal WHERE line ? 'ended'
ON CONFLICT DO NOTHING;
INSERT INTO tool_call
SELECT line->>'review', (line->>'step')::integer, line->>'name', line->>'tool', line->>'outcome',
       (line->>'seconds')::real, (line->>'refused_parts')::integer, (line->>'asked')::integer,
       (line->>'given')::integer
FROM journal WHERE line ? 'step'
ON CONFLICT DO NOTHING;
COMMIT;
SELECT format('Postgres holds %s reviews and %s tool calls.',
              (SELECT count(*) FROM review), (SELECT count(*) FROM tool_call));
"""


def script(journal: Iterable[str]) -> str:
    """Return the SQL that makes the tables and views and adds the journal's lines.

    Each line travels as one field of CSV, so nothing in a line is read as SQL. A line that is not a JSON
    object, such as one cut short when the relay was stopped, is left out.
    """
    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n", quoting=csv.QUOTE_ALL)
    for line in journal:
        try:
            whole = isinstance(json.loads(line), dict)
        except ValueError:
            whole = False
        if whole:
            writer.writerow([line.strip()])
    return SCHEMA + LOAD.format(rows=rows.getvalue())


def main(arguments: list[str]) -> int:
    """Add the journal's lines to Postgres, or print the SQL that would; return the exit status."""
    lines = JOURNAL.read_text(encoding="utf-8").splitlines() if JOURNAL.exists() else []
    sql = script(lines)
    if arguments == ["--print"]:
        sys.stdout.write(sql)
        return 0
    if arguments:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        runs = subprocess.run(  # noqa: S603 - fixed words, and no shell
            ["docker", "inspect", "--format", "{{.State.Running}}", CONTAINER],  # noqa: S607 - root's own PATH
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
    except FileNotFoundError:  # no Docker on this computer
        runs = None
    if runs is None or runs.stdout.strip() != "true":
        print(f"The container {CONTAINER} does not run: nothing was added.")
        return 0
    done = subprocess.run(  # noqa: S603 - fixed words; the journal's lines go in as data, on standard input
        ["docker", "exec", "--interactive", CONTAINER, *PSQL, "--set", "ON_ERROR_STOP=1"],  # noqa: S607
        input=sql,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    sys.stdout.write(done.stdout.strip() + "\n" if done.stdout.strip() else "")
    sys.stderr.write(done.stderr)
    return done.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
