"""``deploy/factorial/review_relay.py``: what stands between a reader's browser and the model that reviews a report.

Each test runs the relay on a free local port and sends it what the review page, behind Caddy, would send, or what
anyone else could. Two stand-ins take the place of the outside world (``_relay.py``): an SMTP server that keeps each
email it is handed, and a local server for the model's API, which the relay talks to through the model's own SDK.

The relay must give the model only its own instructions and tools, let an address in only with the code mailed to
it, stop a review and a day at their limits, and write nothing of a document to its journal or its log.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import random
import re
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, get_args

import pytest

from process_improve.review import __main__ as command
from process_improve.review import brief as package_brief
from process_improve.review import schema
from tests.deploy._relay import MAIL, SCRIPT, Model, Outbox, anthropic, relay, says, smtp, use

if TYPE_CHECKING:
    from collections.abc import Iterator

READER = "reader@example.com"
MAINTAINER = "maintainer@example.org"
ORIGIN = "https://factori.al"
HEADERS = {"Origin": ORIGIN, "Content-Type": "application/json", "X-Real-IP": "203.0.113.7"}
#: A word of the report, which no journal and no log may hold.
TELLTALE = "zirconium"
REPORT = f"We ran a 2^3 factorial on the {TELLTALE} coating line. The mean thickness was 41.7."
#: What the site's build writes for the reviewer (``scripts/build_web_app.py``), cut short.
BRIEF = {
    "instructions": "# Reviewing a document\n\nYou read and you judge. The tools compute.\n",
    "tools": {"evaluate_design": "Scores a design.", "analyze_experiment": "Fits a model to the runs."},
    "structure": {"title": "Review", "type": "object", "properties": {"title": {}, "findings": {}}},
    "words": {
        "state": ["plan_only", "analysis_done"],
        "severity": ["changes_conclusion", "presentation"],
        "kind": ["effect", "other"],
        "status": ["reproduced", "differs", "ok", "problem"],
        "cause": ["source_error"],
        "verdict": ["supported"],
    },
}
REVIEW = {
    "title": f"The {TELLTALE} coating",
    "reading": {"state": "analysis_done"},
    "findings": [{"severity": "changes_conclusion", "title": TELLTALE}, {"severity": TELLTALE}],
    "claims": [
        {"kind": "effect", "status": "reproduced"},
        {"kind": "effect", "status": "differs", "cause": "source_error"},
        {"kind": TELLTALE, "status": "differs", "cause": "source_error"},
    ],
    "checks": [{"status": "ok"}, {"status": "ok"}, {"status": "problem"}],
    "conclusions": [{"verdict": "supported"}],
}


# --------------------------------------------------------------------------- the stand-ins
@pytest.fixture
def outbox(monkeypatch) -> Outbox:
    """Stand ``smtplib.SMTP`` in with a server that keeps each email it is handed."""
    box = Outbox()
    monkeypatch.setattr(relay.smtplib, "SMTP", smtp(box))
    return box


@pytest.fixture
def model() -> Iterator[Model]:
    with Model() as running:
        threading.Thread(target=running.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        yield running
        running.shutdown()


class Clock:
    """A clock a test moves by hand, starting at noon (UTC) on 18 October 2026."""

    def __init__(self) -> None:
        self.now = 1_792_324_800.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def brief(tmp_path) -> Path:
    path = tmp_path / "reviewer.json"
    path.write_text(json.dumps(BRIEF), encoding="utf-8")
    return path


def serving(model, clock, folder: Path, brief: Path, budget: float = 5.0, **given: Any) -> Any:  # noqa: ANN401
    """Start the relay on a free local port, keeping its counts in ``folder``; ``given`` are its other settings."""
    given |= {"brief": brief, "clock": clock}
    running = relay.Server(("127.0.0.1", 0), MAIL, model.client(), folder, budget, **given)
    threading.Thread(target=running.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    return running


@pytest.fixture
def server(outbox, model, clock, brief, tmp_path) -> Iterator[Any]:
    """Run the relay for the test, with five dollars a day, on the test's clock."""
    (tmp_path / "state").mkdir()
    with serving(model, clock, tmp_path / "state", brief) as running:
        yield running
        running.shutdown()


def ask(server, step: str, sent: object, headers: dict[str, str | None] | None = None, *, method: str = "POST") -> Any:  # noqa: ANN401
    """Send one request as Caddy would, with ``headers`` changed (None takes one out); return its status and JSON."""
    body = sent if isinstance(sent, bytes) else json.dumps(sent).encode()
    given = {"Host": "127.0.0.1", **HEADERS, "Content-Length": str(len(body)), **(headers or {})}
    head = "".join(f"{name}: {value}\r\n" for name, value in given.items() if value is not None)
    with socket.create_connection(server.server_address, timeout=20) as connection:
        connection.sendall(f"{method} /api/review{step} HTTP/1.1\r\n{head}\r\n".encode() + body)
        connection.shutdown(socket.SHUT_WR)
        received = b"".join(iter(lambda: connection.recv(2**16), b""))
    top, _, reply = received.partition(b"\r\n\r\n")
    return int(top.split()[1]), json.loads(reply)


def code_for(server, outbox, to: str = READER, where: str = "203.0.113.7") -> str:
    """Ask for a code for an address, and return the one its email holds."""
    status, reply = ask(server, "/code", {"email": to}, {"X-Real-IP": where})
    assert (status, reply) == (200, {"ok": True, "minutes": 10})
    return outbox.code()


def start(server, outbox, to: str = READER, report: str = REPORT, **changes: object) -> Any:  # noqa: ANN401
    """Sign an address in, send its report, and give the first turn, which holds no result, as the page does.

    Return the status and JSON of the first turn, with what ``start`` answered: the session, and the case's name.
    A code or a start that is refused is returned as it was.
    """
    status, refused = ask(server, "/code", {"email": to}, {"X-Real-IP": "203.0.113.7"})
    if status != 200:
        return status, refused
    sent = {"email": to, "code": outbox.code(), "document": {"kind": "pdf", "text": report}}
    status, began = ask(server, "/start", sent | {"keep": False} | changes)
    if status != 200:
        return status, began
    status, reply = ask(server, "/turn", {"session": began["session"], "results": {}})
    return status, {key: value for key, value in began.items() if key != "calls"} | reply


def gave(output: str = '{"ok": true}', **changes: object) -> dict:
    """Return one call's result, as the browser sends it."""
    whole = {"output": output, "error": False, "outcome": "ok", "seconds": 0.412, "refused_parts": 0, "passed": False}
    return whole | {"record": None} | changes


def turn(server, session: str, calls: list[dict], **changes: object) -> Any:  # noqa: ANN401
    """Answer each of the model's calls as the browser would; return the reply's status and JSON."""
    return ask(server, "/turn", {"session": session, "results": {call["id"]: gave(**changes) for call in calls}})


def passes(server, outbox, model, to: str = READER) -> Any:  # noqa: ANN401
    """Carry a review of an address's report to a check that passes; return the last reply's status and JSON."""
    check = use("check", review=REVIEW)
    model.script.append(says(check))
    status, reply = start(server, outbox, to)
    assert status == 200, reply
    return turn(server, reply["session"], [check], output="OK", outcome="passed", passed=True)


def journal(server) -> list[dict]:
    return [json.loads(line) for line in server.journal.read_text(encoding="utf-8").splitlines()]


def until(done, seconds: float = 5.0) -> bool:
    """Wait for what another thread does, and say whether it was done in time."""
    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        time.sleep(0.01)
    return bool(done())


# --------------------------------------------------------------------------- is it open
def test_it_says_it_is_open_and_how_long_a_report_may_be(server):
    status, reply = ask(server, "", b"", {"Origin": None, "Content-Type": None}, method="GET")
    said = {"open": True, "set_up": True, "trial": False, "characters": 200_000, "kinds": list(relay.KINDS)}
    assert (status, reply) == (200, {"ok": True} | said | {"counts": None, "week": 0})


# --------------------------------------------------------------------------- the counts the page draws
def reviewed(name: str, on: str, *calls: tuple[str, str], seconds: float = 0.25, **end: object) -> list[str]:
    """Return a review's lines of the journal: one for each tool call (tool, how it ended, time), and its end."""
    steps = [
        {"review": name, "step": n, "name": "call", "tool": tool, "outcome": outcome, "seconds": seconds}
        for n, (tool, outcome) in enumerate(calls, 1)
    ]
    reads = {"review": name, "step": 0, "name": "spec", "tool": "evaluate_design", "outcome": "ok", "seconds": 0.001}
    last = {"review": name, "ended": "passed", "day": on, "dollars": 0.4012} | end
    return [json.dumps(line) for line in (reads, *steps, last)]


def counts_of(server) -> dict | None:
    return ask(server, "", b"", {"Origin": None, "Content-Type": None}, method="GET")[1]["counts"]


CLAIMS = {"effect/reproduced/-": 3, "power/differs/source_error": 1, "other/not_checked/no_data": 2}
EARLIER = [
    *reviewed("a", "2026-10-14", ("evaluate_design", "ok"), ("analyze_experiment", "ok"), seconds=0.004, claims=CLAIMS),
    *reviewed("b", "2026-10-15", ("evaluate_design", "ok"), ("evaluate_design", "refused")),
    *reviewed("c", "2026-10-15", ("analyze_experiment", "crashed"), ended="stopped", dollars=2.0, seconds=6),
    *reviewed(
        "d", "2026-10-16", ("evaluate_design", "ok"), ("?", "invalid"), seconds=0.02, claims={"mean/reproduced/-": 2}
    ),
    *reviewed("e", "2026-10-17"),
]


def test_the_page_is_given_the_journals_counts_through_yesterday(server, clock):
    today = reviewed("f", "2026-10-18", ("generate_design", "ok"))
    server.journal.write_text("\n".join([*EARLIER, *today, '{"review": "g", "step": 1, "na']) + "\n", encoding="utf-8")
    assert counts_of(server) == {
        "since": "2026-10-14",
        "reviews": 5,
        "dollars": 3.6,
        "recomputed": 6,
        "tools": [["evaluate_design", 4], ["analyze_experiment", 2], ["?", 1]],
        "outcomes": [["ok", 4], ["crashed", 1], ["invalid", 1], ["refused", 1]],
        "milliseconds": {"median": 20.0, "edges": list(relay.MILLISECONDS), "calls": [2, 0, 2, 0, 0, 2, 0, 0, 0, 1]},
    }, "the reviews that ended before today: their cost, and their tool calls most first; a cut line is passed over"
    assert len(relay.MILLISECONDS) + 1 == 10, "ten bins of time; a call of 20 ms is in the bin that starts at 20"
    statuses = set(get_args(schema.ClaimStatus))
    assert set(relay.RECOMPUTED) == statuses - {"not_checked"}, "a number not checked was not computed again"

    with server.journal.open("a", encoding="utf-8") as journal:
        journal.write("\n".join(reviewed("h", "2026-10-18", ("generate_design", "ok"))) + "\n")
    assert counts_of(server)["reviews"] == 5, "the journal is counted once a day"
    clock.now += 24 * 3600
    counted = counts_of(server)
    assert (counted["since"], counted["reviews"], counted["tools"][1]) == ("2026-10-14", 7, ["analyze_experiment", 2])
    assert ["generate_design", 2] in counted["tools"]


def test_the_page_is_given_how_many_reviews_passed_in_the_week_before_today(server, clock):
    assert relay.WEEK_DAYS == 7
    today = relay.day(clock.now)
    on = [(dt.date.fromisoformat(today) - dt.timedelta(days=back)).isoformat() for back in range(9)]
    lines = [
        *reviewed("today", on[0]),
        *reviewed("yesterday", on[1]),
        *reviewed("stopped", on[1], ended="stopped"),
        *reviewed("a week back", on[7]),
        *reviewed("eight days back", on[8]),
        '{"review": "cut", "ended": "pas',
    ]
    server.journal.write_text("\n".join(lines) + "\n", encoding="utf-8")
    reply = ask(server, "", b"", {"Origin": None, "Content-Type": None}, method="GET")[1]
    assert reply["week"] == 2, "yesterday's and the one of a week back: not today's, not one that did not pass"
    assert reply["counts"] is None, "one number tells no review apart, so it is given before the counts are"
    assert relay.week([], today) == 0

    with server.journal.open("a", encoding="utf-8") as journal:
        journal.write("\n".join(reviewed("later", on[0])) + "\n")
    clock.now += 24 * 3600
    assert ask(server, "", b"", {"Origin": None, "Content-Type": None}, method="GET")[1]["week"] == 3, (
        "a day on, today's two count and the one of a week back has left"
    )


def test_fewer_reviews_than_can_hide_one_are_not_counted(server):
    assert relay.COUNTED_FROM == 5
    server.journal.write_text("\n".join(EARLIER[: -len(reviewed("e", "2026-10-17"))]) + "\n", encoding="utf-8")
    assert counts_of(server) is None


def test_reviews_with_no_tool_call_among_them_are_not_counted(server):
    lines = [line for n in range(relay.COUNTED_FROM) for line in reviewed(f"r{n}", "2026-10-14")]
    server.journal.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert counts_of(server) is None, "no chart of no calls, and no median of nothing"


def test_a_journal_that_cannot_be_counted_leaves_the_form_open(server, capsys):
    server.journal.write_text('{"ended": "passed"}\n', encoding="utf-8")  # an end with no review, day or cost
    status, reply = ask(server, "", b"", {"Origin": None, "Content-Type": None}, method="GET")
    assert (status, reply["open"], reply["counts"], reply["week"]) == (200, True, None, 0)
    assert "the journal could not be counted (KeyError)" in capsys.readouterr().err


@pytest.mark.parametrize("why", ["no budget", "no brief", "the day is spent"])
def test_it_is_closed_without_a_budget_or_a_brief_or_once_the_day_is_spent(outbox, model, clock, brief, tmp_path, why):
    budget = 0.0 if why == "no budget" else 5.0
    if why == "no brief":
        brief.unlink()
    with serving(model, clock, tmp_path, brief, budget) as running:
        if why == "the day is spent":
            running.ledger.spend(5.0)
        said = ask(running, "", b"", method="GET")[1]
        assert said["open"] is False
        assert said["set_up"] is (why != "no budget"), "a relay with a budget is full for now, and not closed"
        status, reply = ask(running, "/code", {"email": READER})
        assert (status, reply["ok"]) == (503, False)
        assert not outbox.emails, "no code is mailed for a review that cannot start"
        running.shutdown()


def test_a_trial_takes_reports_from_the_addresses_it_lists_and_no_other(outbox, model, clock, brief, tmp_path):
    listed = "Maker+trial@Example.org"
    with serving(model, clock, tmp_path, brief, only=("maker@example.org",)) as running:
        said = ask(running, "", b"", method="GET")[1]
        assert (said["open"], said["trial"]) == (True, True)

        status, reply = ask(running, "/code", {"email": READER})
        assert (status, reply) == (403, {"ok": False, "error": relay.TRIAL})
        assert not outbox.emails, "an address the trial does not list is mailed nothing"
        sent = {"email": READER, "code": "000000", "document": {"kind": "pdf", "text": REPORT}, "keep": False}
        assert ask(running, "/start", sent)[0] == 403

        for _ in range(3):  # more than the one review a day that any other address has
            status, reply = passes(running, outbox, model, listed)
            assert (status, reply["done"]) == (200, "passed")
        assert running.ledger.counts["reviews"] == {running.ledger.box(listed): 3}
        running.ledger.counts["reviews"][running.ledger.box(listed)] = relay.TRIAL_PER_MAILBOX
        status, reply = start(running, outbox, listed)
        assert (status, reply["error"]) == (429, "that address has had its review for today: try again tomorrow (UTC)")
        running.shutdown()


def test_a_trusted_address_has_a_trials_reviews_a_day_while_any_other_has_one(outbox, model, clock, brief, tmp_path):
    trusted = "Maker+hard.case@Example.org"
    with serving(model, clock, tmp_path, brief, trusted=("maker@example.org",)) as running:
        said = ask(running, "", b"", method="GET")[1]
        assert (said["open"], said["trial"]) == (True, False), "the form stays open to everyone"

        for _ in range(3):
            status, reply = passes(running, outbox, model, trusted)
            assert (status, reply["done"]) == (200, "passed")
        running.ledger.counts["reviews"][running.ledger.box(trusted)] = relay.TRIAL_PER_MAILBOX
        status, reply = start(running, outbox, trusted)
        assert (status, reply["error"]) == (429, "that address has had its review for today: try again tomorrow (UTC)")

        assert passes(running, outbox, model, READER)[0] == 200
        status, reply = start(running, outbox, READER)
        assert (status, reply["error"]) == (429, "that address has had its review for today: try again tomorrow (UTC)")
        running.shutdown()


def test_a_trial_refuses_a_trusted_address_that_it_does_not_list(outbox, model, clock, brief, tmp_path):
    with serving(model, clock, tmp_path, brief, only=("maker@example.org",), trusted=(READER,)) as running:
        status, reply = ask(running, "/code", {"email": READER})
        assert (status, reply) == (403, {"ok": False, "error": relay.TRIAL})
        assert not outbox.emails
        running.shutdown()


# --------------------------------------------------------------------------- the code
def test_a_code_is_mailed_to_the_address_alone_in_fixed_words(server, outbox):
    code = code_for(server, outbox)
    [mail] = outbox.emails
    assert outbox.sent_to == [[READER]]
    assert mail["From"] == "Factorial <review@factori.al>"
    assert mail["To"] == READER
    assert mail["Subject"] == f"{code} is your code for Second opinion"
    assert mail["Auto-Submitted"] == "auto-generated"
    expected = relay.CODE_EMAIL.format(page="https://factori.al/second-opinion/", code=code, minutes=10)
    assert mail.get_content() == expected, "the email holds the code, and nothing a request wrote"


@pytest.mark.parametrize("bad", ["", "reader", "a@b", "Reader <reader@example.com>", "a@example.com, b@example.com", 7])
def test_an_address_that_is_not_one_address_gets_no_email(server, outbox, bad):
    status, reply = ask(server, "/code", {"email": bad})
    assert (status, reply) == (400, {"ok": False, "error": "that is not one email address"})
    assert not outbox.emails


def test_a_mailbox_gets_three_codes_a_day_whatever_its_tag_or_its_case(server, outbox, clock):
    for index, to in enumerate(["reader@example.com", "Reader+one@Example.com", "reader+two@example.com"]):
        code_for(server, outbox, to, where=f"198.51.{index}.1")
    status, reply = ask(server, "/code", {"email": READER}, {"X-Real-IP": "198.51.100.1"})
    assert (status, reply["error"]) == (429, "that address has had its codes for today: try again tomorrow (UTC)")
    assert len(outbox.emails) == 3
    clock.now += 24 * 3600
    code_for(server, outbox, where="198.51.101.1")


def test_a_network_gets_six_codes_an_hour(server, outbox, clock):
    for index in range(6):
        code_for(server, outbox, f"reader{index}@example.com", where=f"203.0.113.{index}")
    refused = ask(server, "/code", {"email": "one-more@example.com"}, {"X-Real-IP": "203.0.113.200"})
    assert refused == (429, {"ok": False, "error": "a network gets at most 6 codes an hour: try again later"})
    code_for(server, outbox, "elsewhere@example.com", where="203.0.114.1")
    clock.now += 3601
    code_for(server, outbox, "one-more@example.com", where="203.0.113.200")


def test_an_email_that_cannot_be_sent_is_said_and_its_cause_goes_to_the_log_alone(server, outbox, capsys):
    outbox.fail = OSError(f"the server said {TELLTALE}")
    status, reply = ask(server, "/code", {"email": READER})
    assert (status, reply["error"]) == (502, "the email could not be sent: try again in a minute")
    assert "(OSError)" in capsys.readouterr().err


# --------------------------------------------------------------------------- signing in
def test_a_review_starts_only_with_the_code_that_was_mailed(server, outbox, model):
    code = code_for(server, outbox)
    wrong = f"{(int(code) + 1) % 10**6:06d}"
    sent = {"email": READER, "document": {"kind": "pdf", "text": REPORT}, "keep": False}
    for guess in (wrong, int(code), None, ""):
        status, reply = ask(server, "/start", sent | {"code": guess})
        assert (status, reply["error"]) == (403, "that code is wrong, or it has ended: ask for a new one")
    status, began = ask(server, "/start", sent | {"code": code})
    assert (status, began["calls"]) == (200, [])
    assert not model.requests, "the model is asked at the first turn, and not before"

    assert ask(server, "/start", sent | {"code": code}) == (200, began), "an answer that was lost is given again"
    assert len(server.sessions) == 1, "and no second review began"
    assert server.ledger.counts["reviews"] == {server.ledger.box(READER): 1}
    model.script.append(says(use("spec", tool="evaluate_design")))
    assert ask(server, "/turn", {"session": began["session"], "results": {}})[0] == 200
    assert ask(server, "/start", sent | {"code": code})[0] == 403, "a code starts one review"


def test_a_wrong_code_ends_the_giving_of_a_start_again(server, outbox):
    code = code_for(server, outbox)
    sent = {"email": READER, "document": {"kind": "pdf", "text": REPORT}, "keep": False}
    assert ask(server, "/start", sent | {"code": code})[0] == 200
    wrong = f"{(int(code) + 1) % 10**6:06d}"
    assert ask(server, "/start", sent | {"code": wrong})[0] == 403
    assert ask(server, "/start", sent | {"code": code})[0] == 403, "nobody tries a second code for a session"
    assert len(server.sessions) == 1


def test_five_wrong_tries_end_a_code(server, outbox):
    code = code_for(server, outbox)
    sent = {"email": READER, "document": {"kind": "pdf", "text": REPORT}, "keep": False}
    for _ in range(5):
        assert ask(server, "/start", sent | {"code": "x" * 6})[0] == 403
    assert ask(server, "/start", sent | {"code": code})[0] == 403


def test_a_code_ends_after_ten_minutes(server, outbox, clock):
    code = code_for(server, outbox)
    clock.now += 601
    status, _ = ask(
        server, "/start", {"email": READER, "code": code, "document": {"kind": "pdf", "text": REPORT}, "keep": False}
    )
    assert status == 403


def test_one_address_cannot_use_the_code_of_another(server, outbox):
    code = code_for(server, outbox)
    sent = {"email": "other@example.com", "code": code, "document": {"kind": "pdf", "text": REPORT}, "keep": False}
    assert ask(server, "/start", sent)[0] == 403


# --------------------------------------------------------------------------- a review, from its report to its end
def test_a_review_runs_turn_by_turn_until_its_checker_passes(server, outbox, model, capsys):
    thought = {"type": "thinking", "thinking": "A 2^3 factorial.", "signature": "c2lnbmVk"}
    spec, call = use("spec", tool="evaluate_design"), use("call", tool="evaluate_design", input={"runs": 8})
    check = use("check", review=REVIEW)
    model.script += [says(thought, spec, cache_creation_input_tokens=2000), says(call), says(check)]

    status, reply = start(server, outbox)
    session = reply.pop("session")
    assert (status, reply) == (200, {"ok": True, "calls": [{"id": spec["id"], "name": "spec", "input": spec["input"]}]})
    assert turn(server, session, [spec], output="the spec")[1]["calls"][0]["input"] == call["input"]
    assert turn(server, session, [call], output="T1 ok", seconds=1.5)[1]["calls"][0]["name"] == "check"
    status, reply = turn(server, session, [check], output="OK", outcome="passed", passed=True)
    assert (status, reply) == (200, {"ok": True, "done": "passed", "said": "The review passed its checker."})
    assert turn(server, session, []) == (status, reply), "the review is over: any turn is told how it ended"
    assert server.told[session][0] is None, "and the calls the model asked for are forgotten"

    first, second, third = model.requests
    assert first["model"] == relay.MODEL
    assert first["stream"] is True
    [system] = first["system"]
    assert system["text"].startswith("You are the reviewer of Second opinion")
    assert BRIEF["instructions"] in system["text"]
    listed = "- `analyze_experiment`: Fits a model to the runs.\n- `evaluate_design`: Scores a design.\n"
    structure = '{"title":"Review","type":"object","properties":{"title":{},"findings":{}}}'
    assert system["text"].endswith(f"{listed}\n## What `schema` prints\n\n{structure}\n")
    assert "What `list` and `schema` print is at the end of the instructions" in system["text"]
    assert system["cache_control"] == first["cache_control"] == {"type": "ephemeral"}
    assert [tool["name"] for tool in first["tools"]] == ["spec", "call", "check", "revise"]
    mark = re.search(r"<document-([0-9a-f]{16})>\n", first["messages"][0]["content"])[1]
    assert f"<document-{mark}>\n{REPORT}\n</document-{mark}>" in first["messages"][0]["content"]
    assert second["system"] == first["system"], "the same instructions, word for word, at every turn"
    assert second["messages"][1]["content"][0] == thought, "the model gets its own thinking back, unchanged"
    assert second["messages"][2]["content"] == [
        {"type": "tool_result", "tool_use_id": spec["id"], "content": "the spec"}
    ]
    assert third["messages"][4]["content"][0]["content"] == "T1 ok"

    calls = [line for line in journal(server) if "step" in line]
    review = journal(server)[-1]
    name = review["review"]
    assert calls == [
        {"review": name, "step": 1, "name": "spec", "tool": "evaluate_design", "outcome": "ok", "seconds": 0.412,
         "refused_parts": 0, "asked": len(json.dumps(spec["input"])), "given": 8},
        {"review": name, "step": 2, "name": "call", "tool": "evaluate_design", "outcome": "ok", "seconds": 1.5,
         "refused_parts": 0, "asked": len(json.dumps(call["input"])), "given": 5},
        {"review": name, "step": 3, "name": "check", "outcome": "passed", "seconds": 0.412, "refused_parts": 0,
         "asked": len(json.dumps(check["input"])), "given": 2},
    ]  # fmt: skip
    assert review | {"seconds": 0} == {
        "review": name, "ended": "passed", "day": "2026-10-18", "model": relay.MODEL, "kind": "pdf",
        "characters": len(REPORT), "turns": 3, "calls": 3, "seconds": 0,
        "dollars": round((300 * 4 + 150 * 20 + 2000 * 5) / 1e6, 4),
        "tokens": {"input_tokens": 300, "output_tokens": 150, "cache_creation_input_tokens": 2000},
        "state": "analysis_done",
        "findings": {"changes_conclusion": 1, "?": 1},
        "claims": {"effect/reproduced/-": 1, "effect/differs/source_error": 1, "?/differs/source_error": 1},
        "checks": {"ok": 2, "problem": 1},
        "conclusions": {"supported": 1},
        "given_back": False,
        "kept": False,
    }  # fmt: skip
    assert not server.cases.exists(), "a reader who did not let the review be kept leaves no case"
    kept = server.journal.read_text(encoding="utf-8") + server.ledger.file.read_text(encoding="utf-8")
    for word in (TELLTALE, READER, "reader", "203.0.113", "41.7", "the spec"):
        assert word not in kept, "nothing of the report, the reader or a result is kept"
        assert word not in capsys.readouterr().err


def test_a_mailbox_gets_one_review_a_day_and_the_count_outlives_a_restart(server, outbox, model, clock, brief):
    assert passes(server, outbox, model)[1]["done"] == "passed"
    status, reply = start(server, outbox, "Reader+again@example.com")
    assert (status, reply["error"]) == (429, "that address has had its review for today: try again tomorrow (UTC)")
    assert len(model.requests) == 1

    with serving(model, clock, server.ledger.file.parent, brief) as again:  # the relay, started again
        assert again.ledger.dollars == server.ledger.dollars > 0
        assert start(again, outbox)[0] == 429
        clock.now += 24 * 3600
        assert passes(again, outbox, model)[1]["done"] == "passed", "a new day (UTC), a new review"
        again.shutdown()


def test_an_address_that_has_had_its_review_is_told_so_when_it_asks_for_a_code(server, outbox, model, clock):
    had = "that address has had its review for today: try again tomorrow (UTC)"
    assert passes(server, outbox, model)[1]["done"] == "passed"
    box, mailed = server.ledger.box(READER), len(outbox.emails)
    status, reply = ask(server, "/code", {"email": "Reader+again@example.com"}, {"X-Real-IP": "203.0.113.7"})
    assert (status, reply) == (429, {"ok": False, "error": had}), "told before a code is mailed, not after it is typed"
    assert len(outbox.emails) == mailed, "no code is mailed"
    assert server.ledger.counts["codes"] == {box: 1}, "and none is counted"
    assert len(server.asked[relay.network("203.0.113.7")]) == 2, "the ask counts for its network, six an hour at most"

    server.codes[box] = ("123456", clock.now + relay.CODE_SECONDS, relay.TRIES)  # a code it still held
    sent = {"email": READER, "code": "123456", "document": {"kind": "pdf", "text": REPORT}, "keep": False}
    status, reply = ask(server, "/start", sent)
    assert (status, reply["error"]) == (429, had), "a review is still refused at its start"
    assert ask(server, "/code", {"email": "other@example.com"})[0] == 200, "another address has its code"


def test_a_review_that_ended_with_none_is_given_back_twice_a_day(server, outbox, model):
    model.script += [says(stop="end_turn")] * 3
    box = server.ledger.box(READER)
    given = [start(server, outbox)[1].get("again") for _ in range(relay.GIVEN_BACK_PER_MAILBOX + 1)]
    assert given == [True, True, None], "the model began each: the mailbox has two of them back, and not the third"
    assert [line["given_back"] for line in journal(server)] == [True, True, False]
    assert (server.ledger.counts["reviews"], server.ledger.counts["given_back"]) == ({box: 1}, {box: 2})
    kept = json.loads(server.ledger.file.read_text(encoding="utf-8"))
    assert kept["given_back"] == {box: 2}, "kept on disk: a restart hands out no more"
    assert ask(server, "/code", {"email": READER})[0] == 429, "its review is had, and so are its three codes"


def test_a_review_the_model_never_answered_is_given_back_whatever_the_day_gave(server, outbox, model):
    box = server.ledger.box(READER)
    for _ in range(relay.CODES_PER_MAILBOX):
        model.script += [500]
        status, reply = start(server, outbox)
        assert status == 502
        stopped = ask(server, "/stop", {"session": reply["session"], "status": 502})[1]
        assert (stopped["done"], stopped["again"]) == ("broke", True)
    assert (server.ledger.counts["reviews"], server.ledger.counts["given_back"]) == ({box: 0}, {})
    assert [line["dollars"] for line in journal(server)] == [0, 0, 0], "it cost nothing, so it is not counted"
    assert server.ledger.counts["codes"] == {box: 0}, "nor is its code: a model that is down uses up no day's codes"
    model.script += [says(stop="end_turn")]
    assert start(server, outbox)[1]["done"] == "stopped", "the model is back: the address starts a review"


def test_a_review_counted_yesterday_takes_nothing_off_todays_count(server, outbox, model, clock):
    box = server.ledger.box(READER)
    sent = {"email": READER, "document": {"kind": "pdf", "text": REPORT}, "keep": False}
    clock.now += 12 * 3600 - 600  # ten minutes before the day (UTC) ends
    assert ask(server, "/start", sent | {"code": code_for(server, outbox)})[0] == 200, "and never given a turn"
    clock.now += 900
    assert passes(server, outbox, model)[1]["done"] == "passed", "a new day, and its review"
    clock.now += relay.SESSION_SECONDS
    assert ask(server, "", b"", {"Origin": None, "Content-Type": None}, method="GET")[0] == 200
    assert [line["ended"] for line in journal(server) if "ended" in line] == ["passed", "abandoned"]
    assert server.ledger.counts["reviews"] == {box: 1}, "yesterday's review gives back nothing of today's"
    assert start(server, outbox)[0] == 429


def test_a_start_given_again_with_another_report_takes_the_place_of_the_first(server, outbox, model):
    other = {"kind": "text", "text": "The answer of the first start was lost, and the reader then chose this report."}
    sent = {"email": READER, "code": code_for(server, outbox), "document": {"kind": "pdf", "text": REPORT}}
    first = ask(server, "/start", sent | {"keep": True})[1]
    status, second = ask(server, "/start", sent | {"document": other, "keep": False})
    assert (status, second["session"]) == (200, first["session"]), "under the same name: one review, and one count"
    assert "case" in first, "the first was to be kept"
    assert "case" not in second, "and what the reader asked last holds: this one is not"
    assert ask(server, "/start", sent | {"document": other, "keep": False})[1] == second, "given again, the same"
    model.script.append(says(stop="end_turn"))
    assert ask(server, "/turn", {"session": second["session"], "results": {}})[1]["done"] == "stopped"
    read = model.requests[0]["messages"][0]["content"]
    assert other["text"] in read, "the model reads the report the page shows"
    assert REPORT not in read
    [line] = journal(server)
    assert (line["kind"], line["characters"], line["kept"]) == ("text", len(other["text"]), False)
    assert not server.cases.exists(), "nothing of the first report is kept"
    assert server.ledger.counts["reviews"] == {server.ledger.box(READER): 0}, "counted once, and given back once"


def test_a_call_that_does_not_fit_its_tool_never_reaches_the_browser(server, outbox, model):
    bad, good, fixed = use("call", tool="evaluate_design"), use("spec", tool="x"), use("call", tool="x", input={})
    model.script += [says(bad, good), says(use("page", review={})), says(fixed), says(stop="end_turn")]
    reply = start(server, outbox)[1]
    assert reply["calls"] == [{"id": fixed["id"], "name": "call", "input": fixed["input"]}]
    told = model.requests[1]["messages"][2]["content"]
    assert told[0] == {"type": "tool_result", "tool_use_id": bad["id"], "is_error": True,
                       "content": "The input must be an object that holds exactly: why, tool, input."}  # fmt: skip
    assert told[1]["content"].startswith("Not run: another call of this turn did not fit its tool.")
    assert "No tool is named 'page'" in model.requests[2]["messages"][4]["content"][0]["content"]
    assert turn(server, reply["session"], [fixed], outcome="invalid", error=True)[1]["done"] == "stopped"
    assert model.requests[3]["messages"][6]["content"][0]["is_error"] is True, "the browser's own refusal is one too"
    assert [line["outcome"] for line in journal(server) if "step" in line] == ["invalid"], "only the browser's call"


def test_a_refused_review_is_corrected_by_its_parts_and_checked_whole(server, outbox, model):
    """The model writes the parts that change, and the browser checks the review they leave: it has one way to."""
    check, title = use("check", review=REVIEW), use("revise", parts={"title": "The coating"})
    early, unknown, empty = (use("revise", parts=parts) for parts in ({"title": "x"}, {"claims": []}, {}))
    last = use("revise", parts={"findings": [{"severity": "changes_conclusion"}]})
    model.script += [says(early), says(check), says(unknown), says(empty), says(title, last)]

    reply = start(server, outbox, keep=True)[1]
    session, name = reply["session"], reply["case"]
    assert reply["calls"] == [{"id": check["id"], "name": "check", "input": check["input"]}]
    said = [request["messages"][-1]["content"][0] for request in model.requests]
    assert said[1] == {"type": "tool_result", "tool_use_id": early["id"], "is_error": True,
                       "content": "No review was checked yet. Give the whole review to `check` first."}  # fmt: skip

    reply = turn(server, session, [check], output="F2 has no title", outcome="failed")[1]
    named, whole = REVIEW | title["input"]["parts"], REVIEW | title["input"]["parts"] | last["input"]["parts"]
    assert reply["calls"] == [
        {"id": title["id"], "name": "check", "input": {"review": named}},
        {"id": last["id"], "name": "check", "input": {"review": whole}},
    ], "each is the check of what it leaves, in the order asked"
    parts = "Give at least one part of the review, by its name. The parts are: title, findings."
    said = [request["messages"][-1]["content"][0] for request in model.requests]
    assert [each["content"] for each in said[2:]] == ["F2 has no title", parts, parts], "a part the build does not name"

    status, reply = ask(server, "/turn", {"session": session, "results": {
        title["id"]: gave("F2 has no title", outcome="failed"), last["id"]: gave("OK", outcome="passed", passed=True),
    }})  # fmt: skip
    assert (status, reply["done"]) == (200, "passed")
    steps = [line for line in journal(server) if "step" in line]
    assert [(line["name"], line["outcome"], line.get("tool")) for line in steps] == [
        ("check", "failed", None), ("revise", "failed", None), ("revise", "passed", None),
    ]  # fmt: skip
    assert steps[2]["asked"] == len(json.dumps(last["input"])), "what the model wrote: the part, not the review"
    assert journal(server)[-1]["findings"] == {"changes_conclusion": 1}, "the review that passed is the whole one"
    assert json.loads(case(server, name)["review.json"]) == whole


def test_a_revise_among_calls_that_do_not_fit_changes_nothing(server, outbox, model):
    check, bad = use("check", review=REVIEW), use("call", tool="evaluate_design")
    lost, kept = use("revise", parts={"title": "lost"}), use("revise", parts={"findings": []})
    model.script += [says(check), says(lost, bad), says(kept)]
    session = start(server, outbox)[1]["session"]
    reply = turn(server, session, [check], output="F2 has no title", outcome="failed")[1]
    assert reply["calls"] == [{"id": kept["id"], "name": "check", "input": {"review": REVIEW | {"findings": []}}}]
    assert turn(server, session, [kept], output="OK", outcome="passed", passed=True)[1]["done"] == "passed"


@pytest.mark.parametrize(("stop", "done"), [("end_turn", "stopped"), ("max_tokens", "cut"), ("refusal", "refused")])
def test_a_review_ends_when_the_model_stops_and_says_how(server, outbox, model, stop, done):
    model.script.append(says(use("check", review={}), stop=stop))
    status, reply = start(server, outbox)
    assert (status, reply["done"], reply["said"]) == (200, done, relay.ENDS[done])
    assert "calls" not in reply, "a call of an answer that was cut off is never run"
    assert journal(server)[-1]["ended"] == done


# --------------------------------------------------------------------------- the limits
def test_a_review_stops_at_its_most_turns(server, outbox, model, monkeypatch):
    monkeypatch.setattr(relay, "TURNS", 2)
    first, second = use("spec", tool="evaluate_design"), use("spec", tool="analyze_experiment")
    model.script += [says(first), says(second)]
    session = start(server, outbox)[1]["session"]
    assert turn(server, session, [first])[1]["calls"]
    ended = {"ok": True, "done": "turns", "said": relay.ENDS["turns"], "again": True}
    assert turn(server, session, [second])[1] == ended
    assert len(model.requests) == 2
    assert [line["step"] for line in journal(server) if "step" in line] == [1, 2], "its last calls are counted too"


def test_a_review_stops_at_the_most_it_may_cost(server, outbox, model):
    asked = use("spec", tool="evaluate_design")
    model.script.append(says(asked, output_tokens=100_000))  # 2 dollars of output, and a little input
    session = start(server, outbox)[1]["session"]
    assert turn(server, session, [asked])[1]["done"] == "dollars"
    assert len(model.requests) == 1


def test_no_review_starts_once_the_day_has_cost_its_budget_and_the_code_is_kept(server, outbox, model, clock):
    code = code_for(server, outbox)
    server.ledger.spend(5.0)
    sent = {"email": READER, "code": code, "document": {"kind": "pdf", "text": REPORT}, "keep": False}
    status, reply = ask(server, "/start", sent)
    assert (status, reply["error"]) == (503, "Second opinion takes no more reports now: try again later")
    clock.now += 24 * 3600 - 12 * 3600 - 1  # the last second of the day (UTC)
    assert ask(server, "", b"", method="GET")[1]["open"] is False
    server.ledger.dollars = 0.0
    model.script.append(says(stop="end_turn"))
    assert ask(server, "/start", sent | {"code": code})[0] == 403, (
        "the code ended meanwhile: it was good for 10 minutes"
    )


def test_a_running_review_holds_its_most_from_the_days_budget(server, outbox, model):
    server.ledger.spend(3.5)  # of 5 dollars a day: room for one review, which may cost 2, and then for no other
    asked = use("spec", tool="evaluate_design")
    model.script += [says(asked), says(stop="end_turn")]
    session = start(server, outbox)[1]["session"]
    assert ask(server, "", b"", method="GET")[1]["open"] is False
    assert ask(server, "/code", {"email": "second@example.com"})[0] == 503
    assert turn(server, session, [asked])[1]["done"] == "stopped", "the review that runs is not stopped for it"
    assert ask(server, "", b"", method="GET")[1]["open"] is True


def test_a_report_longer_than_the_most_is_refused_before_the_model_reads(server, outbox, model, monkeypatch):
    monkeypatch.setattr(relay, "CHARACTERS", 50)
    status, reply = start(server, outbox)
    assert (status, reply["error"]) == (400, "the report must be text of at most 50 characters")
    sent = {"email": READER, "code": outbox.code(), "document": {"kind": "exe", "text": "short"}, "keep": False}
    status, reply = ask(server, "/start", sent)
    assert (status, reply["error"]) == (400, "a report is one of: pdf, docx, xlsx, text")
    status, reply = ask(server, "/start", sent | {"document": {"kind": "pdf", "text": "half a pair: \ud83d"}})
    assert (status, reply["error"]) == (400, "the report is not valid text")
    assert not model.requests


def test_a_brief_that_is_not_one_starts_no_review_and_keeps_the_code(server, outbox, model, brief):
    brief.write_text('{"instructions": "Read."}', encoding="utf-8")
    code = code_for(server, outbox)
    sent = {"email": READER, "code": code, "document": {"kind": "pdf", "text": REPORT}, "keep": False}
    status, reply = ask(server, "/start", sent)
    assert (status, reply["error"]) == (503, "the reviewer's instructions are not on the server")
    brief.write_text(json.dumps(BRIEF), encoding="utf-8")
    model.script.append(says(stop="end_turn"))
    assert ask(server, "/start", sent)[0] == 200


# --------------------------------------------------------------------------- when the model does not answer
def test_a_model_that_fails_at_the_first_turn_is_asked_again_by_the_same_turn(server, outbox, model, capsys):
    asked = use("spec", tool="evaluate_design")
    model.script += [500, says(asked)]
    status, reply = start(server, outbox)
    assert (status, reply["error"]) == (502, "the language model did not answer: try again in a minute")
    assert "(InternalServerError)" in capsys.readouterr().err
    first = {"session": reply["session"], "results": {}}
    assert ask(server, "/turn", first)[1]["calls"][0]["id"] == asked["id"], "the review is there still"
    assert ask(server, "/turn", first)[1]["calls"][0]["id"] == asked["id"], "and its first answer is given again"
    assert len(model.requests) == 2
    assert len(model.requests[1]["messages"]) == 1, "the model reads the report once, and nothing of the failed ask"


def test_a_turn_the_model_failed_can_be_sent_again(server, outbox, model):
    asked, bad = use("call", tool="evaluate_design", input={}), use("nothing")
    model.script += [says(asked), 529, says(bad), 500, says(stop="end_turn")]
    session = start(server, outbox)[1]["session"]
    assert turn(server, session, [asked])[0] == 502
    assert turn(server, session, [asked])[0] == 502, (
        "the relay answered the bad call itself, and the model failed again"
    )
    assert turn(server, session, [asked])[1]["done"] == "stopped", "the same turn again: nothing in it is new"
    last = model.requests[-1]["messages"]
    assert [message["role"] for message in last] == ["user", "assistant", "user", "assistant", "user"]
    assert last[4]["content"][0]["tool_use_id"] == bad["id"]
    assert [line["step"] for line in journal(server) if "step" in line] == [1], "a call is counted once"


# --------------------------------------------------------------------------- what the model is writing
def test_progress_says_what_the_model_is_writing_in_fixed_words_and_counts(server, outbox, model, capsys):
    review = {"title": f"The {TELLTALE} coating", TELLTALE: 1, "findings": [{"severity": "presentation"}]}
    spec, check = use("spec", tool="evaluate_design"), use("check", review=review)
    other, call = use(TELLTALE, tool="evaluate_design"), use("call", tool=TELLTALE, input={"runs": 8})
    again = use("call", tool="evaluate_design", input={"runs": 8})
    model.script += [says({"type": "text", "text": f"I look up {TELLTALE}."}, spec), says(other, call), says(again)]
    model.script.append(says(check))
    seen: list[tuple[int, dict | None]] = []

    def between() -> None:
        """Keep what the relay says once it has read the piece the model just sent, which another thread does."""
        [token] = server.sessions
        answer = len(model.requests)
        last = max((said["characters"] for at, said in seen if at == answer and said), default=0)
        said: list = [None]

        def read() -> bool:
            said[0] = ask(server, "/progress", {"session": token})[1].get("progress")
            return bool(said[0]) and said[0]["characters"] > last

        until(read)
        seen.append((answer, said[0]))

    model.piece, model.between = 30, between
    status, reply = start(server, outbox)
    session = reply["session"]
    assert status == 200, reply
    blank = {"tool": "", "part": "", "reached": 0, "parts": 2}
    words = len(f"I look up {TELLTALE}.")
    assert [said for at, said in seen if at == 1] == [
        blank | {"writing": "text", "characters": words},
        blank | {"writing": "spec", "characters": words + len(json.dumps(spec["input"])), "tool": "evaluate_design"},
    ]
    quiet = {"ok": True, "progress": None, "answered": []}
    assert ask(server, "/progress", {"session": session}) == (200, quiet), "nobody is asked"

    # A tool the relay does not have, and a tool of the package that the build did not list, are not named. The
    # model is told that the first is no tool, and asks again.
    assert turn(server, session, [spec], output="the spec")[1]["calls"][0]["input"] == again["input"]
    assert {(said["writing"], said["tool"]) for at, said in seen if at == 2} == {("", ""), ("call", "")}
    # A call's reason comes first: the tool is named once the model has written it.
    assert {(said["writing"], said["tool"]) for at, said in seen if at == 3} == {
        ("call", ""),
        ("call", "evaluate_design"),
    }

    # The review: the part it has reached, by the parts the structure names, as the input comes piece by piece.
    assert turn(server, session, [again])[1]["calls"][0]["name"] == "check"
    written = [said for at, said in seen if at == len(model.requests)]
    assert {said["writing"] for said in written} == {"check"}
    assert [said["characters"] for said in written] == sorted({said["characters"] for said in written}), "it grows"
    assert written[-1]["characters"] == len(json.dumps(check["input"]))
    reached = [(said["part"], said["reached"]) for said in written]
    assert sorted(set(reached), key=reached.index) == [("", 0), ("title", 1), ("findings", 2)]
    assert TELLTALE not in json.dumps(seen), "no word that a model or a document wrote"

    logged = capsys.readouterr().err
    assert "/api/review/progress" not in logged, "a page asks it every few seconds: its answers are not logged"
    assert ask(server, "/progress", {"session": "no-such-review"}) == (404, {"ok": False, "error": relay.GONE})
    assert ask(server, "/progress", {"session": session, "more": 1})[0] == 400
    assert f"404 {relay.GONE}" in capsys.readouterr().err, "a refusal is logged, as any is"


def test_progress_of_a_review_that_has_ended_says_so_and_refuses_nothing(server, outbox, model, capsys):
    """The page asks while the turn that ends its review is answered: one question may come after the end."""
    session = passes(server, outbox, model) and next(iter(server.told))
    capsys.readouterr()
    ended = {"ok": True, "progress": None, "answered": None, "ended": True}
    assert ask(server, "/progress", {"session": session}) == (200, ended)
    assert "404" not in capsys.readouterr().err, "nothing for the log to call a fault"


def test_progress_names_the_part_that_a_revise_changes():
    session = relay.Session([], [], frozenset(), {}, "pdf", 0, 0.0, parts=("title", "findings"))
    session.writing = relay.BLANK | {"writing": "revise"}
    written = '{"parts": {"findings": ['
    event = SimpleNamespace(type="input_json", partial_json=written, snapshot={"parts": {"findings": []}})
    relay.follow(session, event)
    assert session.writing == relay.BLANK | {"writing": "revise", "characters": 24, "part": "findings", "reached": 1}


def test_progress_names_the_turn_that_has_its_answer_so_a_page_knows_one_that_was_lost(server, outbox, model):
    first, second = use("call", tool="evaluate_design", input={}), use("call", tool="evaluate_design", input={"n": 8})
    model.script += [says(first, second), says(use("spec", tool="evaluate_design"))]
    seen: list[tuple[int, object]] = []

    def between() -> None:
        """Keep which turn the relay says is answered while the model writes its answer to the next."""
        [token] = server.sessions
        seen.append((len(model.requests), ask(server, "/progress", {"session": token})[1]["answered"]))

    model.between = between
    session = start(server, outbox)[1]["session"]
    assert {told for at, told in seen if at == 1} == {None}, "while the first turn waits, no turn has its answer"
    assert ask(server, "/progress", {"session": session})[1]["answered"] == [], "the first turn holds no result"

    assert turn(server, session, [first, second])[0] == 200
    assert [told for at, told in seen if at == 2] == [[]], "still the turn before, while this one waits"
    assert ask(server, "/progress", {"session": session})[1]["answered"] == sorted([first["id"], second["id"]])


def test_a_stop_leaves_the_answer_the_model_is_writing_and_ends_the_review(server, outbox, model):
    call = use("call", tool="evaluate_design", input={})
    review = {"title": "A long review", "findings": [{"severity": "presentation"}] * 40}
    model.script += [says(call), says(use("check", review=review))]
    session = start(server, outbox)[1]["session"]
    stop: list[Any] = []

    def between() -> None:
        """Stop the review once the model has begun its answer, which goes on when the relay knows of the stop."""
        if stop:
            return
        sent = {"session": session, "status": relay.QUIT}
        stop.append(threading.Thread(target=lambda: stop.append(ask(server, "/stop", sent))))
        stop[0].start()
        until(lambda: server.sessions[session].halt)

    model.piece, model.between = 40, between
    status, reply = turn(server, session, [call])
    assert (status, reply["error"]) == (409, relay.HALTED), "the turn that waited is told so; nobody reads it"
    stop[0].join(timeout=20)
    assert stop[1] == (200, {"ok": True, "done": "quit", "said": relay.ENDS["quit"], "again": True})
    line = journal(server)[-1]
    assert (line["ended"], line["status"], line["given_back"]) == ("quit", relay.QUIT, True)
    assert (line["turns"], line["tokens"]["input_tokens"]) == (2, 200), "the answer that was left cost what it read"
    assert not server.sessions, "its place is free"
    assert turn(server, session, [call]) == stop[1], "a turn that comes late is told how the review ended"


def test_a_stop_that_gave_up_its_wait_still_ends_the_review_when_the_answer_is_left(server, outbox, model, monkeypatch):
    """The model sends nothing for longer than a stop waits: the stop is refused, and the review ends all the same."""
    monkeypatch.setattr(relay, "HALT_SECONDS", 0.05)
    call = use("call", tool="evaluate_design", input={})
    model.script += [says(call), says(use("check", review={"title": "A long review " * 40}))]
    session = start(server, outbox)[1]["session"]
    stop: list[Any] = []

    def between() -> None:
        """Hold the answer here: the stop comes, waits its time and gives up, and the answer goes on."""
        if not stop:
            until(lambda: server.sessions[session].writing["characters"] >= 40)
            stop.append(ask(server, "/stop", {"session": session, "status": relay.QUIT}))

    model.piece, model.between = 40, between
    assert turn(server, session, [call])[0] == 409, "the turn that waited: nobody reads it"
    assert [(status, reply["error"]) for status, reply in stop] == [(409, relay.STILL)], "the stop gave up its wait"
    assert not server.sessions, "the review ended when its answer was left: it holds its place no longer"
    line = journal(server)[-1]
    assert (line["ended"], line["status"], line["given_back"]) == ("quit", relay.QUIT, True)
    asked = len(model.requests)
    ended = (200, {"ok": True, "done": "quit", "said": relay.ENDS["quit"], "again": True})
    assert turn(server, session, [call]) == ended, "a tab that is loaded again gives the turn again, and is told"
    assert ask(server, "/stop", {"session": session, "status": relay.QUIT}) == ended, "and so is a stop asked again"
    assert len(model.requests) == asked, "the model is not asked again for a review that was stopped"


def test_a_stop_that_crosses_the_end_of_its_review_is_told_how_the_review_ended(server, outbox, model):
    """The review passes while a stop waits for it: the stop is told it passed, and not that it was stopped."""
    check = use("check", review=REVIEW)
    model.script.append(says(check))
    session = start(server, outbox)[1]["session"]
    held = server.sessions[session]
    assert held.busy.acquire(blocking=False), "as the turn that ends the review holds it"
    stop: list[Any] = []
    sent = {"session": session, "status": relay.QUIT}
    waits = threading.Thread(target=lambda: stop.append(ask(server, "/stop", sent)))
    waits.start()
    assert until(lambda: held.halt)
    passed = server.end(session, held, "passed", REVIEW)
    held.busy.release()
    waits.join(timeout=20)
    assert stop == [(200, {"ok": True} | passed)], "what the review ended as, not what the stop asked for"
    assert passed["done"] == "passed"
    assert [line["ended"] for line in journal(server) if "ended" in line] == ["passed"], "and it ended once"


def test_an_answer_that_was_left_is_counted_by_what_it_had_written(server, outbox, model):
    """The model counts its output when an answer ends: one that is left would cost a day's budget nothing."""
    call = use("call", tool="evaluate_design", input={})
    model.script += [says(call), says(use("check", review={"title": "x" * 6000}), output_tokens=0)]
    session = start(server, outbox)[1]["session"]
    stop: list[Any] = []

    pieces: list[int] = []

    def between() -> None:
        """Stop the review once the relay has read half the answer: the answer is then left."""
        pieces.append(300)
        if sum(pieces) != 3000:
            return
        until(lambda: server.sessions[session].writing["characters"] >= 3000)
        sent = {"session": session, "status": relay.QUIT}
        stop.append(threading.Thread(target=lambda: stop.append(ask(server, "/stop", sent))))
        stop[0].start()
        until(lambda: server.sessions[session].halt)

    model.piece, model.between = 300, between
    assert turn(server, session, [call])[0] == 409
    stop[0].join(timeout=20)
    line = journal(server)[-1]
    written = line["tokens"]["output_tokens"] - 50  # the first answer's 50
    assert 3000 // relay.CHARACTERS_A_TOKEN <= written <= 6000 // relay.CHARACTERS_A_TOKEN, "what it wrote, as tokens"
    assert line["dollars"] == pytest.approx((200 * 4 + line["tokens"]["output_tokens"] * 20) / 1e6, abs=1e-4)


def test_one_answer_gives_a_review_to_be_checked_twice_at_most(server, outbox, model):
    """Each ``revise`` reaches the browser as the whole review, so many in one answer would be many reviews."""
    check = use("check", review=REVIEW)
    many = [use("revise", parts={"title": f"Title {at}"}) for at in range(relay.REVIEWS_A_TURN + 1)]
    last = use("revise", parts={"title": "The coating"})
    model.script += [says(check), says(*many), says(last)]
    session = start(server, outbox)[1]["session"]
    status, reply = turn(server, session, [check], output="the title is too long", outcome="failed")
    assert (status, [call["id"] for call in reply["calls"]]) == (200, [last["id"]]), "none of the many reached it"
    told = model.requests[-1]["messages"][-1]["content"]
    refused = f"One answer gives `check` or `revise` at most {relay.REVIEWS_A_TURN} times."
    assert [each["content"] for each in told] == [refused] * len(many)
    assert reply["calls"][0]["input"] == {"review": REVIEW | {"title": "The coating"}}, "the draft is the last checked"


def test_a_review_stopped_in_its_first_answer_is_counted_and_given_back_twice_a_day(server, outbox, model):
    model.script += [says(use("spec", tool="evaluate_design"))] * 3
    model.piece = 5
    again = []
    for _ in range(relay.GIVEN_BACK_PER_MAILBOX + 1):
        sent = {"email": READER, "code": code_for(server, outbox), "document": {"kind": "pdf", "text": REPORT}}
        session = ask(server, "/start", sent | {"keep": False})[1]["session"]
        stop: list[Any] = []

        def between(session: str = session, stop: list = stop) -> None:
            if not stop:
                quits = {"session": session, "status": relay.QUIT}
                stop.append(threading.Thread(target=lambda: stop.append(ask(server, "/stop", quits))))
                stop[0].start()
                until(lambda: server.sessions[session].halt)

        model.between = between
        assert ask(server, "/turn", {"session": session, "results": {}})[0] == 409
        stop[0].join(timeout=20)
        again.append(stop[1][1].get("again"))
    assert again == [True, True, None], "the model was asked each time: not free, as one it never answered is"
    lines = journal(server)
    assert [(line["ended"], line["turns"], line["tokens"]["input_tokens"]) for line in lines] == [("quit", 1, 100)] * 3
    assert server.ledger.dollars == pytest.approx(sum(line["dollars"] for line in lines), abs=1e-3)
    assert server.ledger.dollars > 0, "and the day's budget holds what each cost"


def test_asking_what_the_model_writes_does_not_keep_a_silent_review(server, outbox, model, clock):
    model.script.append(says(use("spec", tool="evaluate_design")))
    status, reply = start(server, outbox)
    assert status == 200, reply
    clock.now += relay.SESSION_SECONDS - 1
    assert ask(server, "/progress", {"session": reply["session"]})[0] == 200
    clock.now += 2
    server.drop_idle()
    said = ask(server, "/progress", {"session": reply["session"]})[1]
    assert said["ended"] is True, "it waited too long, asked or not"
    assert reply["session"] not in server.sessions


def test_a_step_the_relay_does_not_have_is_told_which_it_has(server):
    refusal = "only /api/review and its code, start, turn, stop, progress are answered here"
    assert ask(server, "/nothing", {}) == (404, {"ok": False, "error": refusal})


# --------------------------------------------------------------------------- a review kept as a case
def record(step: int, tool: str = "evaluate_design", **more: object) -> dict:
    """Return one call's line of the trace, as the browser's recorder writes it."""
    return {"id": f"T{step}", "tool": tool, "outcome": "ok", "seconds": 0.412, "input": {"runs": 8}} | more


def case(server, name: str) -> dict[str, str]:
    """Return the files of one kept case, each by its name."""
    return {path.name: path.read_text(encoding="utf-8") for path in (server.cases / name).iterdir()}


def test_a_review_its_reader_lets_us_keep_is_kept_as_a_case(server, outbox, model):
    spec, call = use("spec", tool="evaluate_design"), use("call", tool="evaluate_design", input={"runs": 8})
    check = use("check", review=REVIEW)
    model.script += [says(spec), says(call), says(check)]

    reply = start(server, outbox, keep=True)[1]
    session, name = reply["session"], reply["case"]
    assert not server.cases.exists(), "a case is written when its review ends"
    turn(server, session, [spec], record=record(0, said="a spec is no line of the trace"))
    turn(server, session, [call], record=record(1, output={"resolution": 4}))
    assert turn(server, session, [check], outcome="passed", passed=True)[1]["done"] == "passed"

    ended = journal(server)[-1]
    assert (ended["review"], ended["kept"]) == (name, True), "the reader is given the name the journal has"
    kept = case(server, name)
    assert sorted(kept) == ["case.json", "report.txt", "review.json", "trace.jsonl"]
    assert kept["report.txt"] == REPORT
    assert [json.loads(line) for line in kept["trace.jsonl"].splitlines()] == [record(1, output={"resolution": 4})]
    assert json.loads(kept["review.json"]) == REVIEW
    assert json.loads(kept["case.json"]) == {key: value for key, value in ended.items() if key != "kept"}
    assert READER not in "".join(kept.values())
    assert "203.0.113" not in "".join(kept.values())
    assert server.held == sum(len(words.encode()) for words in kept.values())

    stats = io.StringIO()
    with contextlib.redirect_stdout(stats):
        assert command.main(["stats", str(server.cases)]) == 0, "the package reads a case as it reads an example"
    assert "evaluate_design" in stats.getvalue()


@pytest.mark.parametrize("how", ["stopped", "abandoned"])
def test_a_case_is_kept_however_its_review_ends(server, outbox, model, clock, how):
    call = use("call", tool="evaluate_design", input={"runs": 8})
    model.script += [says(call), says(stop="end_turn")]
    reply = start(server, outbox, keep=True)[1]
    if how == "abandoned":
        clock.now += relay.SESSION_SECONDS + 1
        server.drop_idle()
    else:
        assert turn(server, reply["session"], [call], record=record(1))[1]["done"] == "stopped"
    kept = case(server, reply["case"])
    assert sorted(kept) == ["case.json", "report.txt", "trace.jsonl"], "no review passed: there is none to keep"
    assert json.loads(kept["case.json"])["ended"] == how
    assert len(kept["trace.jsonl"].splitlines()) == (how == "stopped")


def test_a_case_is_named_even_when_the_model_stops_at_once(server, outbox, model):
    model.script.append(says(stop="end_turn"))
    status, reply = start(server, outbox, keep=True)
    assert (status, reply["done"]) == (200, "stopped")
    assert case(server, reply["case"])["report.txt"] == REPORT


@pytest.mark.parametrize("keep", ["yes", 1, None])
def test_keep_is_true_or_false(server, outbox, keep):
    status, reply = start(server, outbox, keep=keep)
    assert (status, reply["error"]) == (400, "keep says whether the review may be kept as a case: true or false")


def test_a_start_without_keep_is_refused(server, outbox):
    sent = {"email": READER, "code": code_for(server, outbox), "document": {"kind": "pdf", "text": REPORT}}
    assert ask(server, "/start", sent)[0] == 400


@pytest.mark.parametrize("bad", ["T1 ok", [record(1)], {"output": "x" * relay.RECORD_CHARACTERS}])
def test_a_calls_record_is_an_object_of_a_size(server, outbox, model, bad):
    call = use("call", tool="evaluate_design", input={})
    model.script.append(says(call))
    session = start(server, outbox, keep=True)[1]["session"]
    status, reply = turn(server, session, [call], record=bad)
    assert (status, reply["error"]) == (
        400,
        f"a call's record must be an object of at most {relay.RECORD_CHARACTERS} characters",
    )


def test_a_record_is_not_kept_when_the_reader_did_not_let_us(server, outbox, model):
    call = use("call", tool="evaluate_design", input={})
    model.script += [says(call), says(stop="end_turn")]
    session = start(server, outbox)[1]["session"]
    assert turn(server, session, [call], record=record(1))[1]["done"] == "stopped"
    assert not server.cases.exists()
    assert journal(server)[-1]["kept"] is False


def test_no_more_cases_are_kept_once_they_fill_their_room(server, outbox, model, monkeypatch):
    model.script += [says(stop="end_turn")] * 2
    first = start(server, outbox, keep=True)[1]
    monkeypatch.setattr(relay, "CASES_BYTES", server.held)
    second = start(server, outbox, "second@example.com", keep=True)[1]
    assert (second["done"], "case" in first, "case" in second) == ("stopped", True, False)
    assert [path.name for path in server.cases.iterdir()] == [first["case"]]
    assert [line["kept"] for line in journal(server)] == [True, False]


def test_the_room_the_cases_take_outlives_a_restart(server, outbox, model, clock, brief):
    model.script.append(says(stop="end_turn"))
    start(server, outbox, keep=True)
    with serving(model, clock, server.cases.parent, brief) as again:
        assert again.held == server.held > len(REPORT)
        again.shutdown()


def test_half_a_case_is_not_kept(server, outbox, model, monkeypatch, capsys):
    """A disk that fills while a case is written leaves nothing of the report, and the journal says so."""
    model.script.append(says(stop="end_turn"))
    write = Path.write_text

    def full(path: Path, *given: object, **named: object) -> int:
        if path.name == "trace.jsonl":
            raise OSError(28, "No space left on device")
        return write(path, *given, **named)

    monkeypatch.setattr(Path, "write_text", full)
    reply = start(server, outbox, keep=True)[1]
    assert (reply["done"], journal(server)[-1]["kept"], server.held) == ("stopped", False, 0)
    assert list(server.cases.iterdir()) == [], "the report was written before the disk filled: it is gone again"
    assert "a case was not kept (OSError)" in capsys.readouterr().err


def test_a_case_that_cannot_be_written_ends_its_review_all_the_same(server, outbox, model, capsys):
    model.script.append(says(stop="end_turn"))
    server.cases.write_text("a file stands where the folder should", encoding="utf-8")
    status, reply = start(server, outbox, keep=True)
    assert (status, reply["done"]) == (200, "stopped")
    assert journal(server)[-1]["kept"] is False
    assert "a case was not kept (" in capsys.readouterr().err


# --------------------------------------------------------------------------- a turn that is not one
def test_a_turn_must_answer_the_calls_that_were_asked_each_once(server, outbox, model):
    one, two = use("spec", tool="evaluate_design"), use("spec", tool="analyze_experiment")
    model.script.append(says(one, two))
    session = start(server, outbox)[1]["session"]
    error = "the results must be those of the calls the model asked for, each once"
    for results in ({one["id"]: gave()}, {one["id"]: gave(), two["id"]: gave(), "toolu_x": gave()}, [gave(), gave()]):
        assert ask(server, "/turn", {"session": session, "results": results}) == (400, {"ok": False, "error": error})
    whole = {one["id"]: gave(), two["id"]: gave() | {"more": 1}}
    assert ask(server, "/turn", {"session": session, "results": whole})[0] == 400
    whole[two["id"]] = gave(output="x" * (relay.RESULT_CHARACTERS + 1))
    assert ask(server, "/turn", {"session": session, "results": whole})[0] == 400
    assert ask(server, "/turn", {"session": "another", "results": {}})[0] == 404
    assert len(model.requests) == 1


def test_what_a_browser_says_of_a_call_is_kept_only_in_the_relays_own_words(server, outbox, model):
    asked = use("call", tool=TELLTALE, input={})
    model.script += [says(asked), says(stop="end_turn")]
    session = start(server, outbox)[1]["session"]
    odd = {"outcome": TELLTALE, "seconds": "fast", "refused_parts": -1, "error": "yes", "passed": 1}
    assert turn(server, session, [asked], **odd)[1]["done"] == "stopped"
    line = journal(server)[0]
    assert (line["tool"], line["outcome"], line["seconds"], line["refused_parts"]) == ("?", "?", 0.0, None)
    both = (line, journal(server)[-1])
    five = [json.dumps(each | {"review": f"{n}"}) for n in range(relay.COUNTED_FROM) for each in both]
    assert relay.counts(five, "9999")["milliseconds"]["median"] == 0.0, "a time that is no number is counted as none"
    assert "is_error" not in model.requests[1]["messages"][2]["content"][0]


def test_a_turn_waits_its_turn(server, outbox, model):
    asked = use("spec", tool="evaluate_design")
    model.script.append(says(asked))
    session = start(server, outbox)[1]["session"]
    with server.sessions[session].busy:
        status, reply = turn(server, session, [asked])
    assert (status, reply["error"]) == (409, "the model is still answering this review's last turn")


def test_a_turn_whose_answer_was_lost_is_answered_again_as_it_was(server, outbox, model, clock):
    first, second = use("call", tool="evaluate_design", input={}), use("call", tool="analyze_experiment", input={})
    model.script += [says(first), says(second), says(stop="end_turn")]
    session = start(server, outbox)[1]["session"]
    told = turn(server, session, [first])
    assert told[1]["calls"][0]["id"] == second["id"]
    assert turn(server, session, [first]) == told, "the answer did not reach the browser: it is told the same again"
    assert len(model.requests) == 2, "and the model is asked once"
    ended = turn(server, session, [second])
    assert ended[1]["done"] == "stopped"
    assert turn(server, session, [second]) == ended, "how the review ended is told again too"
    assert len(model.requests) == 3
    assert [line["step"] for line in journal(server) if "step" in line] == [1, 2], "each call is counted once"
    assert turn(server, session, [first]) == ended, "any turn of a review that has ended is told how it ended"
    how = {"done": "stopped", "said": relay.ENDS["stopped"], "again": True}
    assert server.told[session][:2] == (None, how)
    clock.now += relay.SESSION_SECONDS + 1
    assert ask(server, "", b"", {"Origin": None, "Content-Type": None}, method="GET")[0] == 200
    assert turn(server, session, [second])[0] == 404, "how it ended is forgotten in its turn"


def test_a_silent_review_is_dropped_when_the_page_asks_whether_reviews_are_taken(server, outbox, model, clock):
    first, second = use("call", tool="evaluate_design", input={}), use("call", tool="analyze_experiment", input={})
    model.script += [says(first), says(second)]
    session = start(server, outbox)[1]["session"]
    assert turn(server, session, [first])[0] == 200
    assert server.told[session][1]["calls"][0]["id"] == second["id"]
    clock.now += relay.SESSION_SECONDS + 1
    status, reply = ask(server, "", b"", {"Origin": None, "Content-Type": None}, method="GET")
    assert (status, reply["open"]) == (200, True), "a review nobody answers holds no place"
    assert journal(server)[-1]["ended"] == "abandoned"
    how = {"ok": True, "done": "abandoned", "said": relay.ENDS["abandoned"], "again": True}
    assert server.told[session][0] is None, "the calls the model asked for go with its conversation"
    assert turn(server, session, [first]) == (200, how), "a browser that comes back is told how it ended"
    assert ask(server, "/stop", {"session": session, "status": 0}) == (200, how), "and so is one that stops"
    assert [line["ended"] for line in journal(server) if "ended" in line] == ["abandoned"], "it ended once"


def test_the_maintainer_is_mailed_the_line_of_each_review_that_ended_and_what_the_day_has_come_to(
    outbox, model, clock, brief, tmp_path, capsys
):
    call, check = use("call", tool="evaluate_design", input={"runs": 8}), use("check", review=REVIEW)
    model.script += [says(call), says(stop="end_turn"), says(check)]
    with serving(model, clock, tmp_path, brief, alert=MAINTAINER) as server:
        reply = start(server, outbox, keep=True)[1]
        assert turn(server, reply["session"], [call])[1]["done"] == "stopped"
        assert until(lambda: len(outbox.emails) == 2), "the code, and then the alert"
        alert, line = outbox.emails[1], journal(server)[-1]
        assert outbox.sent_to[1] == [MAINTAINER]
        assert alert["Subject"] == "Second opinion: review 1 of today ended as stopped"
        words = alert.get_content()
        assert f"Review    {reply['case']}" in words
        assert "stopped: The reviewer stopped before its review passed the checker." in words
        assert f"Today     review 1 of the day (UTC); {server.ledger.dollars:.2f} of 5.00 dollars spent" in words
        assert f"Report    pdf, {len(REPORT)} characters" in words
        assert f"Dollars   {line['dollars']}" in words
        assert "Kept      yes, as the case of that name" in words
        assert "Status    - (the HTTP status" in words, "the browser did not say that it stopped"
        assert "Again     yes: its address may start another review today" in words
        assert TELLTALE not in words, "it holds the journal's line, and nothing of the report"
        assert READER not in words

        passed = start(server, outbox, "second@example.com")[1]["session"]
        assert turn(server, passed, [check], output="OK", outcome="passed", passed=True)[1]["done"] == "passed"
        assert until(lambda: len(outbox.emails) == 4), "a review that passed is mailed too: every review is counted"
        assert outbox.sent_to[3] == [MAINTAINER]
        assert outbox.emails[3]["Subject"] == "Second opinion: review 2 of today ended as passed"
        assert "passed: The review passed its checker." in outbox.emails[3].get_content()
        assert "second@example.com" not in outbox.emails[3].get_content(), "it names no reader"

        server.tell(line | {"kept": False, "given_back": False, "status": 524})
        words = outbox.emails[4].get_content()
        assert "Kept      no" in words
        assert "Status    524 (the HTTP status" in words
        assert "Again     no" in words
        server.ledger.emails = relay.EMAILS_PER_DAY
        server.tell(line)
        assert "the maintainer was not told of a review (the day's emails are all sent)" in capsys.readouterr().err
        server.ledger.emails = 0
        outbox.fail = OSError("no route")
        server.tell(line)
        assert "the maintainer was not told of a review (OSError)" in capsys.readouterr().err
        assert len(outbox.emails) == 5, "the two codes, and the three emails to the maintainer that went"
        server.journal.write_text("not a line of the journal\n", encoding="utf-8")
        assert server.ended_on(line["day"]) == 0, "a journal that cannot be read counts nothing, and stops no email"
        server.shutdown()


def test_a_browser_that_stopped_says_so_and_its_review_ends_at_once(server, outbox, model, monkeypatch):
    call = use("call", tool="evaluate_design", input={})
    model.script += [says(call)]
    session = start(server, outbox)[1]["session"]
    for bad in (True, "524", 600, -1, 5.0, None):
        status, reply = ask(server, "/stop", {"session": session, "status": bad})
        assert (status, reply["error"]) == (400, "status is the HTTP status the browser was last given, or 0 for none")
    monkeypatch.setattr(relay, "HALT_SECONDS", 0.05)
    with server.sessions[session].busy:
        assert ask(server, "/stop", {"session": session, "status": 524})[0] == 409, "the model still answers"

    status, reply = ask(server, "/stop", {"session": session, "status": 524})
    assert (status, reply) == (200, {"ok": True, "done": "broke", "said": relay.ENDS["broke"], "again": True})
    line = journal(server)[-1]
    assert (line["ended"], line["status"], line["turns"], line["given_back"]) == ("broke", 524, 1, True)
    assert not server.sessions, "its place is free at once"
    assert server.ledger.counts["reviews"] == {server.ledger.box(READER): 0}
    assert ask(server, "/stop", {"session": session, "status": 524}) == (status, reply), "a review ends once"
    assert turn(server, session, [call]) == (status, reply), "and a turn that comes late is told how"
    assert ask(server, "/stop", {"session": 7, "status": 0})[0] == 404
    assert ask(server, "/stop", {"session": "no such review", "status": 0})[0] == 404
    assert [line for line in journal(server) if "ended" in line] == [line], "and it has one line"


def test_a_relay_that_is_stopped_ends_each_review_that_runs(outbox, model, clock, brief, tmp_path):
    first, second = use("spec", tool="evaluate_design"), use("spec", tool="analyze_experiment")
    model.script += [says(first), says(second)]
    with serving(model, clock, tmp_path, brief, alert=MAINTAINER) as server:
        one = start(server, outbox)[1]["session"]
        two = start(server, outbox, "second@example.com")[1]["session"]
        had = {server.ledger.box(READER): relay.GIVEN_BACK_PER_MAILBOX}
        server.ledger.counts["given_back"] |= had  # one address has had reviews back already today
        with server.sessions[two].busy:  # the model still answers one of them
            server.leave()
        assert not server.sessions
        ended = [line for line in journal(server) if "ended" in line]
        assert [(line["ended"], line["given_back"]) for line in ended] == [("restarted", True)] * 2
        assert set(server.ledger.counts["reviews"].values()) == {0}, "each address may start again"
        assert server.ledger.counts["given_back"] == had, "the relay stopped them: it counts against no address"
        assert set(server.ledger.counts["codes"].values()) == {0}, "and each has the code it began with back"
        assert until(lambda: len(outbox.emails) == 4), "two codes, and the maintainer is told of both reviews"
        assert server.end(one, relay.Session([], [], frozenset(), {}, "pdf", 1, 0.0), "passed")["done"] == "passed"
        assert len(journal(server)) == len(ended), "a turn that ends later writes no second line for its review"
        server.shutdown()
    with serving(model, clock, tmp_path, brief) as again:
        assert again.ledger.counts["reviews"] == server.ledger.counts["reviews"], "the relay, started again"
        again.shutdown()


@pytest.mark.parametrize("seed", range(24))
def test_a_review_passes_on_a_network_that_loses_answers_and_sends_requests_twice(server, outbox, model, seed):
    """Whole reviews, each on a network that fails by chance: a request arrives twice, its answer is lost, and the
    model does not answer. Each review passes all the same, the model gives each of its answers once, and each
    call is counted once.
    """
    chance = random.Random(seed)  # noqa: S311 - a test's chance, not a secret
    calls = [use("call", tool="evaluate_design", input={"runs": runs}) for runs in range(6)]
    check = use("check", review=REVIEW)
    answers = [says(calls[0]), says(*calls[1:3]), says(calls[3]), says(*calls[4:]), says(check)]
    for answer in answers:
        model.script += [*([529] * chance.randrange(3)), answer]
    asked_of_model = len(model.script)

    def sends(step: str, sent: dict) -> dict:
        while True:
            status, reply = ask(server, step, sent)
            if chance.random() < 0.3:  # the request arrived twice: the browser reads the second answer
                status, reply = ask(server, step, sent)
            if chance.random() < 0.3 or status == 502:  # lost on its way, or the model did not answer
                continue
            assert status == 200, reply
            return reply

    reader = {"email": READER, "code": code_for(server, outbox), "document": {"kind": "pdf", "text": REPORT}}
    began = sends("/start", reader | {"keep": False})
    reply = began
    while "calls" in reply:
        results = {call["id"]: gave(passed=call["name"] == "check") for call in reply["calls"]}
        reply = sends("/turn", {"session": began["session"], "results": results})

    assert reply == {"ok": True, "done": "passed", "said": relay.ENDS["passed"]}
    assert (len(model.requests), model.script) == (asked_of_model, []), "the model gave each answer once"
    lines = journal(server)
    assert [line["step"] for line in lines if "step" in line] == list(range(1, 8)), "each call is counted once"
    [ended] = [line for line in lines if "ended" in line]
    assert (ended["ended"], ended["turns"], ended["calls"]) == ("passed", 5, 7)
    assert server.ledger.counts["reviews"] == {server.ledger.box(READER): 1}
    assert not server.sessions


def test_a_review_whose_browser_went_silent_is_dropped(server, outbox, model, clock):
    model.script += [says(use("spec", tool="evaluate_design")), says(stop="end_turn")]
    session = start(server, outbox)[1]["session"]
    clock.now += relay.SESSION_SECONDS + 1
    assert start(server, outbox, "second@example.com")[0] == 200
    assert journal(server)[0]["ended"] == "abandoned"
    assert turn(server, session, [])[1]["done"] == "abandoned"


# --------------------------------------------------------------------------- a request that is not the page's
@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Origin": "https://example.com"}, 403),
        ({"Origin": None}, 403),
        ({"X-Real-IP": None}, 403),
        ({"X-Real-IP": "not an address"}, 403),
        ({"Content-Type": "text/plain"}, 415),
        ({"Content-Length": None}, 411),
        ({"Content-Length": str(relay.MAX_BODY + 1)}, 413),
        ({"Transfer-Encoding": "chunked"}, 400),
    ],
)
def test_a_request_that_did_not_come_from_the_page_is_refused(server, outbox, headers, status):
    assert ask(server, "/code", {"email": READER}, headers)[0] == status
    assert not outbox.emails


@pytest.mark.parametrize(
    "body",
    [b"not json", b"[" * 100_000, b'{"email": "\xff"}', b"[]", b'{"email": "a@b.c", "more": 1}'],
    # Each case is named here. Unnamed, a body is its own name, and pytest puts the name of the test it runs in an
    # environment variable: Windows takes none longer than 32767 characters, so on Python 3.11 there the 100000
    # brackets failed the test before it began.
    ids=["not JSON", "nested too deep", "not UTF-8", "a list", "a key too many"],
)
def test_a_body_that_is_not_the_request_is_refused(server, outbox, body):
    status, reply = ask(server, "/code", body)
    assert (status, reply["ok"]) == (400, False)
    assert not outbox.emails


def test_a_body_shorter_than_it_says_is_refused(server, outbox, monkeypatch):
    monkeypatch.setattr(relay, "BODY_SECONDS", 0.3)
    assert ask(server, "/code", b'{"email": "rea', {"Content-Length": "40"})[0] == 408
    assert not outbox.emails


def test_an_ipv4_address_written_as_ipv6_is_counted_as_the_network_it_is():
    assert relay.network("::ffff:203.0.113.7") == relay.network("203.0.113.99") == "203.0.113.0/24"
    assert relay.network("2001:db8:1:2::3") == "2001:db8:1::/48"


def test_only_its_own_paths_are_answered(server):
    assert ask(server, "/other", {})[0] == 404
    assert ask(server, "x", {})[0] == 404
    assert ask(server, "/code", b"", method="GET")[0] == 404


def test_a_busy_relay_says_so(server, monkeypatch):
    monkeypatch.setattr(server, "slots", threading.BoundedSemaphore(1))
    with server.slots:
        status, reply = ask(server, "/code", {"email": READER})
    assert (status, reply["error"]) == (503, "the relay is busy: try again in a minute")


def test_a_failure_of_the_relay_is_said_without_what_caused_it(server, outbox, monkeypatch, capsys):
    monkeypatch.setattr(server.ledger, "count", lambda *_, **__: 1 / 0)
    assert ask(server, "/code", {"email": READER}) == (500, {"ok": False, "error": "the relay failed"})
    assert "500 the relay failed (ZeroDivisionError)" in capsys.readouterr().err


# --------------------------------------------------------------------------- the parts
def test_an_answers_cost_follows_the_models_prices():
    usage = anthropic.types.Usage(
        input_tokens=1000, output_tokens=2000, cache_read_input_tokens=30_000, cache_creation_input_tokens=4000
    )
    tokens, dollars = relay.cost(usage)
    assert dollars == pytest.approx((1000 * 4 + 2000 * 20 + 30_000 * 0.2 + 4000 * 5) / 1e6)
    assert tokens["cache_read_input_tokens"] == 30_000
    assert relay.cost(anthropic.types.Usage(input_tokens=1, output_tokens=1))[1] == pytest.approx(24e-6)


def test_a_review_that_is_not_one_is_counted_as_nothing():
    for odd in (None, [], "text", {"findings": "many", "reading": []}, {"claims": [1, None, []]}):
        counted = relay.tally(odd, BRIEF["words"])
        assert counted["state"] == "-"
        assert set(counted["claims"]) <= {"-/-/-"}


def test_the_relay_reads_the_brief_the_package_writes(model, clock, tmp_path):
    """The site's build writes ``process_improve.review.brief()`` beside the page; the relay's prompt is made of it.

    So the stand-in brief of the other tests has the shape of the real one, and a stored review of the package's
    own examples is counted by the real words, with none of them unknown.
    """
    review = pytest.importorskip("process_improve.review")
    path = tmp_path / "reviewer.json"
    path.write_text(json.dumps(review.brief()), encoding="utf-8")
    assert set(json.loads(path.read_text(encoding="utf-8"))) == set(BRIEF)
    with relay.Server(("127.0.0.1", 0), MAIL, model.client(), tmp_path, 5.0, brief=path, clock=clock) as server:
        session = server.session("text", REPORT)
    [system] = session.system
    assert "python -m process_improve.review check" in system["text"], "the instructions the commands print"
    assert "\n- `evaluate_design`: " in system["text"]
    structure = system["text"].rpartition("## What `schema` prints\n\n")[2]
    assert json.loads(structure) == review.Review.model_json_schema(), "the structure, to write a review from"
    assert {"evaluate_design", "analyze_experiment"} <= session.tools
    examples = sorted((SCRIPT.parents[2] / "skills" / "doe-reviewer" / "examples").glob("*/review.json"))
    assert len(examples) >= 3
    for example in examples:
        counted = relay.tally(json.loads(example.read_text(encoding="utf-8")), session.words)
        words = [
            word
            for name in ("findings", "claims", "checks", "conclusions")
            for key in counted[name]
            for word in key.split("/")
        ]
        assert relay.UNKNOWN not in [counted["state"], *words], example.parent.name
        assert sum(counted["checks"].values()) == len(review.schema.CHECKS), "every question of a review is counted"


def test_the_days_counts_start_afresh_at_midnight_utc(tmp_path, clock):
    ledger = relay.Ledger(tmp_path, clock)
    box = ledger.box("Reader+tag@Example.com")
    assert box == ledger.box(READER)
    ledger.spend(1.25)
    assert ledger.count("codes", box, 1, emails=1) is None
    assert ledger.count("codes", box, 1, emails=1) is not None
    assert relay.Ledger(tmp_path, clock).dollars == 1.25, "kept on disk"
    assert READER not in ledger.file.read_text(encoding="utf-8")
    clock.now += 12 * 3600
    assert not ledger.spent(0.01)
    assert ledger.count("codes", box, 1, emails=1) is None
    assert json.loads(ledger.file.read_text(encoding="utf-8")) == {
        "day": "2026-10-19", "dollars": 0.0, "emails": 1, "codes": {box: 1}, "reviews": {}, "given_back": {}
    }  # fmt: skip


def test_counts_written_before_reviews_were_given_back_are_read(tmp_path, clock):
    older = {"day": "2026-10-18", "dollars": 1.5, "emails": 2, "codes": {"a": 3}, "reviews": {"a": 1}}
    (tmp_path / "day.json").write_text(json.dumps(older), encoding="utf-8")
    ledger = relay.Ledger(tmp_path, clock)
    assert (ledger.dollars, ledger.counts) == (1.5, {"codes": {"a": 3}, "reviews": {"a": 1}, "given_back": {}})


def test_the_relay_sends_no_more_emails_in_a_day_than_it_may(tmp_path, clock, monkeypatch):
    monkeypatch.setattr(relay, "EMAILS_PER_DAY", 2)
    monkeypatch.setattr(relay, "MAILBOXES", 3)
    ledger = relay.Ledger(tmp_path, clock)
    assert [ledger.count("codes", name, 9, emails=1) for name in "ab"] == [None, None]
    assert "all the emails it sends in a day" in ledger.count("codes", "c", 9, emails=1)
    assert [ledger.count("reviews", name, 9) for name in "abc"] == [None, None, None]
    assert "too many addresses" in ledger.count("reviews", "d", 9)


@pytest.mark.parametrize("kept", ['{"day": "2026-10-18", "dollars": 3', '{"day": "2026-10-17", "dollars": 3}'])
def test_counts_cut_short_or_of_another_day_start_the_day_again(tmp_path, clock, kept):
    (tmp_path / "day.json").write_text(kept, encoding="utf-8")
    assert relay.Ledger(tmp_path, clock).dollars == 0.0


# --------------------------------------------------------------------------- the settings
def test_the_settings_come_from_the_environment_and_the_credentials(tmp_path):
    (tmp_path / "smtp-password").write_text("the password\n", encoding="utf-8")
    (tmp_path / "model-key").write_text("a-key\n", encoding="utf-8")
    environ = {
        "SMTP_HOST": "smtp.example.net",
        "SMTP_USER": "sender@factori.al",
        "SMTP_FROM_EMAIL": "review@factori.al",
        "STATE_DIRECTORY": str(tmp_path),
        "CREDENTIALS_DIRECTORY": str(tmp_path),
        "REVIEW_DAILY_DOLLARS": "2.50",
    }
    given = relay.settings(environ)
    assert given["mail"] == MAIL
    assert given["model"].api_key == "a-key"
    assert (given["budget"], given["folder"], given["origin"], given["only"]) == (2.5, tmp_path, ORIGIN, [])
    assert given["trusted"] == [], "every address has one review a day, until some are trusted with more"
    assert given["alert"] == "", "nobody is mailed a review that ended, until an address is given"
    assert relay.settings(environ | {"REVIEW_ALERT_EMAIL": MAINTAINER})["alert"] == MAINTAINER
    assert given["brief"] == Path("/srv/factorial/current/review/reviewer.json")
    other = relay.settings(environ | {"REVIEW_ORIGIN": "http://127.0.0.1:8000", "REVIEW_BRIEF": "/tmp/brief.json"})  # noqa: S108
    assert (other["origin"], other["brief"]) == ("http://127.0.0.1:8000", Path("/tmp/brief.json"))  # noqa: S108
    trial = relay.settings(environ | {"REVIEW_ONLY": "maker@example.org, second@example.org"})
    assert trial["only"] == ["maker@example.org", "second@example.org"]
    more = relay.settings(environ | {"REVIEW_TRUSTED": "maker@example.org,second@example.org"})
    assert (more["only"], more["trusted"]) == ([], ["maker@example.org", "second@example.org"])


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"SMTP_HOST": ""}, "SMTP_HOST must be set"),
        ({"SMTP_HOST": "", "STATE_DIRECTORY": ""}, "SMTP_HOST and STATE_DIRECTORY must be set"),
        ({"SMTP_PORT": "smtp"}, "SMTP_PORT is not a port number"),
        ({"REVIEW_DAILY_DOLLARS": "five"}, "REVIEW_DAILY_DOLLARS is not an amount in dollars, such as 5 or 2.50"),
        ({"REVIEW_ONLY": "maker@example.org; nobody"}, "REVIEW_ONLY is not a list of email addresses"),
        ({"REVIEW_TRUSTED": "maker@example.org nobody"}, "REVIEW_TRUSTED is not a list of email addresses"),
        ({"REVIEW_ALERT_EMAIL": "maker@example.org, nobody"}, "REVIEW_ALERT_EMAIL is not one email address"),
        ({"SMTP_USER": "sender"}, "SMTP_USER is set, but the credential smtp-password"),
        ({"REVIEW_DAILY_DOLLARS": "5"}, "REVIEW_DAILY_DOLLARS is set, but the credential model-key"),
    ],
)
def test_a_setting_that_is_missing_or_wrong_is_named(tmp_path, change, reason):
    environ = {
        "SMTP_HOST": "smtp.example.net",
        "SMTP_FROM_EMAIL": "review@factori.al",
        "STATE_DIRECTORY": str(tmp_path),
    }
    with pytest.raises(ValueError, match=re.escape(reason)):
        relay.settings(environ | change)


def test_with_no_budget_it_needs_no_key_and_stays_closed(tmp_path):
    environ = {
        "SMTP_HOST": "smtp.example.net",
        "SMTP_FROM_EMAIL": "review@factori.al",
        "STATE_DIRECTORY": str(tmp_path),
    }
    assert relay.settings(environ)["budget"] == 0.0


def test_the_command_takes_no_argument_and_names_a_bad_setting(monkeypatch, capsys):
    assert relay.main(["now"]) == 2
    monkeypatch.delenv("SMTP_HOST", raising=False)
    assert relay.main([]) == 1
    assert "factorial-review: SMTP_HOST" in capsys.readouterr().err


# --------------------------------------------------------------------------- with the package's own tools
def printed(*argv: str) -> tuple[int, str]:
    """Run one command of ``python -m process_improve.review`` here; return its exit code and what it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = command.main(list(argv))
    return code, out.getvalue()


@pytest.mark.slow
def test_a_stored_example_replayed_through_the_relay_passes_its_checker(outbox, model, clock, tmp_path):
    """The whole loop with the real tools: the relay, a model that asks what the example's reviewer asked, and a
    browser that answers each call with what the package's own command prints.

    The page's loop is to do what ``browser`` does below. The model here is a script, so this shows that the three
    tools carry a review from its first call to a passed check, and not that a model finds its way there.
    """
    example = SCRIPT.parents[2] / "skills" / "doe-reviewer" / "examples" / "seal-strength"
    stored = [json.loads(line) for line in (example / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    review = json.loads((example / "review.json").read_text(encoding="utf-8"))
    specs = [use("spec", tool=tool) for tool in dict.fromkeys(call["tool"] for call in stored)]
    calls = [use("call", tool=call["tool"], input=call["input"]) for call in stored]
    model.script += [says(*specs), *(says(call) for call in calls), says(use("check", review=review))]

    trace, written = tmp_path / "trace.jsonl", tmp_path / "review.json"

    def browser(asked: dict) -> dict:
        """Answer one call as the reader's browser is to: run the command, and say how it ended."""
        match asked["name"], asked["input"]:
            case "spec", {"tool": tool}:
                code, said = printed("spec", tool)
                return gave(said, error=code != 0)
            case "call", {"tool": tool, "input": tool_input}:
                code, said = printed("call", str(trace), tool, json.dumps(tool_input))
                line = json.loads(trace.read_text(encoding="utf-8").splitlines()[-1])
                parts = len(line["refused_parts"])
                how = {"outcome": line["outcome"], "seconds": line["seconds"], "refused_parts": parts}
                return gave(said, error=code != 0, record=line, **how)
        written.write_text(json.dumps(asked["input"]["review"]), encoding="utf-8")  # the third tool: check
        code, said = printed("check", str(written), str(trace), str(example / "report.md"))
        return gave(said, error=code != 0, outcome="passed" if code == 0 else "failed", passed=code == 0)

    path = tmp_path / "reviewer.json"
    path.write_text(json.dumps(package_brief()), encoding="utf-8")
    (tmp_path / "state").mkdir()
    with serving(model, clock, tmp_path / "state", path) as server:
        status, reply = start(server, outbox, report=(example / "report.md").read_text(encoding="utf-8"), keep=True)
        session, kept = reply.get("session"), server.cases / reply.pop("case")
        while "calls" in reply:
            results = {asked["id"]: browser(asked) for asked in reply["calls"]}
            status, reply = ask(server, "/turn", {"session": session, "results": results})
        server.shutdown()
        lines = journal(server)

    assert (status, reply) == (200, {"ok": True, "done": "passed", "said": relay.ENDS["passed"]})
    made = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert [(call["id"], call["tool"], call["outcome"]) for call in made] == [
        (call["id"], call["tool"], call["outcome"]) for call in stored
    ], "the calls the example's reviewer made, with the ids its review names"
    told = model.requests[-1]["messages"][-1]["content"][0]["content"]
    assert told.startswith(f"{made[-1]['id']} {made[-1]['outcome']} "), "the model reads what the command prints"

    *steps, ended = lines
    assert [step["name"] for step in steps] == ["spec"] * len(specs) + ["call"] * len(calls) + ["check"]
    assert [step.get("tool") for step in steps if step["name"] == "call"] == [call["tool"] for call in stored]
    assert {step["outcome"] for step in steps} == {"ok", "passed"}
    assert (ended["ended"], ended["calls"], ended["state"]) == ("passed", len(steps), review["reading"]["state"])
    assert sum(ended["claims"].values()) == len(review["claims"])
    assert sum(ended["findings"].values()) == len(review["findings"])
    assert relay.UNKNOWN not in json.dumps(lines), "every tool and every word of the review is one the relay knows"

    assert (kept / "trace.jsonl").read_text(encoding="utf-8") == trace.read_text(encoding="utf-8")
    code, said = printed("check", *(str(kept / name) for name in ("review.json", "trace.jsonl", "report.txt")))
    assert (code, said[:3]) == (0, "OK:"), "the kept case is a review the package's checker passes"


# --------------------------------------------------------------------------- the files that install it
def test_the_servers_files_agree_with_the_relay(tmp_path):
    """Caddy's route, the unit and the example settings name the port, the credentials and the settings it reads."""
    here = SCRIPT.parent
    caddy, unit = (here / "factorial.caddy").read_text(encoding="utf-8"), here / "factorial-review.service"
    route = re.search(r"@review path (.+)\n\thandle @review \{\n(.+?)\n\t\}\n", caddy, flags=re.DOTALL)
    assert route[1].split() == [relay.PATH, f"{relay.PATH}/*"]
    assert f"reverse_proxy {relay.ADDRESS[0]}:{relay.ADDRESS[1]} " in route[2]
    assert "header_up X-Real-IP {remote_host}" in route[2], "the relay counts by the address Caddy saw"
    [megabytes] = set(re.findall(r"(?:max_size|request_buffers) (\d+)MB", route[2]))
    assert int(megabytes) * 10**6 > relay.MAX_BODY, "a body too long is refused by the relay, in its own words"

    lines = unit.read_text(encoding="utf-8").splitlines()
    setup = (here / "setup.sh").read_text(encoding="utf-8")
    [command] = [line.partition("=")[2] for line in lines if line.startswith("ExecStart=")]
    assert f'install -o root -g root -m 755 "$here/{SCRIPT.name}" {command}\n' in setup
    assert SCRIPT.read_text(encoding="utf-8").startswith("#!/opt/factorial-review/bin/python -I\n")
    assert "python3 -m venv /opt/factorial-review " in setup, "where the script's first line looks for Python"
    assert "StateDirectory=factorial-review" in lines, "systemd names the folder in STATE_DIRECTORY"
    assert "DynamicUser=yes" in lines

    files = dict(line.partition("=")[2].split(":") for line in lines if line.startswith("LoadCredential="))
    assert files == {"smtp-password": "/etc/factorial/smtp-password", "model-key": "/etc/factorial/model-key"}
    credentials = tmp_path / "credentials"
    credentials.mkdir()
    for name in files:
        (credentials / name).write_text(f"the {name}\n", encoding="utf-8")
    read = [line.partition("=")[2] for line in lines if line.startswith("EnvironmentFile=")]
    assert read == ["/etc/factorial/feedback.env", "/etc/factorial/review.env"], "the mail settings are kept once"
    examples = "".join((here / f"{Path(file).stem}.env.example").read_text(encoding="utf-8") for file in read)
    environ = dict(line.split("=", 1) for line in examples.splitlines() if line and not line.startswith("#"))
    assert set(environ) >= {"SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_FROM_EMAIL", "REVIEW_DAILY_DOLLARS"}
    assert environ["REVIEW_ONLY"] == "", "as installed it is no trial: a report is taken from any address"
    assert environ["REVIEW_TRUSTED"] == "", "no address has more than its one review a day"
    assert environ["REVIEW_ALERT_EMAIL"] == "", "and nobody is mailed a review that ended"
    with pytest.raises(ValueError, match="SMTP_HOST and SMTP_FROM_EMAIL"):  # as installed, before they are filled in
        relay.settings(environ | {"STATE_DIRECTORY": str(tmp_path)})
    filled = {"SMTP_HOST": "smtp.example.net", "SMTP_FROM_EMAIL": "review@factori.al", "SMTP_USER": "sender"}
    systemd = {"STATE_DIRECTORY": str(tmp_path), "CREDENTIALS_DIRECTORY": str(credentials)}
    given = relay.settings(environ | filled | systemd)
    assert (given["budget"], given["mail"].password) == (0.0, "the smtp-password"), "closed until a budget is set"
    assert (
        relay.settings(environ | filled | systemd | {"REVIEW_DAILY_DOLLARS": "5"})["model"].api_key == "the model-key"
    )
