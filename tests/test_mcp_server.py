"""Tests for the MCP server (``process_improve.mcp_server``).

Covers three areas:

- ENG-30 (#312): the MCP dispatch path offloads blocking tool execution to a
  worker thread, so a slow tool call does not block other calls on the same
  (async) server.
- #506: the server must publish, for every registered tool, exactly the
  ``input_schema`` that ``get_tool_specs()`` reports; signature introspection
  of the generic ``(**kwargs)`` handler used to discard it entirely.
- #1095: over stdio, what a tool writes to stdout must not reach the protocol
  stream.

The MCP optional dependency is only present with the ``[mcp]`` extra
(``uv sync --dev --all-extras`` installs it), so these tests skip when it is
not installed.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from http import HTTPStatus
from importlib.metadata import version
from pathlib import Path

import pytest

pytest.importorskip("mcp.server.mcpserver")

import uvicorn  # the web server the mcp package serves HTTP with

from process_improve import mcp_server
from process_improve.config import settings
from process_improve.tool_safety import ToolTimeoutError
from process_improve.tool_spec import get_tool_specs

_SLEEP = 0.5


# ---------------------------------------------------------------------------
# Handler dispatch (ENG-30)
# ---------------------------------------------------------------------------


def test_single_call_returns_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single dispatch returns the tool result serialized as JSON (unchanged behavior)."""
    monkeypatch.setattr(mcp_server, "execute_tool_call", lambda name, payload: {"name": name, "echo": payload})
    handler = mcp_server._make_tool_handler("echo")

    out = asyncio.run(handler(value=5))

    assert '"name":"echo"' in out
    assert '"value":5' in out


def test_non_dict_result_is_stringified(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool returning a non-dict is passed through ``str()``, not ``json.dumps``."""
    monkeypatch.setattr(mcp_server, "execute_tool_call", lambda _name, _payload: 42)
    handler = mcp_server._make_tool_handler("scalar")

    assert asyncio.run(handler()) == "42"


def test_concurrent_dispatch_does_not_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two slow tool calls run concurrently rather than serializing on the event loop.

    Drive-by robustness fix from #513: the previous version asserted on wall
    clock (``elapsed < 1.7 * _SLEEP``), which flakes on loaded CI runners. A
    barrier both calls must reach while in flight proves the overlap directly,
    with no timing race: a serialized dispatch never has two calls in flight,
    so the barrier times out and raises ``BrokenBarrierError``.
    """
    barrier = threading.Barrier(2, timeout=20 * _SLEEP)

    def fake_exec(tool_name: str, _payload: dict) -> dict:
        barrier.wait()  # Blocks until BOTH calls are in flight at once.
        return {"tool": tool_name, "ok": True}

    monkeypatch.setattr(mcp_server, "execute_tool_call", fake_exec)
    handler = mcp_server._make_tool_handler("slow")

    async def run_two() -> list[str]:
        return await asyncio.gather(handler(), handler())

    results = asyncio.run(run_two())

    assert len(results) == 2
    assert all('"ok":true' in r for r in results)


def test_tool_safety_error_returns_curated_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``ToolSafetyError`` is serialized via its curated ``to_dict()`` payload."""

    def raise_timeout(_name: str, _payload: dict) -> dict:
        raise ToolTimeoutError("tool call timed out", details={"timeout_s": 10})

    monkeypatch.setattr(mcp_server, "execute_tool_call", raise_timeout)
    handler = mcp_server._make_tool_handler("slow")

    out = json.loads(asyncio.run(handler()))

    assert out == {"error": "timeout", "message": "tool call timed out", "details": {"timeout_s": 10}}


def test_unexpected_error_is_not_leaked(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unexpected exception yields a generic message, not the exception's own text."""

    def boom(_name: str, _payload: dict) -> dict:
        msg = "secret /internal/path detail"
        raise RuntimeError(msg)

    monkeypatch.setattr(mcp_server, "execute_tool_call", boom)
    handler = mcp_server._make_tool_handler("fragile")

    out = json.loads(asyncio.run(handler()))

    assert out == {"error": "internal error while executing tool", "tool": "fragile"}


def test_safe_mode_routes_through_safe_execute(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``settings.mcp_safe_mode`` on, dispatch goes through ``safe_execute_tool_call``."""
    calls: list[str] = []

    def fake_safe(name: str, _payload: dict) -> dict:
        calls.append(name)
        return {"safe": True}

    monkeypatch.setattr(mcp_server, "safe_execute_tool_call", fake_safe)
    monkeypatch.setattr(mcp_server.settings, "mcp_safe_mode", True)
    handler = mcp_server._make_tool_handler("guarded")

    out = asyncio.run(handler())

    assert calls == ["guarded"]
    assert '"safe":true' in out


# ---------------------------------------------------------------------------
# Schema publication (#506)
# ---------------------------------------------------------------------------


def test_published_schemas_match_registry_exactly() -> None:
    """Every registered tool's published ``inputSchema`` equals the registry's ``input_schema``.

    This is the acceptance criterion of #506: the schema an MCP client sees
    (``tools/list``) must be the one ``get_tool_specs()`` computed from the
    tool's pydantic input model - types, required vs optional, enums, bounds,
    and descriptions included - not an empty ``(**kwargs)`` schema.
    """
    server = mcp_server.create_server()
    published = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    specs = {spec["name"]: spec for spec in get_tool_specs()}

    assert set(published) == set(specs)
    assert len(specs) > 0
    for name, spec in specs.items():
        assert published[name].input_schema == spec["input_schema"], f"schema mismatch for tool {name!r}"
        assert published[name].description == spec["description"], f"description mismatch for tool {name!r}"


def test_optional_and_union_parameters_survive() -> None:
    """``anyOf`` unions and the required/optional split reach the published schemas intact.

    Pydantic emits ``anyOf`` (with no top-level ``"type"`` key) for unions such
    as ``int | None``; the old introspection-based registration collapsed every
    such parameter to a bare string. Assert the published schemas still carry
    them, so this test fails if registration ever regresses to introspection.
    """
    server = mcp_server.create_server()
    published = [tool.input_schema for tool in asyncio.run(server.list_tools())]

    n_with_any_of = sum(1 for schema in published if "anyOf" in json.dumps(schema))
    assert n_with_any_of > 0, "expected at least one published schema with an anyOf union"

    n_with_required = sum(1 for schema in published if schema.get("required"))
    assert n_with_required > 0, "expected at least one published schema with required parameters"


def test_call_tool_dispatches_raw_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real server call path hands the request arguments to ``execute_tool_call`` unchanged.

    Registration bypasses pydantic argument-model validation (the registry's
    own ``execute_tool_call`` validates against the tool's real input model),
    so the arguments must reach the dispatcher exactly as the client sent them.
    """
    seen: dict[str, object] = {}

    def fake_exec(name: str, payload: dict) -> dict:
        seen["name"] = name
        seen["payload"] = payload
        return {"ok": True}

    monkeypatch.setattr(mcp_server, "execute_tool_call", fake_exec)
    server = mcp_server.create_server()
    tool_name = get_tool_specs()[0]["name"]
    arguments = {"alpha": 1, "beta": [1.0, None, "x"], "gamma": {"nested": True}}

    result = asyncio.run(server.call_tool(tool_name, arguments))

    assert seen == {"name": tool_name, "payload": arguments}
    assert result.content[0].text == '{"ok":true}'  # compact, the form execute_tool_call's limit measures


def test_main_runs_created_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """``main()`` creates the server and hands control to its ``run()`` loop: stdio, with no argument."""
    ran: list[bool] = []

    class _FakeServer:
        def run(self) -> None:
            ran.append(True)

    monkeypatch.setattr(mcp_server, "create_server", _FakeServer)
    mcp_server.main([])

    assert ran == [True]


# ---------------------------------------------------------------------------
# Streamable HTTP: a client on another machine
# ---------------------------------------------------------------------------

_KEY = "a-long-random-value"


@contextlib.contextmanager
def _served(key: str | None) -> Iterator[str]:
    """Serve the tools over HTTP on a free port of this machine; yield the endpoint's URL."""
    app = mcp_server.http_app(mcp_server.create_server(), "127.0.0.1", key)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive(), "the server did not start"
            time.sleep(0.01)
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/mcp"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _asked(url: str, method: str, params: dict | None = None, headers: dict | None = None) -> tuple[int, dict]:
    """Send one JSON-RPC request as an HTTP client does, past any proxy; return the status and the answer."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode()
    accepts = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    request = urllib.request.Request(url, data=body, headers={**accepts, **(headers or {})})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=30) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as refused:
        return refused.code, {"www-authenticate": refused.headers.get("WWW-Authenticate")}


@pytest.mark.integration
def test_the_tools_are_listed_and_called_over_http() -> None:
    """Each request stands alone and is answered in JSON: no session to open first, no stream to read."""
    with _served(None) as url:
        status, listed = _asked(url, "tools/list")
        assert status == HTTPStatus.OK
        assert [tool["name"] for tool in listed["result"]["tools"]] == [spec["name"] for spec in get_tool_specs()]
        arguments = {"values": [1.0, 2.0, 3.0, 4.0, 100.0], "scale": "raw"}
        status, called = _asked(url, "tools/call", {"name": "median_absolute_deviation", "arguments": arguments})
        assert status == HTTPStatus.OK
        assert json.loads(called["result"]["content"][0]["text"])["mad"] == pytest.approx(1.0)


@pytest.mark.integration
def test_the_answer_to_initialize_names_the_release() -> None:
    """The first answer a client gets says which release computes its numbers; it held no version."""
    hello = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}
    with _served(None) as url:
        status, answer = _asked(url, "initialize", hello)
    assert status == HTTPStatus.OK
    assert answer["result"]["serverInfo"] == {"name": "process-improve", "version": version("process-improve")}


@pytest.mark.integration
def test_over_http_a_request_without_the_key_is_refused() -> None:
    """With a key set, a caller presents it in ``X-API-Key`` or as a bearer token, or is answered 401."""
    with _served(_KEY) as url:
        for refused in ({}, {"X-API-Key": "wrong"}, {"Authorization": f"Basic {_KEY}"}, {"Authorization": "Bearer"}):
            status, answer = _asked(url, "tools/list", headers=refused)
            assert (status, answer) == (HTTPStatus.UNAUTHORIZED, {"www-authenticate": "Bearer"}), refused
        for carried in ({"X-API-Key": _KEY}, {"Authorization": f"Bearer {_KEY}"}, {"authorization": f"bearer {_KEY}"}):
            status, answer = _asked(url, "tools/list", headers=carried)
            assert status == HTTPStatus.OK, carried
            assert len(answer["result"]["tools"]) == len(get_tool_specs())


@pytest.mark.integration
def test_a_large_request_without_the_key_is_answered_401_not_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server reads a refused request's body before it answers, or closing the connection would reset it.

    A reset reaches the caller in place of the 401: on Windows even for a small request, on Linux most often
    from a request of a few megabytes, as these are.
    """
    monkeypatch.setattr(mcp_server, "_REFUSED_BODY_LIMIT", 8 * 2**20)  # under 4 MiB the reset is too rare to test
    with _served(_KEY) as url:
        for _ in range(3):
            status, answer = _asked(url, "tools/list", {"pad": "x" * 5_000_000})
            assert (status, answer) == (HTTPStatus.UNAUTHORIZED, {"www-authenticate": "Bearer"})


@pytest.mark.integration
def test_a_caller_that_waits_for_100_continue_is_refused_before_it_sends_its_body() -> None:
    """Reading the body would answer ``100 Continue``, and the caller would send all of it to be refused."""
    with _served(_KEY) as url:
        address = urllib.parse.urlsplit(url)
        with socket.create_connection((address.hostname, address.port), timeout=10) as caller:
            caller.sendall(
                b"POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                b"Content-Length: 2000000\r\nExpect: 100-continue\r\n\r\n"
            )
            head = caller.recv(4096).lower()
    assert head.startswith(b"http/1.1 401")
    assert b"connection: close" in head, "the body it holds back is not read: the connection ends with the answer"


@pytest.mark.parametrize(
    ("messages", "read"),
    [
        ([{"type": "http.request", "body": b"ab", "more_body": True}, {"type": "http.request", "body": b"c"}], 2),
        ([{"type": "http.request", "body": b"ab", "more_body": True}, {"type": "http.disconnect"}], 2),
        ([{"type": "http.request", "body": b"x" * 9, "more_body": True}] * 5, 2),
        ([{"type": "http.request", "body": b"x" * 10, "more_body": True}, {"type": "http.request", "body": b""}], 2),
    ],
    ids=["to the end of the body", "until the caller leaves", "no further than the limit", "a body of the limit"],
)
def test_a_refused_body_is_read_to_its_end_or_to_the_limit(
    monkeypatch: pytest.MonkeyPatch, messages: list[dict], read: int
) -> None:
    monkeypatch.setattr(mcp_server, "_REFUSED_BODY_LIMIT", 10)
    given = iter(messages)
    asked: list[dict] = []

    async def receive() -> dict:
        asked.append(next(given))
        return asked[-1]

    asyncio.run(mcp_server._discarded({"headers": []}, receive))
    assert len(asked) == read


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Record what ``serve_http`` hands to uvicorn, in place of serving; leave safe mode as it was found."""
    calls: list[dict] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **how: calls.append({"app": app, **how}))
    monkeypatch.setattr(mcp_server, "create_server", lambda: "the server")
    monkeypatch.setattr(mcp_server, "http_app", lambda server, host, key: (server, host, key))
    monkeypatch.setattr(settings, "mcp_safe_mode", False)
    monkeypatch.delenv(mcp_server.API_KEY_VARIABLE, raising=False)
    return calls


def test_serving_http_turns_safe_mode_on(served: list[dict]) -> None:
    """A transport others can reach is not the user's own machine: every call is validated and isolated."""
    mcp_server.main(["--transport", "streamable-http", "--port", "8123"])

    assert settings.mcp_safe_mode is True
    assert served == [{"app": ("the server", "127.0.0.1", None), "host": "127.0.0.1", "port": 8123}]


def test_serving_beyond_this_machine_needs_a_key(served: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    """Off the loopback address the server does not start without a key, and says which variable holds it."""
    with pytest.raises(SystemExit, match=mcp_server.API_KEY_VARIABLE):
        mcp_server.serve_http("0.0.0.0", 8000)  # noqa: S104 - the address a container listens on
    assert served == []
    assert settings.mcp_safe_mode is False, "nothing was changed by a refusal"

    monkeypatch.setenv(mcp_server.API_KEY_VARIABLE, "")  # an empty value is no key
    with pytest.raises(SystemExit):
        mcp_server.serve_http("0.0.0.0", 8000)  # noqa: S104

    monkeypatch.setenv(mcp_server.API_KEY_VARIABLE, _KEY)
    mcp_server.serve_http("0.0.0.0", 8000)  # noqa: S104
    assert served == [{"app": ("the server", "0.0.0.0", _KEY), "host": "0.0.0.0", "port": 8000}]  # noqa: S104


# ---------------------------------------------------------------------------
# The stdio protocol stream (#1095)
# ---------------------------------------------------------------------------

# A server with one extra tool that writes to stdout as osqp and HiGHS do, straight to file
# descriptor 1, and as a Python print does. It is a file, not ``-c``, so a spawned safe-mode
# worker re-imports it and finds the tool.
_NOISY_SERVER = """
import os

from pydantic import BaseModel, ConfigDict

from process_improve import mcp_server
from process_improve.tool_spec import tool_spec


class _NoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


@tool_spec(name="write_to_stdout", description="Write to stdout from C and from Python.", input_model=_NoInput)
def write_to_stdout(spec: _NoInput) -> dict:
    os.write(1, b"Polishing not needed - no active set detected at optimal point\\n")
    print("printed from Python")
    return {"ok": True}


if __name__ == "__main__":
    mcp_server.main()
"""

_REQUESTS = [
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}},
    },
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "write_to_stdout", "arguments": {}}},
]


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize(
    "safe_mode",
    [
        "0",
        pytest.param(
            "1",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="not checked: a Windows worker's standard handles are its own"
            ),
        ),
    ],
)
def test_a_tool_writing_to_stdout_leaves_the_stdio_protocol_stream_valid(tmp_path: Path, safe_mode: str) -> None:
    """Over stdio, every line on stdout is a JSON-RPC message, whatever a tool writes to file descriptor 1.

    The MCP SDK's ``stdio_server`` points fd 1 at stderr while it serves and writes the protocol to a
    private duplicate, so a tool's output lands on stderr, in-process or in a safe-mode worker. A print
    sits in Python's stdout buffer until the call ends flushes it. Without that flush it was written
    at exit, after the SDK had pointed fd 1 back at the protocol stream, or was lost with the worker.
    """
    script = tmp_path / "noisy_server.py"
    script.write_text(_NOISY_SERVER, encoding="utf-8")
    env = {**os.environ, "PROCESS_IMPROVE_MCP_SAFE_MODE": safe_mode, "PROCESS_IMPROVE_TOOL_TIMEOUT": "60"}
    env.pop("PYTHONUNBUFFERED", None)  # buffer stdout, as Python does over a pipe unless told otherwise
    pipe = subprocess.PIPE

    lines: list[bytes] = []
    with subprocess.Popen([sys.executable, str(script)], stdin=pipe, stdout=pipe, stderr=pipe, env=env) as server:  # noqa: S603
        watchdog = threading.Timer(180, server.kill)  # a hung server is killed, which ends the read below
        watchdog.start()
        try:
            server.stdin.write("".join(json.dumps(request) + "\n" for request in _REQUESTS).encode())
            server.stdin.flush()
            # Keep stdin open until the call is answered: at the end of its input the server answers a
            # call still in flight with "Connection closed".
            for line in server.stdout:
                lines.append(line)
                if b'"id":2' in line.replace(b" ", b""):
                    break
            rest, stderr = server.communicate(timeout=60)
        finally:
            watchdog.cancel()
    lines += rest.splitlines()

    messages = []
    for line in filter(bytes.strip, lines):
        try:
            messages.append(json.loads(line))
        except ValueError:
            pytest.fail(f"a line on the protocol stream is not JSON: {line!r}")
    assert all(isinstance(message, dict) and message.get("jsonrpc") == "2.0" for message in messages), lines
    answer = next(message for message in messages if message.get("id") == 2)
    assert json.loads(answer["result"]["content"][0]["text"]) == {"ok": True}
    assert b"Polishing not needed" in stderr
    assert b"printed from Python" in stderr
