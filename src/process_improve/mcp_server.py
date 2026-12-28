"""(c) Kevin Dunn, 2010-2026. MIT License.

MCP (Model Context Protocol) server for process-improve.

Exposes all ``@tool_spec``-decorated functions as MCP tools, making
them instantly available to Claude Desktop, Cursor, VS Code Copilot,
and any other MCP-compatible client.

Usage
-----

Run directly::

    python -m process_improve.mcp_server

Or via the installed entry-point::

    process-improve-mcp

Configuration for Claude Desktop (``claude_desktop_config.json``)::

    {
        "mcpServers": {
            "process-improve": {
                "command": "process-improve-mcp"
            }
        }
    }

For a client on another machine (Microsoft Copilot Studio, a company's own agent), serve the same
tools over Streamable HTTP, at ``/mcp``::

    PROCESS_IMPROVE_MCP_API_KEY=... process-improve-mcp --transport streamable-http --host 0.0.0.0

See :func:`serve_http` for what that transport turns on, and ``docs/user_guide/ai_assistants.rst``
for each client's steps.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import os
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any

from process_improve._extras import require_extra

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.tools import Tool
    from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata
except ImportError as exc:
    raise require_extra("mcp", "mcp") from exc

from process_improve._version import __version__
from process_improve.config import settings
from process_improve.tool_safety import ToolSafetyError, safe_execute_tool_call
from process_improve.tool_spec import discover_tools, execute_tool_call, get_tool_specs

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

_INSTRUCTIONS = (
    "Process improvement tools: robust statistics, multivariate analysis (PCA/PLS), "
    "control charts, designed experiments, batch process analysis, and regression. "
    "All tools accept JSON inputs and return JSON outputs."
)

# Opt-in safety. The default (stdio on the user's own machine) keeps the
# fast in-process path so local Claude Desktop / Cursor integrations don't
# pay subprocess overhead. ``--transport streamable-http`` turns safe mode on
# itself (see ``serve_http``); set ``PROCESS_IMPROVE_MCP_SAFE_MODE=1`` when a
# stdio server is otherwise reachable from untrusted clients.
# Reads via ``settings`` so tests can override at runtime (ENG-09 / ENG-27).

#: The environment variable that holds the key a caller over HTTP must present. It is read here and
#: not through ``settings``: that object's snapshot is made to be printed, and a key is a secret.
API_KEY_VARIABLE = "PROCESS_IMPROVE_MCP_API_KEY"

#: The addresses only this machine can reach, as the SDK lists them for its own check of the ``Host`` header.
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _serialise_tool_error(exc: Exception, tool_name: str) -> str:
    """Return a JSON error string that does not leak internal detail.

    An unexpected exception's message may carry internal detail (filesystem
    paths, library internals). Over an untrusted MCP transport that is an
    information-disclosure risk, so the full traceback is logged server-side and
    only a generic message is returned to the caller. (Structured
    :class:`ToolSafetyError`s, which have a curated payload, are handled by the
    caller before reaching here.)
    """
    logger.error("Tool %r raised an unexpected error", tool_name, exc_info=exc)
    return json.dumps({"error": "internal error while executing tool", "tool": tool_name})


class _SchemaPassthroughMetadata(FuncMetadata):
    """Hand-built ``FuncMetadata`` that skips pydantic argument validation.

    Each tool's published ``inputSchema`` comes from the ``@tool_spec``
    registry, not from a Python signature, so there is no pydantic argument
    model here to validate against. The arguments are passed through unchanged
    to :func:`process_improve.tool_spec.execute_tool_call`, which validates
    them against the tool's real pydantic input model (unknown keys raise
    ``ToolInputInvalidError`` there; see SEC-15).
    """

    def validate_arguments(self, arguments_to_validate: dict[str, Any]) -> dict[str, Any]:
        """Return a shallow copy of the arguments without validating them.

        Parameters
        ----------
        arguments_to_validate : dict[str, Any]
            The raw ``arguments`` dict from the MCP ``tools/call`` request.

        Returns
        -------
        dict[str, Any]
            The same key/value pairs, handed to the handler as ``**kwargs``.
        """
        return dict(arguments_to_validate)


def _make_tool_handler(tool_name: str) -> Callable[..., Awaitable[str]]:
    """Build the async MCP handler for ``tool_name``.

    ENG-30: the tool execution path is synchronous (in safe mode it blocks on a
    ``ProcessPoolExecutor`` future; otherwise it runs the tool in-process). To
    avoid blocking the MCP server's event loop - which would serialize
    concurrent requests when the server is fronted by HTTP / SSE - the blocking
    call is offloaded to a worker thread via ``run_in_executor``. Single-call
    behavior is unchanged.
    """

    async def handler(**kwargs: Any) -> str:  # noqa: ANN401
        """Run the registered tool and return its result as a JSON string."""
        loop = asyncio.get_running_loop()
        sync_call = safe_execute_tool_call if settings.mcp_safe_mode else execute_tool_call
        try:
            result = await loop.run_in_executor(None, sync_call, tool_name, kwargs)
            if isinstance(result, dict):
                return json.dumps(result, default=str, separators=(",", ":"))  # as execute_tool_call measures it
            return str(result)
        except ToolSafetyError as exc:
            # Structured safety errors carry a curated, non-sensitive payload.
            return json.dumps(exc.to_dict())
        except Exception as exc:  # noqa: BLE001 - the outer boundary: any error becomes a reply
            return _serialise_tool_error(exc, tool_name)

    return handler


def _build_tool(spec: dict[str, Any]) -> Tool:
    """Build one MCP ``Tool`` whose published ``inputSchema`` is the registry's schema.

    The tool is constructed directly (not via ``Tool.from_function``) so the
    ``parameters`` field - which the server publishes verbatim as the tool's
    ``inputSchema`` - is exactly ``spec["input_schema"]``: parameter types,
    required vs optional, enums, bounds, and ``anyOf`` unions all survive
    (issue #506). Signature introspection of the generic ``(**kwargs)``
    handler could not synthesize any of that.

    Parameters
    ----------
    spec : dict[str, Any]
        One entry from :func:`process_improve.tool_spec.get_tool_specs`, with
        ``"name"``, ``"description"``, and ``"input_schema"`` keys.

    Returns
    -------
    Tool
        The MCP tool registration object, ready to hand to ``MCPServer``.
    """
    return Tool(
        fn=_make_tool_handler(spec["name"]),
        name=spec["name"],
        title=None,
        description=spec["description"],
        parameters=spec["input_schema"],
        fn_metadata=_SchemaPassthroughMetadata(arg_model=ArgModelBase),
        is_async=True,
        context_kwarg=None,
        annotations=None,
    )


def create_server() -> MCPServer:
    """Create the MCP server with every ``@tool_spec`` tool registered.

    Returns
    -------
    MCPServer
        A server whose ``list_tools()`` publishes, for each registered tool,
        the same ``input_schema`` that
        :func:`process_improve.tool_spec.get_tool_specs` reports.
    """
    discover_tools()
    specs = get_tool_specs()
    logger.info("Registering %d tools with MCP server", len(specs))
    return MCPServer(
        "process-improve",
        version=__version__,
        instructions=_INSTRUCTIONS,
        tools=[_build_tool(spec) for spec in specs],
    )


#: The most of a refused request's body the server reads before it answers 401: the MCP SDK's own limit
#: for a request it serves (``mcp.server.transport_security``), so reading more would help no caller.
_REFUSED_BODY_LIMIT = 4 * 2**20


async def _discarded(scope: Scope, receive: Receive) -> None:
    """Read and drop a refused request's body, up to :data:`_REFUSED_BODY_LIMIT` bytes and one message more.

    A server that closes a connection with part of the request still unread resets it, and the
    caller can then see the reset in place of the answer: on Windows even for a small request, on
    Linux most often for one of a few megabytes. A caller that sends ``Expect: 100-continue`` holds
    its body until the server's first read asks for it, so the server does not read: the 401 goes at
    once and no body is sent. The 401 closes the connection, so a body past the limit is not read on
    and a caller without the key cannot make the server read without end.

    Parameters
    ----------
    scope : Scope
        The request's ASGI scope.
    receive : Receive
        The request's ASGI receive channel.
    """
    if dict(scope["headers"]).get(b"expect", b"").lower() == b"100-continue":
        return
    read = 0
    while read <= _REFUSED_BODY_LIMIT:
        message = await receive()
        if message["type"] != "http.request":  # the caller left
            return
        read += len(message.get("body", b""))
        if not message.get("more_body", False):
            return


class _KeyRequired:
    """Answer 401 to a request that does not carry the server's key.

    The key is taken from ``X-API-Key``, or from ``Authorization: Bearer``. Copilot Studio's "API key"
    sends the key as the whole value of a header the maker names, and its documentation does not say
    whether a ``Bearer`` prefix can be typed there; editors and the MCP SDK's own clients send ``Bearer``.

    Parameters
    ----------
    app : ASGIApp
        The application to guard.
    key : str
        The key a caller must present.
    """

    def __init__(self, app: ASGIApp, key: str) -> None:
        self.app = app
        self.key = key.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass on a request that carries the key, and the server's own start and stop events."""
        if scope["type"] == "http" and not self._carried(scope):
            from starlette.responses import Response  # noqa: PLC0415 - the web stack loads with the HTTP transport only

            await _discarded(scope, receive)
            refused = Response(status_code=401, headers={"WWW-Authenticate": "Bearer", "Connection": "close"})
            await refused(scope, receive, send)
            return
        await self.app(scope, receive, send)

    def _carried(self, scope: Scope) -> bool:
        headers = dict(scope["headers"])
        scheme, _, token = headers.get(b"authorization", b"").partition(b" ")
        given = headers.get(b"x-api-key") or (token if scheme.lower() == b"bearer" else b"")
        return hmac.compare_digest(given, self.key)  # in constant time: a comparison must not say how much matched


def http_app(server: MCPServer, host: str, key: str | None) -> ASGIApp:
    """Return the server as a web application that speaks Streamable HTTP at ``/mcp``.

    Each request stands alone and is answered in one JSON body: the tools never write to the client
    on their own, so no stream is held open, and the server can run as several copies behind a load
    balancer with no session pinned to one of them.

    Parameters
    ----------
    server : MCPServer
        The server, as :func:`create_server` returns it.
    host : str
        The address it will listen on. On a loopback address the SDK also checks each request's
        ``Host`` and ``Origin`` headers, against a web page that reaches for a local server.
    key : str or None
        The key every request must carry, or None for none.

    Returns
    -------
    ASGIApp
        The application, for ``uvicorn`` or any ASGI server.
    """
    app = server.streamable_http_app(stateless_http=True, json_response=True, host=host)
    return _KeyRequired(app, key) if key else app


def serve_http(host: str, port: int) -> None:
    """Serve the tools over Streamable HTTP, for a client on another machine.

    A transport that others can reach is not the user's own machine, so two things change from stdio:

    - Every call runs in safe mode (:attr:`process_improve.config.Settings.mcp_safe_mode`): its input is
      validated, and it runs in a process of its own with a time limit and a memory limit.
    - On any address but a loopback one, a caller must present the key in ``PROCESS_IMPROVE_MCP_API_KEY``,
      and the server does not start without one. TLS is the work of whatever stands in front of it.

    Parameters
    ----------
    host : str
        The address to listen on: ``127.0.0.1`` for this machine alone, ``0.0.0.0`` in a container.
    port : int
        The port to listen on.

    Raises
    ------
    SystemExit
        If ``host`` is not a loopback address and no key is set.
    """
    key = os.environ.get(API_KEY_VARIABLE) or None
    if key is None and host not in _LOOPBACK:
        raise SystemExit(
            f"process-improve-mcp does not serve on {host} without a key: other machines can reach that address. "
            f"Set {API_KEY_VARIABLE} to a long random value, or serve on 127.0.0.1."
        )
    settings.mcp_safe_mode = True
    import uvicorn  # noqa: PLC0415 - the web stack loads with the HTTP transport only

    uvicorn.run(http_app(create_server(), host, key), host=host, port=port)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for the MCP server.

    Over stdio, file descriptor 1 carries the JSON-RPC stream, and a native library such as osqp or
    HiGHS writes to it directly, past any Python-level redirect. While it serves, the SDK's
    ``stdio_server`` points fd 1 at stderr and writes the stream to a private duplicate, so a tool's
    output reaches stderr, in-process or in a safe-mode worker (which inherits fd 1). Handing
    ``stdio_server`` explicit streams would skip that. Python buffers ``sys.stdout`` over a pipe, so
    :func:`process_improve.tool_spec.execute_tool_call` flushes it as each call ends, while fd 1 still
    points at stderr: a print left in the buffer was otherwise written at exit, onto the stream.
    ``tests/test_mcp_server.py`` checks the stream (#1095).

    Parameters
    ----------
    argv : sequence of str, optional
        The command line's arguments; the process's own when None.
    """
    parser = argparse.ArgumentParser(prog="process-improve-mcp", description=_INSTRUCTIONS)
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="stdio for a client that starts this server itself (the default); streamable-http for one elsewhere",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="the address to serve HTTP on (default: this machine alone)"
    )
    parser.add_argument("--port", type=int, default=8000, help="the port to serve HTTP on (default: 8000)")
    args = parser.parse_args(argv)
    if args.transport == "stdio":
        create_server().run()
    else:
        serve_http(args.host, args.port)


if __name__ == "__main__":
    main()
