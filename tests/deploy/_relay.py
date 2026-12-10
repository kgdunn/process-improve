"""Stand-ins for what the review relay talks to, and the relay itself, loaded from its file.

``deploy/factorial/review_relay.py`` mails a code and asks a language model. A test gives it two stand-ins for
them. The SMTP server keeps each email it is handed. The model's API is a local server that answers each request
with the next message of the test's script, streamed as the real one streams it, and keeps what it was sent: so
the relay talks to it through the model's own SDK, and a test reads the very request the model would get.

The relay's own tests use them (``test_review_relay.py``), and so do the tests of what talks to the relay: the
review page (``tests/web/e2e/test_review_page.py``) and the trial script (``tests/deploy/test_review_trial.py``).
"""

from __future__ import annotations

import contextlib
import email
import email.policy
import http.server
import importlib.util
import json
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from process_improve import review

anthropic = pytest.importorskip("anthropic")

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Self

SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "factorial" / "review_relay.py"


def load():
    spec = importlib.util.spec_from_file_location("review_relay", SCRIPT)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


relay = load()

MAIL = relay.Mail("smtp.example.net", 587, "sender@factori.al", "the password", "review@factori.al")


class Outbox:
    """Each email the stand-in SMTP server was handed, parsed back from its bytes, and the error it raises instead."""

    def __init__(self) -> None:
        self.emails: list[Any] = []
        self.sent_to: list[list[str]] = []
        self.fail: Exception | None = None

    def code(self) -> str:
        """Return the code in the last email."""
        return re.search(r"^    ([0-9]{6})$", self.emails[-1].get_content(), flags=re.MULTILINE)[1]


def smtp(box: Outbox) -> type:
    """Return a stand-in for ``smtplib.SMTP`` that hands each email to ``box``."""

    class SMTP:
        def __init__(self, *_: object, **__: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def starttls(self, context: object = None) -> None:
            assert context is not None

        def login(self, user: str, password: str) -> None:
            assert (user, password) == (MAIL.user, MAIL.password)

        def send_message(self, message: Any, from_addr: str, to_addrs: list[str]) -> None:  # noqa: ANN401
            if box.fail:
                raise box.fail
            assert from_addr == MAIL.sender
            box.sent_to.append(to_addrs)
            box.emails.append(email.message_from_bytes(message.as_bytes(), policy=email.policy.default))

    return SMTP


#: Why a stand-in model says it makes a calculation, where a test gives no reason of its own.
WHY = "To check a number that the report gives."


def use(name: str, **given: object) -> dict:
    """Return one call of a tool, as the model asks for it: a calculation with its reason, which the relay requires."""
    use.made = getattr(use, "made", 0) + 1
    given = {"why": WHY} | given if name == "call" else given
    return {"type": "tool_use", "id": f"toolu_{use.made:04d}", "name": name, "input": given}


def says(*content: dict, stop: str = "tool_use", **usage: int) -> dict:
    """Return one answer of the model: its blocks, why it stopped, and the tokens it reports."""
    return {"content": list(content), "stop_reason": stop, "usage": {"input_tokens": 100, "output_tokens": 50} | usage}


def stream(message: dict, piece: int | None = None) -> Iterator[tuple[str, dict]]:
    """Yield the events the API streams for one message: a tool's input whole, or ``piece`` characters at a time."""
    usage = {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0} | message["usage"]
    head = {"id": "msg_01", "type": "message", "role": "assistant", "model": relay.MODEL, "content": []}
    yield "message_start", {"message": head | {"stop_reason": None, "stop_sequence": None, "usage": usage}}
    for index, block in enumerate(message["content"]):
        if block["type"] == "tool_use":
            written = json.dumps(block["input"])
            pieces = [written[at : at + piece] for at in range(0, len(written), piece)] if piece else [written]
            empty, deltas = {"input": {}}, [{"type": "input_json_delta", "partial_json": each} for each in pieces]
        elif block["type"] == "thinking":
            deltas = [{"type": "thinking_delta", "thinking": block["thinking"]}]
            deltas += [{"type": "signature_delta", "signature": block["signature"]}]
            empty = {"thinking": "", "signature": ""}
        else:
            empty, deltas = {"text": ""}, [{"type": "text_delta", "text": block["text"]}]
        yield "content_block_start", {"index": index, "content_block": block | empty}
        for delta in deltas:
            yield "content_block_delta", {"index": index, "delta": delta}
        yield "content_block_stop", {"index": index}
    ending = {"stop_reason": message["stop_reason"], "stop_sequence": None}
    yield "message_delta", {"delta": ending, "usage": {"output_tokens": usage["output_tokens"]}}
    yield "message_stop", {}


class Model(http.server.ThreadingHTTPServer):
    """A stand-in for the model's API: ``script`` holds the answers to come (a number is an error's HTTP status), and
    ``requests`` what it was sent.

    An answer is long in the writing, and a test of what is said meanwhile needs it to stop midway: with ``piece``,
    a tool's input comes that many characters at a time, and ``between`` is called after each piece of an answer has
    been sent, in the thread that sends it.
    """

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Answer)
        self.script: list[dict | int] = []
        self.requests: list[dict] = []
        self.piece: int | None = None
        self.between: Callable[[], None] | None = None

    def client(self) -> Any:  # noqa: ANN401 - the SDK's client
        """Return the SDK's client, sent here and told not to try twice."""
        return anthropic.Anthropic(api_key="a-test-key", base_url=f"http://127.0.0.1:{self.server_port}", max_retries=0)


class Answer(http.server.BaseHTTPRequestHandler):
    server: Model

    def do_POST(self) -> None:
        assert self.path == "/v1/messages"
        assert self.headers["Authorization"] == "Bearer a-test-key"
        self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        answer = self.server.script.pop(0)
        if isinstance(answer, int):
            body = json.dumps({"type": "error", "error": {"type": "api_error", "message": "it broke"}}).encode()
            self.send_response(answer)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        with contextlib.suppress(ConnectionError):  # the relay leaves an answer nobody waits for
            for name, data in stream(answer, self.server.piece):
                self.wfile.write(f"event: {name}\ndata: {json.dumps({'type': name} | data)}\n\n".encode())
                if name == "content_block_delta" and self.server.between:
                    self.server.between()

    def log_message(self, *_: object) -> None:
        pass


@contextmanager
def desk(origin: str, folder: Path, patch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Run the relay for the page at ``origin``, as the site runs it, with the stand-ins behind it.

    The relay has five dollars a day and the package's own instructions, and keeps its counts in ``folder``. What
    is given holds ``model`` (its ``script`` takes the answers to come), ``mail`` (the emails sent), ``relay``, and
    ``forward``: a browser test's route calls it to pass a request on as the site's web server does, with the
    reader's network address added.
    """
    mail = Outbox()
    patch.setattr(relay.smtplib, "SMTP", smtp(mail))
    brief = folder / "reviewer.json"
    brief.write_text(json.dumps(review.brief()), encoding="utf-8")
    with Model() as model, relay.Server(("127.0.0.1", 0), MAIL, model.client(), folder, 5.0, brief, origin) as running:
        for server in (model, running):
            threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

        def forward(route: Any) -> None:  # noqa: ANN401 - a Playwright Route
            step = re.search(r"/api/review(/[a-z]+)?$", route.request.url)[0]
            headers = route.request.all_headers() | {"x-real-ip": "203.0.113.7"}
            route.fulfill(response=route.fetch(url=f"http://127.0.0.1:{running.server_port}{step}", headers=headers))

        yield SimpleNamespace(model=model, mail=mail, relay=running, forward=forward, use=use, says=says)
        running.shutdown()
        model.shutdown()
