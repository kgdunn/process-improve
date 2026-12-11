"""Review a report as factori.al's Second opinion does, on this computer, and count what it cost.

The site makes a review in two halves. The relay on the server holds the language model
(``deploy/factorial/review_relay.py``). The reader's browser runs each tool the model asks for
(``web/second-opinion/bootstrap.py``). This script joins the same two halves in one process, with no browser, no email
and no server: a review made here asks the model what the site asks it, stops at the limits the site stops at,
and is counted in the lines the site's log would hold.

    ant auth login                                             # or set ANTHROPIC_API_KEY
    uv run python scripts/review_trial.py                      # the three stored examples
    uv run python scripts/review_trial.py report.pdf plan.docx # reports of your own
    uv run python scripts/review_trial.py cases/*/report.txt   # the cases the site kept, each under its own name

Each review is written to its own folder under ``--out``: the text that was sent, the calls made, what the checker
said of each review it refused, and, when a review passed, the review and the page a reader gets. ``trial.json``
there holds the counts: what each review cost, how it ended, and each call's tool, time and outcome, in order. It
holds each file's name, and no word of a report.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import secrets
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from process_improve import review as reviewer
from process_improve.review import link as review_link

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "skills" / "doe-reviewer" / "examples"
#: Seconds before a turn the model did not answer is given again: the waits of the page (``web/second-opinion/own.js``).
AGAIN = (5, 20, 60)


def load(name: str, path: Path):
    """Load a module from its file: the relay and the page's Python are files, not parts of the package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


relay = load("review_relay", ROOT / "deploy" / "factorial" / "review_relay.py")
page = load("review_page", ROOT / "web" / "second-opinion" / "bootstrap.py")


def ask(entry: str, **request) -> dict:
    """Ask the page's Python as the page does. A refusal comes back as ``{"ok": False, "error": why}``."""
    return json.loads(getattr(page, entry)(json.dumps(request)))


def patiently(step, pause=time.sleep):
    """Take one step of the relay. One the model did not answer is taken again after a wait, as the page does."""
    for wait in (*AGAIN, None):
        try:
            return step()
        except relay.RefusedError as refused:
            if wait is None or refused.status not in (502, 503):
                raise
            print(f"    {refused}: asking again in {wait} s")
            pause(wait)
    return None


def answer(asked: dict, calls: list[dict], text: str) -> dict:
    """Answer one call of the model here, as the reader's browser does; a tool call adds its line to ``calls``."""
    request = {"name": asked["name"], "input": asked["input"]}
    if asked["name"] == "call":
        request["id"] = f"T{len(calls) + 1}"
    if asked["name"] == "check":
        request |= {"calls": calls, "document": text}
    reply = ask("api_answer", **request)
    if not reply["ok"]:  # what the page tells the model when its Python could not answer at all
        failed = f"The call could not be made in the reader's browser: {reply['error']}"
        return {
            "output": failed,
            "error": True,
            "outcome": "crashed",
            "seconds": 0,
            "refused_parts": 0,
            "passed": False,
            "record": None,
        }
    if "call" in reply:
        calls.append(reply["call"])
    return reply["result"] | {"record": None}  # the relay keeps no case of a trial: this script writes its own


def review(server, kind: str, text: str, pause=time.sleep) -> dict:
    """Carry one review from its first answer to its end: how it ended, its calls, and the review if it passed."""
    token, calls, refused, passed = secrets.token_urlsafe(16), [], [], None
    reply = patiently(lambda: server.begin(token, "trial", 10**6, kind, text), pause)
    while "calls" in reply:
        results = {}
        for asked in reply["calls"]:
            result = results[asked["id"]] = answer(asked, calls, text)
            if result["passed"]:
                passed = asked["input"]["review"]
            print(f"    {asked['name']:5} {asked['input'].get('tool', ''):28} {result['outcome']}")
            if result["outcome"] == "failed":  # a review the checker refused: each one costs a whole review again
                refused.append(result["output"])
                print(why(result["output"]))
        turn = {"session": token, "results": results}
        reply = patiently(lambda turn=turn: server.turn(turn, ""), pause)
    return {**reply, "calls": calls, "refused": refused, "review": passed if reply["done"] == "passed" else None}


def why(said: str, most: int = 3, width: int = 110) -> str:
    """Return the start of what the checker said of a review it refused: its first lines, and how many follow."""
    lines = said.splitlines()
    more = [f"... and {len(lines) - most} more lines"] if len(lines) > most else []
    return "\n".join(f"        {line[:width]}" for line in [*lines[:most], *more])


def report(path: Path) -> tuple[str, str] | None:
    """Return a report's kind and its text, read as the page reads a file; None, with the reason said, if it cannot."""
    data = base64.b64encode(path.read_bytes()).decode()
    read = ask("api_read", name=path.name, data=data, most=relay.CHARACTERS)
    if not read["ok"]:
        print(f"{path.name}: not reviewed. {read['error']}")
        return None
    return read["kind"], read["text"]


def keep(folder: Path, text: str, made: dict) -> None:
    """Write what a review left: the text sent, its calls, each refusal, and the review with its page if it passed."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sent.txt").write_text(text, encoding="utf-8")
    (folder / "calls.jsonl").write_text("".join(json.dumps(call) + "\n" for call in made["calls"]), encoding="utf-8")
    if made["refused"]:
        refusals = (f"--- refused review {n}\n{said}\n" for n, said in enumerate(made["refused"], 1))
        (folder / "refused.txt").write_text("".join(refusals), encoding="utf-8")
    if made["review"] is None:
        return
    (folder / "review.json").write_text(json.dumps(made["review"], indent=1), encoding="utf-8")
    link, said = review_link.link(made["review"], made["calls"], ROOT)
    drawn = ask("api_report", review=made["review"], calls=made["calls"], document=text, link=link, said=said)
    if drawn["ok"]:
        (folder / "review.html").write_text(drawn["html"], encoding="utf-8")


def counts(journal: list[dict], labels: dict[str, str], wall: dict[str, float]) -> list[dict]:
    """Return each review's counts from the relay's journal: its own line, and its calls in the order made."""
    ended = [line for line in journal if "ended" in line]
    return [
        {"report": labels[line["review"]], **line, "wall_seconds": round(wall[line["review"]], 1)}
        | {"steps": [step for step in journal if step["review"] == line["review"] and "step" in step]}
        for line in ended
    ]


def show(trial: list[dict]) -> None:
    """Print the trial: a line for each review, then each tool's calls, time and outcomes."""
    print(f"\n{'report':24} {'ended':9} {'turns':>5} {'calls':>5} {'model s':>8} {'tools s':>8} {'dollars':>8}")
    for each in trial:
        tools = sum(step["seconds"] for step in each["steps"])
        row = f"{each['report'][:24]:24} {each['ended']:9} {each['turns']:5} {each['calls']:5}"
        print(f"{row} {each['seconds']:8.1f} {tools:8.2f} {each['dollars']:8.4f}")
    steps = [step for each in trial for step in each["steps"] if step["name"] == "call"]
    print(f"\n{'tool':32} {'calls':>5} {'seconds':>8}  outcomes")
    for tool in sorted({step["tool"] for step in steps}):
        mine = [step for step in steps if step["tool"] == tool]
        outcomes = ", ".join(f"{name} {n}" for name, n in sorted(Counter(step["outcome"] for step in mine).items()))
        print(f"{tool:32} {len(mine):5} {sum(step['seconds'] for step in mine):8.2f}  {outcomes}")
    tokens = sum((Counter(each["tokens"]) for each in trial), Counter())
    print("\ntokens: " + ", ".join(f"{name.removesuffix('_tokens')} {n:,}" for name, n in sorted(tokens.items())))
    print(f"total: {sum(each['dollars'] for each in trial):.2f} dollars for {len(trial)} reviews")


def examples() -> list[Path]:
    """Return the folders of the stored examples: a plan, a set of results, a finished analysis."""
    return sorted(path.parent for path in EXAMPLES.glob("*/report.md"))


def journal(server) -> list[dict]:
    """Return the lines the relay has written to its journal so far."""
    if not server.journal.is_file():
        return []
    return [json.loads(line) for line in server.journal.read_text(encoding="utf-8").splitlines()]


def main(argv: list[str] | None = None, model=None, pause=time.sleep) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("reports", nargs="*", type=Path, help="Word, PDF, Excel or text files; none: the examples")
    parser.add_argument("--out", type=Path, default=Path("review-trial"), help="where each review is written")
    parser.add_argument("--dollars", type=float, default=6.0, help="the most this run may cost, all reviews together")
    args = parser.parse_args(argv)
    # A kept case and a stored example are both a folder that holds ``report``: the folder is the name.
    names = [path.resolve().parent.name if path.stem == "report" else path.stem for path in args.reports]
    found = [(name, report(path)) for name, path in zip(names, args.reports, strict=True)]
    found = found or [(each.name, ("text", (each / "report.md").read_text(encoding="utf-8"))) for each in examples()]
    # The relay's own client, with the key or the sign-in of this computer.
    model = model or relay.anthropic.Anthropic(timeout=relay.MODEL_SECONDS)
    labels, wall = {}, {}
    with tempfile.TemporaryDirectory() as state:
        brief = Path(state) / "reviewer.json"
        brief.write_text(json.dumps(reviewer.brief()), encoding="utf-8")
        with relay.Server(("127.0.0.1", 0), None, model, Path(state), args.dollars, brief) as server:
            for label, read in found:
                if read is None:
                    continue
                if not server.open():
                    print(f"{label}: not reviewed. The run has spent its {args.dollars:.2f} dollars.")
                    continue
                print(f"{label}: {len(read[1]):,} characters")
                began, lines = time.monotonic(), journal(server)
                try:
                    made = review(server, *read, pause)
                except relay.RefusedError as refused:  # the model did not answer, each time it was asked
                    print(f"    not reviewed: {refused}")
                    continue
                name = journal(server)[len(lines)]["review"]
                labels[name], wall[name] = label, time.monotonic() - began
                keep(args.out / label, read[1], made)
                print(f"    {made['said']}")
            trial = counts(journal(server), labels, wall)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "trial.json").write_text(json.dumps(trial, indent=1), encoding="utf-8")
    if trial:
        show(trial)
    print(f"\nWritten to {args.out}/: trial.json holds these counts and each file's name, and no word of a report.")
    return 0 if trial and all(each["ended"] == "passed" for each in trial) else 1


if __name__ == "__main__":
    sys.exit(main())
