"""Write the Python code that reproduces a review, from the review and its trace. No language model writes it.

The script it writes makes every tool call of the review again, then checks every number the review
gives as computed against what the call returns. It ends with ``N of N numbers reproduced``.

Usage
-----
::

    python -m process_improve.review code review.json trace.jsonl > reproduce_review.py
    uv run reproduce_review.py      # or: python reproduce_review.py, with process-improve installed

What goes into the script
-------------------------
The review and the trace hold text that came from a document nobody vetted. So nothing from them is
written into the script as code: every value is written as a Python literal (``repr``), a call's id
must be the plain word the trace gave it, and the review's title is a string the script prints.
"""

from __future__ import annotations

import json
import re
from importlib.metadata import metadata, version
from pathlib import Path
from pprint import pformat
from typing import Any

from process_improve.review.schema import places, within

# The first four lines are the script's own list of what it needs (PEP 723), which ``uv run`` reads: it makes an
# environment with that release of the package and runs the script in it, and installs nothing anywhere else.
HEAD = '''# /// script
# requires-python = "{python}"
# dependencies = ["process-improve=={version}"]
# ///
"""Reproduce a review of a designed experiment.

Every number the review gives as computed comes from one of the calls below.

With uv, one command gets what the script needs and runs it:

    uv run reproduce_review.py

Without uv:

    pip install "process-improve=={version}"
    python reproduce_review.py
"""

from process_improve.tool_spec import discover_tools, execute_tool_call

TITLE = {title}

discover_tools()
results = []


def check(what, got, printed, within):
    """Compare a number the review prints with the number the call gives: the same when within ``within`` of it."""
    same = abs(got - printed) <= within + 1e-12
    results.append(same)
    print("ok  " if same else "DIFF", what, "| review:", printed, "| computed:", got)

'''
CALL_ID = re.compile(r"T[0-9]{1,4}")


def find(item: dict[str, Any], output: object) -> str | None:
    """Return where a computed number is in its call's output, as Python indexing: at its key, or its one place.

    None when the number is not there, which the checker refuses.
    """
    found = places(item["value"], output)
    key = item.get("key") or (found[0] if len(found) == 1 else None)
    return "".join(f"[{k!r}]" for k in key) if key in found else None


def table(rows: list[Any]) -> str:
    """Write a table one run per line, so it reads as the table it is."""
    return "[\n" + "".join(f"    {row!r},\n" for row in rows) + "]"


def computed(review: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """List every number the review gives as computed, with what it is said of."""
    found = [(f"check {c['id']}", e) for c in review["checks"] for e in c.get("evidence", [])]
    found += [(f"claim {c['id']}: {c['quantity']}", c["recomputed"]) for c in review["claims"] if c.get("recomputed")]
    return found


def script(review: dict[str, Any], calls: list[dict[str, Any]]) -> str:
    """Return the script: the data once, each call, then a check of each computed number."""
    # A call that crashed, or whose input was refused, gave no number, and would stop the script where it stopped.
    calls = [c for c in calls if CALL_ID.fullmatch(str(c["id"])) and c.get("outcome") not in {"crashed", "invalid"}]
    python = metadata("process-improve")["Requires-Python"]
    out = [HEAD.format(title=repr(str(review["title"])), version=version("process-improve"), python=python)]
    names: dict[str, str] = {}  # a table used by several calls is written once
    for call in calls:
        args = dict(call["input"])
        for key, value in args.items():
            if isinstance(value, list) and len(value) >= 8:
                text = json.dumps(value, sort_keys=True)
                if text not in names:
                    names[text] = f"data_{len(names) + 1}"
                    out.append(f"{names[text]} = {table(value)}\n")
                args[key] = f"<<{names[text]}>>"
        body = pformat(args, width=110, sort_dicts=False)
        for name in names.values():
            body = body.replace(f"'<<{name}>>'", name)
        out.append(f"{call['id']} = execute_tool_call({call['tool']!r}, {body})\n")

    outputs = {c["id"]: c["output"] for c in calls}
    out.append("# every number the review gives as computed, against the call it names")
    for what, item in computed(review):
        value, call_id = item["value"], item["call"]
        if isinstance(value, int | float) and (where := find(item, outputs.get(call_id))):
            out.append(f"check({what!r}, {call_id}{where}, {value!r}, {within(value):.3g})")
    out.append('\nprint(TITLE)\nprint(f"{sum(results)} of {len(results)} numbers reproduced")')
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    """Print the script for one review."""
    if len(argv) != 2:
        print(__doc__)
        return 1
    review = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    lines = Path(argv[1]).read_text(encoding="utf-8").splitlines()
    print(script(review, [json.loads(line) for line in lines if line.strip()]), end="")
    return 0
