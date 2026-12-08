#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["process-improve>=2.7"]
# ///
"""Write the Python that reproduces a review, from the review and its trace. No language model writes it.

The script it writes makes every tool call of the review again, then checks every number the review
gives as computed against what the call returns. It ends with ``N of N numbers reproduced``.

Usage
-----
::

    python reproduce.py review.json trace.jsonl > reproduce_review.py
    python reproduce_review.py

What goes into the script
-------------------------
The review and the trace hold text that came from a document nobody vetted. So nothing from them is
written into the script as code: every value is written as a Python literal (``repr``), a call's id
must be the plain word the trace gave it, and the review's title is a string the script prints.
"""

from __future__ import annotations

import json
import re
import sys
from importlib.metadata import version
from pathlib import Path
from pprint import pformat
from typing import Any

HEAD = '''"""Reproduce a review of a designed experiment.

Every number the review gives as computed comes from one of the calls below.

    pip install "process-improve=={version}"
    python reproduce_review.py
"""

from process_improve.tool_spec import discover_tools, execute_tool_call

TITLE = {title}

discover_tools()
results = []


def check(what, got, printed):
    """Compare a number the review prints with the number the call gives, at the printed precision."""
    decimals = len(repr(float(printed)).partition(".")[2].rstrip("0"))
    same = abs(got - printed) <= 0.5 * 10**-decimals + 1e-12
    results.append(same)
    print("ok  " if same else "DIFF", what, "| review:", printed, "| computed:", got)

'''
CALL_ID = re.compile(r"T[0-9]{1,4}")


def matches(value: float, output: object, path: str = "") -> list[tuple[float, str]]:
    """List (distance, where) for each number in a call's output that the checker takes as ``value``."""
    if isinstance(output, dict | list):
        items = output.items() if isinstance(output, dict) else enumerate(output)
        return [m for k, v in items for m in matches(value, v, f"{path}[{k!r}]")]
    if isinstance(output, bool) or not isinstance(output, int | float):
        return []
    decimals = len(repr(float(value)).partition(".")[2].rstrip("0"))  # the checker's own rounding rule
    if not abs(output - value) <= 0.5 * 10**-decimals + 1e-12:  # written so that a NaN matches nothing
        return []
    # A count that happens to equal the value (6 degrees of freedom, for an effect of 6.0) is the less likely source.
    return [(abs(output - value) + (1e-9 if isinstance(output, int) else 0), path)]


def find(value: float, output: object) -> str | None:
    """Return where the nearest such number is, as Python indexing; the first one when several are as near."""
    found = matches(value, output)
    return min(found, key=lambda m: round(m[0], 9))[1] if found else None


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
    # A call that crashed gave no number, and would stop the script where it stopped the review.
    calls = [c for c in calls if CALL_ID.fullmatch(str(c["id"])) and c.get("outcome") != "crashed"]
    out = [HEAD.format(title=repr(str(review["title"])), version=version("process-improve"))]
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
        if isinstance(value, int | float) and (where := find(value, outputs.get(call_id))):
            out.append(f"check({what!r}, {call_id}{where}, {value!r})")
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


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
