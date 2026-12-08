#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Say what a set of reviews shows about the tools: where they are fit for the purpose, and where not.

Every folder under the one given that holds a ``trace.jsonl`` is one review; its ``review.json`` is read
when it is there. The answer has four parts:

tools     for each tool: how many calls, in how many reviews, how they ended, and the median time of one
order     which tool a review calls first, and which tool follows which
faults    where a call crashed (a fault of the library), by the line that raised; and the parts of a call
          that were refused while the call itself went through
numbers   of the numbers the documents report: how many the tools reproduced, and why not for the rest.
          ``library_gap`` counts the numbers no tool computes, by kind of number.

Nothing here reads what a document said: the counts are of tool names, outcomes, and the fixed words of a
review. So the same counts can be kept for every review made, whether or not its data are kept.

Usage
-----
::

    python review_stats.py reviews/            # a report in text
    python review_stats.py reviews/ --json     # the same counts as JSON

A call's time is the time of the call alone. A trace made by ``review_tool.py`` starts Python afresh for
each call, so the first call of a tool also pays for what the tool imports.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

OUTCOMES = ("ok", "invalid", "refused", "crashed")


def outcome(call: dict[str, Any]) -> str:
    """Return how a call ended; a trace from before outcomes were recorded says so through its output."""
    if "outcome" in call:
        return call["outcome"]
    return "refused" if isinstance(call["output"], dict) and "error" in call["output"] else "ok"


def load(folder: Path) -> list[tuple[list[dict[str, Any]], dict[str, Any] | None]]:
    """Return each review under ``folder``: the calls of its trace, in order, and the review when it is there."""
    found = []
    for trace in sorted(folder.rglob("trace.jsonl")):
        calls = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()]
        review = trace.with_name("review.json")
        found.append((calls, json.loads(review.read_text(encoding="utf-8")) if review.is_file() else None))
    return found


def tools(traces: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Return one row per tool, the most called first."""
    ended: dict[str, Counter[str]] = defaultdict(Counter)
    seconds: dict[str, list[float]] = defaultdict(list)
    used: Counter[str] = Counter()
    warned: Counter[str] = Counter()
    for calls in traces:
        used.update({c["tool"] for c in calls})
        for c in calls:
            ended[c["tool"]][outcome(c)] += 1
            warned[c["tool"]] += bool(c.get("warnings"))
            if "seconds" in c:
                seconds[c["tool"]].append(c["seconds"])
    rows = [
        {
            "tool": tool,
            "calls": sum(by.values()),
            "reviews": used[tool],
            **{o: by[o] for o in OUTCOMES},
            "warned": warned[tool],
            "median_seconds": round(statistics.median(seconds[tool]), 3) if seconds[tool] else None,
        }
        for tool, by in ended.items()
    ]
    return sorted(rows, key=lambda r: -r["calls"])


def order(traces: list[list[dict[str, Any]]]) -> dict[str, list[list[Any]]]:
    """Return which tool is called first, and which tool follows which, each with its count."""
    first = Counter(calls[0]["tool"] for calls in traces if calls)
    follows = Counter(f"{a['tool']} > {b['tool']}" for calls in traces for a, b in pairwise(calls))
    after_trouble = Counter(
        f"{a['tool']} ({outcome(a)}) > {b['tool']}"
        for calls in traces
        for a, b in pairwise(calls)
        if outcome(a) != "ok"
    )
    counted = {"first": first, "follows": follows, "after_trouble": after_trouble}
    return {name: [list(x) for x in c.most_common()] for name, c in counted.items()}


def numbers(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the fate of the numbers the documents report, and the kinds of number no tool computes."""
    claims = [c for r in reviews for c in r["claims"]]
    fate = Counter(c["status"] if c["status"] == "reproduced" else f"{c['status']}: {c.get('cause')}" for c in claims)
    gaps = Counter(c.get("kind", "other") for c in claims if c.get("cause") == "library_gap")
    unanswered = Counter(c["id"] for r in reviews for c in r["checks"] if c["status"] == "cannot_tell")
    return {
        "reported": len(claims),
        "fate": [list(x) for x in fate.most_common()],
        "library_gap_by_kind": [list(x) for x in gaps.most_common()],
        "checks_not_answered": [list(x) for x in unanswered.most_common()],
    }


def summary(folder: Path) -> dict[str, Any]:
    """Return every count for the reviews under ``folder``."""
    found = load(folder)
    traces = [calls for calls, _ in found]
    crashed = [c for calls in traces for c in calls if outcome(c) == "crashed"]
    faults = Counter(f"{c['tool']} at {c.get('where') or 'a line not recorded'}" for c in crashed)
    made = [c for calls in traces for c in calls]
    parts = Counter(f"{c['tool']}: {part}" for c in made for part in c.get("refused_parts", []))
    return {
        "reviews": len(found),
        "calls": sum(map(len, traces)),
        "tools": tools(traces),
        "order": order(traces),
        "faults": [list(x) for x in faults.most_common()],
        "refused_parts": [list(x) for x in parts.most_common()],
        "numbers": numbers([review for _, review in found if review]),
    }


def text(s: dict[str, Any], most: int = 8) -> str:
    """Return the counts as a report to read."""
    out = [f"reviews: {s['reviews']}, tool calls: {s['calls']}", "", "Tools"]
    out.append(f"  {'tool':32s} calls reviews   ok invalid refused crashed  warned median s")
    for r in s["tools"]:
        took = "" if r["median_seconds"] is None else f"{r['median_seconds']:.3f}"
        ended = f"{r['ok']:4d} {r['invalid']:7d} {r['refused']:7d} {r['crashed']:7d} {r['warned']:7d}"
        out.append(f"  {r['tool']:32s} {r['calls']:5d} {r['reviews']:7d} {ended} {took:>8s}")
    titles = {
        "first": "Called first",
        "follows": "Which tool follows which",
        "after_trouble": "After a call that failed",
    }
    for key, title in titles.items():
        out += ["", title] + [f"  {n:4d}  {what}" for what, n in s["order"][key][:most]]
    out += ["", "Faults of the library (a call that raised)"] + [f"  {n:4d}  {what}" for what, n in s["faults"]]
    out += ["", "Parts of a call that were refused"] + [f"  {n:4d}  {what}" for what, n in s["refused_parts"]]
    n = s["numbers"]
    out += ["", f"Numbers the documents report: {n['reported']}"] + [f"  {k:4d}  {what}" for what, k in n["fate"]]
    out += ["", "Numbers no tool computes, by kind"] + [f"  {k:4d}  {what}" for what, k in n["library_gap_by_kind"]]
    out += ["", "Design questions left at 'cannot tell'"] + [
        f"  {k:4d}  {what}" for what, k in n["checks_not_answered"]
    ]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    """Print the statistics of the reviews under one folder."""
    paths = [a for a in argv if a != "--json"]
    if len(paths) != 1 or not Path(paths[0]).is_dir():
        print(__doc__)
        return 1
    counts = summary(Path(paths[0]))
    print(json.dumps(counts, indent=1) if "--json" in argv else text(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
